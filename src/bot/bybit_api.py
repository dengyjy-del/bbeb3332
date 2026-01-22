# src/bot/bybit_api.py
from __future__ import annotations

import logging
import random
import re
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Deque, Optional

from pybit.unified_trading import HTTP, WebSocket

from .config import Settings

logger = logging.getLogger(__name__)

# ============================================================
# Non-retryable defaults
# ============================================================

NON_RETRYABLE_DEFAULT = {10001}  # Not supported symbols


# ============================================================
# Errors / classification helpers
# ============================================================


class BybitRestError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        op: str,
        ret_code: Optional[int] = None,
        ret_msg: Optional[str] = None,
        http_status: Optional[int] = None,
        payload: Optional[dict[str, Any]] = None,
        cause: Optional[BaseException] = None,
    ) -> None:
        super().__init__(message)
        self.op = op
        self.ret_code = ret_code
        self.ret_msg = ret_msg
        self.http_status = http_status
        self.payload = payload or {}
        self.__cause__ = cause


class BybitNonRetryableError(BybitRestError):
    pass


class BybitTransientError(BybitRestError):
    pass


# ============================================================
# Main API wrapper
# ============================================================


class BybitAPI:
    """
    Обёртка над pybit (V5 Unified Trading).

    REST:
    - управляемая retry-политика из config: bybit.rest_retry.*
    - критично: retCode=10001 (Not supported symbols) -> NON-RETRYABLE FAIL (без backoff/повторов)
    - единичный лог non-retryable (без спама) по (op,retCode,category,symbol)

    WS:
    - reset/recreate + re-subscribe
    - WS-supervisor: защита от reset storm (лимиты + cooldown)

    NEW (Block B):
    - account ratio (buy/sell) endpoint wrapper: get_account_ratio(...)
      best-effort + защитный парсинг latest buyRatio/sellRatio
    """

    Callback = Callable[[dict], None]

    _RET_CODE_KEYS = ("retCode", "ret_code", "code")
    _RET_MSG_KEYS = ("retMsg", "ret_msg", "message", "msg")
    # ловим и retCode=..., и ErrCode=..., и code=...
    _RE_RET_CODE_IN_TEXT = re.compile(r"(?:retcode|ret_code|errcode|err_code|code)\s*[:=]\s*(\d+)", re.IGNORECASE)

    @dataclass(frozen=True)
    class _WsSub:
        kind: str  # "trade" | "orderbook" | "ticker" | "kline" | "all_liquidation"
        category: Optional[str]  # spot/perp for public streams; None for all_liquidation (perp-only)
        symbol: str
        depth: Optional[int] = None
        interval: Optional[str] = None
        callback: Optional["BybitAPI.Callback"] = None

        def key(self) -> tuple:
            return (self.kind, self.category, self.symbol, self.depth, self.interval)

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._testnet = str(getattr(settings, "bybit_network", "mainnet")).lower() != "mainnet"

        by = getattr(settings, "bybit", None)

        # --- REST timeouts ---
        self._rest_timeout = float(getattr(by, "rest_timeout_seconds", 7.0) if by is not None else 7.0)

        # --- Retry policy (canonical: bybit.rest_retry.* ; legacy fallback: bybit.max_rest_retries etc.) ---
        rest_retry = getattr(by, "rest_retry", None)

        self._retry_enabled = bool(getattr(rest_retry, "enabled", True)) if rest_retry is not None else True
        self._max_attempts = int(getattr(rest_retry, "max_attempts", 3)) if rest_retry is not None else 0
        self._backoff_base = float(getattr(rest_retry, "backoff_base_seconds", 0.6)) if rest_retry is not None else 0.6
        self._backoff_max = float(getattr(rest_retry, "backoff_max_seconds", 8.0)) if rest_retry is not None else 8.0
        self._jitter_ratio = float(getattr(rest_retry, "jitter_ratio", 0.25)) if rest_retry is not None else 0.25

        # --- non-retryable errcodes: поддерживаем оба имени поля (non_retryable_errcodes и non_retryable_ret_codes) ---
        cfg_codes = []
        if rest_retry is not None:
            cfg_codes = (
                getattr(rest_retry, "non_retryable_errcodes", None)
                or getattr(rest_retry, "non_retryable_ret_codes", None)
                or getattr(rest_retry, "non_retryable_ret_codes", None)
                or []
            )

        self._non_retryable_errcodes = set(int(x) for x in (cfg_codes or []) if x is not None) | set(NON_RETRYABLE_DEFAULT)
        # alias (backward compatible with older code paths)
        self._non_retryable_ret_codes = set(self._non_retryable_errcodes)

        # http statuses (если захотите расширить — уже заведено)
        cfg_http = []
        if rest_retry is not None:
            cfg_http = getattr(rest_retry, "non_retryable_http_statuses", None) or [400, 401, 403, 404]
        self._non_retryable_http_statuses = set(int(x) for x in (cfg_http or []) if x is not None)

        # legacy fallback if rest_retry missing / unset
        legacy_max_rest_retries = int(getattr(by, "max_rest_retries", 3) if by is not None else 3)
        if self._max_attempts <= 0:
            # legacy semantics were "retries" not "attempts"
            self._max_attempts = max(1, legacy_max_rest_retries + 1)

        # diagnostics knobs
        self._slow_rest_warn_s = float(getattr(by, "rest_log_slow_seconds", 2.5) if by is not None else 2.5)
        self._log_rest_payload = bool(getattr(by, "rest_log_payload", False) if by is not None else False)

        # non-retryable spam guard
        self._nr_log_lock = threading.Lock()
        self._nr_log_last_ts: dict[tuple, float] = {}
        self._nr_log_ttl_seconds = 300.0

        # --- HTTP client (REST V5) ---
        self._http = HTTP(
            testnet=self._testnet,
            api_key=getattr(settings, "bybit_api_key", None) or None,
            api_secret=getattr(settings, "bybit_api_secret", None) or None,
        )

        # account ratio endpoint availability (pybit versions vary)
        self._http_has_get_account_ratio = hasattr(self._http, "get_account_ratio")
        self._http_has_get_long_short_ratio = hasattr(self._http, "get_long_short_ratio")
        self._account_ratio_missing_logged = False

        # --- WebSocket public streams config ---
        self._ws_ping_interval = float(getattr(getattr(settings, "bybit", None), "ws_ping_interval_seconds", 15.0))
        self._ws_ping_timeout = float(getattr(getattr(settings, "bybit", None), "ws_ping_timeout_seconds", 10.0))

        # ============================================================
        # WS-supervisor settings (reset storm protection)
        # ============================================================
        self._ws_reset_min_interval_seconds: float = float(
            getattr(by, "ws_reset_min_interval_seconds", 5.0) if by is not None else 5.0
        )
        self._ws_reset_min_interval_seconds = max(0.5, self._ws_reset_min_interval_seconds)

        self._ws_reset_window_seconds: float = float(getattr(by, "ws_reset_window_seconds", 60.0) if by is not None else 60.0)
        self._ws_reset_window_seconds = max(5.0, self._ws_reset_window_seconds)

        self._ws_reset_max_in_window: int = int(getattr(by, "ws_reset_max_in_window", 3) if by is not None else 3)
        self._ws_reset_max_in_window = max(1, self._ws_reset_max_in_window)

        self._ws_reset_block_log_throttle_seconds: float = float(
            getattr(by, "ws_reset_block_log_throttle_seconds", 20.0) if by is not None else 20.0
        )
        self._ws_reset_block_log_throttle_seconds = max(1.0, self._ws_reset_block_log_throttle_seconds)

        # lifecycle / state
        self._ws_lock = threading.RLock()
        self._ws_spot: WebSocket = self._create_ws(channel_type=settings.bybit.category_spot)
        self._ws_perp: WebSocket = self._create_ws(channel_type=settings.bybit.category_perp)

        self._ws_subs: dict[tuple, BybitAPI._WsSub] = {}
        self._ws_reset_inflight: bool = False
        self._ws_last_reset_mono: float = 0.0
        self._ws_reset_count: int = 0

        # supervisor runtime state
        self._ws_reset_hist_mono: Deque[float] = deque()  # timestamps of resets (monotonic)
        self._ws_reset_blocked_total: int = 0
        self._ws_reset_blocked_last_reason: Optional[str] = None
        self._ws_reset_block_log_last_mono: float = 0.0

        logger.info(
            "Initialized BybitAPI (testnet=%s, spot=%s, perp=%s, rest_timeout=%.1fs, retry_enabled=%s, max_attempts=%s, "
            "non_retryable_errcodes=%s, ping_interval=%.1fs, ping_timeout=%.1fs, "
            "ws_reset_min_interval=%.1fs, ws_reset_window=%.1fs, ws_reset_max_in_window=%s, "
            "http_has_account_ratio=%s)",
            self._testnet,
            settings.bybit.category_spot,
            settings.bybit.category_perp,
            self._rest_timeout,
            self._retry_enabled,
            self._max_attempts,
            sorted(self._non_retryable_errcodes),
            self._ws_ping_interval,
            self._ws_ping_timeout,
            self._ws_reset_min_interval_seconds,
            self._ws_reset_window_seconds,
            self._ws_reset_max_in_window,
            self._http_has_get_account_ratio or self._http_has_get_long_short_ratio,
        )

    # ============================================================
    # Internal helpers (WS)
    # ============================================================

    def _create_ws(self, *, channel_type: str) -> WebSocket:
        return WebSocket(
            testnet=self._testnet,
            channel_type=channel_type,
            ping_interval=float(self._ws_ping_interval),
            ping_timeout=float(self._ws_ping_timeout),
        )

    def _get_ws_for_category(self, category: str) -> WebSocket:
        if category == self._settings.bybit.category_spot:
            return self._ws_spot
        if category == self._settings.bybit.category_perp:
            return self._ws_perp
        raise ValueError(
            f"Unsupported category '{category}' for WebSocket; "
            f"expected '{self._settings.bybit.category_spot}' or "
            f"'{self._settings.bybit.category_perp}'"
        )

    def _set_ws_for_category(self, category: str, ws: WebSocket) -> None:
        if category == self._settings.bybit.category_spot:
            self._ws_spot = ws
            return
        if category == self._settings.bybit.category_perp:
            self._ws_perp = ws
            return
        raise ValueError(
            f"Unsupported category '{category}' for WebSocket; "
            f"expected '{self._settings.bybit.category_spot}' or "
            f"'{self._settings.bybit.category_perp}'"
        )

    def _ws_reset_allowed_locked(self, *, now_m: float) -> tuple[bool, Optional[str]]:
        """
        WS-supervisor: защита от reset storm.
        Возвращает (allowed, block_reason).
        """
        win = float(self._ws_reset_window_seconds)
        cutoff = now_m - win
        while self._ws_reset_hist_mono and self._ws_reset_hist_mono[0] < cutoff:
            self._ws_reset_hist_mono.popleft()

        if self._ws_last_reset_mono > 0.0:
            dt = now_m - self._ws_last_reset_mono
            if dt < float(self._ws_reset_min_interval_seconds):
                return False, f"min_interval dt={dt:.2f}s < {self._ws_reset_min_interval_seconds:.2f}s"

        if len(self._ws_reset_hist_mono) >= int(self._ws_reset_max_in_window):
            return False, f"max_in_window n={len(self._ws_reset_hist_mono)} >= {self._ws_reset_max_in_window} (win={win:.0f}s)"

        return True, None

    def _log_ws_reset_block_throttled(self, *, reason: str, category: Optional[str], detail: str) -> None:
        now_m = time.monotonic()
        if (now_m - float(self._ws_reset_block_log_last_mono)) < float(self._ws_reset_block_log_throttle_seconds):
            return
        self._ws_reset_block_log_last_mono = now_m
        logger.warning("WS RESET BLOCKED: category=%s reason=%s detail=%s", category, reason, detail)

    # ============================================================
    # Internal helpers (REST)
    # ============================================================

    @staticmethod
    def _fn_name(fn: Any) -> str:
        try:
            return str(getattr(fn, "__name__", "")) or str(fn)
        except Exception:
            return "unknown_fn"

    @classmethod
    def _extract_ret_code_and_msg(cls, resp: Any) -> tuple[Optional[int], Optional[str]]:
        if not isinstance(resp, dict):
            return None, None

        ret_code: Optional[int] = None
        ret_msg: Optional[str] = None

        for k in cls._RET_CODE_KEYS:
            if k in resp:
                try:
                    ret_code = int(float(resp.get(k)))  # type: ignore[arg-type]
                except Exception:
                    ret_code = None
                break

        for k in cls._RET_MSG_KEYS:
            if k in resp:
                try:
                    v = resp.get(k)
                    ret_msg = (str(v).strip() if v is not None else None)
                except Exception:
                    ret_msg = None
                break

        return ret_code, ret_msg

    @classmethod
    def _extract_ret_code_from_exception(cls, e: BaseException) -> Optional[int]:
        s = str(e) or ""
        m = cls._RE_RET_CODE_IN_TEXT.search(s)
        if m:
            try:
                return int(m.group(1))
            except Exception:
                return None

        # conservative fallback: if exception text contains digits for known codes
        digits = re.findall(r"\b(\d{4,6})\b", s)
        for d in digits:
            try:
                i = int(d)
                if i in (10001, 10006):
                    return i
            except Exception:
                continue
        return None

    @staticmethod
    def _is_rate_limit_ret_code(ret_code: Optional[int], ret_msg: Optional[str]) -> bool:
        if ret_code == 10006:
            return True
        s = (ret_msg or "").lower()
        return ("too many visits" in s) or ("rate limit" in s) or ("ratelimit" in s)

    @staticmethod
    def _is_transient_exception(e: BaseException) -> bool:
        s = (str(e) or "").lower()
        transient_markers = (
            "timeout",
            "timed out",
            "connection reset",
            "connection aborted",
            "connection error",
            "temporarily unavailable",
            "bad gateway",
            "gateway timeout",
            "service unavailable",
            "remote end closed",
            "ssl",
        )
        return any(m in s for m in transient_markers)

    def _sleep_backoff(self, *, attempt_idx: int, is_rate_limit: bool) -> None:
        """
        attempt_idx: 0 for first retry (after first failure), 1 for second retry, etc.
        """
        base = max(0.01, float(self._backoff_base))
        backoff = base * (2 ** max(0, int(attempt_idx)))
        backoff = min(float(self._backoff_max), backoff)

        jr = float(max(0.0, min(1.0, self._jitter_ratio)))
        if jr > 0:
            backoff *= 1.0 + (random.random() * 2.0 - 1.0) * jr

        if is_rate_limit:
            backoff = max(backoff, 2.0 + 1.0 * random.random())

        time.sleep(max(0.01, float(backoff)))

    def _log_non_retryable_once(
        self,
        *,
        op_name: str,
        ret_code: Optional[int],
        ret_msg: Optional[str],
        kwargs: dict[str, Any],
    ) -> None:
        category = str(kwargs.get("category") or "")
        symbol = str(kwargs.get("symbol") or "")
        key = (op_name, int(ret_code or -1), category, symbol)

        now = time.monotonic()
        with self._nr_log_lock:
            last = self._nr_log_last_ts.get(key)
            if last is not None and (now - last) < self._nr_log_ttl_seconds:
                return
            self._nr_log_last_ts[key] = now

            if len(self._nr_log_last_ts) > 2000:
                cutoff = now - self._nr_log_ttl_seconds
                self._nr_log_last_ts = {k: t for k, t in self._nr_log_last_ts.items() if t >= cutoff}

        logger.warning(
            "REST NON-RETRYABLE: %s retCode=%s msg=%s category=%s symbol=%s",
            op_name,
            ret_code,
            (ret_msg or "")[:240],
            category,
            symbol,
        )

    def _rest_call(self, fn: Callable[..., dict], *, op: Optional[str] = None, **kwargs: Any) -> dict:
        timeout = float(self._rest_timeout)
        attempts_total = int(max(1, self._max_attempts if self._retry_enabled else 1))

        op_name = (op or self._fn_name(fn)).strip() or "rest_call"
        last_exc: Optional[BaseException] = None

        for attempt in range(attempts_total):
            t0 = time.time()
            try:
                try:
                    resp = fn(request_timeout=timeout, **kwargs)  # type: ignore[arg-type]
                except TypeError:
                    resp = fn(**kwargs)

                dt = time.time() - t0
                if dt >= float(self._slow_rest_warn_s):
                    logger.warning("REST SLOW: %s took %.3fs", op_name, dt)
                else:
                    logger.debug("REST OK: %s took %.3fs", op_name, dt)

                if self._log_rest_payload:
                    try:
                        logger.debug("REST RESP: %s -> %s", op_name, str(resp)[:2000])
                    except Exception:
                        pass

                if not self._retry_enabled:
                    return resp

                ret_code, ret_msg = self._extract_ret_code_and_msg(resp)
                if ret_code is None or ret_code == 0:
                    return resp

                # CRITICAL: non-retryable errcodes -> NO retry/backoff
                if int(ret_code) in self._non_retryable_errcodes:
                    self._log_non_retryable_once(op_name=op_name, ret_code=ret_code, ret_msg=ret_msg, kwargs=kwargs)
                    raise BybitNonRetryableError(
                        f"Bybit REST non-retryable retCode={ret_code} ({ret_msg})",
                        op=op_name,
                        ret_code=ret_code,
                        ret_msg=ret_msg,
                        payload={"kwargs": kwargs, "resp": resp},
                    )

                is_rl = self._is_rate_limit_ret_code(ret_code, ret_msg)
                can_retry = attempt < attempts_total - 1

                if not can_retry:
                    raise BybitRestError(
                        f"Bybit REST retCode={ret_code} ({ret_msg})",
                        op=op_name,
                        ret_code=ret_code,
                        ret_msg=ret_msg,
                        payload={"kwargs": kwargs, "resp": resp},
                    )

                logger.warning(
                    "REST RETRY (retCode): %s attempt=%s/%s retCode=%s msg=%s -> backoff",
                    op_name,
                    attempt + 1,
                    attempts_total,
                    ret_code,
                    (ret_msg or "")[:240],
                )
                self._sleep_backoff(attempt_idx=attempt, is_rate_limit=is_rl)
                continue

            except BybitNonRetryableError:
                raise
            except Exception as e:  # noqa: BLE001
                dt = time.time() - t0
                last_exc = e

                # CRITICAL: if exception carries 10001 -> NO retry/backoff
                ret_code_ex = self._extract_ret_code_from_exception(e)
                if ret_code_ex is not None and int(ret_code_ex) in self._non_retryable_errcodes:
                    self._log_non_retryable_once(op_name=op_name, ret_code=ret_code_ex, ret_msg=str(e), kwargs=kwargs)
                    raise BybitNonRetryableError(
                        f"Bybit REST non-retryable retCode={ret_code_ex} (exception)",
                        op=op_name,
                        ret_code=ret_code_ex,
                        ret_msg=str(e),
                        payload={"kwargs": kwargs},
                        cause=e,
                    ) from e

                if not self._retry_enabled:
                    logger.error("REST FAIL: %s took %.3fs err=%s", op_name, dt, e)
                    raise

                is_transient = self._is_transient_exception(e)
                if attempt >= attempts_total - 1 or not is_transient:
                    logger.error(
                        "REST FAIL: %s attempt=%s/%s took %.3fs err=%s",
                        op_name,
                        attempt + 1,
                        attempts_total,
                        dt,
                        e,
                    )
                    raise

                logger.warning(
                    "REST RETRY (exc): %s attempt=%s/%s took %.3fs err=%s -> backoff",
                    op_name,
                    attempt + 1,
                    attempts_total,
                    dt,
                    e,
                )
                is_rl = "10006" in (str(e) or "") or "too many visits" in (str(e) or "").lower()
                self._sleep_backoff(attempt_idx=attempt, is_rate_limit=is_rl)

        if isinstance(last_exc, BaseException):
            raise last_exc
        raise RuntimeError(f"REST call failed: {op_name}")

    @staticmethod
    def _safe_int(x: Any, default: int = 0) -> int:
        try:
            if x is None:
                return int(default)
            return int(float(x))
        except Exception:
            return int(default)

    @staticmethod
    def _safe_float(x: Any, default: float = 0.0) -> float:
        try:
            if x is None:
                return float(default)
            return float(x)
        except Exception:
            return float(default)

    @classmethod
    def _parse_kline_rows(cls, rs: Any) -> list[dict[str, Any]]:
        if rs is None:
            return []

        if isinstance(rs, dict):
            if "result" in rs and isinstance(rs["result"], dict):
                inner = rs["result"]
                if "list" in inner:
                    rs = inner["list"]
                elif "data" in inner:
                    rs = inner["data"]
                else:
                    rs = inner
            elif "list" in rs:
                rs = rs["list"]
            elif "data" in rs:
                rs = rs["data"]

        if not isinstance(rs, list):
            return []

        out: list[dict[str, Any]] = []
        for r in rs:
            if isinstance(r, (list, tuple)) and len(r) >= 5:
                ts_ms = cls._safe_int(r[0], 0)
                o = cls._safe_float(r[1], 0.0)
                h = cls._safe_float(r[2], 0.0)
                l = cls._safe_float(r[3], 0.0)
                c = cls._safe_float(r[4], 0.0)
                if ts_ms > 0 and h > 0 and l > 0:
                    out.append({"ts_ms": ts_ms, "open": o, "high": h, "low": l, "close": c})
                continue

            if isinstance(r, dict):
                ts_ms = cls._safe_int(r.get("start") or r.get("openTime") or r.get("timestamp") or r.get("t"), 0)
                o = cls._safe_float(r.get("open") or r.get("o"), 0.0)
                h = cls._safe_float(r.get("high") or r.get("h"), 0.0)
                l = cls._safe_float(r.get("low") or r.get("l"), 0.0)
                c = cls._safe_float(r.get("close") or r.get("c"), 0.0)
                if ts_ms > 0 and h > 0 and l > 0:
                    out.append({"ts_ms": ts_ms, "open": o, "high": h, "low": l, "close": c})
                continue

        out.sort(key=lambda x: x["ts_ms"])
        dedup: list[dict[str, Any]] = []
        last_ts = -1
        for x in out:
            ts = int(x["ts_ms"])
            if ts <= last_ts:
                continue
            dedup.append(x)
            last_ts = ts
        return dedup

    # ============================================================
    # REST: Market / status / stats
    # ============================================================

    def get_server_time(self) -> dict:
        return self._rest_call(self._http.get_server_time, op="get_server_time")

    def get_instruments_info(self, *, category: str, symbol: Optional[str] = None, **kwargs: Any) -> dict:
        return self._rest_call(
            self._http.get_instruments_info,
            op=f"get_instruments_info category={category} symbol={symbol or ''}".strip(),
            category=category,
            symbol=symbol,
            **kwargs,
        )

    def get_tickers(self, *, category: str, symbol: Optional[str] = None, **kwargs: Any) -> dict:
        return self._rest_call(
            self._http.get_tickers,
            op=f"get_tickers category={category} symbol={symbol or ''}".strip(),
            category=category,
            symbol=symbol,
            **kwargs,
        )

    def get_orderbook(self, *, category: str, symbol: str, **kwargs: Any) -> dict:
        return self._rest_call(
            self._http.get_orderbook,
            op=f"get_orderbook category={category} symbol={symbol}",
            category=category,
            symbol=symbol,
            **kwargs,
        )

    def get_kline(self, *, category: str, symbol: str, interval: str, **kwargs: Any) -> dict:
        return self._rest_call(
            self._http.get_kline,
            op=f"get_kline category={category} symbol={symbol} interval={interval}",
            category=category,
            symbol=symbol,
            interval=interval,
            **kwargs,
        )

    def get_mark_price_kline(self, *, category: str, symbol: str, interval: str, **kwargs: Any) -> dict:
        return self._rest_call(
            self._http.get_mark_price_kline,
            op=f"get_mark_price_kline category={category} symbol={symbol} interval={interval}",
            category=category,
            symbol=symbol,
            interval=interval,
            **kwargs,
        )

    def get_index_price_kline(self, *, category: str, symbol: str, interval: str, **kwargs: Any) -> dict:
        return self._rest_call(
            self._http.get_index_price_kline,
            op=f"get_index_price_kline category={category} symbol={symbol} interval={interval}",
            category=category,
            symbol=symbol,
            interval=interval,
            **kwargs,
        )

    def get_recent_trades(self, *, category: str, symbol: str, **kwargs: Any) -> dict:
        return self._rest_call(
            self._http.get_recent_trades,
            op=f"get_recent_trades category={category} symbol={symbol}",
            category=category,
            symbol=symbol,
            **kwargs,
        )

    def get_open_interest(self, *, category: str, symbol: str, interval: Optional[str] = None, **kwargs: Any) -> dict:
        params: dict[str, Any] = {"category": category, "symbol": symbol}
        if interval is not None:
            params["intervalTime"] = interval
        params.update(kwargs)
        return self._rest_call(
            self._http.get_open_interest,
            op=f"get_open_interest category={category} symbol={symbol} interval={interval or ''}".strip(),
            **params,
        )

    def get_funding_rate_history(self, *, category: str, symbol: str, **kwargs: Any) -> dict:
        return self._rest_call(
            self._http.get_funding_rate_history,
            op=f"get_funding_rate_history category={category} symbol={symbol}",
            category=category,
            symbol=symbol,
            **kwargs,
        )

    def get_long_short_ratio(self, *, category: str, symbol: Optional[str] = None, **kwargs: Any) -> dict:
        return self._rest_call(
            self._http.get_long_short_ratio,
            op=f"get_long_short_ratio category={category} symbol={symbol or ''}".strip(),
            category=category,
            symbol=symbol,
            **kwargs,
        )

    # ============================================================
    # NEW (Block B): Account long/short ratio (buy/sell) for futures
    # ============================================================

    def get_account_ratio(
        self,
        *,
        category: str,
        symbol: str,
        period: str,
        limit: int = 1,
        **kwargs: Any,
    ) -> dict:
        """
        Получение account ratio (buy/sell) по Bybit V5 market endpoint.

        Expected output fields (typical):
          - result.list[].buyRatio
          - result.list[].sellRatio
          - result.list[].timestamp (or time)

        Best effort:
          - если pybit не содержит get_account_ratio(), пробуем get_long_short_ratio()
          - ошибки/пустые ответы не пробрасываем наружу (возвращаем {}), чтобы MarketState мог трактовать как "нет данных"
        """
        sym = str(symbol or "").strip()
        per = str(period or "").strip()
        if not sym or not per:
            return {}

        fn = None
        if self._http_has_get_account_ratio:
            fn = getattr(self._http, "get_account_ratio", None)
        if fn is None and self._http_has_get_long_short_ratio:
            # fallback for some pybit versions (method naming differs)
            fn = getattr(self._http, "get_long_short_ratio", None)

        if fn is None:
            if not self._account_ratio_missing_logged:
                self._account_ratio_missing_logged = True
                logger.warning(
                    "pybit HTTP has no get_account_ratio/get_long_short_ratio; account ratio will be unavailable "
                    "(symbol=%s period=%s)",
                    sym,
                    per,
                )
            return {}

        params: dict[str, Any] = {"category": category, "symbol": sym, "period": per}
        if limit is not None:
            try:
                params["limit"] = int(max(1, int(limit)))
            except Exception:
                params["limit"] = 1
        params.update(kwargs)

        try:
            return self._rest_call(
                fn,  # type: ignore[arg-type]
                op=f"get_account_ratio category={category} symbol={sym} period={per}",
                **params,
            )
        except BybitNonRetryableError as e:
            logger.warning("get_account_ratio non-retryable: op=%s retCode=%s msg=%s", e.op, e.ret_code, (e.ret_msg or "")[:240])
            return {}
        except Exception as e:  # noqa: BLE001
            logger.warning("get_account_ratio failed: symbol=%s period=%s err=%s", sym, per, e)
            return {}

    @classmethod
    def parse_account_ratio_latest(cls, resp: Any) -> tuple[Optional[float], Optional[float], Optional[float], Optional[int]]:
        """
        Best-effort парсинг latest buyRatio/sellRatio из различных форматов ответа.

        Returns:
          (buy_ratio, sell_ratio, long_short_ratio, ts_ms)
        """
        if not isinstance(resp, dict) or not resp:
            return None, None, None, None

        # unwrap typical layers
        node: Any = resp
        if isinstance(node, dict) and "result" in node:
            node = node.get("result")
        if isinstance(node, dict) and "data" in node:
            # some wrappers use data
            node = node.get("data") or node

        rows: Any = None
        if isinstance(node, dict):
            rows = node.get("list") or node.get("data") or node.get("rows") or node.get("result")
        elif isinstance(node, list):
            rows = node

        if not isinstance(rows, list) or not rows:
            return None, None, None, None

        def _row_ts_ms(r: Any) -> int:
            if isinstance(r, dict):
                v = r.get("timestamp") or r.get("time") or r.get("t") or r.get("ts") or r.get("date")
                try:
                    # Bybit обычно в ms, но встречается sec; heuristic:
                    i = int(float(v)) if v is not None else 0
                    if i > 0 and i < 10_000_000_000:  # seconds range
                        return i * 1000
                    return i
                except Exception:
                    return 0
            if isinstance(r, (list, tuple)) and r:
                try:
                    i = int(float(r[0]))
                    if i > 0 and i < 10_000_000_000:
                        return i * 1000
                    return i
                except Exception:
                    return 0
            return 0

        # choose latest by timestamp if possible
        best = rows[-1]
        best_ts = _row_ts_ms(best)
        if len(rows) >= 2:
            for r in rows:
                ts = _row_ts_ms(r)
                if ts >= best_ts:
                    best = r
                    best_ts = ts

        buy: Optional[float] = None
        sell: Optional[float] = None
        if isinstance(best, dict):
            if "buyRatio" in best:
                buy = cls._safe_float(best.get("buyRatio"), default=0.0)
            elif "longAccount" in best:
                buy = cls._safe_float(best.get("longAccount"), default=0.0)
            elif "longRatio" in best:
                buy = cls._safe_float(best.get("longRatio"), default=0.0)

            if "sellRatio" in best:
                sell = cls._safe_float(best.get("sellRatio"), default=0.0)
            elif "shortAccount" in best:
                sell = cls._safe_float(best.get("shortAccount"), default=0.0)
            elif "shortRatio" in best:
                sell = cls._safe_float(best.get("shortRatio"), default=0.0)

        # normalize zeros to None (so downstream can treat as "no data")
        if buy is not None and buy <= 0:
            buy = None
        if sell is not None and sell <= 0:
            sell = None

        ratio: Optional[float] = None
        if buy is not None and sell is not None and sell > 0:
            try:
                ratio = float(buy) / float(sell)
            except Exception:
                ratio = None

        ts_ms: Optional[int] = int(best_ts) if best_ts > 0 else None
        return buy, sell, ratio, ts_ms

    def get_risk_limit(self, *, category: str, symbol: Optional[str] = None, **kwargs: Any) -> dict:
        return self._rest_call(
            self._http.get_risk_limit,
            op=f"get_risk_limit category={category} symbol={symbol or ''}".strip(),
            category=category,
            symbol=symbol,
            **kwargs,
        )

    def get_announcement(self, *, locale: str = "en-US", **kwargs: Any) -> dict:
        return self._rest_call(
            self._http.get_announcement,
            op=f"get_announcement locale={locale}",
            locale=locale,
            **kwargs,
        )

    # ============================================================
    # Stable candle window fetch for GB labeling (MFE/MAE + barrier)
    # ============================================================

    def get_klines_window_1m(
        self,
        *,
        category: str,
        symbol: str,
        start_ms: int,
        end_ms: int,
        limit_per_call: int = 1000,
        max_candles: int = 6000,
    ) -> list[dict[str, Any]]:
        t0 = time.time()

        start_ms = int(start_ms)
        end_ms = int(end_ms)
        if start_ms <= 0 or end_ms <= 0 or end_ms < start_ms:
            return []

        interval = "1"
        out: list[dict[str, Any]] = []
        cur_start = start_ms

        limit_per_call = max(1, min(int(limit_per_call), 1000))
        max_candles = max(1, int(max_candles))

        calls = 0
        while cur_start <= end_ms and len(out) < max_candles:
            remain = max_candles - len(out)
            lim = min(limit_per_call, remain)

            calls += 1
            rs = self.get_kline(
                category=category,
                symbol=symbol,
                interval=interval,
                start=cur_start,
                end=end_ms,
                limit=lim,
            )
            rows = self._parse_kline_rows(rs)
            if not rows:
                break

            for r in rows:
                ts = int(r["ts_ms"])
                if ts < start_ms:
                    continue
                if ts > end_ms:
                    break
                if out and ts <= int(out[-1]["ts_ms"]):
                    continue
                out.append(r)
                if len(out) >= max_candles:
                    break

            last_ts = int(out[-1]["ts_ms"])
            next_start = last_ts + 60_000
            if next_start <= cur_start:
                break
            cur_start = next_start

            if last_ts >= end_ms:
                break

        dt = time.time() - t0
        if dt >= float(self._slow_rest_warn_s):
            logger.warning(
                "REST WINDOW SLOW: get_klines_window_1m category=%s symbol=%s calls=%s candles=%s dt=%.3fs",
                category,
                symbol,
                calls,
                len(out),
                dt,
            )
        else:
            logger.debug(
                "REST WINDOW: get_klines_window_1m category=%s symbol=%s calls=%s candles=%s dt=%.3fs",
                category,
                symbol,
                calls,
                len(out),
                dt,
            )

        return out

    def get_klines_window(
        self,
        *,
        symbol: str,
        start_ms: int,
        end_ms: int,
        prefer_perp: bool = True,
        max_candles: int = 6000,
    ) -> list[dict[str, Any]]:
        cat_perp = self._settings.bybit.category_perp
        cat_spot = self._settings.bybit.category_spot

        if prefer_perp:
            kl = self.get_klines_window_1m(
                category=cat_perp,
                symbol=symbol,
                start_ms=start_ms,
                end_ms=end_ms,
                max_candles=max_candles,
            )
            if kl:
                return kl
            return self.get_klines_window_1m(
                category=cat_spot,
                symbol=symbol,
                start_ms=start_ms,
                end_ms=end_ms,
                max_candles=max_candles,
            )

        kl = self.get_klines_window_1m(
            category=cat_spot,
            symbol=symbol,
            start_ms=start_ms,
            end_ms=end_ms,
            max_candles=max_candles,
        )
        if kl:
            return kl
        return self.get_klines_window_1m(
            category=cat_perp,
            symbol=symbol,
            start_ms=start_ms,
            end_ms=end_ms,
            max_candles=max_candles,
        )

    # ============================================================
    # WebSocket: public streams (real-time)
    # ============================================================

    def _register_ws_sub(self, sub: _WsSub) -> None:
        with self._ws_lock:
            self._ws_subs[sub.key()] = sub

    def _resubscribe_locked(self, *, category: Optional[str]) -> None:
        subs = list(self._ws_subs.values())

        def need(sub: BybitAPI._WsSub) -> bool:
            if category is None:
                return True
            return sub.category == category or (sub.kind == "all_liquidation" and category == self._settings.bybit.category_perp)

        todo = [s for s in subs if need(s)]
        if not todo:
            return

        for s in todo:
            try:
                if s.kind == "kline":
                    assert s.category is not None
                    assert s.interval is not None
                    assert s.callback is not None
                    ws = self._get_ws_for_category(s.category)
                    ws.kline_stream(symbol=s.symbol, interval=s.interval, callback=s.callback)
                elif s.kind == "trade":
                    assert s.category is not None
                    assert s.callback is not None
                    ws = self._get_ws_for_category(s.category)
                    ws.trade_stream(symbol=s.symbol, callback=s.callback)
                elif s.kind == "orderbook":
                    assert s.category is not None
                    assert s.callback is not None
                    ws = self._get_ws_for_category(s.category)
                    d = int(s.depth) if s.depth is not None else int(getattr(self._settings.bybit, "orderbook_depth", 50))
                    ws.orderbook_stream(symbol=s.symbol, depth=d, callback=s.callback)
                elif s.kind == "ticker":
                    assert s.category is not None
                    assert s.callback is not None
                    ws = self._get_ws_for_category(s.category)
                    ws.ticker_stream(symbol=s.symbol, callback=s.callback)
                elif s.kind == "all_liquidation":
                    assert s.callback is not None
                    ws = self._ws_perp
                    if hasattr(ws, "all_liquidation_stream"):
                        ws.all_liquidation_stream(s.symbol, s.callback)
                else:
                    logger.warning("Unknown WS subscription kind=%s (symbol=%s)", s.kind, s.symbol)
            except Exception as e:  # noqa: BLE001
                logger.exception(
                    "Failed to re-subscribe WS: kind=%s category=%s symbol=%s err=%s",
                    s.kind,
                    s.category,
                    s.symbol,
                    e,
                )

    @staticmethod
    def _safe_ws_exit(ws: WebSocket, *, name: str) -> None:
        try:
            ws.exit()
        except Exception as e:  # noqa: BLE001
            logger.warning("Error closing %s WebSocket: %s", name, e)

    def reset_ws(self, *, category: Optional[str] = None, reason: str = "", force: bool = False) -> None:
        """
        WS-supervisor reset:
        - закрывает и пересоздаёт WS (spot/perp или оба)
        - автоматически повторяет ВСЕ ранее зарегистрированные подписки
        - защита от reset storm (если force=False)

        category:
          - None => reset spot + perp
          - settings.bybit.category_spot / category_perp => reset только эту категорию
        """
        now_m = time.monotonic()

        with self._ws_lock:
            if self._ws_reset_inflight:
                logger.warning("reset_ws skipped: already inflight (reason=%s)", reason)
                return

            if not force:
                allowed, block_reason = self._ws_reset_allowed_locked(now_m=now_m)
                if not allowed:
                    self._ws_reset_blocked_total += 1
                    self._ws_reset_blocked_last_reason = block_reason or "blocked"
                    self._log_ws_reset_block_throttled(
                        reason="storm_protection",
                        category=category,
                        detail=f"{block_reason}; requested_reason={reason}",
                    )
                    return

            self._ws_reset_inflight = True
            self._ws_last_reset_mono = now_m
            self._ws_reset_hist_mono.append(now_m)
            self._ws_reset_count += 1

        try:
            if category is None:
                logger.warning("WS RESET: spot+perp (count=%s) reason=%s", self._ws_reset_count, reason)

                with self._ws_lock:
                    old_spot = self._ws_spot
                    old_perp = self._ws_perp

                self._safe_ws_exit(old_spot, name="spot")
                self._safe_ws_exit(old_perp, name="perp")

                with self._ws_lock:
                    self._ws_spot = self._create_ws(channel_type=self._settings.bybit.category_spot)
                    self._ws_perp = self._create_ws(channel_type=self._settings.bybit.category_perp)
                    self._resubscribe_locked(category=None)
                return

            if category not in (self._settings.bybit.category_spot, self._settings.bybit.category_perp):
                raise ValueError(f"reset_ws: unsupported category={category}")

            logger.warning("WS RESET: category=%s (count=%s) reason=%s", category, self._ws_reset_count, reason)

            with self._ws_lock:
                old = self._get_ws_for_category(category)

            self._safe_ws_exit(old, name=str(category))

            with self._ws_lock:
                new_ws = self._create_ws(channel_type=category)
                self._set_ws_for_category(category, new_ws)
                self._resubscribe_locked(category=category)

        finally:
            with self._ws_lock:
                self._ws_reset_inflight = False

    def get_ws_lifecycle_stats(self) -> dict[str, Any]:
        with self._ws_lock:
            return {
                "ws_reset_count": int(self._ws_reset_count),
                "ws_seconds_since_reset": float(max(0.0, time.monotonic() - self._ws_last_reset_mono))
                if self._ws_last_reset_mono > 0.0
                else None,
                "ws_subscriptions": int(len(self._ws_subs)),
                "ws_reset_inflight": bool(self._ws_reset_inflight),
            }

    def get_ws_supervisor_stats(self) -> dict[str, Any]:
        now_m = time.monotonic()
        with self._ws_lock:
            win = float(self._ws_reset_window_seconds)
            cutoff = now_m - win
            while self._ws_reset_hist_mono and self._ws_reset_hist_mono[0] < cutoff:
                self._ws_reset_hist_mono.popleft()

            return {
                "ws_reset_min_interval_seconds": float(self._ws_reset_min_interval_seconds),
                "ws_reset_window_seconds": float(self._ws_reset_window_seconds),
                "ws_reset_max_in_window": int(self._ws_reset_max_in_window),
                "ws_resets_in_window": int(len(self._ws_reset_hist_mono)),
                "ws_reset_blocked_total": int(self._ws_reset_blocked_total),
                "ws_reset_blocked_last_reason": self._ws_reset_blocked_last_reason,
                "ws_last_reset_seconds_ago": float(max(0.0, now_m - self._ws_last_reset_mono))
                if self._ws_last_reset_mono > 0.0
                else None,
            }

    # ---- subscribe helpers ----

    def subscribe_kline(self, *, category: str, symbol: str, interval: str, callback: Callback) -> None:
        symbol = str(symbol).strip()
        interval = str(interval).strip()
        ws = self._get_ws_for_category(category)

        sub = BybitAPI._WsSub(kind="kline", category=category, symbol=symbol, interval=interval, callback=callback)
        self._register_ws_sub(sub)

        logger.info("Subscribing kline stream: category=%s symbol=%s interval=%s", category, symbol, interval)
        try:
            ws.kline_stream(symbol=symbol, interval=interval, callback=callback)
        except Exception as e:  # noqa: BLE001
            logger.warning("subscribe_kline failed -> will attempt WS reset and re-subscribe (err=%s)", e)
            self.reset_ws(category=category, reason=f"subscribe_kline_failed:{symbol}:{interval}:{e}")

    def subscribe_trades(self, *, category: str, symbol: str, callback: Callback) -> None:
        symbol = str(symbol).strip()
        ws = self._get_ws_for_category(category)

        sub = BybitAPI._WsSub(kind="trade", category=category, symbol=symbol, callback=callback)
        self._register_ws_sub(sub)

        logger.info("Subscribing trade stream: category=%s symbol=%s", category, symbol)
        try:
            ws.trade_stream(symbol=symbol, callback=callback)
        except Exception as e:  # noqa: BLE001
            logger.warning("subscribe_trades failed -> will attempt WS reset and re-subscribe (err=%s)", e)
            self.reset_ws(category=category, reason=f"subscribe_trades_failed:{symbol}:{e}")

    def subscribe_orderbook(self, *, category: str, symbol: str, depth: Optional[int], callback: Callback) -> None:
        symbol = str(symbol).strip()
        d = int(depth) if depth is not None else int(getattr(self._settings.bybit, "orderbook_depth", 50))
        ws = self._get_ws_for_category(category)

        sub = BybitAPI._WsSub(kind="orderbook", category=category, symbol=symbol, depth=int(d), callback=callback)
        self._register_ws_sub(sub)

        logger.info("Subscribing orderbook stream: category=%s symbol=%s depth=%s", category, symbol, d)
        try:
            ws.orderbook_stream(symbol=symbol, depth=d, callback=callback)
        except Exception as e:  # noqa: BLE001
            logger.warning("subscribe_orderbook failed -> will attempt WS reset and re-subscribe (err=%s)", e)
            self.reset_ws(category=category, reason=f"subscribe_orderbook_failed:{symbol}:{d}:{e}")

    def subscribe_ticker(self, *, category: str, symbol: str, callback: Callback) -> None:
        symbol = str(symbol).strip()
        ws = self._get_ws_for_category(category)

        sub = BybitAPI._WsSub(kind="ticker", category=category, symbol=symbol, callback=callback)
        self._register_ws_sub(sub)

        logger.info("Subscribing ticker stream: category=%s symbol=%s", category, symbol)
        try:
            ws.ticker_stream(symbol=symbol, callback=callback)
        except Exception as e:  # noqa: BLE001
            logger.warning("subscribe_ticker failed -> will attempt WS reset and re-subscribe (err=%s)", e)
            self.reset_ws(category=category, reason=f"subscribe_ticker_failed:{symbol}:{e}")

    def subscribe_all_liquidations(self, *, symbol: str, callback: Callback) -> None:
        symbol = str(symbol).strip()
        ws = self._ws_perp  # деривативный public WebSocket

        sub = BybitAPI._WsSub(kind="all_liquidation", category=None, symbol=symbol, callback=callback)
        self._register_ws_sub(sub)

        if not hasattr(ws, "all_liquidation_stream"):
            logger.warning(
                "pybit version does not support all_liquidation_stream; liquidation data for %s will be disabled",
                symbol,
            )
            return

        logger.info("Subscribing ALL liquidation stream: symbol=%s", symbol)
        try:
            ws.all_liquidation_stream(symbol, callback)
        except Exception as e:  # noqa: BLE001
            logger.warning("subscribe_all_liquidations failed -> will attempt PERP WS reset and re-subscribe (err=%s)", e)
            self.reset_ws(
                category=self._settings.bybit.category_perp,
                reason=f"subscribe_all_liquidations_failed:{symbol}:{e}",
            )

    # ============================================================
    # Lifecycle
    # ============================================================

    def close(self) -> None:
        logger.info("Closing Bybit WebSocket connections...")
        with self._ws_lock:
            spot = self._ws_spot
            perp = self._ws_perp
        self._safe_ws_exit(spot, name="spot")
        self._safe_ws_exit(perp, name="perp")
        logger.info("BybitAPI closed.")