# src/bot/main.py
from __future__ import annotations

import hashlib
import inspect
import logging
import os
import signal as os_signal
import sqlite3
import sys
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence, Set, Union

from .bybit_api import BybitAPI
from .config import Settings, load_settings
from .decision import DecisionEngine
from .episode_collector import EpisodeCollector
from .episode_store import EpisodeStore
from .fundamentals import FundamentalsService
from .gradient_store import GradientStore
from .labeling_diagnostics import EpisodeLabelingDiagnostics
from .learning import LearningEngine
from .market_state import MarketState
from .outputs import OutputManager

# ============================================================
#  Optional GB pipeline imports (PARTIAL init-friendly)
#    - Each component is independent.
#    - Failure to import monitor/router MUST NOT disable labeler.
# ============================================================

GBLabeler = None  # type: ignore
GBTrainer = None  # type: ignore
GBPredictor = None  # type: ignore
GBRouter = None  # type: ignore
GBMonitor = None  # type: ignore

_GB_IMPORT_ERRORS: dict[str, str] = {}

# Labeler
try:
    from .gb.labeler import GBLabeler as _GBLabeler  # type: ignore

    GBLabeler = _GBLabeler  # type: ignore
except Exception as e1:  # noqa: BLE001
    try:
        from .gb.labeler import GradientLabeler as _GBLabeler  # type: ignore

        GBLabeler = _GBLabeler  # type: ignore
    except Exception as e2:  # noqa: BLE001
        _GB_IMPORT_ERRORS["labeler"] = f"{type(e1).__name__}: {e1} | fallback: {type(e2).__name__}: {e2}"
        GBLabeler = None  # type: ignore

# Trainer
try:
    from .gb.trainer import GBTrainer as _GBTrainer  # type: ignore

    GBTrainer = _GBTrainer  # type: ignore
except Exception as e1:  # noqa: BLE001
    try:
        from .gb.trainer import CatBoostTrainer as _GBTrainer  # type: ignore

        GBTrainer = _GBTrainer  # type: ignore
    except Exception as e2:  # noqa: BLE001
        _GB_IMPORT_ERRORS["trainer"] = f"{type(e1).__name__}: {e1} | fallback: {type(e2).__name__}: {e2}"
        GBTrainer = None  # type: ignore

# Predictor
try:
    from .gb.predictor import GBPredictor as _GBPredictor  # type: ignore

    GBPredictor = _GBPredictor  # type: ignore
except Exception as e1:  # noqa: BLE001
    try:
        from .gb.predictor import Predictor as _GBPredictor  # type: ignore

        GBPredictor = _GBPredictor  # type: ignore
    except Exception as e2:  # noqa: BLE001
        _GB_IMPORT_ERRORS["predictor"] = f"{type(e1).__name__}: {e1} | fallback: {type(e2).__name__}: {e2}"
        GBPredictor = None  # type: ignore

# Router
try:
    from .gb.router import GBRouter as _GBRouter  # type: ignore

    GBRouter = _GBRouter  # type: ignore
except Exception as e1:  # noqa: BLE001
    try:
        from .gb.router import Router as _GBRouter  # type: ignore

        GBRouter = _GBRouter  # type: ignore
    except Exception as e2:  # noqa: BLE001
        _GB_IMPORT_ERRORS["router"] = f"{type(e1).__name__}: {e1} | fallback: {type(e2).__name__}: {e2}"
        GBRouter = None  # type: ignore

# Monitor
try:
    from .gb.monitor import GBMonitor as _GBMonitor  # type: ignore

    GBMonitor = _GBMonitor  # type: ignore
except Exception as e1:  # noqa: BLE001
    try:
        from .gb.monitor import Monitor as _GBMonitor  # type: ignore

        GBMonitor = _GBMonitor  # type: ignore
    except Exception as e2:  # noqa: BLE001
        _GB_IMPORT_ERRORS["monitor"] = f"{type(e1).__name__}: {e1} | fallback: {type(e2).__name__}: {e2}"
        GBMonitor = None  # type: ignore


# ============================================================
#  Logging setup
# ============================================================


def setup_logging(settings: Settings) -> None:
    log_cfg = getattr(settings, "logging", None)
    level_name = str(getattr(log_cfg, "level", "INFO")).upper() if log_cfg else "INFO"
    level = getattr(logging, level_name, logging.INFO)

    root_logger = logging.getLogger()
    root_logger.setLevel(level)

    for h in list(root_logger.handlers):
        root_logger.removeHandler(h)

    console_handler = logging.StreamHandler(sys.stdout)
    console_format = "%(asctime)s [%(levelname)s] [%(name)s] %(message)s"
    console_handler.setFormatter(logging.Formatter(console_format))
    console_handler.setLevel(level)
    root_logger.addHandler(console_handler)

    if bool(getattr(log_cfg, "log_to_file", False)) and str(getattr(log_cfg, "file_name", "") or ""):
        log_path = Path(str(getattr(log_cfg, "file_name")))
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setFormatter(logging.Formatter(console_format))
        file_handler.setLevel(level)
        root_logger.addHandler(file_handler)

    logging.getLogger(__name__).info(
        "Logging initialized: level=%s, to_file=%s (%s)",
        level_name,
        bool(getattr(log_cfg, "log_to_file", False)) if log_cfg else False,
        str(getattr(log_cfg, "file_name", "")) if log_cfg else "",
    )


# ============================================================
#  Graceful shutdown
# ============================================================

_shutdown_flag = False


def _signal_handler(signum, frame) -> None:  # type: ignore[override]
    global _shutdown_flag
    logging.getLogger(__name__).info("Received signal %s  shutting down...", signum)
    _shutdown_flag = True


def install_signal_handlers() -> None:
    for sig in (os_signal.SIGINT, os_signal.SIGTERM):
        try:
            os_signal.signal(sig, _signal_handler)
        except Exception:
            pass


# ============================================================
#  Main loop helpers
# ============================================================


def _utc_now_ms() -> int:
    return int(time.time() * 1000)


def _dt_to_ms(dt: datetime) -> int:
    try:
        return int(dt.timestamp() * 1000)
    except Exception:
        return _utc_now_ms()


def _cfg_network_name(settings: Settings) -> str:
    v = getattr(settings, "bybit_network", None)
    if v:
        return str(v)

    gen = getattr(settings, "general", None)
    v = getattr(gen, "network", None) if gen else None
    if v:
        return str(v)

    by = getattr(settings, "bybit", None)
    v = getattr(by, "network", None) if by else None
    if v:
        return str(v)

    return "unknown"


def _clean_symbols(raw: Sequence[str]) -> list[str]:
    out: list[str] = []
    for s in raw or []:
        try:
            s2 = str(s).strip()
        except Exception:
            continue
        if not s2:
            continue
        out.append(s2)

    seen = set()
    uniq: list[str] = []
    for s in out:
        if s in seen:
            continue
        seen.add(s)
        uniq.append(s)
    return uniq


def _get_reference_symbols(settings: Settings) -> Set[str]:
    refs: Set[str] = set()

    def _pull(obj: object) -> None:
        if obj is None:
            return
        one = getattr(obj, "reference_symbol", None)
        if isinstance(one, str) and one.strip():
            refs.add(one.strip())
        many = getattr(obj, "reference_symbols", None)
        if isinstance(many, (list, tuple, set)):
            for x in many:
                try:
                    xs = str(x).strip()
                except Exception:
                    continue
                if xs:
                    refs.add(xs)

    _pull(getattr(settings, "market", None))
    _pull(getattr(settings, "analytics", None))
    _pull(getattr(settings, "context", None))
    _pull(getattr(getattr(settings, "context", None), "market_reference", None))
    _pull(settings)

    return refs


def _call_compat(obj: Any, method: str, *args: Any, **kwargs: Any) -> Any:
    """
    Call obj.method with kwargs filtered by the real signature.
    This avoids: "got an unexpected keyword argument 'X'".
    """
    fn = getattr(obj, method, None)
    if not callable(fn):
        raise AttributeError(f"{obj.__class__.__name__}.{method} is not callable")

    if not kwargs:
        return fn(*args)

    try:
        sig = inspect.signature(fn)
        params = sig.parameters

        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        if has_var_kw:
            return fn(*args, **kwargs)

        filtered = {k: v for k, v in kwargs.items() if k in params}
        return fn(*args, **filtered)
    except Exception:
        pass

    # last resort
    try:
        return fn(*args, **kwargs)
    except TypeError:
        keys = list(kwargs.keys())
        for i in range(len(keys)):
            k = keys[-1 - i]
            kk = dict(kwargs)
            kk.pop(k, None)
            try:
                return fn(*args, **kk)
            except TypeError:
                continue
        raise


def _init_gb_router(
    *,
    settings: Settings,
    logger: logging.Logger,
    gb_router_cls: Any,
    predictor: Any,
    monitor: Any,
    gb_output: Any,
    trading_output: Any,
    gradient_store: Any,
    labeler: Any,
    trainer: Any,
) -> Any:
    """
    Initialize GBRouter in a way that survives refactors.

    Preferred: GBRouter.init(...)

    Fallback: GBRouter(...) constructor with decreasing kwargs.
    """
    if gb_router_cls is None:
        return None

    try:
        if hasattr(gb_router_cls, "init") and callable(getattr(gb_router_cls, "init")):
            return _call_compat(
                gb_router_cls,
                "init",
                settings=settings,
                predictor=predictor,
                monitor=monitor,
                gb_output=gb_output,
                trading_output=trading_output,
                gradient_store=gradient_store,
                labeler=labeler,
                trainer=trainer,
            )
    except Exception as e:  # noqa: BLE001
        logger.debug("GBRouter.init(...) attempt failed (will try constructor): %s", e)

    ctor_attempts = [
        dict(
            settings=settings,
            predictor=predictor,
            monitor=monitor,
            gb_output=gb_output,
            trading_output=trading_output,
            gradient_store=gradient_store,
            labeler=labeler,
            trainer=trainer,
        ),
        dict(
            settings=settings,
            predictor=predictor,
            monitor=monitor,
            gb_output=gb_output,
            trading_output=trading_output,
            gradient_store=gradient_store,
        ),
        dict(settings=settings, predictor=predictor, monitor=monitor, gb_output=gb_output, trading_output=trading_output),
        dict(settings=settings, monitor=monitor, gb_output=gb_output, trading_output=trading_output),
        dict(settings=settings, predictor=predictor, monitor=monitor, gb_output=gb_output),
        dict(settings=settings, monitor=monitor, gb_output=gb_output),
        dict(settings=settings, predictor=predictor),
        dict(settings=settings),
        {},
    ]
    last_err: Optional[Exception] = None
    for kw in ctor_attempts:
        try:
            return gb_router_cls(**kw)
        except Exception as e:  # noqa: BLE001
            last_err = e
            continue

    if last_err is not None:
        raise last_err
    return None


# ============================================================
#  GB helpers: model version + routing result normalization
# ============================================================


def _get_gb_model_version(gb_predictor: Any, fallback: Optional[str] = None) -> Optional[str]:
    """
    Best-effort read of current model version from predictor.
    Supports the new contract: predictor.current_model_version
    and several legacy field/method names.
    """
    if gb_predictor is None:
        return fallback

    # preferred: property/field
    for attr in ("current_model_version", "model_version", "version", "loaded_model_version"):
        try:
            v = getattr(gb_predictor, attr, None)
            if isinstance(v, str) and v.strip():
                return v.strip()
        except Exception:
            continue

    # best-effort: method
    for meth in ("get_current_model_version", "get_model_version", "current_version"):
        try:
            fn = getattr(gb_predictor, meth, None)
            if callable(fn):
                v = fn()
                if isinstance(v, str) and v.strip():
                    return v.strip()
        except Exception:
            continue

    return fallback


def _extract_best_triplet(rec: Any) -> tuple[Optional[float], Optional[int], Optional[str]]:
    """
    Normalizes (best_p, best_h, best_side) for the chain log.
    Works across predictor versions.
    """
    if rec is None:
        return None, None, None

    best_p: Optional[float] = None
    best_h: Optional[int] = None
    best_side: Optional[str] = None

    # probability
    for p_name in ("best_p", "p_best", "p_route", "p_win", "p_win_cond"):
        try:
            pv = getattr(rec, p_name, None)
            if pv is None:
                continue
            best_p = float(pv)
            break
        except Exception:
            continue

    # horizon
    for h_name in ("best_h", "best_horizon", "best_horizon_minutes", "horizon_minutes", "horizon", "H"):
        try:
            hv = getattr(rec, h_name, None)
            if hv is None:
                continue
            best_h = int(float(hv))
            break
        except Exception:
            continue

    # side
    for s_name in ("best_side", "side", "signal_side", "direction"):
        try:
            sv = getattr(rec, s_name, None)
            if sv is None:
                continue
            ss = str(sv).strip()
            if ss:
                best_side = ss
                break
        except Exception:
            continue

    return best_p, best_h, best_side


def _stringify_why(v: Any, *, max_len: int = 600) -> str:
    """
    Turn predictor/router diagnostic payloads into a compact one-liner for logs.
    """
    if v is None:
        return "na"
    try:
        if isinstance(v, str):
            s = v.replace("\n", " ").strip()
            return s[:max_len] if len(s) > max_len else s
        if isinstance(v, dict):
            if "summary" in v and isinstance(v.get("summary"), str):
                s = str(v.get("summary")).replace("\n", " ").strip()
                return s[:max_len] if len(s) > max_len else s
            if "reasons_top" in v:
                rt = v.get("reasons_top")
                try:
                    s = f"reasons_top={rt}"
                    s = s.replace("\n", " ").strip()
                    return s[:max_len] if len(s) > max_len else s
                except Exception:
                    pass
            items = []
            for i, (k, val) in enumerate(v.items()):
                if i >= 8:
                    items.append("...")
                    break
                try:
                    items.append(f"{k}={val}")
                except Exception:
                    continue
            s = " ".join(items).replace("\n", " ").strip()
            return s[:max_len] if len(s) > max_len else s
        if isinstance(v, (list, tuple, set)):
            s = ",".join([str(x) for x in list(v)[:12]])
            s = s.replace("\n", " ").strip()
            return s[:max_len] if len(s) > max_len else s
    except Exception:
        pass

    try:
        s = str(v).replace("\n", " ").strip()
        return s[:max_len] if len(s) > max_len else s
    except Exception:
        return "na"


def _norm_route_result_full(v: Any) -> dict[str, Any]:
    """
    Normalize route_and_send() return across versions.

    Returns dict:
      {"sent": bool, "reason": str, "channel": str|None, "p": float|None, "thr": float|None, "details": str|None}
    """
    out = {"sent": False, "reason": "router_return_none", "channel": None, "p": None, "thr": None, "details": None}

    if v is None:
        return out

    if isinstance(v, bool):
        out["sent"] = bool(v)
        out["reason"] = "router_return_bool"
        return out

    if isinstance(v, dict):
        out["sent"] = bool(v.get("sent") if v.get("sent") is not None else v.get("routed"))
        out["reason"] = str(v.get("reason") or v.get("msg") or v.get("status") or "router_return_dict")
        out["channel"] = v.get("channel") or v.get("level")
        out["p"] = v.get("p")
        out["thr"] = v.get("thr") if v.get("thr") is not None else v.get("threshold")
        out["details"] = v.get("details")
        return out

    try:
        if hasattr(v, "sent"):
            out["sent"] = bool(getattr(v, "sent"))
        if hasattr(v, "reason"):
            out["reason"] = str(getattr(v, "reason") or out["reason"])
        if hasattr(v, "channel"):
            out["channel"] = getattr(v, "channel")
        elif hasattr(v, "level"):
            out["channel"] = getattr(v, "level")
        if hasattr(v, "p"):
            out["p"] = getattr(v, "p")
        if hasattr(v, "thr"):
            out["thr"] = getattr(v, "thr")
        elif hasattr(v, "threshold"):
            out["thr"] = getattr(v, "threshold")
        if hasattr(v, "details"):
            out["details"] = getattr(v, "details")
        return out
    except Exception:
        return {
            "sent": False,
            "reason": f"router_return_unknown:{type(v).__name__}",
            "channel": None,
            "p": None,
            "thr": None,
            "details": None,
        }


def _norm_trading_result(v: Any) -> dict[str, Any]:
    """
    Normalize route_trading_and_send()/ticket-engine result across versions.

    Returns dict:
      {"sent": bool, "action": str, "ticket_id": str|None, "reason": str|None, "details": str|None}
    """
    out = {"sent": False, "action": "na", "ticket_id": None, "reason": None, "details": None}

    if v is None:
        out["reason"] = "trading_return_none"
        return out

    if isinstance(v, bool):
        out["sent"] = bool(v)
        out["action"] = "sent" if v else "no_send"
        out["reason"] = "trading_return_bool"
        return out

    if isinstance(v, dict):
        out["sent"] = bool(v.get("sent") if v.get("sent") is not None else v.get("published") or v.get("routed"))
        out["action"] = str(v.get("action") or v.get("decision") or v.get("status") or "na")
        tid = v.get("ticket_id") or v.get("ticket") or v.get("id")
        out["ticket_id"] = str(tid) if tid is not None else None
        out["reason"] = str(v.get("reason") or v.get("msg") or v.get("why") or "na")
        out["details"] = v.get("details")
        return out

    try:
        if hasattr(v, "sent"):
            out["sent"] = bool(getattr(v, "sent"))
        if hasattr(v, "action"):
            out["action"] = str(getattr(v, "action") or out["action"])
        elif hasattr(v, "decision"):
            out["action"] = str(getattr(v, "decision") or out["action"])
        if hasattr(v, "ticket_id"):
            tid = getattr(v, "ticket_id")
            out["ticket_id"] = str(tid) if tid is not None else None
        elif hasattr(v, "ticket"):
            tid = getattr(v, "ticket")
            out["ticket_id"] = str(tid) if tid is not None else None
        if hasattr(v, "reason"):
            out["reason"] = str(getattr(v, "reason") or out["reason"])
        elif hasattr(v, "why"):
            out["reason"] = str(getattr(v, "why") or out["reason"])
        if hasattr(v, "details"):
            out["details"] = getattr(v, "details")
        return out
    except Exception:
        out["reason"] = f"trading_return_unknown:{type(v).__name__}"
        return out


# ============================================================
#  Error spam guard (optional, recommended)
#    - throttle repetitive IntegrityError logs
#    - apply a small per-component backoff on repeated IntegrityError
# ============================================================


class _SpamGuard:
    def __init__(
        self,
        *,
        log_interval_s: float = 30.0,
        integrity_backoff_initial_s: float = 2.0,
        integrity_backoff_max_s: float = 60.0,
        integrity_backoff_factor: float = 2.0,
    ) -> None:
        self._log_interval_ms = int(max(1_000.0, float(log_interval_s) * 1000.0))
        self._backoff_initial_ms = int(max(0.0, float(integrity_backoff_initial_s) * 1000.0))
        self._backoff_max_ms = int(max(0.0, float(integrity_backoff_max_s) * 1000.0))
        self._backoff_factor = float(max(1.0, integrity_backoff_factor))

        self._lock = threading.Lock()
        self._last_log_ms: dict[str, int] = {}
        self._suppressed: dict[str, int] = {}

        self._backoff_ms: dict[str, int] = {}
        self._backoff_until_ms: dict[str, int] = {}

        self._last_exc_text: dict[str, str] = {}

    @staticmethod
    def _is_integrity_error(e: BaseException) -> bool:
        if isinstance(e, sqlite3.IntegrityError):
            return True
        if "IntegrityError" in type(e).__name__:
            return True
        return False

    def can_run(self, key: str, now_ms: int) -> bool:
        with self._lock:
            until = int(self._backoff_until_ms.get(key) or 0)
            return now_ms >= until

    def _should_log_locked(self, key: str, now_ms: int) -> bool:
        last = int(self._last_log_ms.get(key) or 0)
        if last <= 0:
            return True
        return (now_ms - last) >= self._log_interval_ms

    def on_error(
        self,
        *,
        key: str,
        now_ms: int,
        exc: BaseException,
        logger: logging.Logger,
        prefix: str,
        level: int = logging.WARNING,
        extra: Optional[str] = None,
        do_backoff_on_integrity: bool = True,
    ) -> None:
        is_int = self._is_integrity_error(exc)
        exc_txt = f"{type(exc).__name__}: {exc}"
        if extra:
            exc_txt = f"{exc_txt} | {extra}"

        with self._lock:
            self._last_exc_text[key] = exc_txt[:1200]

            should_log = self._should_log_locked(key, now_ms)
            if should_log:
                suppressed = int(self._suppressed.get(key) or 0)
                self._suppressed[key] = 0
                self._last_log_ms[key] = now_ms

                msg = f"{prefix}: {exc_txt}"
                if suppressed > 0:
                    msg = f"{msg} (suppressed {suppressed} repeats)"
            else:
                self._suppressed[key] = int(self._suppressed.get(key) or 0) + 1
                msg = ""

            if is_int and do_backoff_on_integrity and self._backoff_initial_ms > 0:
                cur = int(self._backoff_ms.get(key) or 0)
                if cur <= 0:
                    nxt = self._backoff_initial_ms
                else:
                    nxt = int(min(self._backoff_max_ms, int(cur * self._backoff_factor)))
                self._backoff_ms[key] = nxt
                self._backoff_until_ms[key] = int(now_ms + nxt)

        if msg:
            logger.log(level, "%s", msg)

    def on_success(self, *, key: str) -> None:
        with self._lock:
            self._backoff_ms.pop(key, None)
            self._backoff_until_ms.pop(key, None)

    def get_last_exception_text(self, key: str) -> Optional[str]:
        with self._lock:
            return self._last_exc_text.get(key)


# ============================================================
#  Config helpers (watchdog + subscription limits + GB trading)
# ============================================================


def _cfg_float(obj: Any, name: str, default: float) -> float:
    try:
        v = getattr(obj, name, None)
        if v is None:
            return float(default)
        return float(v)
    except Exception:
        return float(default)


def _cfg_int(obj: Any, name: str, default: int) -> int:
    try:
        v = getattr(obj, name, None)
        if v is None:
            return int(default)
        return int(float(v))
    except Exception:
        return int(default)


def _cfg_bool(obj: Any, name: str, default: bool) -> bool:
    try:
        v = getattr(obj, name, None)
        if v is None:
            return bool(default)
        return bool(v)
    except Exception:
        return bool(default)


def _gb_trading_enabled(settings: Settings) -> bool:
    """
    Backward/forward compatible toggle detector.

    Expected new location (per plan):
      settings.gb_trading.enabled (preferred)

    Also supports likely alternates:
      settings.gb.trading.enabled
      settings.gb.gb_trading.enabled
      settings.trading.enabled
    """
    candidates = []

    try:
        candidates.append(getattr(settings, "gb_trading", None))
    except Exception:
        pass

    try:
        gb = getattr(settings, "gb", None)
        if gb is not None:
            candidates.append(getattr(gb, "trading", None))
            candidates.append(getattr(gb, "gb_trading", None))
    except Exception:
        pass

    try:
        candidates.append(getattr(settings, "trading", None))
    except Exception:
        pass

    for obj in candidates:
        if obj is None:
            continue
        try:
            v = getattr(obj, "enabled", None)
            if v is not None:
                return bool(v)
        except Exception:
            continue

    return False


def _read_list_str(obj: Any, *candidates: str) -> list[str]:
    for name in candidates:
        try:
            v = getattr(obj, name, None)
        except Exception:
            v = None
        if isinstance(v, (list, tuple, set)):
            out: list[str] = []
            for x in v:
                try:
                    s = str(x).strip()
                except Exception:
                    continue
                if s:
                    out.append(s)
            return _clean_symbols(out)
        if isinstance(v, str) and v.strip():
            parts = [p.strip() for p in v.split(",") if p.strip()]
            return _clean_symbols(parts)
    return []


def _apply_whitelist_blacklist(symbols: list[str], whitelist: list[str], blacklist: list[str]) -> list[str]:
    s = list(symbols)
    if whitelist:
        wl = set(whitelist)
        s = [x for x in s if x in wl]
    if blacklist:
        bl = set(blacklist)
        s = [x for x in s if x not in bl]
    return s


def _get_ws_limits(settings: Settings) -> tuple[int, int, list[str], list[str]]:
    by = getattr(settings, "bybit", None)
    wd = getattr(settings, "watchdog", None)

    ws_sub = getattr(by, "ws_subscriptions", None) if by is not None else None

    def _pick_int(default: int, *objs: Any, names: tuple[str, ...]) -> int:
        for o in objs:
            if o is None:
                continue
            for n in names:
                try:
                    v = getattr(o, n, None)
                except Exception:
                    v = None
                if v is None:
                    continue
                try:
                    return int(float(v))
                except Exception:
                    continue
        return int(default)

    max_trades = _pick_int(0, ws_sub, by, wd, names=("max_trades_symbols", "max_trade_symbols", "trades_max_symbols"))
    max_orderbook = _pick_int(0, ws_sub, by, wd, names=("max_orderbook_symbols", "max_ob_symbols", "orderbook_max_symbols"))

    whitelist: list[str] = []
    blacklist: list[str] = []
    for o in (ws_sub, by, wd):
        if o is None:
            continue
        if not whitelist:
            whitelist = _read_list_str(o, "whitelist", "ws_whitelist", "symbols_whitelist")
        if not blacklist:
            blacklist = _read_list_str(o, "blacklist", "ws_blacklist", "symbols_blacklist")

    max_trades = int(max(0, max_trades))
    max_orderbook = int(max(0, max_orderbook))
    return max_trades, max_orderbook, whitelist, blacklist


# ============================================================
#  Symbols hot-reload (Block F)
# ============================================================


def _pick_attr(*objs: Any, names: Sequence[str]) -> Any:
    for o in objs:
        if o is None:
            continue
        for n in names:
            try:
                if hasattr(o, n):
                    v = getattr(o, n, None)
                    if v is not None:
                        return v
            except Exception:
                continue
    return None


def _symbols_digest(symbols: Sequence[str]) -> str:
    s = "\n".join(_clean_symbols(symbols))
    return hashlib.sha1(s.encode("utf-8")).hexdigest()  # noqa: S324 (non-crypto use)


def _parse_symbols_from_text(txt: str) -> list[str]:
    out: list[str] = []
    for raw in (txt or "").splitlines():
        line = raw.strip()
        if not line:
            continue
        if "#" in line:
            line = line.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("-"):
            line = line[1:].strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",") if p.strip()]
        if parts:
            out.extend(parts)
        else:
            out.append(line)
    return _clean_symbols(out)


def _read_symbols_from_file(path: str) -> list[str]:
    p = Path(str(path)).expanduser()
    if not p.is_absolute():
        p = (Path.cwd() / p).resolve()

    if not p.exists() or not p.is_file():
        return []

    txt = p.read_text(encoding="utf-8", errors="ignore")

    if p.suffix.lower() in (".yml", ".yaml"):
        try:
            import yaml  # type: ignore

            data = yaml.safe_load(txt)
            if isinstance(data, dict):
                for k in ("symbols", "tickers", "universe", "signal_symbols", "scan_symbols"):
                    v = data.get(k)
                    if isinstance(v, (list, tuple, set)):
                        return _clean_symbols(list(v))
                    if isinstance(v, str) and v.strip():
                        return _parse_symbols_from_text(v)

                for k1 in ("general", "bot", "settings", "symbols_reload", "hot_reload", "universe"):
                    v1 = data.get(k1)
                    if isinstance(v1, dict):
                        for k2 in ("symbols", "tickers", "universe", "signal_symbols", "scan_symbols"):
                            v2 = v1.get(k2)
                            if isinstance(v2, (list, tuple, set)):
                                return _clean_symbols(list(v2))
                            if isinstance(v2, str) and v2.strip():
                                return _parse_symbols_from_text(v2)

            if isinstance(data, (list, tuple, set)):
                return _clean_symbols(list(data))
        except Exception:
            pass

    return _parse_symbols_from_text(txt)


def _get_symbols_reload_cfg(settings: Settings) -> dict[str, Any]:
    gen = getattr(settings, "general", None)
    by = getattr(settings, "bybit", None)

    cfg_obj = _pick_attr(
        settings,
        gen,
        by,
        names=("symbols_reload", "hot_reload_symbols", "symbols_hot_reload", "universe_reload"),
    )

    enabled = True
    interval_s = 30.0
    source = "file"
    file_path = ""
    reload_settings = True

    if cfg_obj is None:
        return {
            "enabled": False,
            "interval_seconds": float(interval_s),
            "source": str(source),
            "file_path": str(file_path),
            "reload_settings": bool(reload_settings),
        }

    try:
        enabled = bool(getattr(cfg_obj, "enabled", True))
    except Exception:
        enabled = True

    interval_s = float(
        _pick_attr(
            cfg_obj,
            gen,
            names=("interval_seconds", "interval_s", "check_interval_seconds", "reload_interval_seconds"),
        )
        or getattr(cfg_obj, "interval", None)
        or 30.0
    )
    interval_s = max(1.0, float(interval_s))

    source = str(
        _pick_attr(
            cfg_obj,
            gen,
            names=("source", "mode", "provider"),
        )
        or "file"
    ).strip().lower()
    if source not in ("file", "config", "settings"):
        source = "file"

    file_path = str(
        _pick_attr(
            cfg_obj,
            gen,
            names=("file_path", "path", "filepath", "symbols_file", "symbols_path"),
        )
        or ""
    ).strip()

    try:
        reload_settings = bool(getattr(cfg_obj, "reload_settings", True))
    except Exception:
        reload_settings = True

    if not file_path:
        fp2 = getattr(gen, "symbols_file", None) if gen is not None else None
        if isinstance(fp2, str) and fp2.strip():
            file_path = fp2.strip()

    return {
        "enabled": bool(enabled),
        "interval_seconds": float(interval_s),
        "source": str(source),
        "file_path": str(file_path),
        "reload_settings": bool(reload_settings),
    }


def _load_configured_symbols_from_source(
    *,
    settings: Settings,
    source: str,
    file_path: str,
    reload_settings: bool,
) -> list[str]:
    src = (source or "file").strip().lower()

    if src in ("config", "settings"):
        if reload_settings:
            try:
                s2: Settings = load_settings()
                return _clean_symbols(list(getattr(s2, "symbols", []) or []))
            except Exception:
                return _clean_symbols(list(getattr(settings, "symbols", []) or []))
        return _clean_symbols(list(getattr(settings, "symbols", []) or []))

    if file_path:
        syms = _read_symbols_from_file(file_path)
        return _clean_symbols(syms)

    return []


# ============================================================
#  Heartbeat + Watchdog
# ============================================================


def _ws_age_s(last_seen: Optional[datetime], now: datetime) -> float:
    if last_seen is None:
        return -1.0
    try:
        return max(0.0, float((now - last_seen).total_seconds()))
    except Exception:
        return -1.0


def _guess_reset_category_from_reason(reason: str, settings: Settings) -> Optional[str]:
    r = (reason or "").lower()
    if "spot" in r:
        return settings.bybit.category_spot
    if "perp" in r or "linear" in r or "deriv" in r:
        return settings.bybit.category_perp
    return None


def _pop_ws_reset_request(state: Any) -> Optional[Union[str, dict]]:
    candidates = (
        "pop_ws_reset_request",
        "pop_ws_restart_request",
        "pop_ws_reset_reason",
        "pop_ws_restart_reason",
        "consume_ws_reset_request",
        "consume_ws_restart_request",
        "consume_ws_reset_reason",
        "consume_ws_restart_reason",
        "get_ws_reset_request",
        "get_ws_restart_request",
    )
    for m in candidates:
        try:
            fn = getattr(state, m, None)
            if callable(fn):
                v = fn()
                if v:
                    return v
        except Exception:
            continue
    return None


def _gb_touch_status(settings: Settings, gb_predictor: Any) -> dict[str, Any]:
    out: dict[str, Any] = {"enabled": None, "loaded": None, "touch_horizons": None}

    gb = getattr(settings, "gb", None)
    pred_cfg = getattr(gb, "predictor", None) if gb is not None else None
    try:
        if pred_cfg is not None and getattr(pred_cfg, "use_touch_inference", None) is not None:
            out["enabled"] = bool(getattr(pred_cfg, "use_touch_inference"))
    except Exception:
        pass

    if gb_predictor is None:
        return out

    try:
        d = getattr(gb_predictor, "_touch_clf_by_h", None)
        if isinstance(d, dict):
            hs = sorted([int(k) for k in d.keys() if isinstance(k, (int, float)) or str(k).isdigit()])
            out["touch_horizons"] = hs
            out["loaded"] = True if len(hs) > 0 else False
            return out
    except Exception:
        pass

    for name in ("uses_touch_model", "touch_enabled", "has_touch_model", "touch_model_loaded"):
        try:
            v = getattr(gb_predictor, name, None)
            if isinstance(v, bool):
                out["loaded"] = v
                break
        except Exception:
            continue

    return out


class _Watchdog(threading.Thread):
    def __init__(
        self,
        *,
        logger: logging.Logger,
        state: dict,
        lock: threading.Lock,
        stop_evt: threading.Event,
        restart_evt: threading.Event,
        ws_reset_evt: threading.Event,
        no_progress_ms: int,
        check_every_ms: int,
        grace_ms: int,
        hard_exit: bool,
        no_signals_ms: int,
        no_ws_data_ms: int,
        ws_stale_s: float,
        ws_reset_cooldown_s: float,
        max_ws_resets_per_hour: int,
        action_on_stale: str,
        action_on_no_signals: str,
    ) -> None:
        super().__init__(daemon=True)
        self._logger = logger
        self._state = state
        self._lock = lock
        self._stop = stop_evt
        self._restart = restart_evt
        self._ws_reset = ws_reset_evt

        self._no_progress_ms = int(max(5_000, no_progress_ms))
        self._check_every_ms = int(max(500, check_every_ms))
        self._grace_ms = int(max(0, grace_ms))
        self._hard_exit = bool(hard_exit)

        self._no_signals_ms = int(max(0, no_signals_ms))
        self._no_ws_data_ms = int(max(0, no_ws_data_ms))
        self._ws_stale_s = float(max(1.0, ws_stale_s))

        self._ws_reset_cooldown_s = float(max(0.0, ws_reset_cooldown_s))
        self._max_ws_resets_per_hour = int(max(1, max_ws_resets_per_hour))

        self._action_on_stale = (action_on_stale or "reset_ws").strip()
        self._action_on_no_signals = (action_on_no_signals or "reset_ws").strip()

        self._triggered_at_ms: Optional[int] = None
        self._ws_action_last_at_ms: Optional[int] = None
        self._ws_actions_last_hour: deque[int] = deque()

    def _can_fire_ws_action(self, now_ms: int) -> bool:
        if self._ws_action_last_at_ms is not None and self._ws_reset_cooldown_s > 0:
            if (now_ms - self._ws_action_last_at_ms) < int(self._ws_reset_cooldown_s * 1000.0):
                return False

        one_hour_ms = 60 * 60 * 1000
        while self._ws_actions_last_hour and (now_ms - self._ws_actions_last_hour[0]) > one_hour_ms:
            self._ws_actions_last_hour.popleft()

        if len(self._ws_actions_last_hour) >= self._max_ws_resets_per_hour:
            return False

        return True

    def _record_ws_action(self, now_ms: int) -> None:
        self._ws_action_last_at_ms = now_ms
        self._ws_actions_last_hour.append(now_ms)

    def _apply_action(self, *, action: str, reason: str) -> None:
        a = (action or "").strip().lower()
        if a == "restart_process":
            self._logger.error("WATCHDOG: requesting PROCESS RESTART (%s).", reason)
            self._restart.set()
            return
        if a == "log_only":
            self._logger.error("WATCHDOG: detected condition (log_only) (%s).", reason)
            return

        self._logger.error("WATCHDOG: requesting WS reset (%s).", reason)
        with self._lock:
            self._state["ws_reset_reason"] = reason
            self._state["ws_reset_requested_ms"] = _utc_now_ms()
        self._ws_reset.set()

    def run(self) -> None:
        try:
            while not self._stop.is_set():
                time.sleep(self._check_every_ms / 1000.0)

                now_ms = _utc_now_ms()
                with self._lock:
                    last_end = int(self._state.get("last_loop_end_ms") or 0)
                    last_stage = str(self._state.get("last_stage") or "")
                    last_stage_ms = int(self._state.get("last_stage_ms") or 0)
                    loops = int(self._state.get("loop_count") or 0)

                    signals = int(self._state.get("signals_sent") or 0)
                    last_sig = int(self._state.get("last_signal_ms") or 0)
                    started = int(self._state.get("started_ms") or 0)

                    ws_min_age_s = float(self._state.get("ws_min_age_s") or -1.0)
                    ws_any_age_s = float(self._state.get("ws_any_age_s") or -1.0)

                if last_end > 0:
                    stale = now_ms - last_end
                    if stale >= self._no_progress_ms:
                        if self._triggered_at_ms is None:
                            self._triggered_at_ms = now_ms
                            self._logger.error(
                                "WATCHDOG: no main-loop progress for %.1fs (loops=%s signals=%s last_stage=%s stage_age=%.1fs). "
                                "Requesting restart...",
                                stale / 1000.0,
                                loops,
                                signals,
                                last_stage or "na",
                                (now_ms - last_stage_ms) / 1000.0 if last_stage_ms else -1.0,
                            )
                            self._restart.set()

                            try:
                                import threading as _t

                                _t.interrupt_main()
                            except Exception:
                                pass

                            try:
                                os_signal.raise_signal(os_signal.SIGINT)
                            except Exception:
                                pass

                        if self._hard_exit and self._grace_ms > 0 and self._triggered_at_ms is not None:
                            if (now_ms - self._triggered_at_ms) >= self._grace_ms:
                                self._logger.critical(
                                    "WATCHDOG: still no progress after grace %.1fs -> hard exit to allow supervisor restart.",
                                    self._grace_ms / 1000.0,
                                )
                                try:
                                    for h in logging.getLogger().handlers:
                                        try:
                                            h.flush()
                                        except Exception:
                                            pass
                                except Exception:
                                    pass
                                os._exit(3)  # noqa: S606
                        continue
                    else:
                        self._triggered_at_ms = None

                ws_is_dead = (ws_min_age_s >= 0.0) and (ws_min_age_s >= self._ws_stale_s)

                want_action = False
                action = "reset_ws"
                reason = ""

                if self._no_ws_data_ms > 0 and ws_is_dead:
                    want_action = True
                    action = self._action_on_stale
                    reason = f"watchdog:no_ws_data ws_min_age_s={ws_min_age_s:.1f} ws_any_age_s={ws_any_age_s:.1f}"

                if not want_action and self._no_signals_ms > 0:
                    base_ms = last_sig if last_sig > 0 else started
                    if base_ms > 0:
                        sig_stale_s = (now_ms - base_ms) / 1000.0
                        if (now_ms - base_ms) >= self._no_signals_ms and ws_is_dead:
                            want_action = True
                            action = self._action_on_no_signals
                            reason = (
                                f"watchdog:no_signals age_s={sig_stale_s:.0f} "
                                f"ws_min_age_s={ws_min_age_s:.1f} ws_any_age_s={ws_any_age_s:.1f}"
                            )

                if want_action:
                    if self._can_fire_ws_action(now_ms):
                        self._record_ws_action(now_ms)
                        self._apply_action(action=action, reason=reason)
                    else:
                        self._logger.warning("WATCHDOG: condition met but throttled (cooldown/window). (%s)", reason)

        except Exception as e:  # noqa: BLE001
            self._logger.exception("WATCHDOG: thread crashed: %s", e)


# ============================================================
#  One run (supports soft-restart)
# ============================================================


def _run_bot_once(settings: Settings, logger: logging.Logger) -> str:
    """
    Returns:
      "exit"     -> normal stop or shutdown
      "restart"  -> watchdog requested restart (or fatal condition)
    """
    configured_symbols = _clean_symbols(list(getattr(settings, "symbols", []) or []))
    ref_symbols = _get_reference_symbols(settings)
    signal_symbols = [s for s in configured_symbols if s not in ref_symbols]

    max_trades, max_orderbook, whitelist, blacklist = _get_ws_limits(settings)
    signal_symbols = _apply_whitelist_blacklist(signal_symbols, whitelist, blacklist)

    sr_cfg = _get_symbols_reload_cfg(settings)
    symbols_reload_enabled = bool(sr_cfg.get("enabled", False))
    symbols_reload_interval_s = float(sr_cfg.get("interval_seconds", 30.0))
    symbols_reload_source = str(sr_cfg.get("source", "file"))
    symbols_reload_file_path = str(sr_cfg.get("file_path", ""))
    symbols_reload_reload_settings = bool(sr_cfg.get("reload_settings", True))

    symbols_reload_last_check_mono = 0.0
    symbols_reload_last_digest = _symbols_digest(configured_symbols)
    symbols_reload_last_err_mono = 0.0

    gen = getattr(settings, "general", None)
    poll_interval = float(getattr(gen, "poll_interval_seconds", 10.0)) if gen else 10.0
    poll_interval = max(0.1, poll_interval)

    heartbeat_every_s = _cfg_float(gen, "heartbeat_every_seconds", 300.0) if gen else 300.0
    if gen and getattr(gen, "heartbeat_every_minutes", None) is not None:
        heartbeat_every_s = float(_cfg_float(gen, "heartbeat_every_minutes", heartbeat_every_s / 60.0)) * 60.0
    heartbeat_every_ms = int(max(30_000, heartbeat_every_s * 1000.0))

    wd_cfg = getattr(settings, "watchdog", None)
    watchdog_enabled = bool(getattr(wd_cfg, "enabled", True)) if wd_cfg is not None else True

    watchdog_no_progress_s = _cfg_float(gen, "watchdog_no_progress_seconds", 900.0) if gen else 900.0
    if gen and getattr(gen, "watchdog_no_progress_minutes", None) is not None:
        watchdog_no_progress_s = float(_cfg_float(gen, "watchdog_no_progress_minutes", watchdog_no_progress_s / 60.0)) * 60.0
    watchdog_no_progress_ms = int(max(60_000, watchdog_no_progress_s * 1000.0))

    watchdog_check_every_ms = int(max(1_000, _cfg_int(gen, "watchdog_check_every_seconds", 5) * 1000)) if gen else 5_000

    watchdog_grace_s = _cfg_float(gen, "watchdog_grace_seconds", 30.0) if gen else 30.0
    watchdog_grace_ms = int(max(0, watchdog_grace_s * 1000.0))

    watchdog_hard_exit = _cfg_bool(gen, "watchdog_hard_exit", True) if gen else True

    watchdog_no_signals_s = float(getattr(wd_cfg, "no_signals_seconds", 600.0)) if wd_cfg is not None else 600.0
    watchdog_no_signals_ms = int(max(0, watchdog_no_signals_s * 1000.0))

    watchdog_no_ws_data_s = float(getattr(wd_cfg, "no_market_updates_seconds", 90.0)) if wd_cfg is not None else 90.0
    watchdog_no_ws_data_ms = int(max(0, watchdog_no_ws_data_s * 1000.0))

    action_on_stale = str(getattr(wd_cfg, "action_on_stale", "reset_ws")) if wd_cfg is not None else "reset_ws"
    action_on_no_signals = str(getattr(wd_cfg, "action_on_no_signals", "reset_ws")) if wd_cfg is not None else "reset_ws"

    by = getattr(settings, "bybit", None)

    ws_health_tick_s = _cfg_float(by, "ws_health_tick_seconds", 2.0) if by is not None else 2.0
    ws_health_tick_s = max(0.5, float(ws_health_tick_s))

    ws_stale_s = None
    if wd_cfg is not None and getattr(wd_cfg, "ws_stale_seconds", None) is not None:
        ws_stale_s = float(getattr(wd_cfg, "ws_stale_seconds"))
    if ws_stale_s is None:
        ws_stale_s = _cfg_float(by, "ws_stale_seconds", 45.0) if by is not None else 45.0
    ws_stale_s = max(5.0, float(ws_stale_s))

    ws_reset_cooldown_s = None
    if wd_cfg is not None and getattr(wd_cfg, "ws_reset_cooldown_seconds", None) is not None:
        ws_reset_cooldown_s = float(getattr(wd_cfg, "ws_reset_cooldown_seconds"))
    if ws_reset_cooldown_s is None:
        ws_reset_cooldown_s = _cfg_float(by, "ws_restart_cooldown_seconds", 30.0) if by is not None else 30.0
    ws_reset_cooldown_s = max(0.0, float(ws_reset_cooldown_s))

    max_ws_resets_per_hour = int(getattr(wd_cfg, "max_ws_resets_per_hour", 60)) if wd_cfg is not None else 60
    max_ws_resets_per_hour = max(1, int(max_ws_resets_per_hour))

    slow_step_warn_s = _cfg_float(gen, "slow_step_warn_seconds", 5.0) if gen else 5.0
    slow_step_warn_ms = int(max(500, slow_step_warn_s * 1000.0))

    # Spam guard (optional; defaults safe if not configured)
    spam_log_interval_s = _cfg_float(gen, "error_throttle_seconds", 30.0) if gen else 30.0
    spam_backoff_initial_s = _cfg_float(gen, "integrity_backoff_initial_seconds", 2.0) if gen else 2.0
    spam_backoff_max_s = _cfg_float(gen, "integrity_backoff_max_seconds", 60.0) if gen else 60.0

    spam_guard = _SpamGuard(
        log_interval_s=spam_log_interval_s,
        integrity_backoff_initial_s=spam_backoff_initial_s,
        integrity_backoff_max_s=spam_backoff_max_s,
        integrity_backoff_factor=2.0,
    )

    logger.info("Starting bot for symbols: %s", signal_symbols)
    if ref_symbols:
        logger.info("Reference symbols (no signals): %s", sorted(ref_symbols))
    logger.info("Network: %s", _cfg_network_name(settings))

    if whitelist or blacklist or max_trades or max_orderbook:
        logger.info(
            "WS selector/limits: whitelist=%s blacklist=%s max_trades_symbols=%s max_orderbook_symbols=%s",
            len(whitelist) if whitelist else 0,
            len(blacklist) if blacklist else 0,
            max_trades if max_trades else "na",
            max_orderbook if max_orderbook else "na",
        )

    if symbols_reload_enabled:
        logger.info(
            "Symbols hot-reload enabled: source=%s interval=%.0fs file_path=%s reload_settings=%s",
            symbols_reload_source,
            symbols_reload_interval_s,
            symbols_reload_file_path or "na",
            symbols_reload_reload_settings,
        )

    logger.info(
        "Runtime: poll_interval=%.2fs heartbeat=%.0fs "
        "watchdog_enabled=%s no_progress=%.0fs (hard_exit=%s grace=%.0fs) "
        "no_signals=%.0fs no_ws_data=%.0fs ws_stale=%.0fs ws_tick=%.1fs "
        "ws_reset_cooldown=%.0fs max_ws_resets_per_hour=%s "
        "error_throttle=%.0fs integrity_backoff=[%.0fs..%.0fs]",
        poll_interval,
        heartbeat_every_ms / 1000.0,
        watchdog_enabled,
        watchdog_no_progress_ms / 1000.0,
        watchdog_hard_exit,
        watchdog_grace_ms / 1000.0,
        watchdog_no_signals_ms / 1000.0,
        watchdog_no_ws_data_ms / 1000.0,
        ws_stale_s,
        ws_health_tick_s,
        ws_reset_cooldown_s,
        max_ws_resets_per_hour,
        spam_log_interval_s,
        spam_backoff_initial_s,
        spam_backoff_max_s,
    )

    api: Optional[BybitAPI] = None
    state: Optional[MarketState] = None
    outputs: Optional[OutputManager] = None
    episode_store: Optional[EpisodeStore] = None
    gradient_store: Optional[GradientStore] = None

    fundamentals: Optional[FundamentalsService] = None
    learning: Optional[LearningEngine] = None
    collector: Optional[EpisodeCollector] = None
    decision: Optional[DecisionEngine] = None

    label_diag: Optional[EpisodeLabelingDiagnostics] = None

    gb_labeler: Any = None
    gb_monitor: Any = None
    gb_trainer: Any = None
    gb_predictor: Any = None
    gb_router: Any = None

    # local counters (fallback if router doesn't expose sent_count/drop_count)
    gb_router_sent_local = 0
    gb_router_drop_local = 0
    gb_trading_sent_local = 0
    gb_trading_drop_local = 0

    gb_cfg = getattr(settings, "gb", None)
    trainer_cfg = getattr(gb_cfg, "trainer", None) if gb_cfg is not None else None
    skip_labeling_while_training = bool(getattr(trainer_cfg, "skip_labeling_while_training", False)) if trainer_cfg is not None else False

    gb_trading_enabled = _gb_trading_enabled(settings)

    # Step#3 chain log throttle (optional)
    gb_chain_log_every_s = float(getattr(gb_cfg, "chain_log_every_seconds", 0.0)) if gb_cfg is not None else 0.0
    gb_chain_log_every_s = max(0.0, gb_chain_log_every_s)
    gb_chain_last_log_ms = 0

    def _gb_chain_can_log(now_ms: int) -> bool:
        nonlocal gb_chain_last_log_ms
        if gb_chain_log_every_s <= 0:
            return True
        if (now_ms - gb_chain_last_log_ms) >= int(gb_chain_log_every_s * 1000.0):
            gb_chain_last_log_ms = now_ms
            return True
        return False

    st_lock = threading.Lock()
    st = {
        "started_ms": _utc_now_ms(),
        "last_loop_end_ms": 0,
        "last_stage": "init",
        "last_stage_ms": _utc_now_ms(),
        "loop_count": 0,
        "signals_sent": 0,
        "last_signal_ms": 0,
        "last_error_ms": 0,
        "ws_min_age_s": -1.0,
        "ws_any_age_s": -1.0,
        "ws_reset_reason": "",
        "ws_reset_requested_ms": 0,
        # heartbeat fields (GB chain)
        "gb_router_sent": 0,
        "gb_router_drop": 0,
        "gb_trading_sent": 0,
        "gb_trading_drop": 0,
    }
    wd_stop = threading.Event()
    wd_restart = threading.Event()
    wd_ws_reset = threading.Event()

    def _mark_stage(name: str) -> None:
        with st_lock:
            st["last_stage"] = str(name)
            st["last_stage_ms"] = _utc_now_ms()

    def _mark_loop_end() -> None:
        with st_lock:
            st["last_loop_end_ms"] = _utc_now_ms()
            st["loop_count"] = int(st.get("loop_count") or 0) + 1

    def _mark_signal_sent() -> None:
        with st_lock:
            st["signals_sent"] = int(st.get("signals_sent") or 0) + 1
            st["last_signal_ms"] = _utc_now_ms()

    def _mark_error() -> None:
        with st_lock:
            st["last_error_ms"] = _utc_now_ms()

    def _bump_gb_router(sent: bool) -> None:
        nonlocal gb_router_sent_local, gb_router_drop_local
        if sent:
            gb_router_sent_local += 1
        else:
            gb_router_drop_local += 1
        with st_lock:
            st["gb_router_sent"] = int(gb_router_sent_local)
            st["gb_router_drop"] = int(gb_router_drop_local)

    def _bump_gb_trading(sent: bool) -> None:
        nonlocal gb_trading_sent_local, gb_trading_drop_local
        if sent:
            gb_trading_sent_local += 1
        else:
            gb_trading_drop_local += 1
        with st_lock:
            st["gb_trading_sent"] = int(gb_trading_sent_local)
            st["gb_trading_drop"] = int(gb_trading_drop_local)

    def _timed(label: str, fn, *args, **kwargs):
        t0 = _utc_now_ms()
        ok = False
        try:
            rv = fn(*args, **kwargs)
            ok = True
            return rv
        finally:
            dt = _utc_now_ms() - t0
            if dt >= slow_step_warn_ms:
                logger.warning("SLOW STEP: %s took %.3fs", label, dt / 1000.0)
            else:
                logger.debug("STEP: %s took %.3fs (ok=%s)", label, dt / 1000.0, ok)

    wd = _Watchdog(
        logger=logger,
        state=st,
        lock=st_lock,
        stop_evt=wd_stop,
        restart_evt=wd_restart,
        ws_reset_evt=wd_ws_reset,
        no_progress_ms=watchdog_no_progress_ms,
        check_every_ms=watchdog_check_every_ms,
        grace_ms=watchdog_grace_ms,
        hard_exit=watchdog_hard_exit,
        no_signals_ms=watchdog_no_signals_ms,
        no_ws_data_ms=watchdog_no_ws_data_ms,
        ws_stale_s=ws_stale_s,
        ws_reset_cooldown_s=ws_reset_cooldown_s,
        max_ws_resets_per_hour=max_ws_resets_per_hour,
        action_on_stale=action_on_stale,
        action_on_no_signals=action_on_no_signals,
    )

    last_heartbeat_ms = 0
    last_ws_health_tick_mono = 0.0
    last_ws_reset_attempt_mono = 0.0

    last_gb_reload_model_version: Optional[str] = None
    last_gb_reload_finished_at_ms: int = 0
    last_gb_poll_state: str = ""

    def _norm_train_status(v: Any) -> dict[str, Any]:
        out = {"state": "", "ok": None, "finished_at_ms": 0, "model_version": None, "error": None}

        if v is None:
            return out

        if isinstance(v, bool):
            if v:
                out["state"] = "finished"
                out["ok"] = True
                out["finished_at_ms"] = _utc_now_ms()
            else:
                out["state"] = "idle"
            return out

        if isinstance(v, str):
            s = v.strip().lower()
            if s in ("finished_ok", "ok", "trained", "done_ok"):
                out["state"] = "finished"
                out["ok"] = True
                out["finished_at_ms"] = _utc_now_ms()
            elif s in ("finished_fail", "fail", "done_fail", "error"):
                out["state"] = "finished"
                out["ok"] = False
                out["finished_at_ms"] = _utc_now_ms()
            elif s in ("started", "running", "already_running", "in_progress"):
                out["state"] = "running"
            elif s in ("not_due", "idle", "skipped"):
                out["state"] = "idle"
            else:
                out["state"] = s
            return out

        if isinstance(v, dict):
            stt = v.get("state") or v.get("status") or v.get("result") or ""
            out["state"] = str(stt or "").strip().lower()

            okv = v.get("ok")
            if isinstance(okv, bool):
                out["ok"] = okv

            mv = v.get("model_version") or v.get("version")
            if mv is not None:
                out["model_version"] = str(mv)

            fam = v.get("finished_at_ms") or v.get("finished_ms") or 0
            out["finished_at_ms"] = int(fam) if isinstance(fam, (int, float)) else 0

            if not out["finished_at_ms"]:
                fas = v.get("finished_at_s") or v.get("finished_s") or 0
                if isinstance(fas, (int, float)) and fas > 0:
                    out["finished_at_ms"] = int(float(fas) * 1000.0)

            err = v.get("error") or v.get("err") or v.get("traceback")
            if err is not None:
                out["error"] = str(err)

            if not out["state"] and isinstance(out["ok"], bool):
                out["state"] = "finished"

            return out

        return out

    def _ws_ages_for_key_symbols(now_dt: datetime) -> dict[str, float]:
        ages = {"trades_age_s": -1.0, "orderbook_age_s": -1.0, "liquidations_age_s": -1.0}
        if state is None:
            return ages

        try:
            ref_syms: list[str] = []
            try:
                ref_syms = list(state.get_reference_symbols())  # type: ignore[union-attr]
            except Exception:
                ref_syms = []

            trade_sym = (ref_syms[0] if ref_syms else (signal_symbols[0] if signal_symbols else "")) or ""
            prim_sym = (signal_symbols[0] if signal_symbols else trade_sym) or ""

            if trade_sym:
                last_seen = state.get_ws_last_seen(trade_sym)  # type: ignore[union-attr]
                ages["trades_age_s"] = _ws_age_s(last_seen.get("trades"), now_dt)

            if prim_sym:
                last_seen2 = state.get_ws_last_seen(prim_sym)  # type: ignore[union-attr]
                ages["orderbook_age_s"] = _ws_age_s(last_seen2.get("orderbook"), now_dt)
                ages["liquidations_age_s"] = _ws_age_s(last_seen2.get("liquidations"), now_dt)
        except Exception:
            return ages

        return ages

    def _update_shared_ws_ages(now_dt: datetime) -> dict[str, float]:
        ages = _ws_ages_for_key_symbols(now_dt)
        vals = [v for v in ages.values() if isinstance(v, (int, float)) and v >= 0.0]
        ws_max = max(vals) if vals else -1.0
        ws_min = min(vals) if vals else -1.0
        with st_lock:
            st["ws_any_age_s"] = float(ws_max)
            st["ws_min_age_s"] = float(ws_min)
        return ages

    def _maybe_do_ws_reset(*, reason: str, category: Optional[str]) -> None:
        nonlocal last_ws_reset_attempt_mono
        if api is None:
            return

        m = time.monotonic()
        if ws_reset_cooldown_s > 0 and (m - last_ws_reset_attempt_mono) < ws_reset_cooldown_s:
            return
        if ws_reset_cooldown_s <= 0 and (m - last_ws_reset_attempt_mono) < 1.0:
            return
        last_ws_reset_attempt_mono = m

        try:
            with st_lock:
                last_stage = str(st.get("last_stage") or "")
                stage_ms = int(st.get("last_stage_ms") or 0)
                loops = int(st.get("loop_count") or 0)
                signals = int(st.get("signals_sent") or 0)
                ws_any = float(st.get("ws_any_age_s") or -1.0)
                ws_min = float(st.get("ws_min_age_s") or -1.0)
            stage_age = (_utc_now_ms() - stage_ms) / 1000.0 if stage_ms else -1.0
            reason2 = (
                f"{reason} | last_stage={last_stage} stage_age_s={stage_age:.0f} loops={loops} "
                f"signals={signals} ws_any_age_s={ws_any:.1f} ws_min_age_s={ws_min:.1f}"
            )
        except Exception:
            reason2 = reason

        try:
            api.reset_ws(category=category, reason=reason2)
            try:
                if state is not None and hasattr(state, "on_ws_restarted"):
                    _call_compat(state, "on_ws_restarted", reason=reason2)
            except Exception:
                pass
        except Exception as e:  # noqa: BLE001
            logger.warning("WS reset call failed (non-fatal): %s", e)

    def _maybe_symbols_hot_reload(now_m: float) -> None:
        nonlocal configured_symbols, signal_symbols
        nonlocal symbols_reload_last_check_mono, symbols_reload_last_digest, symbols_reload_last_err_mono

        if not symbols_reload_enabled or state is None:
            return

        if symbols_reload_interval_s > 0 and (now_m - symbols_reload_last_check_mono) < symbols_reload_interval_s:
            return
        symbols_reload_last_check_mono = now_m

        try:
            new_configured = _load_configured_symbols_from_source(
                settings=settings,
                source=symbols_reload_source,
                file_path=symbols_reload_file_path,
                reload_settings=symbols_reload_reload_settings,
            )

            if symbols_reload_source == "file" and symbols_reload_file_path and not new_configured:
                if (now_m - symbols_reload_last_err_mono) > 60.0:
                    symbols_reload_last_err_mono = now_m
                    logger.warning(
                        "Symbols hot-reload: file returned empty or missing (%s) -> keeping current universe.",
                        symbols_reload_file_path,
                    )
                return

            if not new_configured:
                return

            d = _symbols_digest(new_configured)
            if d == symbols_reload_last_digest:
                return

            old_set = set(configured_symbols)
            new_set = set(new_configured)
            added = [s for s in new_configured if s not in old_set]
            removed = [s for s in configured_symbols if s not in new_set]

            configured_symbols = list(new_configured)

            ss = [s for s in configured_symbols if s not in ref_symbols]
            ss = _apply_whitelist_blacklist(ss, whitelist, blacklist)
            signal_symbols = list(ss)

            _mark_stage("symbols_reload.apply_universe")
            _timed("state.apply_universe", _call_compat, state, "apply_universe", new_symbols=list(configured_symbols))

            symbols_reload_last_digest = d

            logger.info(
                "Symbols hot-reload applied: total=%s added=%s removed=%s (signals=%s)",
                len(configured_symbols),
                len(added),
                len(removed),
                len(signal_symbols),
            )
            if added:
                logger.info("Symbols hot-reload added: %s", added[:50])
            if removed:
                logger.info("Symbols hot-reload removed: %s", removed[:50])

        except Exception as e:  # noqa: BLE001
            if (now_m - symbols_reload_last_err_mono) > 60.0:
                symbols_reload_last_err_mono = now_m
                logger.warning("Symbols hot-reload failed (ignored): %s", e)

    try:
        _mark_stage("init_clients")

        api = BybitAPI(settings)
        state = MarketState(settings, api)

        # initial universe override (if enabled)
        try:
            if symbols_reload_enabled:
                init_syms = _load_configured_symbols_from_source(
                    settings=settings,
                    source=symbols_reload_source,
                    file_path=symbols_reload_file_path,
                    reload_settings=symbols_reload_reload_settings,
                )
                if init_syms:
                    configured_symbols = list(init_syms)
                    symbols_reload_last_digest = _symbols_digest(configured_symbols)

                    ss = [s for s in configured_symbols if s not in ref_symbols]
                    ss = _apply_whitelist_blacklist(ss, whitelist, blacklist)
                    signal_symbols = list(ss)

                    _timed("state.apply_universe(init)", _call_compat, state, "apply_universe", new_symbols=list(configured_symbols))
        except Exception:
            pass

        fundamentals = FundamentalsService(settings)
        episode_store = EpisodeStore(settings)
        learning = LearningEngine(settings, episode_store)

        gradient_store = GradientStore(settings)

        collector = EpisodeCollector(settings=settings, store=episode_store, fundamentals=fundamentals, learning=learning)
        decision = DecisionEngine(settings=settings, fundamentals=fundamentals, learning=learning, collector=collector)

        outputs = OutputManager(settings)
        label_diag = EpisodeLabelingDiagnostics(settings, episode_store_obj=episode_store)

        # ============================================================
        #  GB pipeline init (PARTIAL)
        # ============================================================
        gb_enabled = bool(getattr(gb_cfg, "enabled", True)) if gb_cfg is not None else True

        gb_output = None
        try:
            if outputs is not None:
                gb_output = outputs.get_gb_output()
        except Exception:
            gb_output = None

        trading_output = None
        try:
            if outputs is not None and hasattr(outputs, "get_trading_output"):
                trading_output = outputs.get_trading_output()
        except Exception:
            trading_output = None

        if _GB_IMPORT_ERRORS:
            for k, msg in _GB_IMPORT_ERRORS.items():
                logger.warning("GB import failed: %s -> %s", k, msg)

        if gb_enabled and gradient_store is not None:
            try:
                if GBMonitor is not None:
                    gb_monitor = GBMonitor(settings=settings)  # type: ignore[call-arg]
            except Exception as e:  # noqa: BLE001
                logger.warning("GBMonitor init failed (ignored): %s", e)
                gb_monitor = None

            try:
                if GBLabeler is not None:
                    gb_labeler = GBLabeler(settings=settings)  # type: ignore[call-arg]
            except Exception as e:  # noqa: BLE001
                logger.warning("GBLabeler init failed (ignored): %s", e)
                gb_labeler = None

            try:
                if GBTrainer is not None:
                    gb_trainer = GBTrainer(settings=settings)  # type: ignore[call-arg]
            except Exception as e:  # noqa: BLE001
                logger.warning("GBTrainer init failed (ignored): %s", e)
                gb_trainer = None

            try:
                if GBPredictor is not None:
                    gb_predictor = GBPredictor(settings=settings)  # type: ignore[call-arg]
            except Exception as e:  # noqa: BLE001
                logger.warning("GBPpredictor init failed (ignored): %s", e)
                gb_predictor = None

            try:
                if GBRouter is not None:
                    gb_router = _init_gb_router(
                        settings=settings,
                        logger=logger,
                        gb_router_cls=GBRouter,
                        predictor=gb_predictor,
                        monitor=gb_monitor,
                        gb_output=gb_output,
                        trading_output=trading_output,
                        gradient_store=gradient_store,
                        labeler=gb_labeler,
                        trainer=gb_trainer,
                    )
            except Exception as e:  # noqa: BLE001
                logger.warning("GBRouter init failed (ignored; labeler/trainer/predictor may still run): %s", e)
                gb_router = None

            # seed model version (if predictor already has it)
            last_gb_reload_model_version = _get_gb_model_version(gb_predictor, fallback=last_gb_reload_model_version)

            ts = _gb_touch_status(settings, gb_predictor)
            logger.info(
                "GB pipeline: enabled=%s labeler=%s trainer=%s predictor=%s router=%s monitor=%s gb_output=%s "
                "gb_trading_enabled=%s trading_output=%s "
                "skip_labeling_while_training=%s model_ver=%s touch_inference_enabled=%s touch_loaded=%s touch_horizons=%s",
                gb_enabled,
                gb_labeler.__class__.__name__ if gb_labeler else "na",
                gb_trainer.__class__.__name__ if gb_trainer else "na",
                gb_predictor.__class__.__name__ if gb_predictor else "na",
                gb_router.__class__.__name__ if gb_router else "na",
                gb_monitor.__class__.__name__ if gb_monitor else "na",
                getattr(gb_output, "enabled", False) if gb_output is not None else False,
                bool(gb_trading_enabled),
                getattr(trading_output, "enabled", False) if trading_output is not None else False,
                skip_labeling_while_training,
                last_gb_reload_model_version or "na",
                ts.get("enabled"),
                ts.get("loaded"),
                ts.get("touch_horizons"),
            )
        else:
            logger.info(
                "GB pipeline disabled: enabled=%s gradient_store=%s",
                gb_enabled,
                gradient_store is not None,
            )

        start_time = datetime.now(timezone.utc)
        logger.info("Bot initialized at %s", start_time.isoformat())

        _mark_stage("watchdog_start")
        with st_lock:
            st["last_loop_end_ms"] = _utc_now_ms()
        if watchdog_enabled:
            wd.start()
        else:
            logger.warning("Watchdog disabled by config (watchdog.enabled=false).")

        # ============================================================
        #  Main loop
        # ============================================================
        last_heartbeat_ms = 0
        last_gb_poll_state = ""
        train_info = {"state": "", "ok": None, "finished_at_ms": 0, "model_version": None, "error": None}

        while not _shutdown_flag and not wd_restart.is_set():
            loop_t0 = _utc_now_ms()
            now = datetime.now(timezone.utc)
            now_ms = _dt_to_ms(now)

            try:
                _mark_stage("symbols_reload.tick")
                try:
                    _maybe_symbols_hot_reload(time.monotonic())
                except Exception:
                    pass

                _mark_stage("ws_health_tick")
                try:
                    m = time.monotonic()
                    if (m - last_ws_health_tick_mono) >= ws_health_tick_s:
                        last_ws_health_tick_mono = m
                        _timed("state.ws_health_tick", _call_compat, state, "ws_health_tick", now=now, now_ms=now_ms, api=api)
                except Exception as e:  # noqa: BLE001
                    _mark_error()
                    logger.debug("ws_health_tick failed (non-fatal): %s", e)

                try:
                    req = _pop_ws_reset_request(state)
                    if req:
                        cat: Optional[str] = None
                        reason = ""
                        if isinstance(req, dict):
                            reason = str(req.get("reason") or req.get("msg") or req.get("cause") or req)[:800]
                            c = req.get("category")
                            if c:
                                cat = str(c)
                        else:
                            reason = str(req)[:800]
                        if not cat:
                            cat = _guess_reset_category_from_reason(reason, settings)
                        logger.warning("WS RESET REQUEST from MarketState: category=%s reason=%s", cat, reason)
                        _maybe_do_ws_reset(reason=f"market_state:{reason}", category=cat)
                except Exception:
                    pass

                _mark_stage("state.update_from_rest")
                try:
                    _timed("state.update_from_rest", state.update_from_rest)  # type: ignore[union-attr]
                except Exception as e:  # noqa: BLE001
                    _mark_error()
                    logger.warning("Error in state.update_from_rest: %s", e)

                _mark_stage("gradient_store.tick")
                try:
                    if gradient_store is not None:
                        _timed("gradient_store.tick", _call_compat, gradient_store, "tick", now=now, state=state, api=api)
                        spam_guard.on_success(key="gradient_store.tick")
                except Exception as e:  # noqa: BLE001
                    _mark_error()
                    spam_guard.on_error(
                        key="gradient_store.tick",
                        now_ms=now_ms,
                        exc=e,
                        logger=logger,
                        prefix="Error in gradient_store.tick",
                        do_backoff_on_integrity=False,
                    )

                # ---------------- GB trainer lifecycle ----------------
                _mark_stage("gb_trainer.maybe_train")
                try:
                    if gb_trainer is not None:
                        _timed("gb_trainer.maybe_train", _call_compat, gb_trainer, "maybe_train", now=now, now_ms=now_ms)
                        spam_guard.on_success(key="gb_trainer.maybe_train")
                except Exception as e:  # noqa: BLE001
                    _mark_error()
                    spam_guard.on_error(
                        key="gb_trainer.maybe_train",
                        now_ms=now_ms,
                        exc=e,
                        logger=logger,
                        prefix="Error in gb_trainer.maybe_train",
                        do_backoff_on_integrity=False,
                    )

                _mark_stage("gb_trainer.terminate_if_timeout")
                try:
                    if gb_trainer is not None and hasattr(gb_trainer, "terminate_if_timeout"):
                        _timed("gb_trainer.terminate_if_timeout", _call_compat, gb_trainer, "terminate_if_timeout", now=now, now_ms=now_ms)
                except Exception as e:  # noqa: BLE001
                    _mark_error()
                    logger.debug("gb_trainer.terminate_if_timeout failed (non-fatal): %s", e)

                _mark_stage("gb_trainer.poll_status")
                train_status = None
                train_info = {"state": "", "ok": None, "finished_at_ms": 0, "model_version": None, "error": None}
                try:
                    if gb_trainer is not None and hasattr(gb_trainer, "poll_status"):
                        train_status = _timed("gb_trainer.poll_status", _call_compat, gb_trainer, "poll_status", now=now, now_ms=now_ms)
                        train_info = _norm_train_status(train_status)
                except Exception as e:  # noqa: BLE001
                    _mark_error()
                    logger.debug("gb_trainer.poll_status failed (non-fatal): %s", e)

                trainer_running = False
                try:
                    if gb_trainer is not None and hasattr(gb_trainer, "is_running"):
                        trainer_running = bool(_call_compat(gb_trainer, "is_running"))
                    else:
                        trainer_running = (train_info.get("state") or "") in ("running", "started", "in_progress")
                except Exception:
                    trainer_running = (train_info.get("state") or "") in ("running", "started", "in_progress")

                # ---------------- GB labeler ----------------
                _mark_stage("gb_labeler.tick")
                try:
                    if gb_labeler is not None:
                        if skip_labeling_while_training and trainer_running:
                            logger.debug("GBLabeler: skipped due to training_running (skip_labeling_while_training=true).")
                        else:
                            if spam_guard.can_run("gb_labeler.tick", now_ms):
                                _timed(
                                    "gb_labeler.tick",
                                    _call_compat,
                                    gb_labeler,
                                    "tick",
                                    api=api,
                                    state=state,
                                    now=now,
                                    now_ms=now_ms,
                                    trainer=gb_trainer,
                                    gb_trainer=gb_trainer,
                                    gb_monitor=gb_monitor,
                                    monitor=gb_monitor,
                                )
                                spam_guard.on_success(key="gb_labeler.tick")
                            else:
                                logger.debug("GBLabeler: backoff active, skip tick for now.")
                except Exception as e:  # noqa: BLE001
                    _mark_error()
                    spam_guard.on_error(
                        key="gb_labeler.tick",
                        now_ms=now_ms,
                        exc=e,
                        logger=logger,
                        prefix="Error in gb_labeler.tick",
                        do_backoff_on_integrity=True,
                    )

                # ---------------- Collector + monitor ----------------
                _mark_stage("episode_collector.tick")
                try:
                    cur_signal_symbols = list(signal_symbols)
                    _timed("episode_collector.tick", collector.tick, now=now, symbols=cur_signal_symbols, state=state, api=api)  # type: ignore[union-attr]
                    spam_guard.on_success(key="episode_collector.tick")
                except Exception as e:  # noqa: BLE001
                    _mark_error()
                    spam_guard.on_error(
                        key="episode_collector.tick",
                        now_ms=now_ms,
                        exc=e,
                        logger=logger,
                        prefix="Error in episode_collector.tick",
                        do_backoff_on_integrity=False,
                    )

                _mark_stage("gb_monitor.tick")
                try:
                    if gb_monitor is not None:
                        _timed("gb_monitor.tick", _call_compat, gb_monitor, "tick", now=now, now_ms=now_ms, state=state, api=api)
                        spam_guard.on_success(key="gb_monitor.tick")
                except Exception as e:  # noqa: BLE001
                    _mark_error()
                    spam_guard.on_error(
                        key="gb_monitor.tick",
                        now_ms=now_ms,
                        exc=e,
                        logger=logger,
                        prefix="Error in gb_monitor.tick",
                        do_backoff_on_integrity=False,
                    )

                # ---------------- optional: GB trading maintenance tick (TTL closures etc.) ----------------
                _mark_stage("gb_trading.maintenance_tick")
                try:
                    if gb_trading_enabled and gb_router is not None:
                        for mname in ("trading_tick", "tick_trading", "maybe_close_expired_tickets", "tick_tickets"):
                            if hasattr(gb_router, mname):
                                _timed(
                                    f"gb_router.{mname}",
                                    _call_compat,
                                    gb_router,
                                    mname,
                                    now=now,
                                    now_ms=now_ms,
                                    state=state,
                                    api=api,
                                )
                                break
                except Exception as e:  # noqa: BLE001
                    _mark_error()
                    logger.debug("GB trading maintenance tick failed (non-fatal): %s", e)

                # ---------------- reload predictor after training finished ----------------
                _mark_stage("gb_predictor.reload_if_finished")
                try:
                    state_s = str(train_info.get("state") or "")
                    okv = train_info.get("ok")
                    finished_at_ms = int(train_info.get("finished_at_ms") or 0)
                    model_version = train_info.get("model_version")

                    finished = state_s == "finished" or state_s in ("finished_ok", "finished_fail")
                    finished_ok = finished and (okv is True or state_s == "finished_ok")
                    finished_fail = finished and (okv is False or state_s == "finished_fail")

                    new_finished_event = False
                    if finished:
                        if finished_at_ms > 0:
                            new_finished_event = finished_at_ms != last_gb_reload_finished_at_ms
                        elif state_s != last_gb_poll_state:
                            new_finished_event = True

                    if finished_ok and new_finished_event and gb_predictor is not None and hasattr(gb_predictor, "reload_models"):
                        _timed("gb_predictor.reload_models", _call_compat, gb_predictor, "reload_models", prefer_finished_status_version=True)
                        last_gb_reload_finished_at_ms = finished_at_ms or _utc_now_ms()
                        if model_version:
                            last_gb_reload_model_version = str(model_version)

                        last_gb_reload_model_version = _get_gb_model_version(gb_predictor, fallback=last_gb_reload_model_version)

                        ts = _gb_touch_status(settings, gb_predictor)
                        logger.info(
                            "GBPpredictor: models reloaded after async training (finished_ok). model_version=%s touch_loaded=%s touch_horizons=%s",
                            last_gb_reload_model_version or "na",
                            ts.get("loaded"),
                            ts.get("touch_horizons"),
                        )

                    if finished_fail and new_finished_event:
                        err = train_info.get("error")
                        logger.error("GBTrainer: training finished_fail (bot continues). error=%s", (str(err)[:2000] if err else "na"))

                    last_gb_poll_state = state_s
                except Exception as e:  # noqa: BLE001
                    _mark_error()
                    spam_guard.on_error(
                        key="gb_predictor.reload_if_finished",
                        now_ms=now_ms,
                        exc=e,
                        logger=logger,
                        prefix="GBPpredictor: reload handling failed (non-fatal)",
                        do_backoff_on_integrity=False,
                    )

                _mark_stage("labeling_diagnostics.maybe_log")
                try:
                    if label_diag is not None:
                        _timed("labeling_diagnostics.maybe_log", label_diag.maybe_log, now)
                except Exception as e:  # noqa: BLE001
                    _mark_error()
                    logger.warning("Error in labeling diagnostics: %s", e)

                # ---------------- Decision loop ----------------
                _mark_stage("decision_loop")
                cur_signal_symbols = list(signal_symbols)
                for symbol in cur_signal_symbols:
                    try:
                        sig = decision.maybe_emit_signal(symbol=symbol, state=state, now=now)  # type: ignore[union-attr]
                        if sig is None:
                            continue

                        try:
                            collector.on_signal(sig)  # type: ignore[union-attr]
                        except Exception as e:  # noqa: BLE001
                            _mark_error()
                            spam_guard.on_error(
                                key="collector.on_signal",
                                now_ms=now_ms,
                                exc=e,
                                logger=logger,
                                prefix="collector.on_signal failed",
                                do_backoff_on_integrity=False,
                            )

                        episode_key: Optional[str] = None
                        try:
                            if gradient_store is not None:
                                episode_key = _call_compat(gradient_store, "add_signal", sig)
                        except Exception as e:  # noqa: BLE001
                            _mark_error()
                            spam_guard.on_error(
                                key="gradient_store.add_signal",
                                now_ms=now_ms,
                                exc=e,
                                logger=logger,
                                prefix="gradient_store.add_signal failed",
                                do_backoff_on_integrity=True,
                            )

                        # ============================================================
                        #  GB chain (Step #3): payload ok? -> predictor rec? -> router send?
                        # ============================================================
                        try:
                            if gb_predictor is not None:
                                details = getattr(sig, "details", None) or {}
                                payload = details.get("episode_payload") if isinstance(details, dict) else None

                                model_ver_fallback = _get_gb_model_version(gb_predictor, fallback=last_gb_reload_model_version) or "na"

                                payload_ok = isinstance(payload, dict) and bool(payload)

                                if not payload_ok:
                                    if _gb_chain_can_log(now_ms):
                                        logger.info(
                                            "GB: predicted ok=false payload_ok=false model_ver=%s best_p=na best_h=na best_side=na why=no_payload",
                                            model_ver_fallback,
                                        )
                                else:
                                    gb_rec = _call_compat(
                                        gb_predictor,
                                        "predict",
                                        episode_payload=payload,
                                        timestamp_ms=now_ms,
                                        now=now,
                                        now_ms=now_ms,
                                    )

                                    # attach prediction into signal.details
                                    try:
                                        if isinstance(details, dict):
                                            details["gb"] = gb_rec
                                            if episode_key:
                                                details["gb_episode_key"] = episode_key
                                            sig.details = details  # type: ignore[attr-defined]
                                    except Exception:
                                        pass

                                    rec_ok = bool(getattr(gb_rec, "ok", False)) if gb_rec is not None else False

                                    rec_ver = str(getattr(gb_rec, "model_version", "") or "").strip() if gb_rec is not None else ""
                                    if not rec_ver:
                                        rec_ver = model_ver_fallback

                                    best_p, best_h, best_side = _extract_best_triplet(gb_rec)
                                    bp_txt = "na" if best_p is None else f"{float(best_p):.4f}"
                                    bh_txt = "na" if best_h is None else str(int(best_h))
                                    bs_txt = "na" if not best_side else str(best_side)

                                    why_val = None
                                    if not rec_ok:
                                        for nm in ("reason_summary", "why", "reason", "details"):
                                            try:
                                                why_val = getattr(gb_rec, nm, None)
                                                if why_val is not None:
                                                    break
                                            except Exception:
                                                continue
                                    why_txt = _stringify_why(why_val) if not rec_ok else ""

                                    if _gb_chain_can_log(now_ms):
                                        if rec_ok:
                                            logger.info(
                                                "GB: predicted ok=true payload_ok=true model_ver=%s best_p=%s best_h=%s best_side=%s",
                                                rec_ver,
                                                bp_txt,
                                                bh_txt,
                                                bs_txt,
                                            )
                                        else:
                                            logger.info(
                                                "GB: predicted ok=false payload_ok=true model_ver=%s best_p=%s best_h=%s best_side=%s why=%s",
                                                rec_ver,
                                                bp_txt,
                                                bh_txt,
                                                bs_txt,
                                                why_txt or "na",
                                            )

                                    # telemetry router (existing)
                                    if gb_router is not None:
                                        try:
                                            rr = _call_compat(
                                                gb_router,
                                                "route_and_send",
                                                rec=gb_rec,
                                                recommendation=gb_rec,
                                                episode_key=episode_key,
                                                raw_payload=payload,
                                                gb_output=gb_output,
                                                monitor=gb_monitor,
                                                now=now,
                                                now_ms=now_ms,
                                            )
                                            nrr = _norm_route_result_full(rr)
                                            sent = bool(nrr.get("sent"))
                                            reason = str(nrr.get("reason") or "na")
                                            channel = nrr.get("channel")
                                            _bump_gb_router(sent)

                                            if _gb_chain_can_log(now_ms):
                                                logger.info(
                                                    "GB: routed sent=%s reason=%s channel=%s",
                                                    bool(sent),
                                                    reason,
                                                    (str(channel) if channel else "na"),
                                                )
                                        except Exception as e:  # noqa: BLE001
                                            _mark_error()
                                            _bump_gb_router(False)
                                            if _gb_chain_can_log(now_ms):
                                                logger.info("GB: routed sent=false reason=exception channel=na")
                                            logger.exception("GB: route_and_send exception: %s", e)

                                    # trading router (new; fully optional / backward-compatible)
                                    if gb_trading_enabled and gb_router is not None and rec_ok:
                                        try:
                                            if hasattr(gb_router, "route_trading_and_send"):
                                                tr = _call_compat(
                                                    gb_router,
                                                    "route_trading_and_send",
                                                    rec=gb_rec,
                                                    recommendation=gb_rec,
                                                    episode_key=episode_key,
                                                    raw_payload=payload,
                                                    episode_payload=payload,
                                                    signal=sig,
                                                    sig=sig,
                                                    trading_output=trading_output,
                                                    output=trading_output,
                                                    now=now,
                                                    now_ms=now_ms,
                                                    state=state,
                                                    api=api,
                                                    monitor=gb_monitor,
                                                    gb_monitor=gb_monitor,
                                                    predictor=gb_predictor,
                                                )
                                                ntr = _norm_trading_result(tr)
                                                tsent = bool(ntr.get("sent"))
                                                action = str(ntr.get("action") or "na")
                                                ticket_id = ntr.get("ticket_id")
                                                reason = str(ntr.get("reason") or "na")
                                                _bump_gb_trading(tsent)

                                                if _gb_chain_can_log(now_ms):
                                                    logger.info(
                                                        "GB_TRADING: sent=%s action=%s ticket_id=%s reason=%s",
                                                        bool(tsent),
                                                        action,
                                                        (str(ticket_id) if ticket_id else "na"),
                                                        reason,
                                                    )
                                            else:
                                                _bump_gb_trading(False)
                                        except Exception as e:  # noqa: BLE001
                                            _mark_error()
                                            _bump_gb_trading(False)
                                            logger.debug("GB_TRADING: route_trading_and_send failed (non-fatal): %s", e)
                        except Exception as e:  # noqa: BLE001
                            _mark_error()
                            spam_guard.on_error(
                                key="gb_predict_route",
                                now_ms=now_ms,
                                exc=e,
                                logger=logger,
                                prefix="GB predict/route failed",
                                do_backoff_on_integrity=False,
                            )

                        try:
                            outputs.publish(sig)  # type: ignore[union-attr]
                            _mark_signal_sent()
                        except Exception as e:  # noqa: BLE001
                            _mark_error()
                            spam_guard.on_error(
                                key="outputs.publish",
                                now_ms=now_ms,
                                exc=e,
                                logger=logger,
                                prefix="outputs.publish failed",
                                do_backoff_on_integrity=False,
                            )

                    except Exception as e:  # noqa: BLE001
                        _mark_error()
                        spam_guard.on_error(
                            key=f"decision.maybe_emit_signal:{symbol}",
                            now_ms=now_ms,
                            exc=e,
                            logger=logger,
                            prefix=f"Error in decision.maybe_emit_signal for {symbol}",
                            do_backoff_on_integrity=False,
                        )

            except KeyboardInterrupt:
                logger.info("KeyboardInterrupt  shutting down loop...")
                break
            except Exception as e:  # noqa: BLE001
                _mark_error()
                spam_guard.on_error(
                    key="main.loop.unhandled",
                    now_ms=now_ms,
                    exc=e,
                    logger=logger,
                    prefix="UNHANDLED loop error (will continue)",
                    level=logging.ERROR,
                    do_backoff_on_integrity=False,
                )

            _mark_loop_end()

            ws_ages = _update_shared_ws_ages(now)

            if wd_ws_reset.is_set() and api is not None:
                try:
                    with st_lock:
                        reason = str(st.get("ws_reset_reason") or "")[:900]
                    cat = _guess_reset_category_from_reason(reason, settings) or settings.bybit.category_perp
                    logger.warning("WS RESET (watchdog): category=%s reason=%s", cat, reason)
                    _maybe_do_ws_reset(reason=reason or "watchdog:ws_reset", category=cat)
                finally:
                    wd_ws_reset.clear()
                    with st_lock:
                        st["ws_reset_reason"] = ""
                        st["ws_reset_requested_ms"] = 0

            now2_ms = _utc_now_ms()
            if (now2_ms - last_heartbeat_ms) >= heartbeat_every_ms:
                with st_lock:
                    loops = int(st.get("loop_count") or 0)
                    signals = int(st.get("signals_sent") or 0)
                    last_sig = int(st.get("last_signal_ms") or 0)
                    last_err = int(st.get("last_error_ms") or 0)
                    last_end = int(st.get("last_loop_end_ms") or 0)
                    last_stage = str(st.get("last_stage") or "")
                    last_stage_ms = int(st.get("last_stage_ms") or 0)
                    ws_any_age_s = float(st.get("ws_any_age_s") or -1.0)
                    ws_min_age_s = float(st.get("ws_min_age_s") or -1.0)
                    gb_rs = int(st.get("gb_router_sent") or 0)
                    gb_rd = int(st.get("gb_router_drop") or 0)
                    gbt_rs = int(st.get("gb_trading_sent") or 0)
                    gbt_rd = int(st.get("gb_trading_drop") or 0)

                sig_age = (now2_ms - last_sig) / 1000.0 if last_sig else -1.0
                err_age = (now2_ms - last_err) / 1000.0 if last_err else -1.0
                loop_age = (now2_ms - last_end) / 1000.0 if last_end else -1.0
                stage_age = (now2_ms - last_stage_ms) / 1000.0 if last_stage_ms else -1.0
                loop_dt = (now2_ms - loop_t0) / 1000.0

                ws_stats = {}
                ws_sup = {}
                try:
                    if api is not None and hasattr(api, "get_ws_lifecycle_stats"):
                        ws_stats = api.get_ws_lifecycle_stats()  # type: ignore[assignment]
                except Exception:
                    ws_stats = {}

                try:
                    if api is not None and hasattr(api, "get_ws_supervisor_stats"):
                        ws_sup = api.get_ws_supervisor_stats()  # type: ignore[assignment]
                except Exception:
                    ws_sup = {}

                # Monitor status (optional)
                gbm_ok = gbm_fail = None
                gbm_last_exc = None
                gbm_last_exc_age_s = None
                try:
                    if gb_monitor is not None and hasattr(gb_monitor, "get_status"):
                        stt = _call_compat(gb_monitor, "get_status", now_ms=now2_ms, recent_window_minutes=60)
                        if isinstance(stt, dict):
                            diag = stt.get("labeler_diag") if isinstance(stt.get("labeler_diag"), dict) else {}
                            if isinstance(diag, dict):
                                gbm_ok = diag.get("outcomes_insert_ok")
                                gbm_fail = diag.get("outcomes_insert_fail")
                                gbm_last_exc = diag.get("outcomes_last_exception")
                                at_ms = diag.get("outcomes_last_exception_at_ms")
                                if isinstance(at_ms, (int, float)) and int(at_ms) > 0:
                                    gbm_last_exc_age_s = max(0.0, (now2_ms - int(at_ms)) / 1000.0)
                except Exception:
                    pass

                ts = _gb_touch_status(settings, gb_predictor)

                last_exc_short = None
                try:
                    if gbm_last_exc:
                        last_exc_short = str(gbm_last_exc).replace("\n", " ")[:220]
                except Exception:
                    last_exc_short = None

                gb_model_ver = _get_gb_model_version(gb_predictor, fallback=last_gb_reload_model_version) or "na"

                # best-effort: if router maintains counters, prefer them
                try:
                    if gb_router is not None and hasattr(gb_router, "sent_count"):
                        gb_rs = int(getattr(gb_router, "sent_count") or gb_rs)
                    if gb_router is not None and hasattr(gb_router, "drop_count"):
                        gb_rd = int(getattr(gb_router, "drop_count") or gb_rd)
                    if gb_router is not None and hasattr(gb_router, "trading_sent_count"):
                        gbt_rs = int(getattr(gb_router, "trading_sent_count") or gbt_rs)
                    if gb_router is not None and hasattr(gb_router, "trading_drop_count"):
                        gbt_rd = int(getattr(gb_router, "trading_drop_count") or gbt_rd)
                except Exception:
                    pass

                logger.info(
                    "HEARTBEAT: alive loops=%s signals=%s loop_dt=%.2fs last_signal_age=%.0fs last_error_age=%.0fs "
                    "last_stage=%s stage_age=%.0fs loop_age=%.0fs "
                    "ws_age(trades/orderbook/liq)=%.0fs/%.0fs/%.0fs ws_any(max)=%.0fs ws_min(min)=%.0fs "
                    "ws_resets=%s ws_subs=%s ws_since_reset=%s ws_blocked=%s ws_in_window=%s "
                    "gb_train_state=%s gb_model_ver=%s gb_router_sent=%s gb_router_drop=%s "
                    "gb_trading_enabled=%s gb_trading_sent=%s gb_trading_drop=%s "
                    "gb_touch_loaded=%s gb_touch_h=%s "
                    "outcomes_ok=%s outcomes_fail=%s outcomes_last_exc_age=%.0fs outcomes_last_exc=%s "
                    "universe=%s signals_universe=%s",
                    loops,
                    signals,
                    loop_dt,
                    sig_age if sig_age >= 0 else -1.0,
                    err_age if err_age >= 0 else -1.0,
                    last_stage or "na",
                    stage_age if stage_age >= 0 else -1.0,
                    loop_age if loop_age >= 0 else -1.0,
                    ws_ages.get("trades_age_s", -1.0),
                    ws_ages.get("orderbook_age_s", -1.0),
                    ws_ages.get("liquidations_age_s", -1.0),
                    ws_any_age_s if ws_any_age_s >= 0 else -1.0,
                    ws_min_age_s if ws_min_age_s >= 0 else -1.0,
                    ws_stats.get("ws_reset_count", "na") if isinstance(ws_stats, dict) else "na",
                    ws_stats.get("ws_subscriptions", "na") if isinstance(ws_stats, dict) else "na",
                    ws_stats.get("ws_seconds_since_reset", "na") if isinstance(ws_stats, dict) else "na",
                    ws_sup.get("ws_reset_blocked_total", "na") if isinstance(ws_sup, dict) else "na",
                    ws_sup.get("ws_resets_in_window", "na") if isinstance(ws_sup, dict) else "na",
                    str(train_info.get("state") or "na"),
                    gb_model_ver,
                    gb_rs,
                    gb_rd,
                    bool(gb_trading_enabled),
                    gbt_rs,
                    gbt_rd,
                    ts.get("loaded"),
                    ts.get("touch_horizons"),
                    gbm_ok if gbm_ok is not None else "na",
                    gbm_fail if gbm_fail is not None else "na",
                    gbm_last_exc_age_s if isinstance(gbm_last_exc_age_s, (int, float)) else -1.0,
                    last_exc_short or "na",
                    len(configured_symbols),
                    len(signal_symbols),
                )
                last_heartbeat_ms = now2_ms

            elapsed_s = (_utc_now_ms() - loop_t0) / 1000.0
            time.sleep(max(0.1, poll_interval - elapsed_s))

    finally:
        try:
            wd_stop.set()
        except Exception:
            pass

        try:
            if outputs is not None:
                outputs.close()
        except Exception as e:  # noqa: BLE001
            logger.warning("Error closing outputs: %s", e)

        for obj, name in (
            (gb_router, "gb_router"),
            (gb_predictor, "gb_predictor"),
            (gb_trainer, "gb_trainer"),
            (gb_labeler, "gb_labeler"),
            (gb_monitor, "gb_monitor"),
        ):
            try:
                if obj is not None and hasattr(obj, "close") and callable(getattr(obj, "close")):
                    obj.close()
            except Exception as e:  # noqa: BLE001
                logger.warning("Error closing %s: %s", name, e)

        try:
            if gradient_store is not None:
                gradient_store.close()
        except Exception as e:  # noqa: BLE001
            logger.warning("Error closing GradientStore: %s", e)

        try:
            if episode_store is not None:
                episode_store.close()
        except Exception as e:  # noqa: BLE001
            logger.warning("Error closing EpisodeStore: %s", e)

        try:
            if api is not None:
                api.close()
        except Exception as e:  # noqa: BLE001
            logger.warning("Error closing Bybit API: %s", e)

    if wd_restart.is_set() and not _shutdown_flag:
        logger.error("Main loop exit due to watchdog restart request.")
        return "restart"

    return "exit"


# ============================================================
#  Entrypoint
# ============================================================


def main() -> None:
    settings: Settings = load_settings()

    setup_logging(settings)
    logger = logging.getLogger("bot.main")

    install_signal_handlers()

    while not _shutdown_flag:
        try:
            res = _run_bot_once(settings, logger)
            if res == "restart" and not _shutdown_flag:
                time.sleep(1.0)
                continue
            break
        except KeyboardInterrupt:
            logger.info("KeyboardInterrupt  shutting down...")
            break
        except Exception as e:  # noqa: BLE001
            logger.exception("FATAL in main supervisor loop: %s", e)
            if _shutdown_flag:
                break
            time.sleep(2.0)
            continue

    logger.info("Bot stopped.")


if __name__ == "__main__":
    main()