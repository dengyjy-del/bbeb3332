# src/bot/gb/router.py
from __future__ import annotations

import json
import logging
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from .monitor import GBMonitor, GBTradeRecord

logger = logging.getLogger(__name__)

_TELEGRAM_MAX_LEN = 4096  # hard limit (safe-guard below)


def _get_attr(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        v = obj.get(name, default)
        return v if v is not None else default
    return getattr(obj, name, default)


def _get_nested(obj: Any, path: str, default: Any = None) -> Any:
    cur = obj
    for part in str(path).split("."):
        cur = _get_attr(cur, part, None)
        if cur is None:
            return default
    return cur


def _is_policy_store(obj: Any) -> bool:
    """
    Defensive type-check for GBPolicyStore-like objects.
    We only rely on behavior (duck-typing), not class identity.
    """
    if obj is None:
        return False
    for m in ("insert_candidate", "get_active_ticket", "upsert_ticket"):
        fn = getattr(obj, m, None)
        if fn is None or not callable(fn):
            return False
    return True


def _engine_store_is_valid(engine: Any) -> bool:
    """
    TicketEngine stores reference to store in self._store in current project.
    If engine shape differs, we fall back to a weak check (cannot guarantee).
    """
    if engine is None:
        return False
    st = getattr(engine, "_store", None)
    if st is None:
        return False
    return _is_policy_store(st)


def _safe_json_loads(v: Any) -> Any:
    if v is None:
        return None
    if isinstance(v, (dict, list)):
        return v
    try:
        s = str(v)
    except Exception:
        return None
    s = s.strip()
    if not s:
        return None
    try:
        return json.loads(s)
    except Exception:
        return None


def _ts_to_seconds(ts: Any) -> Optional[float]:
    """
    Accepts seconds or milliseconds timestamps and normalizes to seconds.
    """
    if ts is None:
        return None
    try:
        x = float(ts)
    except Exception:
        return None
    if x != x:
        return None
    # heuristic: ms timestamps are usually > 1e12
    if x > 1e12:
        x = x / 1000.0
    return float(x)


@dataclass
class GBRouteResult:
    """
    Unified contract required by plan:

      {
        "sent": bool,
        "reason": "below_threshold|no_rec|no_model|bad_payload|exception|sent",
        "channel": "gb60|gb70|gb90|None",
        "p": float|None,
        "thr": float|None
      }

    Backward compatibility:
      - 'level' kept as alias of channel (older call sites)
      - 'threshold' kept as alias of thr (older call sites)
      - 'metric' kept for observability
    """

    sent: bool
    channel: Optional[str]  # "gb60" | "gb70" | "gb90"
    reason: str

    p: Optional[float] = None
    thr: Optional[float] = None

    # backward compat aliases (some call sites might read these)
    level: Optional[str] = None
    threshold: Optional[float] = None

    metric: Optional[str] = None
    details: Optional[str] = None  # extra context (e.g. predictor why)


@dataclass
class GBTradingRouteResult:
    """
    Trading contour result (policy-layer).

    Stable fields for logs/QA:
      - enabled: whether gb_trading is enabled
      - action: IGNORE|OPEN|UPDATE|FLIP|CLOSE|ERROR|DISABLED
      - sent: whether a Telegram message was sent to trading output
      - ticket_id: resolved ticket id if any
      - symbol: symbol if available
      - reason/details: free-form but consistent
    """

    enabled: bool
    action: str
    sent: bool

    ticket_id: Optional[str] = None
    symbol: Optional[str] = None

    reason: str = "na"
    details: Optional[str] = None


class GBRouter:
    """
    Routes GB recommendations into 3 separate Telegram destinations (gb60/gb70/gb90).

    Additionally supports an OPTIONAL trading contour (gb_trading) driven by policy-layer:
      - route_trading_and_send(...) will:
          1) log shadow candidates (inside TicketEngine/Store)
          2) maintain 1 active ticket per symbol
          3) emit OPEN/UPDATE/FLIP/CLOSE messages into separate trading output

    Variant A (recommended): GBRouter.trading_tick(...)
      - runs periodic ticket maintenance (TTL/TP/SL close) even when no new recommendations arrive
      - runs periodic PolicyTrainer (train_policy_if_needed) on a timer

    Important:
      - route_and_send() behavior is preserved (telemetry channels, stateless).
      - trading contour is a separate method and is disabled by default.
    """

    _ALLOWED_ROUTE_METRICS = {"p_win", "p_win_cond"}

    def __init__(
        self,
        settings: Any,
        *,
        monitor: GBMonitor,
        gb_output: Any,
        trading_output: Any = None,
    ) -> None:
        self._settings = settings
        self._monitor = monitor
        self._out = gb_output
        self._trading_out = trading_output  # optional

        gb = getattr(settings, "gb", None)
        gb_router = getattr(gb, "router", None) if gb is not None else None

        # thresholds (prefer gb.router.*, fallback to gb.*)
        self._t60 = float(
            getattr(gb_router, "threshold_p60", getattr(gb, "threshold_p60", 0.60)) if gb is not None else 0.60
        )
        self._t70 = float(
            getattr(gb_router, "threshold_p70", getattr(gb, "threshold_p70", 0.70)) if gb is not None else 0.70
        )
        self._t90 = float(
            getattr(gb_router, "threshold_p90", getattr(gb, "threshold_p90", 0.90)) if gb is not None else 0.90
        )

        # route metric (prefer gb.router.route_metric, fallback to gb.route_metric)
        rm_raw = None
        if gb_router is not None:
            rm_raw = getattr(gb_router, "route_metric", None)
        if rm_raw is None and gb is not None:
            rm_raw = getattr(gb, "route_metric", None)

        rm = str(rm_raw or "p_win").strip().lower()
        self._route_metric = rm if rm in self._ALLOWED_ROUTE_METRICS else "p_win"

        # formatting toggles
        self._include_top_factors = bool(getattr(gb, "include_top_factors_in_msg", True) if gb else True)
        self._include_model_version = bool(getattr(gb, "include_model_version_in_msg", True) if gb else True)
        self._include_two_stage_probs = bool(getattr(gb, "include_two_stage_probs_in_msg", True) if gb else True)

        # feature transparency toggles (optional; default ON)
        self._include_feature_stats = bool(getattr(gb, "include_feature_stats_in_msg", True) if gb else True)
        self._max_feature_names_in_msg = int(getattr(gb, "max_feature_names_in_msg", 30) if gb else 30)

        # optional fanout: send to all passing levels or only the highest
        self._fanout = bool(getattr(gb, "route_fanout", False) if gb else False)

        # unified decision log cadence (avoid spam if loop is hot)
        self._log_every_seconds = float(getattr(gb, "router_log_every_seconds", 0.0) if gb else 0.0)  # 0 => always
        self._last_decision_log_ms = 0

        # --- trading contour config (optional; default disabled) ---
        self._trading_enabled = bool(
            _get_nested(settings, "gb_trading.enabled", None)
            if _get_nested(settings, "gb_trading.enabled", None) is not None
            else _get_nested(settings, "gb.trading.enabled", False)
        )

        # separate log cadence for trading decisions
        tr_log_every = _get_nested(settings, "gb_trading.router_log_every_seconds", None)
        if tr_log_every is None:
            tr_log_every = _get_nested(settings, "gb.trading.router_log_every_seconds", None)
        self._trading_log_every_seconds = float(tr_log_every or 0.0)
        self._last_trading_log_ms = 0

        # maintenance + training tick knobs (Variant A)
        mt = _get_nested(settings, "gb_trading.maintenance_tick_seconds", None)
        if mt is None:
            mt = _get_nested(settings, "gb.trading.maintenance_tick_seconds", None)
        self._maintenance_tick_seconds = float(mt or 30.0)

        tt = _get_nested(settings, "gb_trading.training_controller.tick_seconds", None)
        if tt is None:
            tt = _get_nested(settings, "gb.trading.training_controller.tick_seconds", None)
        self._training_tick_seconds = float(tt or 60.0)

        # optional: only use cached payload if fresh enough (avoid stale TP/SL closes)
        mp = _get_nested(settings, "gb_trading.maintenance_payload_max_age_seconds", None)
        if mp is None:
            mp = _get_nested(settings, "gb.trading.maintenance_payload_max_age_seconds", None)
        self._maintenance_payload_max_age_seconds = float(mp or 120.0)

        self._last_maintenance_ts = 0.0
        self._last_training_ts = 0.0

        # lazy policy holders
        self._policy_store: Any = None
        self._ticket_engine: Any = None

        # counters for heartbeat
        self.sent_count = 0
        self.drop_count = 0

        self.trading_sent_count = 0
        self.trading_drop_count = 0

        self._sanitize_thresholds()

        logger.info(
            "GBRouter: route_metric=%s thresholds: p60=%.4f p70=%.4f p90=%.4f fanout=%s trading_enabled=%s "
            "maintenance_tick=%.1fs training_tick=%.1fs",
            self._route_metric,
            self._t60,
            self._t70,
            self._t90,
            self._fanout,
            bool(self._trading_enabled),
            float(self._maintenance_tick_seconds),
            float(self._training_tick_seconds),
        )

    # ============================================================
    # Variant A: unified trading tick (maintenance + training)
    # ============================================================

    def trading_tick(
        self,
        now_ts: Optional[float] = None,
        *,
        market_state: Any = None,
        episode_payload_cache: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """
        Variant A (recommended): single periodic tick for gb_trading contour.

        Responsibilities:
          1) Maintenance tick (every gb_trading.maintenance_tick_seconds):
             - iterate ACTIVE tickets from sqlite
             - call TicketEngine._maybe_close_ticket(ticket, payload, now_ts)
             - if CLOSE decision publishes message -> send to trading output

          2) Training tick (every gb_trading.training_controller.tick_seconds):
             - call train_policy_if_needed(store, settings)

        Notes:
          - Designed to be safe: all failures are caught and logged; returns status dict.
          - Accepts flexible call sites (market_state / episode_payload_cache / kwargs payload aliases).
        """
        if now_ts is None:
            now_ts = float(time.time())
        else:
            try:
                now_ts = float(now_ts)
            except Exception:
                now_ts = float(time.time())

        # allow alias kwargs
        if episode_payload_cache is None:
            episode_payload_cache = (
                kwargs.get("payload_cache")
                or kwargs.get("episode_cache")
                or kwargs.get("episode_payloads")
                or kwargs.get("payload_by_symbol")
                or None
            )
        if market_state is None:
            market_state = kwargs.get("state") or kwargs.get("ms") or None

        out: Dict[str, Any] = {
            "ok": True,
            "now_ts": float(now_ts),
            "maintenance": {"ran": False},
            "training": {"ran": False},
        }

        if not self._trading_enabled:
            out["ok"] = False
            out["reason"] = "gb_trading_disabled"
            return out

        # ---- maintenance tick ----
        try:
            mt_s = float(self._maintenance_tick_seconds)
        except Exception:
            mt_s = 30.0

        if mt_s > 0 and (float(now_ts) - float(self._last_maintenance_ts)) >= mt_s:
            try:
                maint_res = self._maintenance_close_tickets(
                    now_ts=float(now_ts),
                    market_state=market_state,
                    episode_payload_cache=episode_payload_cache if isinstance(episode_payload_cache, dict) else None,
                )
                out["maintenance"] = {"ran": True, **maint_res}
            except Exception as e:  # noqa: BLE001
                logger.exception("GBRouter.trading_tick: maintenance failed: %s", e)
                out["maintenance"] = {"ran": True, "ok": False, "error": f"{type(e).__name__}:{e}"}
            finally:
                self._last_maintenance_ts = float(now_ts)

        # ---- training tick ----
        try:
            tc_enabled = _get_nested(self._settings, "gb_trading.training_controller.enabled", None)
            if tc_enabled is None:
                tc_enabled = _get_nested(self._settings, "gb.trading.training_controller.enabled", None)
            tc_enabled = True if tc_enabled is None else bool(tc_enabled)

            policy_train_enabled = _get_nested(self._settings, "gb_trading.policy.train_enabled", None)
            if policy_train_enabled is None:
                policy_train_enabled = _get_nested(self._settings, "gb.trading.policy.train_enabled", None)
            policy_train_enabled = True if policy_train_enabled is None else bool(policy_train_enabled)

            tt_s = float(self._training_tick_seconds)
        except Exception:
            tc_enabled = True
            policy_train_enabled = True
            tt_s = 60.0

        if tc_enabled and policy_train_enabled and tt_s > 0 and (float(now_ts) - float(self._last_training_ts)) >= tt_s:
            try:
                tr_res = self._training_tick(now_ts=float(now_ts))
                out["training"] = {"ran": True, **tr_res}
            except Exception as e:  # noqa: BLE001
                logger.exception("GBRouter.trading_tick: training failed: %s", e)
                out["training"] = {"ran": True, "ok": False, "error": f"{type(e).__name__}:{e}"}
            finally:
                self._last_training_ts = float(now_ts)

        return out

    def _training_tick(self, *, now_ts: float) -> Dict[str, Any]:
        store = self._lazy_init_policy_store()
        # Lazy import to avoid import cycles and unnecessary startup cost
        from .policy.policy_trainer import train_policy_if_needed  # type: ignore

        res = train_policy_if_needed(store=store, settings=self._settings, force=False)
        # normalize
        trained = bool(_get_attr(res, "get", None) and res.get("trained")) if isinstance(res, dict) else bool(
            _get_attr(res, "trained", False)
        )
        reason = res.get("reason") if isinstance(res, dict) else _get_attr(res, "reason", "na")
        return {
            "ok": True,
            "trained": bool(trained),
            "reason": str(reason or "na"),
            "result": res,
            "now_ts": float(now_ts),
        }

    def _maintenance_close_tickets(
        self,
        *,
        now_ts: float,
        market_state: Any,
        episode_payload_cache: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Close tickets on TTL and (optionally) TP/SL using TicketEngine._maybe_close_ticket,
        by iterating ACTIVE tickets directly from SQLite.

        Why SQLite scan:
          - TicketEngine currently only closes during evaluate(rec), so without new recs TTL never triggers.
          - Store does not expose list_active_tickets() in public API (we keep router self-sufficient).
        """
        store = self._lazy_init_policy_store()
        engine = self._lazy_init_ticket_engine()

        # Fetch active tickets (read-only connection; WAL makes this safe)
        tickets = self._list_active_tickets_from_db(db_path=getattr(store, "db_path", None) or self._get_policy_db_path())
        if not tickets:
            logger.debug("_maintenance_close_tickets: no active tickets found")
            return {"ok": True, "active": 0, "closed": 0, "sent": 0, "dropped": 0}

        logger.info(
            "_maintenance_close_tickets: checking %d active tickets, market_state=%s, cache_keys=%s",
            len(tickets),
            type(market_state).__name__ if market_state is not None else "None",
            list(episode_payload_cache.keys())[:5] if isinstance(episode_payload_cache, dict) else "None",
        )

        closed = 0
        sent = 0
        dropped = 0
        payload_found = 0
        payload_missing = 0

        for t in tickets:
            sym = str(_get_attr(t, "symbol", "") or "").upper()
            payload = self._lookup_payload_for_symbol(
                symbol=sym,
                now_ts=float(now_ts),
                market_state=market_state,
                episode_payload_cache=episode_payload_cache,
            )

            if payload is not None:
                payload_found += 1
                # Log price found
                price = None
                for pk in ("mark_price", "last_price", "price"):
                    if isinstance(payload, dict):
                        price = payload.get(pk)
                    else:
                        price = getattr(payload, pk, None)
                    if price is not None:
                        break
                logger.debug(
                    "_maintenance_close_tickets: payload FOUND for symbol=%s price=%s source=%s",
                    sym,
                    price,
                    payload.get("_source", "unknown") if isinstance(payload, dict) else "unknown",
                )
            else:
                payload_missing += 1
                logger.debug("_maintenance_close_tickets: payload MISSING for symbol=%s", sym)

            # Only close TP/SL if payload is fresh; TTL close can proceed with None payload.
            if payload is not None and not self._payload_is_fresh(payload, now_ts=float(now_ts)):
                logger.debug("_maintenance_close_tickets: payload STALE for symbol=%s, setting to None", sym)
                payload = None

            try:
                # TicketEngine internal method (exists in your current codebase)
                fn = getattr(engine, "_maybe_close_ticket", None)
                if fn is None or not callable(fn):
                    raise RuntimeError("TicketEngine has no _maybe_close_ticket(ticket, episode_payload, now_ts)")

                decision = fn(ticket=t, episode_payload=payload, now_ts=float(now_ts))
            except Exception as e:  # noqa: BLE001
                logger.warning(
                    "GBRouter.maintenance: _maybe_close_ticket failed symbol=%s ticket_id=%s err=%s",
                    sym or "na",
                    str(_get_attr(t, "ticket_id", None) or "na"),
                    e,
                )
                continue

            action_raw = self._decision_get(decision, "action", default="IGNORE")
            try:
                action_raw = getattr(action_raw, "value", action_raw)
            except Exception:
                pass
            action = str(action_raw or "IGNORE").upper()

            if action != "CLOSE":
                continue

            closed += 1

            # Send message if engine decided so
            should_send = bool(self._decision_get(decision, "send", default=False) or self._decision_get(decision, "should_send", default=False))
            text = None
            for k in ("text", "message_text", "message", "msg"):
                v = self._decision_get(decision, k, default=None)
                if v:
                    text = str(v)
                    break

            if should_send and text:
                if self._trading_out is None:
                    dropped += 1
                    continue
                try:
                    self._send_trading_text(text=text)
                    sent += 1
                    self.trading_sent_count += 1
                except Exception as se:  # noqa: BLE001
                    logger.warning(
                        "GBRouter.maintenance: send CLOSE failed symbol=%s ticket_id=%s err=%s",
                        sym or "na",
                        str(self._decision_get(decision, "ticket_id", default=None) or "na"),
                        se,
                    )
                    dropped += 1
            else:
                # no message to send (or not requested)
                dropped += 1

        logger.info(
            "_maintenance_close_tickets: DONE active=%d closed=%d sent=%d payload_found=%d payload_missing=%d",
            len(tickets),
            closed,
            sent,
            payload_found,
            payload_missing,
        )

        return {"ok": True, "active": len(tickets), "closed": closed, "sent": sent, "dropped": dropped, "payload_found": payload_found, "payload_missing": payload_missing}

    def _payload_is_fresh(self, payload: Any, *, now_ts: float) -> bool:
        """
        Determine whether payload is fresh enough to use for TP/SL closes.
        TTL closes are allowed even without payload.
        """
        max_age = float(self._maintenance_payload_max_age_seconds)
        if max_age <= 0:
            return True

        ts = None
        if isinstance(payload, dict):
            ts = payload.get("ts")
            if ts is None:
                ts = payload.get("timestamp_s")
            if ts is None:
                ts = payload.get("timestamp_ms")
            if ts is None:
                ts = payload.get("timestamp")
            if ts is None:
                ts = payload.get("now_ts")
        else:
            for k in ("ts", "timestamp_s", "timestamp_ms", "timestamp", "now_ts"):
                v = getattr(payload, k, None)
                if v is not None:
                    ts = v
                    break

        tsv = _ts_to_seconds(ts)
        if tsv is None:
            # unknown timestamp -> treat as stale for TP/SL closes
            return False

        age = float(now_ts) - float(tsv)
        if age != age:
            return False
        return age <= max_age

    def _lookup_payload_for_symbol(
        self,
        *,
        symbol: str,
        now_ts: float,
        market_state: Any,
        episode_payload_cache: Optional[Dict[str, Any]],
    ) -> Optional[Any]:
        sym = str(symbol or "").upper()
        if not sym:
            return None

        # 1) explicit cache mapping
        if isinstance(episode_payload_cache, dict):
            v = episode_payload_cache.get(sym)
            if v is None:
                # common variant: lowercase keys
                v = episode_payload_cache.get(sym.lower())
            if v is not None:
                logger.debug("_lookup_payload_for_symbol: found in episode_payload_cache symbol=%s", sym)
                return v

        # 2) market_state dict-like
        if isinstance(market_state, dict):
            for key in ("episode_payload_cache", "payload_cache", "payload_by_symbol", "last_payload_by_symbol"):
                mp = market_state.get(key)
                if isinstance(mp, dict):
                    v = mp.get(sym) or mp.get(sym.lower())
                    if v is not None:
                        logger.debug("_lookup_payload_for_symbol: found in market_state[%s] symbol=%s", key, sym)
                        return v

        # 3) market_state object-like (best-effort) - existing methods
        if market_state is not None and not isinstance(market_state, dict):
            for meth in ("get_episode_payload", "get_payload", "get_latest_payload", "get_last_payload"):
                fn = getattr(market_state, meth, None)
                if fn is None or not callable(fn):
                    continue
                try:
                    v = fn(sym)
                    if v is not None:
                        logger.debug("_lookup_payload_for_symbol: found via %s symbol=%s", meth, sym)
                        return v
                except Exception:
                    continue

            for attr in ("episode_payload_cache", "payload_cache", "payload_by_symbol", "last_payload_by_symbol"):
                mp = getattr(market_state, attr, None)
                if isinstance(mp, dict):
                    v = mp.get(sym) or mp.get(sym.lower())
                    if v is not None:
                        logger.debug("_lookup_payload_for_symbol: found in market_state.%s symbol=%s", attr, sym)
                        return v

            # 4) CRITICAL FIX: Try to get price from MarketState.get_perp_ticker() or get_spot_ticker()
            # This is the PRIMARY source for current price in this project!
            perp_ticker = None
            for ticker_method in ("get_perp_ticker", "get_spot_ticker", "get_ticker"):
                fn = getattr(market_state, ticker_method, None)
                if fn is None or not callable(fn):
                    continue
                try:
                    perp_ticker = fn(sym)
                    if perp_ticker is not None:
                        break
                except Exception:
                    continue

            if perp_ticker is not None:
                # Extract price from ticker snapshot
                price = None
                for price_attr in ("last_price", "lastPrice", "mark_price", "markPrice", "price", "mid_price"):
                    p = getattr(perp_ticker, price_attr, None)
                    if p is None and isinstance(perp_ticker, dict):
                        p = perp_ticker.get(price_attr)
                    if p is not None:
                        try:
                            price = float(p)
                            if price > 0:
                                break
                        except (ValueError, TypeError):
                            continue
                        price = None

                if price is not None and price > 0:
                    # Build a minimal payload with the price
                    payload = {
                        "symbol": sym,
                        "mark_price": price,
                        "last_price": price,
                        "price": price,
                        "ts": now_ts,
                        "timestamp_s": now_ts,
                        "_source": "market_state_ticker",
                    }
                    logger.debug(
                        "_lookup_payload_for_symbol: built payload from ticker symbol=%s price=%.8g",
                        sym,
                        price,
                    )
                    return payload

        logger.debug("_lookup_payload_for_symbol: no payload found for symbol=%s", sym)
        return None

    def _list_active_tickets_from_db(self, db_path: Any) -> list[Dict[str, Any]]:
        """
        Read ACTIVE tickets directly from sqlite to support maintenance without new recs.
        Returns list of dict-like rows (safe for TicketEngine._get_attr usage).
        """
        # Resolve db path
        if isinstance(db_path, Path):
            p = db_path
        else:
            try:
                p = Path(str(db_path))
            except Exception:
                p = Path("data/gb_trading.sqlite")

        if not p.is_absolute():
            # store.py resolves relative paths from project root, but router does not import that resolver.
            # We keep it conservative: treat relative as cwd-relative here; store.db_path is preferred anyway.
            p = (Path.cwd() / p).resolve()

        if not p.exists():
            return []

        sql = """
        SELECT
            ticket_id, symbol, side, status,
            horizon_minutes, opened_ts, updated_ts, expires_ts,
            tp_pct, sl_pct, ref_price,
            opened_by_candidate_id, last_candidate_id,
            closed_ts, close_reason, close_meta_json,
            meta_json
        FROM gb_tickets
        WHERE status = 'ACTIVE'
        ORDER BY updated_ts DESC;
        """

        rows: list[Dict[str, Any]] = []
        try:
            conn = sqlite3.connect(str(p), timeout=2.0, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            cur = conn.cursor()
            cur.execute(sql)
            fetched = cur.fetchall()
            cur.close()
            conn.close()

            for r in fetched:
                d = dict(r)
                # parse JSON blobs (optional)
                d["meta_json"] = _safe_json_loads(d.get("meta_json"))
                d["close_meta_json"] = _safe_json_loads(d.get("close_meta_json"))
                rows.append(d)
            return rows
        except Exception as e:  # noqa: BLE001
            logger.debug("GBRouter: _list_active_tickets_from_db failed db=%s err=%s", str(p), e)
            return []

    # ============================================================
    # Public (telemetry flow)
    # ============================================================

    def route_and_send(
        self,
        *args: Any,
        rec: Optional[Any] = None,
        recommendation: Optional[Any] = None,
        episode_key: Optional[str] = None,
        raw_payload: Optional[Dict[str, Any]] = None,
        text_override: Optional[str] = None,
        **kwargs: Any,
    ) -> GBRouteResult:
        _ = raw_payload
        _ = kwargs

        # 1) positional bridge
        pos_rec: Optional[Any] = None
        if args:
            try:
                if hasattr(args[0], "ok") and (
                    hasattr(args[0], "p_win") or hasattr(args[0], "p_win_cond") or hasattr(args[0], "reason")
                ):
                    pos_rec = args[0]
            except Exception:
                pos_rec = None

        # 2) keyword bridge (rec wins)
        if rec is None:
            rec = recommendation if recommendation is not None else pos_rec

        if rec is None:
            rr = self._mk_result(
                sent=False,
                channel=None,
                reason="bad_payload",
                p=None,
                thr=None,
                details="missing_rec",
            )
            self._log_decision(rr)
            self.drop_count += 1
            return rr

        # If recommendation is not ok => no send (normalized: no_rec)
        if not bool(getattr(rec, "ok", False)):
            why = str(getattr(rec, "reason", "na") or "na")
            why2 = getattr(rec, "why", None)
            details = f"{why}"
            if why2:
                details = f"{why} | {why2}"
            rr = self._mk_result(
                sent=False,
                channel=None,
                reason="no_rec",
                p=None,
                thr=None,
                details=details,
            )
            self._log_decision(rr)
            self.drop_count += 1
            return rr

        p_route, prob_reason = self._get_route_prob(rec)
        if p_route is None:
            rr = self._mk_result(
                sent=False,
                channel=None,
                reason="no_model",
                p=None,
                thr=None,
                details=f"{self._route_metric}:{prob_reason}",
            )
            self._log_decision(rr)
            self.drop_count += 1
            return rr

        level, thr = self._pick_level_with_threshold(float(p_route))
        if level is None:
            rr = self._mk_result(
                sent=False,
                channel=None,
                reason="below_threshold",
                p=float(p_route),
                thr=float(self._t60),
                details=f"metric={self._route_metric}({prob_reason})",
            )
            self._log_decision(rr)
            self.drop_count += 1
            return rr

        text = text_override if text_override is not None else self._format_message(level=level, rec=rec)

        # send
        try:
            if self._fanout:
                sent_any = False
                last_lvl: Optional[str] = None
                last_thr: Optional[float] = None

                for lvl in ("gb60", "gb70", "gb90"):
                    t = self._thr_for(lvl)
                    if t is None or float(p_route) < float(t):
                        continue
                    self._out.send_gb(level=lvl, text=text)
                    self._record_monitor(level=lvl, rec=rec, episode_key=episode_key, p_route=float(p_route))
                    sent_any = True
                    last_lvl = lvl
                    last_thr = float(t)
                    self.sent_count += 1

                if sent_any:
                    rr = self._mk_result(
                        sent=True,
                        channel=last_lvl or level,
                        reason="sent",
                        p=float(p_route),
                        thr=float(last_thr if last_thr is not None else thr),
                        details=f"fanout metric={self._route_metric}({prob_reason})",
                    )
                    self._log_decision(rr)
                    return rr

                rr = self._mk_result(
                    sent=False,
                    channel=None,
                    reason="exception",
                    p=float(p_route),
                    thr=float(thr) if thr is not None else None,
                    details="fanout_no_targets",
                )
                self._log_decision(rr)
                self.drop_count += 1
                return rr

            # default: only highest matching level
            self._out.send_gb(level=level, text=text)
            self._record_monitor(level=level, rec=rec, episode_key=episode_key, p_route=float(p_route))
            self.sent_count += 1

            rr = self._mk_result(
                sent=True,
                channel=level,
                reason="sent",
                p=float(p_route),
                thr=float(thr) if thr is not None else None,
                details=f"metric={self._route_metric}({prob_reason})",
            )
            self._log_decision(rr)
            return rr

        except Exception as e:  # noqa: BLE001
            logger.exception("GBRouter: send failed level=%s err=%s", level, e)
            rr = self._mk_result(
                sent=False,
                channel=level,
                reason="exception",
                p=float(p_route),
                thr=float(thr) if thr is not None else None,
                details=f"send_failed:{type(e).__name__}",
            )
            self._log_decision(rr)
            self.drop_count += 1
            return rr

    # ============================================================
    # Public (trading flow) a�� policy-layer
    # ============================================================

    def route_trading_and_send(
        self,
        *args: Any,
        rec: Optional[Any] = None,
        recommendation: Optional[Any] = None,
        episode_key: Optional[str] = None,
        episode_payload: Optional[Dict[str, Any]] = None,
        raw_payload: Optional[Dict[str, Any]] = None,
        text_override: Optional[str] = None,
        **kwargs: Any,
    ) -> GBTradingRouteResult:
        """
        Trading contour router: TicketEngine + TradingOutput.

        Expected behavior:
          - If trading is disabled -> DISABLED
          - If rec not ok -> IGNORE(no_rec)
          - Else -> delegate to TicketEngine.evaluate(...), optionally send to trading output
        """
        # allow call-site override (do not crash if absent)
        try:
            out_override = kwargs.get("trading_output", None)
            if out_override is None:
                out_override = kwargs.get("output", None)
            if out_override is not None:
                self._trading_out = out_override
        except Exception:
            pass

        # allow call-site override for policy store (advanced / tests) a�� BUT validate shape!
        try:
            store_override = kwargs.get("policy_store", None) or kwargs.get("store", None)
            if store_override is not None:
                if _is_policy_store(store_override):
                    self._policy_store = store_override
                else:
                    logger.warning(
                        "GBRouter: IGNORE invalid policy_store override type=%s (missing GBPolicyStore methods)",
                        type(store_override).__name__,
                    )
        except Exception:
            pass

        # 1) positional bridge
        pos_rec: Optional[Any] = None
        if args:
            try:
                if hasattr(args[0], "ok") and (
                    hasattr(args[0], "p_win") or hasattr(args[0], "p_win_cond") or hasattr(args[0], "reason")
                ):
                    pos_rec = args[0]
            except Exception:
                pos_rec = None

        # 2) keyword bridge (rec wins)
        if rec is None:
            rec = recommendation if recommendation is not None else pos_rec

        sym = None
        try:
            sym = str(getattr(rec, "symbol", "") or "") if rec is not None else None
        except Exception:
            sym = None

        if not self._trading_enabled:
            r = GBTradingRouteResult(
                enabled=False,
                action="DISABLED",
                sent=False,
                ticket_id=None,
                symbol=sym,
                reason="disabled",
                details=None,
            )
            self._log_trading_decision(r)
            self.trading_drop_count += 1
            return r

        if rec is None:
            r = GBTradingRouteResult(
                enabled=True,
                action="ERROR",
                sent=False,
                ticket_id=None,
                symbol=None,
                reason="bad_payload",
                details="missing_rec",
            )
            self._log_trading_decision(r)
            self.trading_drop_count += 1
            return r

        if not bool(getattr(rec, "ok", False)):
            why = str(getattr(rec, "reason", "na") or "na")
            why2 = getattr(rec, "why", None)
            details = f"{why}" + (f" | {why2}" if why2 else "")
            r = GBTradingRouteResult(
                enabled=True,
                action="IGNORE",
                sent=False,
                ticket_id=None,
                symbol=sym,
                reason="no_rec",
                details=details,
            )
            self._log_trading_decision(r)
            self.trading_drop_count += 1
            return r

        payload = episode_payload if episode_payload is not None else raw_payload

        if self._trading_out is None:
            r = GBTradingRouteResult(
                enabled=True,
                action="ERROR",
                sent=False,
                ticket_id=None,
                symbol=sym,
                reason="no_trading_output",
                details="trading_output is None (will be fixed in next step: main.py wiring)",
            )
            self._log_trading_decision(r)
            self.trading_drop_count += 1
            return r

        try:
            engine = kwargs.get("ticket_engine") or kwargs.get("policy_engine") or self._ticket_engine

            # HARD GUARD: if someone injected a wrong engine (or it was built wrong earlier),
            # drop it and rebuild a correct one.
            if engine is not None and not _engine_store_is_valid(engine):
                logger.warning(
                    "GBRouter: invalid TicketEngine detected (store is not GBPolicyStore). Resetting and re-initializing."
                )
                engine = None
                self._ticket_engine = None

            if engine is None:
                engine = self._lazy_init_ticket_engine()
                self._ticket_engine = engine

            decision = self._call_ticket_engine(
                engine=engine,
                rec=rec,
                episode_key=episode_key,
                episode_payload=payload,
            )

            # action may be enum -> take .value when available
            action_raw = self._decision_get(decision, "action", default="IGNORE")
            try:
                action_raw = getattr(action_raw, "value", action_raw)
            except Exception:
                pass
            action = str(action_raw or "IGNORE").upper()

            ticket_id = self._decision_get(decision, "ticket_id", default=None)
            if ticket_id is not None:
                ticket_id = str(ticket_id)

            # TicketEngine contract: send (not should_send)
            send_flag = self._decision_get(decision, "send", default=None)
            if send_flag is None:
                send_flag = self._decision_get(decision, "should_send", default=False)
            should_send = bool(send_flag)

            # TicketEngine contract: text/message (not only message_text)
            text = text_override if text_override is not None else None
            if text is None:
                for k in ("text", "message_text", "message", "msg"):
                    v = self._decision_get(decision, k, default=None)
                    if v:
                        text = v
                        break

            if text is None and should_send:
                text = self._format_trading_fallback_message(action=action, rec=rec, ticket_id=ticket_id)

            # base reason/details from engine
            reason = str(self._decision_get(decision, "reason", default="ok") or "ok")
            details = self._decision_get(decision, "details", default=None)
            if details is not None:
                details = str(details)

            sent = False
            if should_send and text:
                try:
                    self._send_trading_text(text=str(text))
                    sent = True
                    self.trading_sent_count += 1
                except Exception as se:  # noqa: BLE001
                    # IMPORTANT: do not kill routing on send failure
                    logger.exception(
                        "GBRouter: trading send failed action=%s symbol=%s ticket_id=%s err=%s",
                        action,
                        str(sym or "na"),
                        str(ticket_id or "na"),
                        se,
                    )
                    sent = False
                    reason = "send_failed"
                    details = f"{type(se).__name__}:{se}"

            if not sent:
                self.trading_drop_count += 1

            r = GBTradingRouteResult(
                enabled=True,
                action=action,
                sent=sent,
                ticket_id=ticket_id,
                symbol=sym,
                reason=reason,
                details=details,
            )
            self._log_trading_decision(r)

            # Optional monitor hook (non-breaking)
            try:
                if hasattr(self._monitor, "record_trading_action") and callable(
                    getattr(self._monitor, "record_trading_action")
                ):
                    self._monitor.record_trading_action(
                        symbol=str(sym or ""),
                        action=str(action),
                        ticket_id=str(ticket_id or ""),
                        sent=bool(sent),
                        reason=str(reason),
                    )
            except Exception:
                pass

            return r

        except Exception as e:  # noqa: BLE001
            logger.exception("GBRouter: trading route failed: %s", e)
            r = GBTradingRouteResult(
                enabled=True,
                action="ERROR",
                sent=False,
                ticket_id=None,
                symbol=sym,
                reason="exception",
                details=f"{type(e).__name__}:{e}",
            )
            self._log_trading_decision(r)
            self.trading_drop_count += 1
            return r

    # ============================================================
    # TicketEngine + PolicyStore integration (strict wiring)
    # ============================================================

    def _get_policy_db_path(self) -> str:
        """
        Source of truth for policy-store sqlite file.

        Preferred:
          - settings.gb_trading.db_path
        Fallback:
          - settings.gb.trading.db_path
        Default:
          - data/gb_trading.sqlite
        """
        p = _get_nested(self._settings, "gb_trading.db_path", None)
        if p is None:
            p = _get_nested(self._settings, "gb.trading.db_path", None)
        return str(p or "data/gb_trading.sqlite")

    def _get_policy_settings(self) -> Any:
        """
        Best-effort policy settings object/dict.
        We accept both 'policy' and 'policy_engine' keys for forward/back compat.
        """
        for path in (
            "gb_trading.policy",
            "gb_trading.policy_engine",
            "gb.trading.policy",
            "gb.trading.policy_engine",
        ):
            v = _get_nested(self._settings, path, None)
            if v is not None:
                return v
        return None

    def _lazy_init_policy_store(self) -> Any:
        """
        Lazily create GBPolicyStore(db_path=gb_trading.db_path).

        IMPORTANT (Phase 1 requirement):
          - Store path must be consistent (resolved to project root in store.py).
          - We must not pass Settings object where GBPolicyStore is expected.
        """
        if self._policy_store is not None:
            if _is_policy_store(self._policy_store):
                return self._policy_store

            # If someone polluted self._policy_store with a wrong object, reset.
            logger.warning(
                "GBRouter: policy_store is invalid type=%s. Resetting to rebuild GBPolicyStore.",
                type(self._policy_store).__name__,
            )
            self._policy_store = None

        try:
            from .policy.store import GBPolicyStore  # type: ignore
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(f"GBPolicyStore import failed: {type(e).__name__}: {e}") from e

        db_path = self._get_policy_db_path()
        self._policy_store = GBPolicyStore(db_path=db_path)

        if not _is_policy_store(self._policy_store):
            # This should never happen unless imports are broken / wrong class is returned.
            raise RuntimeError(
                f"GBPolicyStore constructed but does not expose required methods; type={type(self._policy_store).__name__}"
            )

        return self._policy_store

    def _lazy_init_ticket_engine(self) -> Any:
        """
        Strict wiring:
          - TicketEngine(store: GBPolicyStore, *, policy_settings=...)
          - NEVER initialize TicketEngine with settings as the first positional argument
            (that caused: 'Settings' object has no attribute insert_candidate/get_active_ticket).
        """
        if self._ticket_engine is not None:
            if _engine_store_is_valid(self._ticket_engine):
                return self._ticket_engine

            logger.warning(
                "GBRouter: cached TicketEngine is invalid (store is not GBPolicyStore). Resetting to rebuild."
            )
            self._ticket_engine = None

        store = self._lazy_init_policy_store()
        policy_cfg = self._get_policy_settings()

        try:
            from .policy.ticket_engine import TicketEngine as TicketEngineCls  # type: ignore
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(f"TicketEngine import failed (.policy.ticket_engine): {type(e).__name__}: {e}") from e

        # Prefer keyword signature: TicketEngine(store=..., policy_settings=...)
        try:
            self._ticket_engine = TicketEngineCls(store=store, policy_settings=policy_cfg)
        except TypeError:
            # Fallback: TicketEngine(store, policy_settings=...)
            try:
                self._ticket_engine = TicketEngineCls(store, policy_settings=policy_cfg)
            except TypeError:
                # Fallback: TicketEngine(store)
                self._ticket_engine = TicketEngineCls(store)
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(f"TicketEngine init failed: {type(e).__name__}: {e}") from e

        if not _engine_store_is_valid(self._ticket_engine):
            raise RuntimeError(
                "TicketEngine initialized but its internal store is not GBPolicyStore-like "
                f"(engine_type={type(self._ticket_engine).__name__})"
            )

        return self._ticket_engine

    @staticmethod
    def _decision_get(decision: Any, key: str, default: Any = None) -> Any:
        if decision is None:
            return default
        if isinstance(decision, dict):
            v = decision.get(key, default)
            return v if v is not None else default
        v = getattr(decision, key, default)
        return v if v is not None else default

    def _call_ticket_engine(
        self,
        *,
        engine: Any,
        rec: Any,
        episode_key: Optional[str],
        episode_payload: Optional[Dict[str, Any]],
    ) -> Any:
        """
        Calls a TicketEngine-like object with tolerant method/arg selection.
        """
        now_ms = int(time.time() * 1000)

        def _try_call(fn: Any) -> Any:
            attempts_kw = [
                {"rec": rec, "episode_key": episode_key, "episode_payload": episode_payload, "now_ms": now_ms},
                {"recommendation": rec, "episode_key": episode_key, "episode_payload": episode_payload, "now_ms": now_ms},
                {"signal": rec, "episode_key": episode_key, "episode_payload": episode_payload, "now_ms": now_ms},
                {"candidate": rec, "episode_key": episode_key, "episode_payload": episode_payload, "now_ms": now_ms},
                {"rec": rec, "episode_key": episode_key, "raw_payload": episode_payload, "now_ms": now_ms},
                {"recommendation": rec, "episode_key": episode_key, "raw_payload": episode_payload, "now_ms": now_ms},
                {"rec": rec, "episode_key": episode_key, "episode_payload": episode_payload},
                {"recommendation": rec, "episode_key": episode_key, "episode_payload": episode_payload},
                {"signal": rec, "episode_key": episode_key, "payload": episode_payload},
                {"candidate": rec, "payload": episode_payload},
                {"rec": rec},
                {"recommendation": rec},
                {"signal": rec},
                {"candidate": rec},
            ]

            for kw in attempts_kw:
                try:
                    return fn(**kw)
                except TypeError:
                    continue

            for args in (
                (rec, episode_key, episode_payload, now_ms),
                (rec, episode_key, episode_payload),
                (rec, episode_payload),
                (rec, episode_key),
                (rec,),
            ):
                try:
                    return fn(*args)
                except TypeError:
                    continue

            raise TypeError("no compatible call signature")

        # 1) If engine itself is callable (__call__)
        try:
            if callable(engine):
                try:
                    return _try_call(engine)
                except TypeError:
                    pass
        except Exception:
            pass

        # 2) Preferred method names (ordered) a�� include 'evaluate' (your TicketEngine public API)
        preferred_names = (
            "evaluate",
            "decide",
            "process_candidate",
            "on_candidate",
            "route",
            "process",
            "handle",
            "handle_signal",
            "handle_candidate",
            "on_signal",
            "process_signal",
            "process_recommendation",
            "on_recommendation",
            "apply",
            "apply_policy",
            "run",
            "step",
            "tick",
            "update",
        )

        for m in preferred_names:
            fn = getattr(engine, m, None)
            if fn is None or not callable(fn):
                continue
            try:
                return _try_call(fn)
            except TypeError:
                continue

        # 3) Auto-pick if there is exactly one public callable
        try:
            import inspect

            public_callables: list[str] = []
            for name, member in inspect.getmembers(engine):
                if name.startswith("_"):
                    continue
                if callable(member):
                    public_callables.append(name)

            if len(public_callables) == 1:
                fn = getattr(engine, public_callables[0], None)
                if fn is not None and callable(fn):
                    return _try_call(fn)

            eng_t = type(engine)
            raise RuntimeError(
                "TicketEngine has no compatible callable entrypoint. "
                f"expected one of {list(preferred_names)} or __call__; "
                f"available_public_callables={public_callables} "
                f"type={eng_t.__module__}.{eng_t.__name__}"
            )
        except RuntimeError:
            raise
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(f"TicketEngine dispatch introspection failed: {type(e).__name__}: {e}") from e

    def _send_trading_text(self, text: str) -> None:
        msg = str(text or "")
        if len(msg) > _TELEGRAM_MAX_LEN:
            keep = max(0, _TELEGRAM_MAX_LEN - 60)
            msg = msg[:keep].rstrip() + "\n...(truncated)"

        out = self._trading_out

        for fn_name, call_kwargs in (
            ("send_trade", {"text": msg}),
            ("send_trading", {"text": msg}),
            ("send", {"target": "trade", "text": msg}),
            ("send", {"level": "trade", "text": msg}),
        ):
            fn = getattr(out, fn_name, None)
            if fn is None or not callable(fn):
                continue
            try:
                fn(**call_kwargs)
                return
            except TypeError:
                continue

        fn2 = getattr(out, "send_gb", None)
        if fn2 is not None and callable(fn2):
            try:
                fn2(level="trade", text=msg)
                return
            except Exception:
                pass

        raise RuntimeError("Trading output does not support send_trade/send_trading/send(...) APIs")

    # ============================================================
    # Result helpers (telemetry)
    # ============================================================

    def _mk_result(
        self,
        *,
        sent: bool,
        channel: Optional[str],
        reason: str,
        p: Optional[float],
        thr: Optional[float],
        details: Optional[str] = None,
    ) -> GBRouteResult:
        rr = GBRouteResult(
            sent=bool(sent),
            channel=channel,
            reason=str(reason),
            p=float(p) if p is not None else None,
            thr=float(thr) if thr is not None else None,
            metric=self._route_metric,
            details=details,
        )
        rr.level = rr.channel
        rr.threshold = rr.thr
        return rr

    # ============================================================
    # Decision logging (telemetry)
    # ============================================================

    def _log_decision(self, r: GBRouteResult) -> None:
        now_ms = int(time.time() * 1000)
        if self._log_every_seconds and self._log_every_seconds > 0:
            if (now_ms - self._last_decision_log_ms) < int(self._log_every_seconds * 1000):
                return
            self._last_decision_log_ms = now_ms

        p_txt = "na" if r.p is None else f"{float(r.p):.4f}"
        thr_txt = "na" if r.thr is None else f"{float(r.thr):.4f}"
        ch_txt = r.channel or "na"
        det = r.details or "na"

        if r.sent:
            logger.info(
                "GBRouter: send channel=%s p=%s thr=%s metric=%s reason=%s details=%s",
                ch_txt,
                p_txt,
                thr_txt,
                r.metric or self._route_metric,
                r.reason,
                det,
            )
        else:
            logger.info(
                "GBRouter: drop reason=%s p=%s thr=%s metric=%s channel=%s details=%s",
                r.reason,
                p_txt,
                thr_txt,
                r.metric or self._route_metric,
                ch_txt,
                det,
            )

    def _log_trading_decision(self, r: GBTradingRouteResult) -> None:
        now_ms = int(time.time() * 1000)
        if self._trading_log_every_seconds and self._trading_log_every_seconds > 0:
            if (now_ms - self._last_trading_log_ms) < int(self._trading_log_every_seconds * 1000):
                return
            self._last_trading_log_ms = now_ms

        logger.info(
            "GB_TRADING: enabled=%s action=%s sent=%s symbol=%s ticket_id=%s reason=%s details=%s",
            bool(r.enabled),
            str(r.action),
            bool(r.sent),
            str(r.symbol or "na"),
            str(r.ticket_id or "na"),
            str(r.reason or "na"),
            str(r.details or "na"),
        )

    # ============================================================
    # Routing metric (telemetry)
    # ============================================================

    def _get_route_prob(self, rec: Any) -> Tuple[Optional[float], str]:
        metric = self._route_metric

        if metric == "p_win":
            p_raw = getattr(rec, "p_win", None)
            if p_raw is None:
                return None, "missing_p_win"
            try:
                return self._clamp01(float(p_raw)), "ok"
            except Exception:
                return None, "bad_p_win_type"

        p_raw = getattr(rec, "p_win_cond", None)
        if p_raw is None:
            p_fb = getattr(rec, "p_win", None)
            if p_fb is None:
                return None, "missing_p_win_cond_and_p_win"
            try:
                return self._clamp01(float(p_fb)), "fallback_to_p_win"
            except Exception:
                return None, "bad_p_win_fallback_type"

        try:
            return self._clamp01(float(p_raw)), "ok"
        except Exception:
            return None, "bad_p_win_cond_type"

    @staticmethod
    def _clamp01(p: float) -> float:
        try:
            if p != p:
                return 0.0
            if p < 0.0:
                return 0.0
            if p > 1.0:
                return 1.0
            return float(p)
        except Exception:
            return 0.0

    # ============================================================
    # Internals: thresholds / routing (telemetry)
    # ============================================================

    @staticmethod
    def _sanitize_thr_value(v: Any) -> float:
        try:
            x = float(v)
        except Exception:
            x = 0.0

        if x > 1.0 and x <= 100.0:
            x = x / 100.0

        if x != x:
            return 0.0
        if x < 0.0:
            return 0.0
        if x > 1.0:
            return 1.0
        return float(x)

    def _sanitize_thresholds(self) -> None:
        self._t60 = self._sanitize_thr_value(self._t60)
        self._t70 = self._sanitize_thr_value(self._t70)
        self._t90 = self._sanitize_thr_value(self._t90)

        if self._t70 < self._t60:
            self._t70 = self._t60
        if self._t90 < self._t70:
            self._t90 = self._t70

    def _pick_level_with_threshold(self, p: float) -> Tuple[Optional[str], Optional[float]]:
        pp = float(p)
        if pp >= self._t90:
            return "gb90", self._t90
        if pp >= self._t70:
            return "gb70", self._t70
        if pp >= self._t60:
            return "gb60", self._t60
        return None, None

    def _thr_for(self, level: str) -> Optional[float]:
        if level == "gb60":
            return self._t60
        if level == "gb70":
            return self._t70
        if level == "gb90":
            return self._t90
        return None

    # ============================================================
    # Monitor (telemetry)
    # ============================================================

    def _record_monitor(self, *, level: str, rec: Any, episode_key: Optional[str], p_route: float) -> None:
        try:
            ek = episode_key or (
                f"{getattr(rec, 'symbol', 'na')}|{getattr(rec, 'scenario', 'na')}|{int(getattr(rec, 'timestamp_ms', 0) or 0)}"
            )
            tr = GBTradeRecord(
                episode_key=str(ek),
                symbol=str(getattr(rec, "symbol", "") or ""),
                scenario=str(getattr(rec, "scenario", "") or ""),
                timestamp_ms=int(getattr(rec, "timestamp_ms", 0) or 0),
                bot_level=str(level),
                side=str(getattr(rec, "side", "na") or "na"),
                horizon_minutes=int(getattr(rec, "horizon_minutes", 0) or 0),
                entry_price=(
                    float(getattr(rec, "entry_price", 0.0) or 0.0)
                    if getattr(rec, "entry_price", None) is not None
                    else None
                ),
                tp_pct=float(getattr(rec, "tp_pct", 0.0) or 0.0),
                sl_pct=float(getattr(rec, "sl_pct", 0.0) or 0.0),
                p_win=float(p_route),
                p_touch=(float(getattr(rec, "p_touch", 0.0)) if getattr(rec, "p_touch", None) is not None else None),
                p_win_cond=(
                    float(getattr(rec, "p_win_cond", 0.0)) if getattr(rec, "p_win_cond", None) is not None else None
                ),
                model_version=(str(getattr(rec, "model_version", "") or "") or None),
                tp_price=(float(getattr(rec, "tp_price", 0.0)) if getattr(rec, "tp_price", None) is not None else None),
                sl_price=(float(getattr(rec, "sl_price", 0.0)) if getattr(rec, "sl_price", None) is not None else None),
            )
            self._monitor.record_sent_trade(tr)
        except Exception as e:  # noqa: BLE001
            logger.debug("GBRouter: monitor record failed: %s", e)

    # ============================================================
    # Formatting (telemetry)
    # ============================================================

    def _format_message(self, *, level: str, rec: Any) -> str:
        tag = level.upper()
        sym = str(getattr(rec, "symbol", "") or "NA")
        side = str(getattr(rec, "side", "") or "na").upper()
        H = int(getattr(rec, "horizon_minutes", 0) or 0)

        entry = float(getattr(rec, "entry_price", 0.0) or 0.0)
        tp_price = float(getattr(rec, "tp_price", 0.0) or 0.0)
        sl_price = float(getattr(rec, "sl_price", 0.0) or 0.0)

        tp_pct = float(getattr(rec, "tp_pct", 0.0) or 0.0)
        sl_pct = float(getattr(rec, "sl_pct", 0.0) or 0.0)

        p_win = float(getattr(rec, "p_win", 0.0) or 0.0)
        p_win_pct = p_win * 100.0

        edge = float(getattr(rec, "expected_edge_pct", 0.0) or 0.0)

        p_touch = getattr(rec, "p_touch", None)
        p_win_cond = getattr(rec, "p_win_cond", None)

        p_route, route_reason = self._get_route_prob(rec)
        p_route = float(p_route or 0.0)
        p_route_pct = p_route * 100.0

        pred_up = getattr(rec, "pred_up_mfe_pct", None)
        pred_down = getattr(rec, "pred_down_mae_pct", None)

        if pred_up is None and hasattr(rec, "pred_mfe_pct"):
            pred_up = getattr(rec, "pred_mfe_pct", None)
        if pred_down is None and hasattr(rec, "pred_mae_pct"):
            v = getattr(rec, "pred_mae_pct", None)
            try:
                pred_down = abs(float(v)) if v is not None else None
            except Exception:
                pred_down = None

        side_lower = str(getattr(rec, "side", "") or "").lower()
        stop_pct_signed = -sl_pct if side_lower == "long" else sl_pct
        take_pct_signed = tp_pct if side_lower == "long" else -tp_pct

        lines: list[str] = []
        lines.append(f"[{tag}] {sym} a�� {side} (H={H}m)")
        lines.append("")
        lines.append(f"Entry: {entry:.8g} (market)")
        lines.append(f"Stop:  {sl_price:.8g} ({self._fmt_signed_pct(stop_pct_signed)})")
        lines.append(f"Take:  {tp_price:.8g} ({self._fmt_signed_pct(take_pct_signed)})")
        lines.append("")
        lines.append(f"P(win): {p_win_pct:.1f}% | Expected edge: {edge:+.2f}% | RR: {self._fmt_rr(tp_pct, sl_pct)}")

        if self._route_metric != "p_win":
            suffix = "" if route_reason == "ok" else f" ({route_reason})"
            lines.append(f"Route metric: {self._route_metric} = {p_route_pct:.1f}%{suffix}")

        if self._include_two_stage_probs and p_touch is not None and p_win_cond is not None:
            try:
                pt = float(p_touch)
                pc = float(p_win_cond)
                lines.append(f"Two-stage: p_touch={pt*100.0:.1f}% | p_win|touch={pc*100.0:.1f}%")
            except Exception:
                pass

        if pred_up is not None or pred_down is not None:
            pu = float(pred_up or 0.0)
            pd = float(pred_down or 0.0)
            lines.append(f"Pred up/down: +{pu:.2f}% / -{pd:.2f}%")

        if self._include_feature_stats:
            ft = self._safe_int(getattr(rec, "feature_total", None))
            fu = self._safe_int(getattr(rec, "feature_used", None))
            if ft is not None and fu is not None and ft > 0:
                pct = (float(fu) / float(ft)) * 100.0 if ft > 0 else 0.0
                lines.append(f"Used features: {fu}/{ft} ({pct:.1f}%)")

            ignored_const = getattr(rec, "ignored_constant_features", None)
            ignored_empty = getattr(rec, "ignored_empty_features", None)

            if ignored_const:
                line = self._fmt_feature_list_line(
                    label="Ignored constant features",
                    names=self._coerce_str_list(ignored_const),
                    max_names=max(5, int(self._max_feature_names_in_msg)),
                    max_chars=900,
                )
                if line:
                    lines.append(line)

            if ignored_empty:
                line = self._fmt_feature_list_line(
                    label="Ignored empty features",
                    names=self._coerce_str_list(ignored_empty),
                    max_names=max(5, int(self._max_feature_names_in_msg)),
                    max_chars=900,
                )
                if line:
                    lines.append(line)

        mv = getattr(rec, "model_version", None)
        trained_on = self._infer_trained_on(rec)
        if self._include_model_version and mv:
            if trained_on:
                lines.append(f"Model: {mv} (trained on {trained_on})")
            else:
                lines.append(f"Model: {mv}")
        else:
            if trained_on:
                lines.append(f"Trained on: {trained_on}")

        if self._include_top_factors and getattr(rec, "top_factors", None):
            parts: list[str] = []
            try:
                for name, val in (getattr(rec, "top_factors") or [])[:6]:
                    try:
                        parts.append(f"{name}:{float(val):+.2f}")
                    except Exception:
                        continue
            except Exception:
                parts = []
            if parts:
                lines.append("Top factors: " + " | ".join(parts))

        msg = "\n".join(lines)

        if len(msg) > _TELEGRAM_MAX_LEN:
            keep = max(0, _TELEGRAM_MAX_LEN - 60)
            msg = msg[:keep].rstrip() + "\n...(truncated)"
        return msg

    def _format_trading_fallback_message(self, *, action: str, rec: Any, ticket_id: Optional[str]) -> str:
        sym = str(getattr(rec, "symbol", "") or "NA")
        side = str(getattr(rec, "side", "") or "na").upper()
        H = int(getattr(rec, "horizon_minutes", 0) or 0)

        entry = float(getattr(rec, "entry_price", 0.0) or 0.0)
        tp_price = float(getattr(rec, "tp_price", 0.0) or 0.0)
        sl_price = float(getattr(rec, "sl_price", 0.0) or 0.0)
        tp_pct = float(getattr(rec, "tp_pct", 0.0) or 0.0)
        sl_pct = float(getattr(rec, "sl_pct", 0.0) or 0.0)

        p_win = float(getattr(rec, "p_win", 0.0) or 0.0) * 100.0
        edge = float(getattr(rec, "expected_edge_pct", 0.0) or 0.0)

        tid = f" ticket={ticket_id}" if ticket_id else ""
        msg = (
            f"[TRADE] {action}{tid}\n"
            f"{sym} a�� {side} (H={H}m)\n\n"
            f"Entry: {entry:.8g}\n"
            f"Stop:  {sl_price:.8g} ({self._fmt_signed_pct(-sl_pct if side == 'LONG' else sl_pct)})\n"
            f"Take:  {tp_price:.8g} ({self._fmt_signed_pct(tp_pct if side == 'LONG' else -tp_pct)})\n\n"
            f"P(win): {p_win:.1f}% | Expected edge: {edge:+.2f}% | RR: {self._fmt_rr(tp_pct, sl_pct)}"
        )

        if len(msg) > _TELEGRAM_MAX_LEN:
            keep = max(0, _TELEGRAM_MAX_LEN - 60)
            msg = msg[:keep].rstrip() + "\n...(truncated)"
        return msg

    @staticmethod
    def _fmt_signed_pct(pct: float) -> str:
        return f"{pct:+.2f}%"

    @staticmethod
    def _fmt_rr(tp_pct: float, sl_pct: float) -> str:
        sl = float(sl_pct)
        if sl <= 0:
            return "na"
        rr = float(tp_pct) / sl
        return f"{rr:.2f}"

    # ============================================================
    # Helpers: feature list formatting + trained-on inference
    # ============================================================

    @staticmethod
    def _safe_int(v: Any) -> Optional[int]:
        if v is None:
            return None
        try:
            if isinstance(v, bool):
                return None
            n = int(float(v))
            return n
        except Exception:
            return None

    @staticmethod
    def _coerce_str_list(v: Any) -> list[str]:
        if v is None:
            return []
        if isinstance(v, (list, tuple)):
            out: list[str] = []
            for x in v:
                try:
                    s = str(x).strip()
                except Exception:
                    continue
                if s:
                    out.append(s)
            return out
        if isinstance(v, str):
            parts = [p.strip() for p in v.split(",") if p.strip()]
            return parts
        try:
            s2 = str(v).strip()
            return [s2] if s2 else []
        except Exception:
            return []

    @staticmethod
    def _dedup_keep_order(xs: list[str]) -> list[str]:
        seen = set()
        out: list[str] = []
        for x in xs:
            if x in seen:
                continue
            seen.add(x)
            out.append(x)
        return out

    def _fmt_feature_list_line(self, *, label: str, names: list[str], max_names: int, max_chars: int) -> Optional[str]:
        names = self._dedup_keep_order([n for n in (names or []) if n])
        if not names:
            return None

        max_names = max(3, int(max_names))
        max_chars = max(80, int(max_chars))

        prefix = f"{label}: "
        used: list[str] = []

        more = 0
        for n in names:
            if len(used) >= max_names:
                more = len(names) - len(used)
                break
            cand = used + [n]
            line = prefix + ", ".join(cand)
            if len(line) > max_chars and used:
                more = len(names) - len(used)
                break
            if len(line) > max_chars and not used:
                n2 = n[: max(1, max_chars - len(prefix) - 10)].rstrip() + "a��"
                used.append(n2)
                more = len(names) - len(used)
                break
            used.append(n)

        line2 = prefix + ", ".join(used)
        if more > 0:
            line2 += f" (+{more} more)"
        return line2

    def _infer_trained_on(self, rec: Any) -> Optional[str]:
        for key in (
            "train_samples",
            "train_rows",
            "n_train",
            "n_samples",
            "train_size",
            "trained_on",
            "trained_rows",
            "dataset_rows",
        ):
            v = getattr(rec, key, None)
            n = self._safe_int(v)
            if n is not None and n > 0:
                return f"{n:,}".replace(",", " ")

        meta = getattr(rec, "metadata", None)
        if isinstance(meta, dict):
            for key in (
                "train_samples",
                "train_rows",
                "n_train",
                "n_samples",
                "train_size",
                "trained_on",
                "dataset_rows",
            ):
                n = self._safe_int(meta.get(key))
                if n is not None and n > 0:
                    return f"{n:,}".replace(",", " ")
        return None


__all__ = ["GBRouter", "GBRouteResult", "GBTradingRouteResult"]
