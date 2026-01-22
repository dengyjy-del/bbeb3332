# src/bot/signals.py
from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Sequence

from .bybit_api import BybitAPI
from .config import Settings
from .decision import DecisionEngine
from .episode_collector import EpisodeCollector
from .episode_store import EpisodeStore
from .fundamentals import FundamentalsService
from .learning import KNNLearningEngine
from .market_state import MarketState
from .models import Signal
import math

logger = logging.getLogger(__name__)

# Step 3.3: bring GB payload keys/types closer to the “contract” upstream,
# so predictor’s tolerant adapter is a safety net, not a permanent crutch.
try:
    from .gb.features import build_gb_features
except Exception:  # noqa: BLE001
    build_gb_features = None  # type: ignore[assignment]


def _get_attr(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        v = obj.get(name, default)
        return v if v is not None else default
    return getattr(obj, name, default)


def _get_nested(obj: Any, path: str, default: Any = None) -> Any:
    cur = obj
    for part in path.split("."):
        cur = _get_attr(cur, part, None)
        if cur is None:
            return default
    return cur


def _safe_int(x: Any, default: int = 0) -> int:
    try:
        if x is None or isinstance(x, bool):
            return int(default)
        return int(float(x))
    except Exception:
        return int(default)


def _safe_float(x: Any, default: float = 0.0) -> float:
    try:
        if x is None or isinstance(x, bool):
            return float(default)
        v = float(x)
        if v != v or v in (float("inf"), float("-inf")):
            return float(default)
        return float(v)
    except Exception:
        return float(default)


def _safe_scenario(sig: Signal) -> str:
    try:
        sc = getattr(sig, "scenario", None)
        if sc is None:
            return "signal"
        if hasattr(sc, "value"):
            return str(getattr(sc, "value"))
        return str(sc)
    except Exception:
        return "signal"


def _extract_skip_reason(decision: Any) -> str:
    """
    Best-effort: DecisionEngine implementations vary.
    Prefer public properties we added (last_skip_reason), fall back to common legacy names.
    """
    for name in (
        "last_skip_reason",
        "last_filter_reason",
        "last_reason",
        "last_decision_reason",
        "debug_last_reason",
        "_last_skip_reason",
        "_last_filter_reason",
        "_last_reason",
    ):
        try:
            v = getattr(decision, name, None)
            if v:
                return str(v)
        except Exception:
            continue
    return "none"


def _extract_last_stage(decision: Any) -> str:
    for name in (
        "last_stage",
        "debug_last_stage",
        "_last_stage",
    ):
        try:
            v = getattr(decision, name, None)
            if v:
                return str(v)
        except Exception:
            continue
    return "na"


def _extract_episode_payload(sig: Signal) -> Optional[Dict[str, Any]]:
    try:
        d = getattr(sig, "details", None)
        if isinstance(d, dict):
            p = d.get("episode_payload")
            if isinstance(p, dict):
                return p
    except Exception:
        pass
    return None


def _set_episode_payload(sig: Signal, payload: Dict[str, Any]) -> None:
    try:
        d = getattr(sig, "details", None)
        if not isinstance(d, dict):
            d = {}
        d["episode_payload"] = payload
        setattr(sig, "details", d)
    except Exception:
        return


def _get_from_payload(payload: Dict[str, Any], key: str, default: Any = None) -> Any:
    """
    Get by exact key OR dotted-path (payload["a"]["b"]).
    Also supports keys like "pv.last_price" stored literally (flat dotted keys).
    """
    if not isinstance(payload, dict):
        return default
    if key in payload:
        v = payload.get(key, default)
        return v if v is not None else default
    cur: Any = payload
    for part in key.split("."):
        if not isinstance(cur, dict):
            return default
        if part not in cur:
            return default
        cur = cur.get(part)
    return cur if cur is not None else default


def _flatten_one_level(payload: Dict[str, Any], prefix: str, sub: Any) -> None:
    """
    Adds:
      - prefix.key
      - prefix_key
    for first-level keys in sub dict.
    Uses setdefault to avoid overriding explicit upstream values.
    """
    if not isinstance(sub, dict) or not isinstance(prefix, str) or not prefix:
        return
    for k, v in sub.items():
        if not isinstance(k, str) or not k:
            continue
        payload.setdefault(f"{prefix}.{k}", v)
        payload.setdefault(f"{prefix}_{k}", v)


def _normalize_jsonish(obj: Any) -> Any:
    """
    Keep payload values stable, but normalize obvious cases:
      - tuples -> lists (so list-features can be expanded consistently)
      - enums -> .value
      - datetime -> iso string
    Do NOT coerce numeric/cat types here; predictor’s tolerant inference covers that.
    """
    if obj is None:
        return None
    if isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, datetime):
        try:
            return obj.isoformat()
        except Exception:
            return str(obj)
    if isinstance(obj, tuple):
        return list(obj)
    # enum-like
    try:
        v = getattr(obj, "value", None)
        if isinstance(v, (str, int, float, bool)) and v is not None:
            return v
    except Exception:
        pass
    return obj


def _ensure_gb_contract_on_episode_payload(
    *,
    payload: Dict[str, Any],
    symbol: str,
    scenario: str,
    now: Optional[datetime],
    settings: Settings,
) -> Dict[str, Any]:
    """
    Step 3.3: Make episode_payload closer to the training contract:
      - ensure ids: symbol/scenario/timestamp_ms, plus gb.* + gb_* aliases
      - if nested blocks exist (gb/pv/fut/ob/dt/ctx/vol/st), flatten one level to dotted and underscore keys
      - optional: run gb.features.build_gb_features() to fill missing required features with defaults
    """
    if not isinstance(payload, dict):
        payload = {}

    # normalize a few values without changing meaning
    for k in list(payload.keys()):
        if isinstance(k, str):
            payload[k] = _normalize_jsonish(payload.get(k))

    # base ids
    sym = str(symbol or "").strip()
    scn = str(scenario or "").strip() or "signal"
    payload.setdefault("symbol", sym)
    payload.setdefault("scenario", scn)

    # timestamp_ms (prefer existing)
    ts_ms = _safe_int(payload.get("timestamp_ms"), 0)
    if ts_ms <= 0:
        t = now or datetime.now(timezone.utc)
        try:
            if t.tzinfo is None:
                t = t.replace(tzinfo=timezone.utc)
            else:
                t = t.astimezone(timezone.utc)
        except Exception:
            pass
        ts_ms = int(t.timestamp() * 1000)
        payload["timestamp_ms"] = ts_ms

    # canonical GB ids in both styles
    payload.setdefault("gb_01_symbol", sym)
    payload.setdefault("gb_02_scenario", scn)
    payload.setdefault("gb.01_symbol", sym)
    payload.setdefault("gb.02_scenario", scn)

    # if there is nested gb-block, flatten it
    gb_block = payload.get("gb")
    if isinstance(gb_block, dict):
        _flatten_one_level(payload, "gb", gb_block)

    # common nested blocks from pipeline
    for pref in ("pv", "price_volume", "fut", "futures", "dt", "delta", "ob", "orderbook", "ctx", "context", "vol", "volatility", "st", "status"):
        sub = payload.get(pref)
        if isinstance(sub, dict):
            _flatten_one_level(payload, pref, sub)

    # Ensure entry price hints are present if price_volume exists
    # (predictor uses pv.last_price / entry_price as best-effort)
    pv = payload.get("pv")
    if isinstance(pv, dict):
        lp = pv.get("last_price")
        if lp is not None:
            payload.setdefault("pv.last_price", lp)
            payload.setdefault("pv_last_price", lp)
            payload.setdefault("last_price", lp)
            payload.setdefault("price", lp)

    # If payload has flat "pv.last_price" already, also mirror to underscore alias (helpful for older training)
    lp2 = payload.get("pv.last_price")
    if lp2 is not None:
        payload.setdefault("pv_last_price", lp2)

    # Optional: fill to contract using gb.features (best-effort, non-blocking)
    if callable(build_gb_features):
        try:
            # pass models_dir if configured (same hierarchy we used elsewhere)
            models_dir = (
                _get_nested(settings, "gb.models_dir", None)
                or _get_nested(settings, "gb.trainer.artifacts_dir", None)
                or _get_nested(settings, "gb.trainer.models_dir", None)
                or None
            )
            payload = build_gb_features(
                payload,
                models_dir=str(models_dir) if models_dir else None,
                metadata_file=str(_get_nested(settings, "gb.trainer.metadata_file", None) or "metadata.json"),
                latest_file="latest.json",
            )
        except Exception:
            # leave payload as-is
            pass

    return payload


def _try_get_15m_liq_from_signal(sig: Signal) -> Optional[tuple[float, float]]:
    """
    Best-effort:
      - prefer fut.liq_long_15m_usdt / fut.liq_short_15m_usdt
      - then long_liquidation_volume_15m / short_liquidation_volume_15m (if present)
      - works with either flat dotted keys OR nested dicts.
    """
    payload = _extract_episode_payload(sig) or {}

    candidates = [
        ("fut.liq_long_15m_usdt", "fut.liq_short_15m_usdt"),
        ("fut.liq_long_15m", "fut.liq_short_15m"),
        ("fut.long_liquidation_volume_15m", "fut.short_liquidation_volume_15m"),
        ("fut.long_liq_15m_usdt", "fut.short_liq_15m_usdt"),
        ("futures.liq_long_15m_usdt", "futures.liq_short_15m_usdt"),
        ("futures.long_liquidation_volume_15m", "futures.short_liquidation_volume_15m"),
    ]

    for a, b in candidates:
        la = _get_from_payload(payload, a, None)
        lb = _get_from_payload(payload, b, None)
        if la is None or lb is None:
            continue
        L = _safe_float(la, float("nan"))
        S = _safe_float(lb, float("nan"))
        if not math.isfinite(L) or not math.isfinite(S):
            continue
        return (float(L), float(S))

    return None


def _patch_liq_line_1m_to_15m(sig: Signal) -> None:
    """
    Step 8: "liq 1m ..." -> "liq 15m ..." patching in message.
    Only patches if 15m values already exist in details["episode_payload"].
    """
    try:
        msg = getattr(sig, "message", None)
        if not isinstance(msg, str) or not msg:
            return

        liq15 = _try_get_15m_liq_from_signal(sig)
        if liq15 is None:
            return

        L, S = liq15

        lines = msg.splitlines()
        changed = False
        for i, line in enumerate(lines):
            low = line.lower()

            if "liq1m" in low and "l/s=" in low:
                pos = low.find("liq1m")
                if pos >= 0:
                    prefix = line[:pos]
                    lines[i] = f"{prefix}liq(15m) L/S={L:,.0f}/{S:,.0f}"
                    changed = True
                continue

            if ("liq 1m" in low or "liq(1m)" in low) and ("l/s" in low or "l=" in low):
                if "l/s=" in low:
                    pos = low.find("liq")
                    prefix = line[:pos] if pos >= 0 else ""
                    lines[i] = f"{prefix}liq(15m) L/S={L:,.0f}/{S:,.0f}"
                    changed = True

        if changed:
            setattr(sig, "message", "\n".join(lines))

            # optional debug hint
            try:
                d = getattr(sig, "details", None)
                if isinstance(d, dict):
                    fmt = d.get("format")
                    if not isinstance(fmt, dict):
                        fmt = {}
                    fmt["liq_window_minutes"] = 15
                    d["format"] = fmt
                    setattr(sig, "details", d)
            except Exception:
                pass

    except Exception:
        return


class SignalEngine:
    """
    LEGACY compatibility layer.

    Now it's a thin wrapper around DecisionEngine + EpisodeCollector, while preserving
    older imports/initialization patterns.

    Step 3.3 addition:
      - normalize/augment details["episode_payload"] to be GB-contract-friendly
        before EpisodeCollector persists it.
    """

    def __init__(
        self,
        settings: Settings,
        episode_store: EpisodeStore,
        fundamentals: Optional[FundamentalsService] = None,
        learning: Optional[KNNLearningEngine] = None,
        *,
        collector: Optional[EpisodeCollector] = None,
        decision: Optional[DecisionEngine] = None,
        **kwargs: Any,
    ) -> None:
        self._settings = settings

        self._collector: EpisodeCollector = collector or EpisodeCollector(
            settings=settings,
            store=episode_store,
            fundamentals=fundamentals,
            learning=learning,
        )

        self._decision: DecisionEngine = decision or DecisionEngine(
            settings=settings,
            fundamentals=fundamentals,
            learning=learning,
            collector=self._collector,
        )

        self._scan_log_interval_s = float(
            _safe_float(
                _get_nested(settings, "signals.scan_log_interval_seconds", None)
                or _get_nested(settings, "general.scan_log_interval_seconds", None)
                or _get_nested(settings, "general.heartbeat_interval_seconds", None)
                or 300.0,
                300.0,
            )
        )
        self._scan_log_interval_s = max(10.0, self._scan_log_interval_s)
        self._last_scan_log_ts = 0.0

    @property
    def decision(self) -> DecisionEngine:
        return self._decision

    @property
    def collector(self) -> EpisodeCollector:
        return self._collector

    # --------------------------------------------------------
    # main-loop friendly tick (optional)
    # --------------------------------------------------------
    def tick(
        self,
        *,
        now: Optional[datetime] = None,
        api: Optional[BybitAPI] = None,
        state: Optional[MarketState] = None,
        symbols: Optional[Sequence[str]] = None,
        **kwargs: Any,
    ) -> None:
        """
        Compatibility: SignalEngine.tick(...)
        Delegates to collector.tick (upkeep).
        Optionally runs scan() if run_scan=True.
        """
        try:
            self._collector.tick(now=now, api=api, state=state, symbols=symbols)
        except Exception as e:  # noqa: BLE001
            logger.debug("SignalEngine.tick -> collector.tick failed: %s", e)

        run_scan = bool(kwargs.get("run_scan") or kwargs.get("scan") or False)
        if not run_scan:
            return

        if state is None or not symbols:
            return

        try:
            self.scan(symbols=tuple(symbols), state=state, now=now, write_episode=True)
        except Exception as e:  # noqa: BLE001
            logger.warning("SignalEngine.tick(run_scan) failed: %s", e)

    # --------------------------------------------------------
    # Batch scan with summary log
    # --------------------------------------------------------
    def scan(
        self,
        *,
        symbols: Sequence[str],
        state: MarketState,
        now: Optional[datetime] = None,
        write_episode: bool = True,
    ) -> Sequence[Signal]:
        t0 = time.time()

        total = 0
        emitted = 0
        filtered = 0

        reason_counts: Dict[str, int] = {}
        stage_counts: Dict[str, int] = {}
        scenario_counts: Dict[str, int] = {}

        out: list[Signal] = []

        for sym in symbols or []:
            total += 1
            sym_s = str(sym)
            try:
                sig = self.maybe_emit_signal(symbol=sym_s, state=state, now=now, write_episode=write_episode)
                if sig is None:
                    filtered += 1
                    r = _extract_skip_reason(self._decision)
                    stg = _extract_last_stage(self._decision)
                    reason_counts[r] = reason_counts.get(r, 0) + 1
                    stage_counts[stg] = stage_counts.get(stg, 0) + 1
                    continue

                emitted += 1
                sc = _safe_scenario(sig)
                scenario_counts[sc] = scenario_counts.get(sc, 0) + 1
                out.append(sig)

            except Exception as e:  # noqa: BLE001
                filtered += 1
                reason_counts["exception"] = reason_counts.get("exception", 0) + 1
                logger.warning("SignalEngine.scan: exception for %s: %s", sym_s, e)

        dt = time.time() - t0

        now_ts = time.time()
        should_log = (emitted > 0) or ((now_ts - self._last_scan_log_ts) >= self._scan_log_interval_s)
        if should_log:
            self._last_scan_log_ts = now_ts

            def _top(d: Dict[str, int], k: int = 6) -> str:
                if not d:
                    return ""
                items = sorted(d.items(), key=lambda x: int(x[1]), reverse=True)[: max(1, int(k))]
                return ", ".join([f"{a}={b}" for a, b in items])

            reasons_s = _top(reason_counts, 8)
            stages_s = _top(stage_counts, 6)
            scen_s = _top(scenario_counts, 8)

            logger.info(
                "Signal scan finished: total=%s signals=%s filtered=%s dt=%.3fs%s%s%s",
                total,
                emitted,
                filtered,
                dt,
                f" reasons[{reasons_s}]" if reasons_s else "",
                f" stages[{stages_s}]" if stages_s else "",
                f" scenarios[{scen_s}]" if scen_s else "",
            )

        return out

    # --------------------------------------------------------
    # legacy API
    # --------------------------------------------------------
    def maybe_emit_signal(
        self,
        symbol: str,
        state: MarketState,
        now: Optional[datetime] = None,
        *,
        write_episode: bool = True,
    ) -> Optional[Signal]:
        """
        Old API: returns Signal or None.

        Important:
          - DecisionEngine sets details["episode_payload"] (source of truth for EpisodeStore).
          - Step 3.3: normalize/augment episode_payload to contract-friendly before persisting.
          - Step 8: best-effort post-process message line (liq 1m -> liq 15m) if 15m already present.
        """
        try:
            sig = self._decision.maybe_emit_signal(symbol=symbol, state=state, now=now)
            if sig is None:
                return None

            # Step 3.3: enforce GB payload contract as early as possible (upstream fix)
            try:
                payload = _extract_episode_payload(sig) or {}
                scenario = _safe_scenario(sig)
                payload2 = _ensure_gb_contract_on_episode_payload(
                    payload=payload,
                    symbol=str(symbol),
                    scenario=str(scenario),
                    now=now,
                    settings=self._settings,
                )
                _set_episode_payload(sig, payload2)
            except Exception:
                pass

            # Step 8: best-effort patch (non-breaking)
            _patch_liq_line_1m_to_15m(sig)

            if write_episode:
                try:
                    self._collector.on_signal(sig)
                except Exception as e:  # noqa: BLE001
                    logger.debug("SignalEngine.maybe_emit_signal: collector.on_signal failed: %s", e)

            return sig
        except Exception as e:  # noqa: BLE001
            logger.debug("SignalEngine.maybe_emit_signal failed: %s", e)
            return None


__all__ = ["SignalEngine"]