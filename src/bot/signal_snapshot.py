# src/bot/signal_snapshot.py
# -*- coding: utf-8 -*-
from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from .learning import LearningPrediction
from .models import FeatureSet, ScenarioScores, ScoreComponents

# Step 3.2: make snapshot capable of producing a GB-compatible feature payload
# (same shapes/keys as training, incl. nested + dotted keys + list features).
try:
    from .gb.features import build_gb_features
except Exception:  # noqa: BLE001
    build_gb_features = None  # type: ignore[assignment]


def _safe_float(x: Any, default: float = 0.0) -> float:
    """Safe float conversion: protects formatting from None/NaN/inf."""
    try:
        if x is None or x == "":
            return default
        v = float(x)
        if not math.isfinite(v):
            return default
        return v
    except Exception:  # noqa: BLE001
        return default


def _get(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    try:
        return getattr(obj, name, default)
    except Exception:  # noqa: BLE001
        return default


def _fmt_pct(x: Any, digits: int = 2) -> str:
    v = _safe_float(x, 0.0)
    return f"{v:+.{digits}f}%"


def _fmt_funding_pct(x: Any) -> str:
    # funding_rate is a decimal fraction: 0.00005 == 0.005%
    v = _safe_float(x, 0.0) * 100.0
    return f"{v:+.4f}%"


def _fmt_num(x: Any, digits: int = 2) -> str:
    v = _safe_float(x, 0.0)
    return f"{v:.{digits}f}"


def _fmt_k(x: Any) -> str:
    v = _safe_float(x, 0.0)
    abs_v = abs(v)
    if abs_v >= 1_000_000_000:
        return f"{v/1_000_000_000:.1f}B"
    if abs_v >= 1_000_000:
        return f"{v/1_000_000:.1f}M"
    if abs_v >= 1_000:
        return f"{v/1_000:.1f}K"
    return f"{v:.0f}"


def _best_score(scores: ScenarioScores) -> float:
    return max(
        _safe_float(_get(scores, "pump_start_score", 0.0)),
        _safe_float(_get(scores, "pump_overheat_score", 0.0)),
        _safe_float(_get(scores, "silent_accumulation_score", 0.0)),
        _safe_float(_get(scores, "silent_distribution_score", 0.0)),
        _safe_float(_get(scores, "dump_start_score", 0.0)),
        _safe_float(_get(scores, "dump_overheat_score", 0.0)),
        _safe_float(_get(scores, "short_trend_score", 0.0)),
        _safe_float(_get(scores, "short_squeeze_risk_score", 0.0)),
        _safe_float(_get(scores, "liquidation_slam_short_score", 0.0)),
    )


def _best_scenario_name(scores: ScenarioScores) -> str:
    """
    Best-effort scenario label for GB payloads.
    This is only used when the caller didn't supply scenario explicitly.
    """
    items = [
        ("pump_start", _safe_float(_get(scores, "pump_start_score", 0.0))),
        ("pump_overheat", _safe_float(_get(scores, "pump_overheat_score", 0.0))),
        ("silent_accumulation", _safe_float(_get(scores, "silent_accumulation_score", 0.0))),
        ("silent_distribution", _safe_float(_get(scores, "silent_distribution_score", 0.0))),
        ("dump_start", _safe_float(_get(scores, "dump_start_score", 0.0))),
        ("dump_overheat", _safe_float(_get(scores, "dump_overheat_score", 0.0))),
        ("short_trend", _safe_float(_get(scores, "short_trend_score", 0.0))),
        ("short_squeeze_risk", _safe_float(_get(scores, "short_squeeze_risk_score", 0.0))),
        ("liquidation_slam_short", _safe_float(_get(scores, "liquidation_slam_short_score", 0.0))),
    ]
    best = max(items, key=lambda x: float(x[1])) if items else ("na", 0.0)
    return str(best[0] or "na")


# -------------------------------------------------------------------
# Fundamentals / CMC block
# -------------------------------------------------------------------
def _fmt_usd_compact(v: float) -> str:
    v = float(v)
    av = abs(v)
    if av >= 1e12:
        return f"{v/1e12:.1f}T"
    if av >= 1e9:
        return f"{v/1e9:.1f}B"
    if av >= 1e6:
        return f"{v/1e6:.1f}M"
    if av >= 1e3:
        return f"{v/1e3:.1f}K"
    return f"{v:.0f}"


def _fundamentals_cmc_block(fundamentals: Any) -> list[str]:
    if fundamentals is None:
        return []

    try:
        mc = getattr(fundamentals, "market_cap_usd", None)
        fdv = getattr(fundamentals, "fdv_usd", None)
        vol = getattr(fundamentals, "volume_24h_usd", None)

        if fdv is None and vol is None and mc is None:
            return []

        out: list[str] = ["Fundamentals / CMC"]

        if mc is not None:
            mc_v = float(mc)
            out.append(f"MktCap≈{_fmt_usd_compact(mc_v)} USD" if abs(mc_v) >= 1e6 else f"MktCap≈{mc_v:,.0f} USD")
        else:
            out.append("MktCap≈—")

        if fdv is not None:
            fdv_v = float(fdv)
            out.append(f"FDV≈{_fmt_usd_compact(fdv_v)} USD" if abs(fdv_v) >= 1e6 else f"FDV≈{fdv_v:,.0f} USD")
        else:
            out.append("FDV≈—")

        if vol is not None:
            vol_v = float(vol)
            out.append(f"vol24h≈{_fmt_usd_compact(vol_v)} USD" if abs(vol_v) >= 1e6 else f"vol24h≈{vol_v:,.0f} USD")
        else:
            out.append("vol24h≈—")

        # Ratio only when both are present and meaningful
        try:
            if mc is not None and vol is not None:
                mc_v = float(mc)
                vol_v = float(vol)
                if mc_v > 0:
                    out.append(f"Vol/Mkt Cap (24h)≈{(vol_v / mc_v * 100.0):.2f}%")
                else:
                    out.append("Vol/Mkt Cap (24h)≈—")
            else:
                out.append("Vol/Mkt Cap (24h)≈—")
        except Exception:
            out.append("Vol/Mkt Cap (24h)≈—")

        return out
    except Exception:
        return []


# -------------------------------------------------------------------
# POC helpers
# -------------------------------------------------------------------
def _poc_bucket(loc01: float) -> str:
    loc01 = _safe_float(loc01, 0.0)
    if loc01 >= 0.66:
        return "high"
    if loc01 <= 0.33:
        return "low"
    return "mid"


# -------------------------------------------------------------------
# Liquidations helpers (Step 9: prefer 15m fields)
# -------------------------------------------------------------------
def _pick_liq_usdt_pair(fut: Any) -> Tuple[Optional[float], Optional[float], str]:
    """
    Returns (L, S, label). Prefer 15m values, fall back to 1m if only that exists.
    Label is one of: "15m", "1m", "na".
    """
    candidates_15m = [
        ("liq_long_15m_usdt", "liq_short_15m_usdt"),
        ("liq_long_15m", "liq_short_15m"),
        ("long_liquidation_volume_15m", "short_liquidation_volume_15m"),
        ("long_liq_15m_usdt", "short_liq_15m_usdt"),
    ]
    for a, b in candidates_15m:
        la = _get(fut, a, None)
        lb = _get(fut, b, None)
        if la is None or lb is None:
            continue
        L = _safe_float(la, float("nan"))
        S = _safe_float(lb, float("nan"))
        if math.isfinite(L) and math.isfinite(S):
            return float(L), float(S), "15m"

    candidates_1m = [
        ("liq_long_1m_usdt", "liq_short_1m_usdt"),
        ("liq_long_1m", "liq_short_1m"),
        ("long_liquidation_volume_1m", "short_liquidation_volume_1m"),
    ]
    for a, b in candidates_1m:
        la = _get(fut, a, None)
        lb = _get(fut, b, None)
        if la is None or lb is None:
            continue
        L = _safe_float(la, float("nan"))
        S = _safe_float(lb, float("nan"))
        if math.isfinite(L) and math.isfinite(S):
            return float(L), float(S), "1m"

    return None, None, "na"


# -------------------------------------------------------------------
# Step 3.2: structured snapshot payload for GB (training/inference contract-friendly)
# -------------------------------------------------------------------
def _model_to_dict(obj: Any) -> Any:
    """
    Best-effort deep conversion of pydantic/dataclass-like objects to dicts/lists/primitives.
    Keeps lists as-is (important for list-feature expansion later).
    """
    if obj is None:
        return None

    # primitives
    if isinstance(obj, (str, int, float, bool)):
        return obj

    # datetime
    if isinstance(obj, datetime):
        return obj.isoformat()

    # list/tuple
    if isinstance(obj, (list, tuple)):
        return [_model_to_dict(x) for x in obj]

    # dict
    if isinstance(obj, dict):
        out: Dict[str, Any] = {}
        for k, v in obj.items():
            if not isinstance(k, str):
                continue
            out[k] = _model_to_dict(v)
        return out

    # Enum-like
    try:
        v = getattr(obj, "value", None)
        if isinstance(v, (str, int, float, bool)) and v is not None:
            return v
    except Exception:
        pass

    # pydantic v2
    try:
        md = getattr(obj, "model_dump", None)
        if callable(md):
            return md(mode="python", exclude_none=True)
    except Exception:
        pass

    # pydantic v1
    try:
        dd = getattr(obj, "dict", None)
        if callable(dd):
            return dd(exclude_none=True)
    except Exception:
        pass

    # fallback: __dict__
    try:
        d = getattr(obj, "__dict__", None)
        if isinstance(d, dict):
            return {k: _model_to_dict(v) for k, v in d.items() if isinstance(k, str)}
    except Exception:
        pass

    return str(obj)


def _flatten_one_level(dst: dict, prefix: str, src: dict) -> None:
    """
    dst["prefix.key"] = src[key] for each key
    """
    for k, v in (src or {}).items():
        if not isinstance(k, str):
            continue
        dst[f"{prefix}.{k}"] = v


def build_gb_snapshot_features(
    *,
    symbol: str,
    ts: datetime,
    features: FeatureSet,
    scores: ScenarioScores,
    components: ScoreComponents,
    fundamentals: Any | None = None,
    scenario: Optional[str] = None,
    gb_models_dir: Optional[str] = None,
    gb_metadata_file: str = "metadata.json",
    gb_latest_file: str = "latest.json",
) -> Dict[str, Any]:
    """
    GB-compatible flat feature dict (for training / inference).

    Emits:
      - top-level primitives (symbol, timestamp_ms, scenario, ...)
      - sub-dicts (price_volume, futures, delta, orderbook, context, volatility, status)
      - flattened keys via dotted prefix: ctx.htf_trend, pv.last_price, ...
      - fundamentals when available
    """
    scenario_s = (scenario or "").strip() or _best_scenario_name(scores)

    pv = _model_to_dict(_get(features, "price_volume")) or {}
    fut = _model_to_dict(_get(features, "futures")) or {}
    dt = _model_to_dict(_get(features, "delta")) or {}
    ob = _model_to_dict(_get(features, "orderbook")) or {}
    ctx = _model_to_dict(_get(features, "context")) or {}
    vol = _model_to_dict(_get(features, "volatility") or _get(features, "vol")) or {}
    st = _model_to_dict(_get(features, "status")) or {}

    payload: Dict[str, Any] = {
        "symbol": str(symbol or ""),
        "timestamp_ms": int(
            (ts.replace(tzinfo=timezone.utc) if ts.tzinfo is None else ts.astimezone(timezone.utc)).timestamp() * 1000
        ),
        "scenario": scenario_s,
        "best_score": _best_score(scores),
    }

    if isinstance(pv, dict):
        payload.setdefault("price_volume", pv)
        payload.setdefault("pv", pv)
        _flatten_one_level(payload, "price_volume", pv)
        _flatten_one_level(payload, "pv", pv)

    if isinstance(fut, dict):
        payload.setdefault("futures", fut)
        payload.setdefault("fut", fut)
        _flatten_one_level(payload, "futures", fut)
        _flatten_one_level(payload, "fut", fut)

    if isinstance(dt, dict):
        payload.setdefault("delta", dt)
        payload.setdefault("dt", dt)
        _flatten_one_level(payload, "delta", dt)
        _flatten_one_level(payload, "dt", dt)

    if isinstance(ob, dict):
        payload.setdefault("orderbook", ob)
        payload.setdefault("ob", ob)
        _flatten_one_level(payload, "orderbook", ob)
        _flatten_one_level(payload, "ob", ob)

    if isinstance(ctx, dict):
        payload.setdefault("context", ctx)
        payload.setdefault("ctx", ctx)
        _flatten_one_level(payload, "context", ctx)
        _flatten_one_level(payload, "ctx", ctx)

    if isinstance(vol, dict):
        payload.setdefault("volatility", vol)
        payload.setdefault("vol", vol)
        _flatten_one_level(payload, "volatility", vol)
        _flatten_one_level(payload, "vol", vol)

    if isinstance(st, dict):
        payload.setdefault("status", st)
        payload.setdefault("st", st)
        _flatten_one_level(payload, "status", st)
        _flatten_one_level(payload, "st", st)

    # snapshot also writes canonical gb keys (both dot and underscore variants)
    payload.setdefault("gb_01_symbol", str(symbol or ""))
    payload.setdefault("gb_02_scenario", scenario_s)
    payload.setdefault("gb.01_symbol", str(symbol or ""))
    payload.setdefault("gb.02_scenario", scenario_s)

    # entry price hints for gb.features.py (it checks top-level "pv.last_price")
    last_price = None
    try:
        if isinstance(pv, dict):
            last_price = pv.get("last_price", None)
    except Exception:
        last_price = None
    if last_price is not None:
        payload.setdefault("pv.last_price", last_price)
    # also support generic names
    payload.setdefault("last_price", last_price)
    payload.setdefault("price", last_price)

    # fundamentals (flat fields commonly used in contracts)
    if fundamentals is not None:
        try:
            mc = getattr(fundamentals, "market_cap_usd", None)
            fdv = getattr(fundamentals, "fdv_usd", None)
            vol24 = getattr(fundamentals, "volume_24h_usd", None)
            if mc is not None:
                payload.setdefault("market_cap_usd", mc)
            if fdv is not None:
                payload.setdefault("fdv_usd", fdv)
            if vol24 is not None:
                payload.setdefault("volume_24h_usd", vol24)
            payload.setdefault("fundamentals", _model_to_dict(fundamentals) if isinstance(_model_to_dict(fundamentals), dict) else {})
        except Exception:
            pass

    # if available, fill to model contract (preferred)
    if callable(build_gb_features):
        try:
            return build_gb_features(
                payload,
                models_dir=gb_models_dir,
                metadata_file=gb_metadata_file,
                latest_file=gb_latest_file,
            )
        except Exception:
            return payload

    return payload


def build_signal_snapshot_payload(
    *,
    symbol: str,
    ts: datetime,
    features: FeatureSet,
    scores: ScenarioScores,
    components: ScoreComponents,
    learning: Optional[LearningPrediction] = None,  # kept for compat
    fundamentals: Any | None = None,
    scenario: Optional[str] = None,
    gb_models_dir: Optional[str] = None,
    gb_metadata_file: str = "metadata.json",
    gb_latest_file: str = "latest.json",
    include_text: bool = True,
) -> Dict[str, Any]:
    """
    Structured snapshot for storage/training:

      - text: same as build_signal_snapshot() output (optional)
      - gb_features: contract-friendly feature dict (Step 3.2)
      - minimal ids: symbol, timestamp_ms, scenario

    This does NOT change existing call sites; it's an additive API.
    """
    out: Dict[str, Any] = {
        "symbol": str(symbol or ""),
        "timestamp_ms": int((ts.replace(tzinfo=timezone.utc) if ts.tzinfo is None else ts.astimezone(timezone.utc)).timestamp() * 1000),
        "scenario": (scenario or "").strip() or _best_scenario_name(scores),
    }

    out["gb_features"] = build_gb_snapshot_features(
        symbol=symbol,
        ts=ts,
        features=features,
        scores=scores,
        components=components,
        fundamentals=fundamentals,
        scenario=scenario,
        gb_models_dir=gb_models_dir,
        gb_metadata_file=gb_metadata_file,
        gb_latest_file=gb_latest_file,
    )

    if include_text:
        out["text"] = build_signal_snapshot(
            symbol=symbol,
            ts=ts,
            features=features,
            scores=scores,
            components=components,
            learning=learning,
            fundamentals=fundamentals,
        )
    return out


# -------------------------------------------------------------------
# Snapshot text (unchanged outward behavior)
# -------------------------------------------------------------------
def build_signal_snapshot(
    *,
    symbol: str,
    ts: datetime,
    features: FeatureSet,
    scores: ScenarioScores,
    components: ScoreComponents,
    learning: Optional[LearningPrediction] = None,  # kept for backward-compat, not shown
    fundamentals: Any | None = None,
    **_: Any,  # backward-compat for older call sites
) -> str:
    """
    Snapshot format (Step 9):
      - Futures / Funding: liq 15m L/S=.../... USDT (preferred),
        with safe fallback to 1m if 15m not yet available.
      - Orderbook/Walls: refill_rate=...
      - Clusters / POC: poc_location=0.72 (high) (+ optional poc_price if present)

    Step 3.2 note:
      - for training/storage use build_signal_snapshot_payload() which also emits GB-friendly features.
    """
    border = "=" * 30

    pv = _get(features, "price_volume")
    fut = _get(features, "futures")
    dt = _get(features, "delta")
    ob = _get(features, "orderbook")
    st = _get(features, "status")
    ctx = _get(features, "context")
    vol = _get(features, "volatility") or _get(features, "vol")

    # -------------------------
    # Market(BTC) / context
    # -------------------------
    btc_ret_5m = _get(ctx, "btc_ret_5m", 0.0)
    alt_btc_div_1h = _get(ctx, "alt_btc_divergence_1h", 0.0)
    corr_short = _get(ctx, "correlation_short_window", 0.0)
    mvr = _get(ctx, "market_volatility_regime", "na")

    try:
        mvr_val = getattr(mvr, "value", None)
        if isinstance(mvr_val, str) and mvr_val:
            mvr = mvr_val
    except Exception:
        pass

    market_block = [
        "Market (BTC)",
        f"BTC ret 5m={_fmt_pct(btc_ret_5m, 2)}; alt-btc div 1h={_fmt_pct(alt_btc_div_1h, 2)}",
        f"corr(short)={_fmt_num(corr_short, 2)}; vol_regime={mvr}",
    ]

    # -------------------------
    # Price / Volume (symbol)
    # -------------------------
    price_block = [
        "Price / Volume",
        f"1m/3m/5m={_fmt_pct(_get(pv, 'ret_1m', 0.0), 2)}/"
        f"{_fmt_pct(_get(pv, 'ret_3m', 0.0), 2)}/"
        f"{_fmt_pct(_get(pv, 'ret_5m', 0.0), 2)}; "
        f"15m/60m={_fmt_pct(_get(pv, 'ret_15m', 0.0), 2)}/{_fmt_pct(_get(pv, 'ret_60m', 0.0), 2)}",
        f"4h/24h={_fmt_pct(_get(pv, 'ret_240m', 0.0), 2)}/{_fmt_pct(_get(pv, 'ret_1440m', 0.0), 2)}; "
        f"vol24h≈{_fmt_k(_get(pv, 'volume_24h', 0.0))} USDT",
        f"vol_spike 1m/5m/15m=x{_fmt_num(_get(pv, 'volume_spike_1m', 1.0), 2)}/"
        f"x{_fmt_num(_get(pv, 'volume_spike_5m', 1.0), 2)}/"
        f"x{_fmt_num(_get(pv, 'volume_spike_15m', 1.0), 2)}",
    ]

    # -------------------------
    # Clusters / POC
    # -------------------------
    poc_loc = _safe_float(_get(pv, "poc_location", 0.0), 0.0)
    poc_lbl = _poc_bucket(poc_loc)
    poc_price = _get(pv, "poc_price", None)  # optional

    poc_line = f"poc_location={poc_loc:.2f} ({poc_lbl})"
    if poc_price is not None:
        poc_line += f"; poc_price≈{_fmt_num(poc_price, 6)}"

    poc_block = ["Clusters / POC", poc_line]

    # -------------------------
    # Absorption / stealth
    # -------------------------
    compression = _get(vol, "compression", _get(ctx, "compression", 0.0))
    v2r = _get(vol, "volume_to_range_ratio", _get(ctx, "volume_to_range_ratio", 0.0))
    price_impact = _get(vol, "price_impact", _get(ctx, "price_impact", 0.0))
    atr_15m = _get(vol, "atr_15m", 0.0)
    sigma_15m = _get(vol, "sigma_15m", 0.0)

    absorption_block = [
        "Absorption / Stealth",
        f"compression={_fmt_num(compression, 3)}; v/r={_fmt_num(v2r, 3)}; price_impact={_fmt_num(price_impact, 6)}",
        f"atr_15m={_fmt_num(atr_15m, 6)}; sigma_15m={_fmt_num(sigma_15m, 6)}",
    ]

    # -------------------------
    # CVD / OI
    # -------------------------
    cvd_slope_30m = _get(dt, "cvd_slope_30m", 0.0)
    cvd_slope_60m = _get(dt, "cvd_slope_60m", 0.0)
    div_flags = _get(dt, "divergence_flags", 0)

    oi2p_15m = _get(fut, "oi_to_price_ratio_15m", 0.0)
    oi2p_60m = _get(fut, "oi_to_price_ratio_60m", 0.0)
    oi_acc = _get(fut, "oi_accumulation_score", 0.0)

    cvd_oi_block = [
        "CVD / OI",
        f"Δ(5m)={_fmt_num(_get(dt, 'delta_5m', 0.0), 0)}; "
        f"Δ(60m)={_fmt_num(_get(dt, 'delta_60m', 0.0), 0)}; "
        f"cumΔ(60m)={_fmt_num(_get(dt, 'cumulative_delta_60m', 0.0), 0)}",
        f"cvd_slope 30m/60m={_fmt_num(cvd_slope_30m, 4)}/{_fmt_num(cvd_slope_60m, 4)}; div_flags={div_flags}",
        f"OI={_fmt_k(_get(fut, 'open_interest', 0.0))}; "
        f"ΔOI 5m/15m/60m={_fmt_pct(_get(fut, 'open_interest_change_5m', 0.0), 1)}/"
        f"{_fmt_pct(_get(fut, 'open_interest_change_15m', 0.0), 1)}/"
        f"{_fmt_pct(_get(fut, 'open_interest_change_60m', 0.0), 1)}; "
        f"oi_z={_fmt_num(_get(fut, 'open_interest_zscore', 0.0), 2)}",
        f"oi/price 15m/60m={_fmt_num(oi2p_15m, 4)}/{_fmt_num(oi2p_60m, 4)}; oi_acc={_fmt_num(oi_acc, 3)}",
    ]

    # -------------------------
    # Futures / Funding + Liquidations (Step 9)
    # -------------------------
    funding = _get(fut, "funding_rate", 0.0)
    funding_ch_30m = _get(fut, "funding_change_30m", 0.0)
    funding_turn = _get(fut, "funding_turn_flag", False)
    basis = _get(fut, "basis_percent", 0.0)
    basis_ch_15m = _get(fut, "basis_change_15m", 0.0)

    L, S, liq_label = _pick_liq_usdt_pair(fut)
    if liq_label == "15m":
        liq_line = f"liq 15m L/S={float(L):,.0f}/{float(S):,.0f} USDT"
    elif liq_label == "1m":
        liq_line = f"liq 1m (fallback) L/S={float(L):,.0f}/{float(S):,.0f} USDT"
    else:
        liq_line = "liq 15m L/S=na/na USDT"

    futures_block = [
        "Futures / Funding",
        f"funding={_fmt_funding_pct(funding)}; Δfunding_30m={_fmt_num(funding_ch_30m, 6)}; turn={'Y' if bool(funding_turn) else 'n'}",
        f"basis={_fmt_pct(basis, 2)}; Δbasis_15m={_fmt_num(basis_ch_15m, 4)}",
        liq_line,
    ]

    # -------------------------
    # Walls / Stops
    # -------------------------
    wall_bid_s = _get(ob, "wall_persistence_bid_s", 0.0)
    wall_ask_s = _get(ob, "wall_persistence_ask_s", 0.0)
    wall_pull = _get(ob, "wall_pull_event", 0.0)

    dist_hi = _get(ctx, "distance_to_recent_high", 0.0)
    dist_lo = _get(ctx, "distance_to_recent_low", 0.0)
    breakout_pressure = _get(ctx, "breakout_pressure", 0.0)

    walls_stops_block = [
        "Walls / Stops",
        f"wall_persist bid/ask={_fmt_num(wall_bid_s, 0)}/{_fmt_num(wall_ask_s, 0)} s; wall_pull={_fmt_num(wall_pull, 0)}",
        f"dist_to_high/low={_fmt_num(dist_hi, 3)}/{_fmt_num(dist_lo, 3)}; breakout_pressure={_fmt_num(breakout_pressure, 3)}",
    ]

    # -------------------------
    # Orderbook
    # -------------------------
    refill_rate = _safe_float(_get(ob, "depth_refill_rate", 0.0), 0.0)

    orderbook_block = [
        "Orderbook",
        f"bid_depth≈{_fmt_k(_get(ob, 'bid_depth_near', 0.0))} USDT; "
        f"ask_depth≈{_fmt_k(_get(ob, 'ask_depth_near', 0.0))} USDT; "
        f"spread≈{_fmt_num(_get(ob, 'spread_percent', 0.0), 3)}%",
        f"imbalance≈{_fmt_num(_get(ob, 'depth_imbalance_near', 0.5), 3)}; refill_rate≈{_fmt_k(refill_rate)}",
    ]

    # -------------------------
    # Context / status (minimal)
    # -------------------------
    status_code = _get(_get(st, "status_code"), "value", "UNKNOWN")
    if bool(_get(st, "delist_soon", False)):
        status_code = f"{status_code} / delist_soon"

    htf_trend = _get(_get(ctx, "htf_trend"), "value", "range")
    regime = _get(_get(ctx, "market_regime"), "value", "normal")
    liq_tier = _get(_get(ctx, "liquidity_tier"), "value", "mid")
    spread_risk = _get(_get(ctx, "spread_risk"), "value", "normal")
    cap = _safe_float(_get(ctx, "capacity_usdt", 0.0))

    context_block = [
        "Context",
        f"HTF trend={htf_trend}; HTF ret 4h/24h={_fmt_pct(_get(ctx, 'htf_ret_4h', 0.0), 2)}/{_fmt_pct(_get(ctx, 'htf_ret_24h', 0.0), 2)}",
        f"regime={regime}; liquidity={liq_tier}; spread_risk={spread_risk}; capacity≈{_fmt_k(cap)} USDT",
        f"status={status_code}",
    ]

    # -------------------------
    # Build final
    # -------------------------
    lines: List[str] = [border]
    lines.append(f"{symbol} @ {ts.strftime('%Y-%m-%d %H:%M:%S')} UTC")
    lines.append("")

    lines.extend(market_block)
    lines.append("")

    lines.extend(price_block)
    lines.append("")

    lines.extend(poc_block)
    lines.append("")

    lines.extend(absorption_block)
    lines.append("")

    lines.extend(cvd_oi_block)
    lines.append("")

    lines.extend(futures_block)
    lines.append("")

    lines.extend(walls_stops_block)
    lines.append("")

    lines.extend(orderbook_block)
    lines.append("")

    lines.extend(context_block)

    fund_lines = _fundamentals_cmc_block(fundamentals)
    if fund_lines:
        lines.append("")
        lines.extend(fund_lines)

    lines.append(border)
    return "\n".join(lines)


__all__ = [
    "build_signal_snapshot",
    "build_signal_snapshot_payload",
    "build_gb_snapshot_features",
]
