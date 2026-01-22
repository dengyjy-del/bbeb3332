# src/bot/decision.py
from __future__ import annotations

import collections
import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Deque, Dict, Optional, Tuple

from .analytics import build_feature_set, calc_scenario_scores, pick_best_scenario
from .config import Settings
from .episode_collector import CollectedEpisode, EpisodeCollector
from .fundamentals import FundamentalsService, FundamentalsSnapshot
from .learning import KNNLearningEngine, LearningPrediction
from .market_state import MarketState
from .models import (
    FeatureSet,
    ScenarioScores,
    ScenarioType,
    ScoreComponents,
    Signal,
    SignalStage,
    SignalStyle,
)
from .signal_snapshot import build_signal_snapshot

logger = logging.getLogger(__name__)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _sf(x: Any, default: float = 0.0) -> float:
    """Safe-float helper to avoid None/NaN/inf poisoning."""
    try:
        v = float(x)
        if v != v:  # NaN
            return default
        if v in (float("inf"), float("-inf")):
            return default
        return v
    except Exception:
        return default


def _safe_ratio(a: float, b: float) -> float:
    a = _sf(a, 0.0)
    b = _sf(b, 0.0)
    if b <= 0.0 and a <= 0.0:
        return 1.0
    if b <= 0.0:
        return float("inf")
    return a / b


def _safe_ratio_finite(a: float, b: float, *, default: float = 0.0, cap: float = 999.0) -> float:
    """
    Safe ratio, but always returns a finite float:
      - if inf/NaN -> default
      - cap upper bound (to keep payload stable)
    """
    r = _safe_ratio(a, b)
    r = _sf(r, default)
    if cap > 0:
        r = max(-cap, min(cap, r))
    return float(r)


def _scenario_to_str(scenario: Any) -> str:
    try:
        v = getattr(scenario, "value", None)
        if isinstance(v, str) and v:
            return v
    except Exception:
        pass
    return str(scenario) if scenario is not None else "unknown"


def _scenario_style_and_ttl(scenario: ScenarioType) -> Tuple[SignalStyle, int]:
    if scenario in (
        ScenarioType.PUMP_START,
        ScenarioType.DUMP_START,
        ScenarioType.LIQUIDATION_SLAM_SHORT,
        ScenarioType.PUMP_OVERHEAT,
        ScenarioType.DUMP_OVERHEAT,
        ScenarioType.SHORT_SQUEEZE_RISK,
    ):
        style = SignalStyle.SCALP
    else:
        style = SignalStyle.SWING

    if scenario in (ScenarioType.PUMP_START, ScenarioType.DUMP_START, ScenarioType.LIQUIDATION_SLAM_SHORT):
        ttl = 10
    elif scenario in (ScenarioType.PUMP_OVERHEAT, ScenarioType.DUMP_OVERHEAT, ScenarioType.SHORT_SQUEEZE_RISK):
        ttl = 20
    else:
        ttl = 60

    return style, ttl


def _stage_for_score(scenario: ScenarioType, score: float, settings: Settings) -> SignalStage:
    th_cfg = settings.signal_limits.score_thresholds

    if scenario == ScenarioType.PUMP_START:
        th = th_cfg.pump_start
    elif scenario == ScenarioType.PUMP_OVERHEAT:
        th = th_cfg.pump_overheat
    elif scenario == ScenarioType.SILENT_ACCUMULATION:
        th = th_cfg.silent_accumulation
    elif scenario == ScenarioType.SILENT_DISTRIBUTION:
        th = th_cfg.silent_distribution
    elif scenario == ScenarioType.DUMP_START:
        th = th_cfg.dump_start
    elif scenario == ScenarioType.DUMP_OVERHEAT:
        th = th_cfg.dump_overheat
    elif scenario == ScenarioType.SHORT_TREND:
        th = th_cfg.short_trend
    elif scenario == ScenarioType.SHORT_SQUEEZE_RISK:
        th = th_cfg.short_squeeze_risk
    else:
        th = th_cfg.liquidation_slam_short

    th = max(0.0, min(_sf(th, 0.0), 0.99))
    score = max(0.0, min(_sf(score, 0.0), 1.0))

    if score <= th:
        return SignalStage.EARLY

    norm = (score - th) / max(1e-6, 1.0 - th)
    if norm < 0.33:
        return SignalStage.EARLY
    if norm < 0.66:
        return SignalStage.MATURE
    return SignalStage.LATE


def _fmt_pct(x: Any) -> str:
    return f"{_sf(x, 0.0):+.2f}%"


def _fmt_funding_pct(x: Any) -> str:
    # funding_rate is a decimal fraction (e.g., 0.00005 == 0.005%)
    return f"{(_sf(x, 0.0) * 100.0):+.4f}%"


def _poc_bucket(loc: float) -> str:
    loc = _sf(loc, 0.0)
    if loc <= 0.33:
        return "low"
    if loc >= 0.66:
        return "high"
    return "mid"


def _vol_regime_str(raw: Any) -> str:
    """
    Нужен именно строковый режим (как в snapshot: normal/low/high).
    В payload мы оставляем и строку, и числовую версию (для ML).
    """
    if isinstance(raw, str) and raw.strip():
        return raw.strip().lower()
    v = _sf(raw, 0.0)
    if v <= -0.5:
        return "low"
    if v >= 0.5:
        return "high"
    return "normal"


def _fund_get_any(fund: Optional[FundamentalsSnapshot], names: Tuple[str, ...], default: Any = None) -> Any:
    if fund is None:
        return default
    for n in names:
        try:
            if hasattr(fund, n):
                v = getattr(fund, n)
                if v is not None:
                    return v
        except Exception:
            continue
    return default


def _obj_get_any(obj: Any, names: Tuple[str, ...], default: Any = None) -> Any:
    """
    Best-effort getter for dataclass/objects with evolving field names.
    """
    if obj is None:
        return default
    for n in names:
        try:
            if hasattr(obj, n):
                v = getattr(obj, n)
                if v is not None:
                    return v
        except Exception:
            continue
    return default


# ============================================================
#  GB details (step 11): normalize + merge into Signal.details
# ============================================================

_GB_ALLOWED_TOP_KEYS = {
    "side",
    "horizon_min",
    "horizon",
    "H",
    "entry",
    "entry_price",
    "tp",
    "sl",
    "p_win",
    "prob",
    "expected",
    "exp",
    "model_version",
    "model",
    "top_factors",
    "factors",
    "reason",
    "notes",
    "episode_id",
    "episode_key",
}


def _normalize_gb_block(gb: Any) -> Optional[Dict[str, Any]]:
    """
    Приводит GB-рекомендацию к стабильному dict-формату:
      details["gb"] = {
         "side": "long"/"short",
         "horizon_min": 60,
         "entry": ...,
         "tp": ...,
         "sl": ...,
         "p_win": 0.73,
         "expected": {...},
         "top_factors": [...],
         "model_version": "vX",
         "episode_id"/"episode_key": ...
      }
    """
    if gb is None:
        return None

    if isinstance(gb, dict):
        raw = gb
    else:
        try:
            raw = dict(getattr(gb, "__dict__", {}) or {})
        except Exception:
            raw = {}

    if not isinstance(raw, dict) or not raw:
        return None

    out: Dict[str, Any] = {}

    for k, v in raw.items():
        if not isinstance(k, str):
            continue
        kk = k.strip()
        if not kk:
            continue
        if kk in _GB_ALLOWED_TOP_KEYS:
            out[kk] = v

    if "H" in out and "horizon_min" not in out:
        try:
            out["horizon_min"] = int(_sf(out.get("H"), 0.0))
        except Exception:
            pass

    if "horizon" in out and "horizon_min" not in out:
        try:
            out["horizon_min"] = int(_sf(out.get("horizon"), 0.0))
        except Exception:
            pass

    if "entry_price" in out and "entry" not in out:
        out["entry"] = out.get("entry_price")

    if "prob" in out and "p_win" not in out:
        out["p_win"] = out.get("prob")

    if "side" in out:
        try:
            s = str(out["side"]).strip().lower()
            if s in ("buy", "long", "l"):
                out["side"] = "long"
            elif s in ("sell", "short", "s"):
                out["side"] = "short"
            else:
                out["side"] = s
        except Exception:
            pass

    if "horizon_min" in out:
        try:
            out["horizon_min"] = int(_sf(out["horizon_min"], 0.0))
        except Exception:
            pass

    for f in ("entry", "tp", "sl"):
        if f in out:
            out[f] = _sf(out.get(f), 0.0)

    if "p_win" in out:
        out["p_win"] = float(max(0.0, min(1.0, _sf(out.get("p_win"), 0.0))))

    for k in ("expected", "top_factors", "reason", "notes"):
        if k in out:
            try:
                _ = str(out[k]) if out[k] is not None else None
            except Exception:
                out[k] = None

    return out or None


def _merge_gb_into_details(details: Dict[str, Any], gb: Any, *, overwrite: bool = False) -> None:
    gb_norm = _normalize_gb_block(gb)
    if gb_norm is None:
        return

    cur = details.get("gb")
    if isinstance(cur, dict) and cur and not overwrite:
        for k, v in gb_norm.items():
            if k not in cur or cur.get(k) in (None, "", 0, 0.0):
                cur[k] = v
        details["gb"] = cur
        return

    details["gb"] = gb_norm


# ============================================================
#  episode_payload builder (gb.01..gb.59 + service fields)
# ============================================================

def _ensure_episode_payload_keys(
    payload: Dict[str, Any],
    *,
    symbol: str,
    ts: datetime,
    scenario: Any,
    features: FeatureSet,
    fund: Optional[FundamentalsSnapshot],
) -> Dict[str, Any]:
    """
    Гарантируем, что в episode_payload присутствуют пункты 1–59 (gb.01..gb.59),
    плюс служебные и совместимые pv/dt/ob/fut/ctx/fund ключи.

    Дополнительно:
      - OI в USDT: fut.oi_usdt = fut.oi * pv.last_price
      - OI/vol24h (Bybit vol24h USDT): fut.oi_over_vol24h

    NEW (Block C):
      - Bybit Long/Short (account ratio): fut.ls_buy_ratio, fut.ls_sell_ratio, fut.long_short_ratio
        (заполняется из FuturesFeatures; если нет — безопасные дефолты)
    """
    pv = features.price_volume
    dt = features.delta
    ob = features.orderbook
    fut = features.futures
    ctx = features.context
    vol = getattr(features, "volatility", None) or getattr(features, "vol", None)

    last_price = _sf(getattr(pv, "last_price", 0.0))
    ret_1m = _sf(getattr(pv, "ret_1m", 0.0))
    ret_3m = _sf(getattr(pv, "ret_3m", 0.0))
    ret_5m = _sf(getattr(pv, "ret_5m", 0.0))
    ret_15m = _sf(getattr(pv, "ret_15m", 0.0))
    ret_60m = _sf(getattr(pv, "ret_60m", 0.0))
    ret_180m = _sf(getattr(pv, "ret_180m", 0.0))
    ret_240m = _sf(getattr(pv, "ret_240m", 0.0))
    ret_1440m = _sf(getattr(pv, "ret_1440m", 0.0))

    vol_spike_1m = _sf(getattr(pv, "volume_spike_1m", 0.0))
    vol_spike_5m = _sf(getattr(pv, "volume_spike_5m", 0.0))
    vol_spike_15m = _sf(getattr(pv, "volume_spike_15m", 0.0))
    vol24h_bybit = _sf(getattr(pv, "volume_24h", 0.0))

    poc_loc = _sf(getattr(pv, "poc_location", 0.0))

    compression = _sf(getattr(vol, "compression", 0.0)) if vol is not None else _sf(getattr(ctx, "compression", 0.0))
    v2r = _sf(getattr(vol, "volume_to_range_ratio", 0.0)) if vol is not None else _sf(getattr(ctx, "volume_to_range_ratio", 0.0))
    price_impact = _sf(getattr(vol, "price_impact", 0.0)) if vol is not None else _sf(getattr(ctx, "price_impact", 0.0))
    atr_15m = _sf(getattr(vol, "atr_15m", 0.0)) if vol is not None else 0.0
    sigma_15m = _sf(getattr(vol, "sigma_15m", 0.0)) if vol is not None else 0.0

    delta_5m = _sf(getattr(dt, "delta_5m", 0.0))
    delta_60m = _sf(getattr(dt, "delta_60m", 0.0))
    cum_delta_60m = _sf(getattr(dt, "cumulative_delta_60m", 0.0))
    cvd_slope_30m = _sf(getattr(dt, "cvd_slope_30m", 0.0))
    cvd_slope_60m = _sf(getattr(dt, "cvd_slope_60m", 0.0))
    div_flags = _sf(getattr(dt, "divergence_flags", 0.0))

    oi_contracts = _sf(getattr(fut, "open_interest", 0.0))
    oi_ch_5m = _sf(getattr(fut, "open_interest_change_5m", 0.0))
    oi_ch_15m = _sf(getattr(fut, "open_interest_change_15m", 0.0))
    oi_ch_60m = _sf(getattr(fut, "open_interest_change_60m", 0.0))
    oi_z = _sf(getattr(fut, "open_interest_zscore", 0.0))

    oi2p_15m = _sf(getattr(fut, "oi_to_price_ratio_15m", 0.0))
    oi2p_60m = _sf(getattr(fut, "oi_to_price_ratio_60m", 0.0))
    oi_acc = _sf(getattr(fut, "oi_accumulation_score", 0.0))

    funding = _sf(getattr(fut, "funding_rate", 0.0))
    funding_ch_30m = _sf(getattr(fut, "funding_change_30m", 0.0))
    funding_turn_flag = bool(getattr(fut, "funding_turn_flag", False))

    basis = _sf(getattr(fut, "basis_percent", 0.0))
    basis_ch_15m = _sf(getattr(fut, "basis_change_15m", 0.0))

    liq_long_1m = _sf(getattr(fut, "liq_long_1m_usdt", 0.0))
    liq_short_1m = _sf(getattr(fut, "liq_short_1m_usdt", 0.0))

    # --- NEW: Bybit Long/Short account ratio fields (best-effort names) ---
    ls_buy_ratio = _sf(_obj_get_any(fut, ("ls_buy_ratio", "buy_ratio", "long_ratio", "longShortBuyRatio"), 0.0))
    ls_sell_ratio = _sf(_obj_get_any(fut, ("ls_sell_ratio", "sell_ratio", "short_ratio", "longShortSellRatio"), 0.0))
    ls_ratio = _sf(_obj_get_any(fut, ("long_short_ratio", "longShortRatio", "ls_ratio"), 0.0))
    if ls_ratio <= 0.0:
        ls_ratio = _safe_ratio_finite(ls_buy_ratio, ls_sell_ratio, default=0.0)

    wall_bid_s = _sf(getattr(ob, "wall_persistence_bid_s", 0.0))
    wall_ask_s = _sf(getattr(ob, "wall_persistence_ask_s", 0.0))
    wall_pull = _sf(getattr(ob, "wall_pull_event", 0.0))

    bid_depth = _sf(getattr(ob, "bid_depth_near", 0.0))
    ask_depth = _sf(getattr(ob, "ask_depth_near", 0.0))
    spread_pct = _sf(getattr(ob, "spread_percent", 0.0))
    imbalance = _sf(getattr(ob, "depth_imbalance_near", 0.0))
    refill_rate = _sf(getattr(ob, "depth_refill_rate", 0.0))

    dist_hi = _sf(getattr(ctx, "distance_to_recent_high", 0.0))
    dist_lo = _sf(getattr(ctx, "distance_to_recent_low", 0.0))
    breakout_pressure = _sf(getattr(ctx, "breakout_pressure", 0.0))

    btc_ret_5m = _sf(getattr(ctx, "btc_ret_5m", 0.0))
    alt_btc_div_1h = _sf(getattr(ctx, "alt_btc_divergence_1h", 0.0))
    corr_short = _sf(getattr(ctx, "correlation_short_window", 0.0))

    vol_regime_raw = getattr(ctx, "market_volatility_regime", None)
    vol_regime_s = _vol_regime_str(vol_regime_raw)

    htf_trend = getattr(ctx, "htf_trend", None)
    if htf_trend is not None:
        try:
            htf_trend = getattr(htf_trend, "value", htf_trend)
        except Exception:
            pass
    htf_trend_s = str(htf_trend).strip().lower() if htf_trend is not None else "na"
    capacity_usdt = _sf(getattr(ctx, "capacity_usdt", 0.0))

    mcap_usd = _sf(_fund_get_any(fund, ("market_cap_usd", "mcap_usd"), 0.0), 0.0)
    fdv_usd = _sf(_fund_get_any(fund, ("fdv_usd", "fully_diluted_market_cap_usd", "fully_diluted_market_cap"), 0.0), 0.0)
    age_days = _sf(_fund_get_any(fund, ("age_days", "asset_age_days"), 0.0), 0.0)
    rank = _sf(_fund_get_any(fund, ("rank", "cmc_rank"), 0.0), 0.0)

    cmc_vol24h_usd = _sf(_fund_get_any(fund, ("volume_24h_usd", "vol24h_usd", "volume_24h"), 0.0), 0.0)
    vol_mcap_24h_pct = _fund_get_any(fund, ("vol_mcap_24h_pct", "vol_mcap_24h_percent"), None)
    if vol_mcap_24h_pct is None:
        vol_mcap_24h_pct = (cmc_vol24h_usd / mcap_usd * 100.0) if mcap_usd > 0 else 0.0
    vol_mcap_24h_pct = _sf(vol_mcap_24h_pct, 0.0)

    oi_usdt = (oi_contracts * last_price) if (oi_contracts > 0 and last_price > 0) else 0.0
    oi_over_vol24h = (oi_usdt / vol24h_bybit) if vol24h_bybit > 0 else 0.0

    payload["symbol"] = symbol
    payload["ts"] = ts.isoformat()
    payload["scenario"] = _scenario_to_str(scenario)

    payload["pv.last_price"] = last_price
    payload["pv.ret_1m"] = ret_1m
    payload["pv.ret_3m"] = ret_3m
    payload["pv.ret_5m"] = ret_5m
    payload["pv.ret_15m"] = ret_15m
    payload["pv.ret_60m"] = ret_60m
    payload["pv.ret_180m"] = ret_180m
    payload["pv.ret_240m"] = ret_240m
    payload["pv.ret_1440m"] = ret_1440m
    payload["pv.volume_spike_1m"] = vol_spike_1m
    payload["pv.volume_spike_5m"] = vol_spike_5m
    payload["pv.volume_spike_15m"] = vol_spike_15m
    payload["pv.volume_24h"] = vol24h_bybit
    payload["pv.poc_location"] = poc_loc

    payload["dt.delta_5m"] = delta_5m
    payload["dt.delta_60m"] = delta_60m
    payload["dt.cum_delta_60m"] = cum_delta_60m
    payload["dt.cvd_slope_30m"] = cvd_slope_30m
    payload["dt.cvd_slope_60m"] = cvd_slope_60m
    payload["dt.divergence_flags"] = div_flags

    payload["ob.bid_depth_near"] = bid_depth
    payload["ob.ask_depth_near"] = ask_depth
    payload["ob.spread_percent"] = spread_pct
    payload["ob.depth_imbalance_near"] = imbalance
    payload["ob.wall_persistence_bid_s"] = wall_bid_s
    payload["ob.wall_persistence_ask_s"] = wall_ask_s
    payload["ob.wall_pull_event"] = wall_pull
    payload["ob.depth_refill_rate"] = refill_rate

    payload["fut.oi"] = oi_contracts
    payload["fut.oi_change_5m"] = oi_ch_5m
    payload["fut.oi_change_15m"] = oi_ch_15m
    payload["fut.oi_change_60m"] = oi_ch_60m
    payload["fut.oi_zscore"] = oi_z
    payload["fut.oi_to_price_ratio_15m"] = oi2p_15m
    payload["fut.oi_to_price_ratio_60m"] = oi2p_60m
    payload["fut.oi_accumulation_score"] = oi_acc
    payload["fut.funding_rate"] = funding
    payload["fut.funding_change_30m"] = funding_ch_30m
    payload["fut.funding_turn_flag"] = 1 if funding_turn_flag else 0
    payload["fut.basis_percent"] = basis
    payload["fut.basis_change_15m"] = basis_ch_15m
    payload["fut.liq_long_1m_usdt"] = liq_long_1m
    payload["fut.liq_short_1m_usdt"] = liq_short_1m

    # --- NEW: long/short ratios as separate payload keys (for GradientStore columns later) ---
    payload["fut.ls_buy_ratio"] = _sf(ls_buy_ratio, 0.0)
    payload["fut.ls_sell_ratio"] = _sf(ls_sell_ratio, 0.0)
    payload["fut.long_short_ratio"] = _sf(ls_ratio, 0.0)

    payload["fut.oi_usdt"] = _sf(oi_usdt, 0.0)
    payload["fut.oi_over_vol24h"] = _sf(oi_over_vol24h, 0.0)

    payload["ctx.btc_ret_5m"] = btc_ret_5m
    payload["ctx.alt_btc_divergence_1h"] = alt_btc_div_1h
    payload["ctx.correlation_short_window"] = corr_short

    mvr_raw = getattr(ctx, "market_volatility_regime", None)
    if isinstance(mvr_raw, str):
        mvr_num = {"low": -1.0, "normal": 0.0, "high": 1.0}.get(mvr_raw.strip().lower(), 0.0)
    else:
        mvr_num = _sf(mvr_raw, 0.0)
    payload["ctx.market_volatility_regime"] = _sf(mvr_num, 0.0)
    payload["ctx.vol_regime"] = vol_regime_s

    payload["ctx.distance_to_recent_high"] = dist_hi
    payload["ctx.distance_to_recent_low"] = dist_lo
    payload["ctx.breakout_pressure"] = breakout_pressure
    payload["ctx.htf_trend"] = htf_trend_s
    payload["ctx.capacity_usdt"] = capacity_usdt

    if vol is not None:
        payload["vol.sigma_15m"] = sigma_15m
        payload["vol.atr_15m"] = atr_15m
        payload["vol.compression"] = compression
        payload["vol.volume_to_range_ratio"] = v2r
        payload["vol.price_impact"] = price_impact
    else:
        payload.setdefault("vol.sigma_15m", sigma_15m)
        payload.setdefault("vol.atr_15m", atr_15m)
        payload.setdefault("vol.compression", compression)
        payload.setdefault("vol.volume_to_range_ratio", v2r)
        payload.setdefault("vol.price_impact", price_impact)

    payload["fund.market_cap_usd"] = mcap_usd
    payload["fund.fdv_usd"] = fdv_usd
    payload["fund.age_days"] = age_days
    payload["fund.rank"] = rank
    payload["fund.volume_24h_usd"] = cmc_vol24h_usd
    payload["fund.vol_mcap_24h_pct"] = vol_mcap_24h_pct

    gb: Dict[str, Any] = {}

    def _k(n: int, name: str) -> str:
        return f"gb.{n:02d}_{name}"

    gb[_k(1, "symbol")] = symbol
    gb[_k(2, "scenario")] = _scenario_to_str(scenario)
    gb[_k(3, "ts_iso")] = ts.isoformat()
    gb[_k(4, "move_60m_pct")] = ret_60m
    gb[_k(5, "move_180m_pct")] = ret_180m
    gb[_k(6, "vol_spike_5m")] = vol_spike_5m
    gb[_k(7, "funding_pct")] = funding * 100.0
    gb[_k(8, "oi_change_60m_pct")] = oi_ch_60m
    gb[_k(9, "corr_btc")] = corr_short
    gb[_k(10, "mcap_usd")] = mcap_usd
    gb[_k(11, "age_days")] = age_days
    gb[_k(12, "rank")] = rank
    gb[_k(13, "btc_ret_5m_pct")] = btc_ret_5m
    gb[_k(14, "alt_btc_div_1h_pct")] = alt_btc_div_1h
    gb[_k(15, "corr_short")] = corr_short
    gb[_k(16, "vol_regime")] = vol_regime_s
    # Keep contract: gb.17 reserved, but now we can safely stash ls_ratio (float) without changing numbering.
    gb[_k(17, "reserved")] = _sf(ls_ratio, 0.0)
    gb[_k(18, "ret_1m_3m_5m_pct")] = [ret_1m, ret_3m, ret_5m]
    gb[_k(19, "ret_15m_60m_pct")] = [ret_15m, ret_60m]
    gb[_k(20, "ret_4h_24h_pct")] = [ret_240m, ret_1440m]
    gb[_k(21, "vol24h_bybit_usdt")] = vol24h_bybit
    gb[_k(22, "vol_spike_1m_5m_15m")] = [vol_spike_1m, vol_spike_5m, vol_spike_15m]
    gb[_k(23, "poc_location")] = poc_loc
    gb[_k(24, "compression")] = compression
    gb[_k(25, "volume_to_range_ratio")] = v2r
    gb[_k(26, "price_impact")] = price_impact
    gb[_k(27, "atr_15m")] = atr_15m
    gb[_k(28, "sigma_15m")] = sigma_15m
    gb[_k(29, "delta_5m")] = delta_5m
    gb[_k(30, "delta_60m")] = delta_60m
    gb[_k(31, "cum_delta_60m")] = cum_delta_60m
    gb[_k(32, "cvd_slope_30m_60m")] = [cvd_slope_30m, cvd_slope_60m]
    gb[_k(33, "div_flags")] = div_flags
    gb[_k(34, "oi_contracts")] = oi_contracts
    gb[_k(35, "d_oi_5m_15m_60m_pct")] = [oi_ch_5m, oi_ch_15m, oi_ch_60m]
    gb[_k(36, "oi_z")] = oi_z
    gb[_k(37, "oi_to_price_15m_60m")] = [oi2p_15m, oi2p_60m]
    gb[_k(38, "oi_acc")] = oi_acc
    gb[_k(39, "funding_pct_repeat")] = funding * 100.0
    gb[_k(40, "d_funding_30m")] = funding_ch_30m
    gb[_k(41, "turn")] = "y" if funding_turn_flag else "n"
    gb[_k(42, "basis_pct")] = basis
    gb[_k(43, "d_basis_15m")] = basis_ch_15m
    gb[_k(44, "liq_1m_L_S_usdt")] = [liq_long_1m, liq_short_1m]
    gb[_k(45, "wall_persist_bid_ask_s")] = [wall_bid_s, wall_ask_s]
    gb[_k(46, "wall_pull")] = wall_pull
    gb[_k(47, "dist_to_high_low")] = [dist_hi, dist_lo]
    gb[_k(48, "breakout_pressure")] = breakout_pressure
    gb[_k(49, "bid_depth_usdt")] = bid_depth
    gb[_k(50, "ask_depth_usdt")] = ask_depth
    gb[_k(51, "spread_pct")] = spread_pct
    gb[_k(52, "imbalance")] = imbalance
    gb[_k(53, "refill_rate")] = refill_rate
    gb[_k(54, "htf_trend")] = htf_trend_s
    gb[_k(55, "htf_ret_4h_24h_pct")] = [ret_240m, ret_1440m]
    gb[_k(56, "capacity_usdt")] = capacity_usdt
    gb[_k(57, "fdv_usd")] = fdv_usd
    gb[_k(58, "vol24h_cmc_usd")] = cmc_vol24h_usd
    gb[_k(59, "vol_mcap_24h_pct")] = vol_mcap_24h_pct

    for kk, vv in gb.items():
        payload[kk] = vv

    return payload


def _build_episode_payload(
    *,
    symbol: str,
    ts: datetime,
    scenario: Any,
    features: FeatureSet,
    scores: ScenarioScores,
    components: ScoreComponents,
    fund: Optional[FundamentalsSnapshot],
) -> Dict[str, Any]:
    pv = features.price_volume
    dt = features.delta
    ob = features.orderbook
    fut = features.futures
    ctx = features.context
    vol = getattr(features, "volatility", None) or getattr(features, "vol", None)

    spot_available = getattr(ctx, "spot_available", None)
    if spot_available is None:
        spot_available = True
    data_quality = getattr(ctx, "data_quality", None) or ("full" if bool(spot_available) else "partial")

    # --- NEW: Bybit Long/Short ratio fields (best-effort names) ---
    ls_buy_ratio = _sf(_obj_get_any(fut, ("ls_buy_ratio", "buy_ratio", "long_ratio", "longShortBuyRatio"), 0.0))
    ls_sell_ratio = _sf(_obj_get_any(fut, ("ls_sell_ratio", "sell_ratio", "short_ratio", "longShortSellRatio"), 0.0))
    ls_ratio = _sf(_obj_get_any(fut, ("long_short_ratio", "longShortRatio", "ls_ratio"), 0.0))
    if ls_ratio <= 0.0:
        ls_ratio = _safe_ratio_finite(ls_buy_ratio, ls_sell_ratio, default=0.0)

    payload: Dict[str, Any] = {
        "symbol": symbol,
        "ts": ts.isoformat(),
        "scenario": _scenario_to_str(scenario),
        "meta.spot_available": bool(spot_available),
        "meta.data_quality": str(data_quality),
        "ctx.spot_available": bool(spot_available),
        "ctx.data_quality": str(data_quality),
        "pv.last_price": _sf(getattr(pv, "last_price", 0.0)),
        "pv.ret_1m": _sf(getattr(pv, "ret_1m", 0.0)),
        "pv.ret_3m": _sf(getattr(pv, "ret_3m", 0.0)),
        "pv.ret_5m": _sf(getattr(pv, "ret_5m", 0.0)),
        "pv.ret_15m": _sf(getattr(pv, "ret_15m", 0.0)),
        "pv.ret_60m": _sf(getattr(pv, "ret_60m", 0.0)),
        "pv.ret_180m": _sf(getattr(pv, "ret_180m", 0.0)),
        "pv.ret_240m": _sf(getattr(pv, "ret_240m", 0.0)),
        "pv.ret_1440m": _sf(getattr(pv, "ret_1440m", 0.0)),
        "pv.volume_spike_1m": _sf(getattr(pv, "volume_spike_1m", 0.0)),
        "pv.volume_spike_5m": _sf(getattr(pv, "volume_spike_5m", 0.0)),
        "pv.volume_spike_15m": _sf(getattr(pv, "volume_spike_15m", 0.0)),
        "pv.volume_24h": _sf(getattr(pv, "volume_24h", 0.0)),
        "pv.poc_location": _sf(getattr(pv, "poc_location", 0.0)),
        "vol.sigma_15m": _sf(getattr(vol, "sigma_15m", 0.0)) if vol is not None else 0.0,
        "vol.atr_15m": _sf(getattr(vol, "atr_15m", 0.0)) if vol is not None else 0.0,
        "vol.compression": _sf(getattr(vol, "compression", 0.0)) if vol is not None else 0.0,
        "vol.volume_to_range_ratio": _sf(getattr(vol, "volume_to_range_ratio", 0.0)) if vol is not None else 0.0,
        "vol.price_impact": _sf(getattr(vol, "price_impact", 0.0)) if vol is not None else 0.0,
        "dt.delta_5m": _sf(getattr(dt, "delta_5m", 0.0)),
        "dt.delta_60m": _sf(getattr(dt, "delta_60m", 0.0)),
        "dt.cum_delta_60m": _sf(getattr(dt, "cumulative_delta_60m", 0.0)),
        "dt.cvd_slope_30m": _sf(getattr(dt, "cvd_slope_30m", 0.0)),
        "dt.cvd_slope_60m": _sf(getattr(dt, "cvd_slope_60m", 0.0)),
        "dt.divergence_flags": _sf(getattr(dt, "divergence_flags", 0.0)),
        "ob.bid_depth_near": _sf(getattr(ob, "bid_depth_near", 0.0)),
        "ob.ask_depth_near": _sf(getattr(ob, "ask_depth_near", 0.0)),
        "ob.spread_percent": _sf(getattr(ob, "spread_percent", 0.0)),
        "ob.depth_imbalance_near": _sf(getattr(ob, "depth_imbalance_near", 0.0)),
        "ob.wall_persistence_bid_s": _sf(getattr(ob, "wall_persistence_bid_s", 0.0)),
        "ob.wall_persistence_ask_s": _sf(getattr(ob, "wall_persistence_ask_s", 0.0)),
        "ob.wall_pull_event": _sf(getattr(ob, "wall_pull_event", 0.0)),
        "ob.depth_refill_rate": _sf(getattr(ob, "depth_refill_rate", 0.0)),
        "fut.oi": _sf(getattr(fut, "open_interest", 0.0)),
        "fut.oi_change_5m": _sf(getattr(fut, "open_interest_change_5m", 0.0)),
        "fut.oi_change_15m": _sf(getattr(fut, "open_interest_change_15m", 0.0)),
        "fut.oi_change_60m": _sf(getattr(fut, "open_interest_change_60m", 0.0)),
        "fut.oi_zscore": _sf(getattr(fut, "open_interest_zscore", 0.0)),
        "fut.funding_rate": _sf(getattr(fut, "funding_rate", 0.0)),
        "fut.basis_percent": _sf(getattr(fut, "basis_percent", 0.0)),
        "fut.basis_change_15m": _sf(getattr(fut, "basis_change_15m", 0.0)),
        "fut.oi_to_price_ratio_15m": _sf(getattr(fut, "oi_to_price_ratio_15m", 0.0)),
        "fut.oi_to_price_ratio_60m": _sf(getattr(fut, "oi_to_price_ratio_60m", 0.0)),
        "fut.oi_accumulation_score": _sf(getattr(fut, "oi_accumulation_score", 0.0)),
        "fut.funding_change_30m": _sf(getattr(fut, "funding_change_30m", 0.0)),
        "fut.funding_turn_flag": 1 if bool(getattr(fut, "funding_turn_flag", False)) else 0,
        "fut.liq_long_1m_usdt": _sf(getattr(fut, "liq_long_1m_usdt", 0.0)),
        "fut.liq_short_1m_usdt": _sf(getattr(fut, "liq_short_1m_usdt", 0.0)),
        # --- NEW: long/short ratio fields (separate keys) ---
        "fut.ls_buy_ratio": _sf(ls_buy_ratio, 0.0),
        "fut.ls_sell_ratio": _sf(ls_sell_ratio, 0.0),
        "fut.long_short_ratio": _sf(ls_ratio, 0.0),
        "ctx.btc_ret_5m": _sf(getattr(ctx, "btc_ret_5m", 0.0)),
        "ctx.alt_btc_divergence_1h": _sf(getattr(ctx, "alt_btc_divergence_1h", 0.0)),
        "ctx.correlation_short_window": _sf(getattr(ctx, "correlation_short_window", 0.0)),
        "ctx.distance_to_recent_high": _sf(getattr(ctx, "distance_to_recent_high", 0.0)),
        "ctx.distance_to_recent_low": _sf(getattr(ctx, "distance_to_recent_low", 0.0)),
        "ctx.breakout_pressure": _sf(getattr(ctx, "breakout_pressure", 0.0)),
        "cmp.trend": _sf(getattr(components, "trend_score", 0.0)),
        "cmp.orderflow": _sf(getattr(components, "orderflow_score", 0.0)),
        "cmp.oi": _sf(getattr(components, "oi_score", 0.0)),
        "cmp.liq": _sf(getattr(components, "liq_score", 0.0)),
        "score.max": _sf(
            max(
                _sf(getattr(scores, "pump_start_score", 0.0)),
                _sf(getattr(scores, "pump_overheat_score", 0.0)),
                _sf(getattr(scores, "silent_accumulation_score", 0.0)),
                _sf(getattr(scores, "silent_distribution_score", 0.0)),
                _sf(getattr(scores, "dump_start_score", 0.0)),
                _sf(getattr(scores, "dump_overheat_score", 0.0)),
                _sf(getattr(scores, "short_trend_score", 0.0)),
                _sf(getattr(scores, "short_squeeze_risk_score", 0.0)),
                _sf(getattr(scores, "liquidation_slam_short_score", 0.0)),
            )
        ),
    }

    if fund is not None:
        payload["fund.market_cap_usd"] = _sf(getattr(fund, "market_cap_usd", 0.0), 0.0)
        payload["fund.fdv_usd"] = _sf(getattr(fund, "fdv_usd", 0.0), 0.0)
        payload["fund.age_days"] = _sf(getattr(fund, "age_days", 0.0), 0.0)
        payload["fund.rank"] = _sf(getattr(fund, "rank", 0.0), 0.0)
    else:
        payload["fund.market_cap_usd"] = 0.0
        payload["fund.fdv_usd"] = 0.0
        payload["fund.age_days"] = 0.0
        payload["fund.rank"] = 0.0

    return _ensure_episode_payload_keys(
        payload,
        symbol=symbol,
        ts=ts,
        scenario=scenario,
        features=features,
        fund=fund,
    )


@dataclass(frozen=True)
class DecisionResult:
    scenario: ScenarioType
    scores: ScenarioScores
    components: ScoreComponents
    signal: Signal
    fundamentals: Optional[FundamentalsSnapshot]
    prediction: Optional[LearningPrediction]
    episode_payload: Optional[Dict[str, Any]] = None


def clamp01(x: float) -> float:
    x = _sf(x, 0.0)
    if x < 0.0:
        return 0.0
    if x > 1.0:
        return 1.0
    return x


class DecisionEngine:
    """
    Engine принятия решения о сигнале.

    Важно (spot optional):
      - Отсутствие spot НЕ должно блокировать сигнал.
      - Если data_quality=partial, делаем мягкую деградацию confidence/score,
        но не запрещаем сигнал полностью.

    Диагностика (step 7):
      - counters причин skip
      - last_stage / last_skip_reason / last_skip_symbol
      - логирование skip (с троттлингом, чтобы не спамить)
    """

    def __init__(
        self,
        *,
        settings: Settings,
        fundamentals: Optional[FundamentalsService] = None,
        learning: Optional[KNNLearningEngine] = None,
        collector: Optional[EpisodeCollector] = None,
        **kwargs: Any,
    ) -> None:
        self._settings = settings
        self._fund = fundamentals
        self._learning = learning
        self._collector = collector

        self._last_signal_ts_per_symbol: Dict[str, datetime] = {}
        self._recent_signals_ts: Deque[datetime] = collections.deque()

        # --- diagnostics
        self._skip_counts: Dict[str, int] = {}
        self._skip_counts_by_symbol: Dict[str, Dict[str, int]] = {}
        self._last_stage: str = "init"
        self._last_skip_reason: str = ""
        self._last_skip_symbol: str = ""
        self._last_skip_ts: Optional[datetime] = None
        self._skip_log_last: Dict[Tuple[str, str], datetime] = {}
        self._skip_log_min_interval_s: float = float(getattr(getattr(settings, "signal_limits", None), "skip_log_min_interval_s", 60.0) or 60.0)

    # --------------------------------------------------------
    # PUBLIC API (diagnostics)
    # --------------------------------------------------------

    @property
    def last_stage(self) -> str:
        return self._last_stage

    @property
    def last_skip_reason(self) -> str:
        return self._last_skip_reason

    @property
    def last_skip_symbol(self) -> str:
        return self._last_skip_symbol

    @property
    def last_skip_ts(self) -> Optional[datetime]:
        return self._last_skip_ts

    def get_skip_stats(self) -> Dict[str, Any]:
        """
        Lightweight stats snapshot (safe to call from main heartbeat if needed).
        """
        return {
            "last_stage": self._last_stage,
            "last_skip_reason": self._last_skip_reason,
            "last_skip_symbol": self._last_skip_symbol,
            "last_skip_ts": self._last_skip_ts.isoformat() if self._last_skip_ts else None,
            "skip_counts": dict(self._skip_counts),
        }

    # --------------------------------------------------------
    # PUBLIC API
    # --------------------------------------------------------

    def maybe_emit_signal(
        self,
        symbol: str,
        state: MarketState,
        now: Optional[datetime] = None,
    ) -> Optional[Signal]:
        now = now or _utc_now()

        self._mark_stage("build_feature_set")
        try:
            features = build_feature_set(symbol, now, state, self._settings)
        except Exception as e:  # noqa: BLE001
            self._skip(symbol, now, "build_feature_set_error", extra={"err": str(e)[:200]})
            return None

        res = self.maybe_decide(symbol=symbol, ts=now, features=features)
        if res is None:
            return None
        return res.signal

    def maybe_decide(
        self,
        *,
        symbol: str,
        ts: Optional[datetime],
        features: FeatureSet,
        payload_for_learning: Optional[Dict[str, Any]] = None,
    ) -> Optional[DecisionResult]:
        ts = ts or _utc_now()

        self._mark_stage("calc_scenario_scores")
        try:
            scores, components_by_scenario = calc_scenario_scores(features, self._settings)
        except Exception as e:  # noqa: BLE001
            self._skip(symbol, ts, "calc_scenario_scores_error", extra={"err": str(e)[:200]})
            return None

        self._mark_stage("pick_best_scenario")
        scenario = pick_best_scenario(scores, self._settings)
        if scenario is None:
            self._skip(symbol, ts, "no_scenario")
            return None

        components = components_by_scenario.get(scenario)
        if components is None:
            self._skip(symbol, ts, "no_components_for_scenario", extra={"scenario": _scenario_to_str(scenario)})
            return None

        # data quality
        self._mark_stage("data_quality")
        spot_available = True
        data_quality = "full"
        try:
            ctx = features.context
            st = features.status
            spot_available = bool(
                getattr(ctx, "spot_available", None)
                if getattr(ctx, "spot_available", None) is not None
                else getattr(st, "spot_available", True)
            )
            data_quality = str(
                getattr(ctx, "data_quality", None)
                if getattr(ctx, "data_quality", None) is not None
                else getattr(st, "data_quality", "full")
            )
        except Exception:
            spot_available = True
            data_quality = "full"

        if data_quality not in ("full", "partial"):
            data_quality = "partial" if spot_available is False else "full"

        self._mark_stage("liquidity_filters")
        if not self._passes_liquidity_filters(features, data_quality=data_quality):
            self._skip(symbol, ts, "liquidity_filter_fail", extra={"data_quality": data_quality})
            return None

        self._mark_stage("anti_spam")
        if not self._passes_anti_spam(symbol, ts):
            self._skip(symbol, ts, "anti_spam_block", extra={"data_quality": data_quality})
            return None

        self._mark_stage("score_adjust")
        raw_score_value = self._scenario_score(scenario, scores)
        score_value = float(raw_score_value)

        if data_quality == "partial":
            score_value = clamp01(score_value * 0.95)
            self._mark_stage("partial_minimum_data_check")
            if not self._has_minimum_perp_signal_data(features):
                self._skip(symbol, ts, "partial_minimum_data_fail")
                return None

        fund_snap: Optional[FundamentalsSnapshot] = None
        pred: Optional[LearningPrediction] = None
        episode_payload: Optional[Dict[str, Any]] = None

        self._mark_stage("episode_collect_or_build_payload")
        if self._collector is not None:
            try:
                collected: CollectedEpisode = self._collector.collect(
                    symbol=symbol,
                    ts=ts,
                    scenario=scenario,
                    features=features,
                    scores=scores,
                    components=components,
                    signal_score=score_value,
                    write_to_store=False,
                )
                fund_snap = collected.fund
                pred = collected.prediction
                episode_payload = collected.payload

                if episode_payload is not None:
                    episode_payload = _ensure_episode_payload_keys(
                        episode_payload,
                        symbol=symbol,
                        ts=ts,
                        scenario=scenario,
                        features=features,
                        fund=fund_snap,
                    )
            except Exception as e:  # noqa: BLE001
                # collector errors should not crash the loop; degrade gracefully
                self._skip(symbol, ts, "collector_collect_error", extra={"err": str(e)[:200]})
                fund_snap = self._safe_get_fundamentals(symbol)
                episode_payload = None
                pred = None
        else:
            fund_snap = self._safe_get_fundamentals(symbol)

            if payload_for_learning is not None:
                episode_payload = payload_for_learning
                episode_payload = _ensure_episode_payload_keys(
                    episode_payload,
                    symbol=symbol,
                    ts=ts,
                    scenario=scenario,
                    features=features,
                    fund=fund_snap,
                )
            else:
                try:
                    episode_payload = _build_episode_payload(
                        symbol=symbol,
                        ts=ts,
                        scenario=scenario,
                        features=features,
                        scores=scores,
                        components=components,
                        fund=fund_snap,
                    )
                except Exception as e:  # noqa: BLE001
                    self._skip(symbol, ts, "build_episode_payload_error", extra={"err": str(e)[:200]})
                    episode_payload = None

            if self._learning is not None and episode_payload is not None:
                self._mark_stage("learning_predict")
                try:
                    pred = self._learning.predict(episode_payload)
                except Exception as e:  # noqa: BLE001
                    logger.debug("learning.predict failed for %s: %s", symbol, e)
                    pred = None

        self._mark_stage("build_signal")
        try:
            sig = self._build_signal(
                symbol=symbol,
                ts=ts,
                scenario=scenario,
                features=features,
                scores=scores,
                components=components,
                fundamentals=fund_snap,
                prediction=pred,
                episode_payload=episode_payload,
                score_value_override=score_value,
                spot_available=spot_available,
                data_quality=data_quality,
            )
        except Exception as e:  # noqa: BLE001
            self._skip(symbol, ts, "build_signal_error", extra={"err": str(e)[:200]})
            return None

        self._mark_stage("register_signal")
        self._register_signal(symbol, ts)

        return DecisionResult(
            scenario=scenario,
            scores=scores,
            components=components,
            signal=sig,
            fundamentals=fund_snap,
            prediction=pred,
            episode_payload=episode_payload,
        )

    # --------------------------------------------------------
    # diagnostics helpers
    # --------------------------------------------------------

    def _mark_stage(self, name: str) -> None:
        self._last_stage = str(name)

    def _inc_skip(self, symbol: str, reason: str) -> None:
        self._skip_counts[reason] = int(self._skip_counts.get(reason, 0)) + 1
        by_sym = self._skip_counts_by_symbol.get(symbol)
        if by_sym is None:
            by_sym = {}
            self._skip_counts_by_symbol[symbol] = by_sym
        by_sym[reason] = int(by_sym.get(reason, 0)) + 1

    def _should_log_skip(self, symbol: str, reason: str, ts: datetime) -> bool:
        key = (symbol, reason)
        last = self._skip_log_last.get(key)
        if last is None:
            self._skip_log_last[key] = ts
            return True
        if (ts - last).total_seconds() >= self._skip_log_min_interval_s:
            self._skip_log_last[key] = ts
            return True
        return False

    def _skip(self, symbol: str, ts: datetime, reason: str, extra: Optional[Dict[str, Any]] = None) -> None:
        self._last_skip_reason = str(reason)
        self._last_skip_symbol = str(symbol)
        self._last_skip_ts = ts
        self._inc_skip(symbol, reason)

        if self._should_log_skip(symbol, reason, ts):
            fields = {
                "symbol": symbol,
                "reason": reason,
                "last_stage": self._last_stage,
            }
            if extra:
                fields.update(extra)
            logger.info("DECISION SKIP: %s", fields)
        else:
            logger.debug("DECISION SKIP(throttled): symbol=%s reason=%s last_stage=%s", symbol, reason, self._last_stage)

    # --------------------------------------------------------
    # filters
    # --------------------------------------------------------

    def _has_minimum_perp_signal_data(self, features: FeatureSet) -> bool:
        try:
            pv = features.price_volume
            ob = features.orderbook
            fut = features.futures
            dt = features.delta

            trades_hint = (
                _sf(getattr(pv, "volume_1m", 0.0)) > 0
                or _sf(getattr(pv, "volume_5m", 0.0)) > 0
                or _sf(getattr(pv, "volume_15m", 0.0)) > 0
            )

            depth = _sf(getattr(ob, "bid_depth_near", 0.0)) + _sf(getattr(ob, "ask_depth_near", 0.0))
            ob_hint = depth > 0.0

            oi_hint = _sf(getattr(fut, "open_interest", 0.0)) > 0.0 or _sf(getattr(fut, "open_interest_zscore", 0.0)) != 0.0
            delta_hint = _sf(getattr(dt, "delta_5m", 0.0)) != 0.0 or _sf(getattr(dt, "delta_60m", 0.0)) != 0.0

            return bool(trades_hint or ob_hint or oi_hint or delta_hint)
        except Exception:
            return True

    def _has_trades_or_oi_hint(self, features: FeatureSet) -> bool:
        try:
            pv = features.price_volume
            fut = features.futures
            trades_hint = (
                _sf(getattr(pv, "volume_1m", 0.0)) > 0
                or _sf(getattr(pv, "volume_5m", 0.0)) > 0
                or _sf(getattr(pv, "volume_15m", 0.0)) > 0
            )
            oi_hint = _sf(getattr(fut, "open_interest", 0.0)) > 0.0 or _sf(getattr(fut, "open_interest_zscore", 0.0)) != 0.0
            return bool(trades_hint or oi_hint)
        except Exception:
            return True

    def _passes_liquidity_filters(self, features: FeatureSet, *, data_quality: str) -> bool:
        lf = self._settings.liquidity_filters
        pv = features.price_volume
        ob = features.orderbook

        min_vol_24h = _sf(getattr(lf, "min_24h_quote_volume_usdt", 0.0))
        min_depth = _sf(getattr(lf, "min_orderbook_depth_usdt", 0.0))
        max_spread = _sf(getattr(lf, "max_spread_percent", 999.0))

        if data_quality == "partial":
            min_vol_24h *= 0.70
            min_depth *= 0.85

        vol24 = _sf(getattr(pv, "volume_24h", 0.0))
        depth_near = _sf(getattr(ob, "bid_depth_near", 0.0)) + _sf(getattr(ob, "ask_depth_near", 0.0))
        spread = _sf(getattr(ob, "spread_percent", 0.0))

        if depth_near < min_depth:
            return False
        if spread > max_spread:
            return False

        if vol24 < min_vol_24h:
            if data_quality == "partial" and vol24 <= 0.0:
                if not self._has_trades_or_oi_hint(features):
                    return False
                if not self._has_minimum_perp_signal_data(features):
                    return False
                return True
            return False

        return True

    def _passes_anti_spam(self, symbol: str, now: datetime) -> bool:
        limits = self._settings.signal_limits

        last_ts = self._last_signal_ts_per_symbol.get(symbol)
        if last_ts is not None:
            diff = (now - last_ts).total_seconds()
            if diff < getattr(limits, "min_seconds_between_signals_per_symbol", 30):
                return False

        one_minute_ago = now - timedelta(seconds=60)
        while self._recent_signals_ts and self._recent_signals_ts[0] < one_minute_ago:
            self._recent_signals_ts.popleft()

        if len(self._recent_signals_ts) >= getattr(limits, "max_signals_per_minute_total", 9999):
            return False

        return True

    def _register_signal(self, symbol: str, now: datetime) -> None:
        self._last_signal_ts_per_symbol[symbol] = now
        self._recent_signals_ts.append(now)

    # --------------------------------------------------------
    # fundamentals
    # --------------------------------------------------------

    def _safe_get_fundamentals(self, symbol: str) -> Optional[FundamentalsSnapshot]:
        if self._fund is None:
            return None
        try:
            return self._fund.get(symbol)
        except Exception as e:  # noqa: BLE001
            logger.debug("FundamentalsService.get failed for %s: %s", symbol, e)
            return None

    # --------------------------------------------------------
    # scoring helpers
    # --------------------------------------------------------

    def _scenario_score(self, scenario: ScenarioType, scores: ScenarioScores) -> float:
        if scenario == ScenarioType.PUMP_START:
            return _sf(getattr(scores, "pump_start_score", 0.0))
        if scenario == ScenarioType.PUMP_OVERHEAT:
            return _sf(getattr(scores, "pump_overheat_score", 0.0))
        if scenario == ScenarioType.SILENT_ACCUMULATION:
            return _sf(getattr(scores, "silent_accumulation_score", 0.0))
        if scenario == ScenarioType.SILENT_DISTRIBUTION:
            return _sf(getattr(scores, "silent_distribution_score", 0.0))
        if scenario == ScenarioType.DUMP_START:
            return _sf(getattr(scores, "dump_start_score", 0.0))
        if scenario == ScenarioType.DUMP_OVERHEAT:
            return _sf(getattr(scores, "dump_overheat_score", 0.0))
        if scenario == ScenarioType.SHORT_TREND:
            return _sf(getattr(scores, "short_trend_score", 0.0))
        if scenario == ScenarioType.SHORT_SQUEEZE_RISK:
            return _sf(getattr(scores, "short_squeeze_risk_score", 0.0))
        return _sf(getattr(scores, "liquidation_slam_short_score", 0.0))

    # --------------------------------------------------------
    # optional helper for main/router integration
    # --------------------------------------------------------

    @staticmethod
    def attach_gb(signal: Signal, gb: Any, *, overwrite: bool = False) -> None:
        """
        Safe hook for runtime (main.py): merges GB recommendation into Signal.details
        without breaking existing signals.
        """
        try:
            d = getattr(signal, "details", None)
            if not isinstance(d, dict):
                d = {}
            _merge_gb_into_details(d, gb, overwrite=overwrite)
            signal.details = d  # type: ignore[attr-defined]
        except Exception:
            return

    # --------------------------------------------------------
    # signal formatting
    # --------------------------------------------------------

    def _build_signal(
        self,
        *,
        symbol: str,
        ts: datetime,
        scenario: ScenarioType,
        features: FeatureSet,
        scores: ScenarioScores,
        components: ScoreComponents,
        fundamentals: Optional[FundamentalsSnapshot],
        prediction: Optional[LearningPrediction],
        episode_payload: Optional[Dict[str, Any]],
        score_value_override: Optional[float] = None,
        spot_available: bool = True,
        data_quality: str = "full",
    ) -> Signal:
        pv = features.price_volume
        dt = features.delta
        ob = features.orderbook
        fut = features.futures
        st = features.status
        ctx = features.context
        vol = getattr(features, "volatility", None) or getattr(features, "vol", None)

        style, ttl_minutes = _scenario_style_and_ttl(scenario)
        score_value = float(score_value_override) if score_value_override is not None else self._scenario_score(scenario, scores)

        total_score_for_stage = getattr(components, "total_score", None)
        if total_score_for_stage is None:
            total_score_for_stage = score_value
        else:
            if data_quality == "partial":
                total_score_for_stage = clamp01(_sf(total_score_for_stage, 0.0) * 0.95)

        stage = _stage_for_score(scenario, _sf(total_score_for_stage, 0.0), self._settings)

        pv_last_price = _sf(getattr(pv, "last_price", 0.0))
        pv_ret_3m = _sf(getattr(pv, "ret_3m", 0.0))
        pv_ret_5m = _sf(getattr(pv, "ret_5m", 0.0))
        pv_ret_60m = _sf(getattr(pv, "ret_60m", 0.0))
        pv_ret_240m = _sf(getattr(pv, "ret_240m", 0.0))
        pv_ret_1440m = _sf(getattr(pv, "ret_1440m", 0.0))
        pv_vol_spike_5m = _sf(getattr(pv, "volume_spike_5m", 0.0))
        pv_vol_spike_15m = _sf(getattr(pv, "volume_spike_15m", 0.0))

        oi_ch_5m = _sf(getattr(fut, "open_interest_change_5m", 0.0))
        oi_ch_15m = _sf(getattr(fut, "open_interest_change_15m", 0.0))
        oi_ch_60m = _sf(getattr(fut, "open_interest_change_60m", 0.0))

        funding = _sf(getattr(fut, "funding_rate", 0.0))
        basis = _sf(getattr(fut, "basis_percent", 0.0))

        liq_long_5m = _sf(getattr(fut, "long_liquidation_volume_5m", 0.0))
        liq_long_15m = _sf(getattr(fut, "long_liquidation_volume_15m", 0.0))
        liq_short_5m = _sf(getattr(fut, "short_liquidation_volume_5m", 0.0))
        liq_short_15m = _sf(getattr(fut, "short_liquidation_volume_15m", 0.0))

        liq_long_1m = _sf(getattr(fut, "liq_long_1m_usdt", 0.0))
        liq_short_1m = _sf(getattr(fut, "liq_short_1m_usdt", 0.0))

        refill_rate = _sf(getattr(ob, "depth_refill_rate", 0.0))
        poc_loc = _sf(getattr(pv, "poc_location", 0.0))
        poc_tag = _poc_bucket(poc_loc)

        dt_delta_5m = _sf(getattr(dt, "delta_5m", 0.0))
        dt_delta_60m = _sf(getattr(dt, "delta_60m", 0.0))
        dt_cum_60m = _sf(getattr(dt, "cumulative_delta_60m", 0.0))
        dt_sell_share_5m = _sf(getattr(dt, "sell_share_5m", 0.0))

        bid_depth = _sf(getattr(ob, "bid_depth_near", 0.0))
        ask_depth = _sf(getattr(ob, "ask_depth_near", 0.0))
        spread_pct = _sf(getattr(ob, "spread_percent", 0.0))

        btc_ret_5m = _sf(getattr(ctx, "btc_ret_5m", 0.0))
        alt_btc_div_1h = _sf(getattr(ctx, "alt_btc_divergence_1h", 0.0))
        corr_short = _sf(getattr(ctx, "correlation_short_window", 0.0))

        compression = _sf(getattr(vol, "compression", 0.0)) if vol is not None else 0.0

        # ----------------------------------------------------
        # NEW: Long/Short (buy/sell) ratios (Block C)
        # ----------------------------------------------------
        ls_buy_ratio = _sf(_obj_get_any(fut, ("ls_buy_ratio", "buy_ratio", "long_ratio", "longShortBuyRatio"), 0.0))
        ls_sell_ratio = _sf(_obj_get_any(fut, ("ls_sell_ratio", "sell_ratio", "short_ratio", "longShortSellRatio"), 0.0))
        ls_ratio = _sf(_obj_get_any(fut, ("long_short_ratio", "longShortRatio", "ls_ratio"), 0.0))
        if ls_ratio <= 0.0:
            ls_ratio = _safe_ratio_finite(ls_buy_ratio, ls_sell_ratio, default=0.0)

        if (ls_buy_ratio > 0.0) or (ls_sell_ratio > 0.0):
            ls_line = f"Long/Short (buy/sell): {ls_buy_ratio:.3f} / {ls_sell_ratio:.3f} (ratio={ls_ratio:.3f})"
        elif ls_ratio > 0.0:
            ls_line = f"Long/Short ratio: {ls_ratio:.3f}"
        else:
            ls_line = "Long/Short (buy/sell): n/a"

        # ----------------------------------------------------
        # MESSAGE
        # ----------------------------------------------------
        if scenario == ScenarioType.PUMP_START:
            title = f"{symbol} — PUMP START (LONG)"
            line1 = f"Move: 3m={_fmt_pct(pv_ret_3m)}, 5m={_fmt_pct(pv_ret_5m)} | vol_spike_5m=x{pv_vol_spike_5m:.2f}"
            line2 = f"OI(15m)={oi_ch_15m:+.1f}% | funding={_fmt_funding_pct(funding)} | bid/ask?{_safe_ratio(bid_depth, ask_depth):.2f}"
        elif scenario == ScenarioType.PUMP_OVERHEAT:
            title = f"{symbol} — PUMP OVERHEAT (SHORT/TP)"
            line1 = f"Move: 60m={_fmt_pct(pv_ret_60m)} | vol_spike_5m=x{pv_vol_spike_5m:.2f}"
            line2 = f"OI(60m)={oi_ch_60m:+.1f}% | funding={_fmt_funding_pct(funding)} | basis={basis:+.2f}%"
        elif scenario == ScenarioType.SILENT_ACCUMULATION:
            title = f"{symbol} — SILENT ACCUM (LONG/INSIDE)"
            line1 = f"Move: 60m={_fmt_pct(pv_ret_60m)} | OI(60m)={oi_ch_60m:+.1f}% | cum?(60m)={dt_cum_60m:+.0f}"
            line2 = f"funding={_fmt_funding_pct(funding)} | refill_rate?{refill_rate:,.0f} | compression={compression:.3f}"
        elif scenario == ScenarioType.SILENT_DISTRIBUTION:
            title = f"{symbol} — SILENT DISTR (SHORT)"
            status_hint = "TRADING"
            if not getattr(st, "is_trading", True) or getattr(st, "delist_soon", False):
                status_hint = f"{getattr(getattr(st, 'status_code', None), 'value', 'UNKNOWN')} / delist-risk"
            line1 = f"Move: 60m={_fmt_pct(pv_ret_60m)} | OI(60m)={oi_ch_60m:+.1f}% | cum?(60m)={dt_cum_60m:+.0f}"
            line2 = (
                f"funding={_fmt_funding_pct(funding)} | POC={poc_tag} ({poc_loc:.2f}) | "
                f"ask/bid?{_safe_ratio(ask_depth, bid_depth):.2f} | status={status_hint}"
            )
        elif scenario == ScenarioType.DUMP_START:
            title = f"{symbol} — DUMP START (SHORT)"
            line1 = f"Move: 3m={_fmt_pct(pv_ret_3m)} | vol_spike_5m=x{pv_vol_spike_5m:.2f} | ?(5m)={dt_delta_5m:+.0f}"
            line2 = f"OI(5m)={oi_ch_5m:+.1f}% | funding={_fmt_funding_pct(funding)} | ask/bid?{_safe_ratio(ask_depth, bid_depth):.2f}"
        elif scenario == ScenarioType.DUMP_OVERHEAT:
            title = f"{symbol} — DUMP OVERHEAT (LATE/BOUNCE RISK)"
            line1 = f"Move: 60m={_fmt_pct(pv_ret_60m)} | vol_spike_15m=x{pv_vol_spike_15m:.2f} | spread={spread_pct:.3f}%"
            line2 = f"liq(15m) L={liq_long_15m:,.0f} / S={liq_short_15m:,.0f} | funding={_fmt_funding_pct(funding)}"
        elif scenario == ScenarioType.SHORT_TREND:
            ret_180m = _sf(getattr(pv, "ret_180m", 0.0))
            title = f"{symbol} — SHORT TREND"
            line1 = f"Move: 60m={_fmt_pct(pv_ret_60m)} | 180m={_fmt_pct(ret_180m)} | vol_spike_5m=x{pv_vol_spike_5m:.2f}"
            line2 = f"funding={_fmt_funding_pct(funding)} | OI(60m)={oi_ch_60m:+.1f}% | corr(BTC)={corr_short:.2f}"
        elif scenario == ScenarioType.SHORT_SQUEEZE_RISK:
            funding_z = _sf(getattr(fut, "funding_extreme_score", 0.0))
            oi_z = _sf(getattr(fut, "open_interest_zscore", 0.0))
            title = f"{symbol} — SHORT SQUEEZE RISK"
            line1 = f"Trend: 4h={_fmt_pct(pv_ret_240m)} | 24h={_fmt_pct(pv_ret_1440m)}"
            line2 = (
                f"funding={_fmt_funding_pct(funding)} | funding_z={funding_z:.2f} | oi_z={oi_z:.2f} | "
                f"liq1m L/S={liq_long_1m:,.0f}/{liq_short_1m:,.0f}"
            )
        else:
            title = f"{symbol} — LIQUIDATION SLAM (SHORT)"
            line1 = f"liq(5m) L={liq_long_5m:,.0f} / S={liq_short_5m:,.0f} | vol_spike_5m=x{pv_vol_spike_5m:.2f}"
            line2 = f"OI(5m)={oi_ch_5m:+.1f}% | ?(5m)={dt_delta_5m:+.0f} | sell_share_5m={dt_sell_share_5m:.2f}"

        # Insert new L/S ratios line as a separate stable line (requested)
        msg_lines = [title, line1, line2, ls_line]

        if fundamentals is not None:
            try:
                mc = getattr(fundamentals, "market_cap_usd", None)
                age = getattr(fundamentals, "age_days", None)
                rnk = getattr(fundamentals, "rank", None)

                if mc is not None:
                    mc_v = float(mc)
                    age_s = f"{float(age):.0f}d" if age is not None else "na"
                    rnk_s = f"{float(rnk):.0f}" if rnk is not None else "na"
                    msg_lines.append(f"Fundamentals: mcap?{mc_v:,.0f} USD, age?{age_s}, rank?{rnk_s}")
            except Exception:
                pass

        message = "\n".join(msg_lines)

        details: Dict[str, Any] = {
            "scenario": scenario.value,
            "score": round(_sf(score_value, 0.0), 4),
            "score_raw": round(_sf(self._scenario_score(scenario, scores), 0.0), 4),
            "style": style.value,
            "stage": stage.value,
            "ttl_minutes": ttl_minutes,
            "data_quality": str(data_quality),
            "spot_available": bool(spot_available),
            # --- decision diagnostics
            "decision.last_stage": self._last_stage,
            "decision.last_skip_reason": self._last_skip_reason,
            "decision.last_skip_symbol": self._last_skip_symbol,
            # --- NEW: ensure L/S ratios exist in signal.details (for downstream payload/episodes) ---
            "long_short": {
                "buy_ratio": float(ls_buy_ratio),
                "sell_ratio": float(ls_sell_ratio),
                "ratio": float(ls_ratio),
            },
            "format": {
                "funding_is_percent": True,
                "funding_rate_decimal": float(funding),
                "funding_percent": float(funding * 100.0),
            },
            "components": {
                "trend": round(_sf(getattr(components, "trend_score", 0.0)), 4),
                "orderflow": round(_sf(getattr(components, "orderflow_score", 0.0)), 4),
                "oi": round(_sf(getattr(components, "oi_score", 0.0)), 4),
                "liq": round(_sf(getattr(components, "liq_score", 0.0)), 4),
                "total": round(_sf(getattr(components, "total_score", score_value)), 4),
            },
        }

        if episode_payload is not None:
            details["episode_payload"] = episode_payload

            try:
                gb_hint = None
                if isinstance(episode_payload, dict):
                    gb_hint = episode_payload.get("gb") or episode_payload.get("gb_recommendation") or episode_payload.get("gb.recommendation")
                if gb_hint is not None:
                    _merge_gb_into_details(details, gb_hint, overwrite=False)
            except Exception:
                pass

        if fundamentals is not None:
            details["fundamentals"] = {
                "market_cap_usd": getattr(fundamentals, "market_cap_usd", None),
                "fdv_usd": getattr(fundamentals, "fdv_usd", None),
                "age_days": getattr(fundamentals, "age_days", None),
                "rank": getattr(fundamentals, "rank", None),
                "circulating_supply": getattr(fundamentals, "circulating_supply", None),
                "total_supply": getattr(fundamentals, "total_supply", None),
                "max_supply": getattr(fundamentals, "max_supply", None),
                "source": getattr(fundamentals, "source", None),
                "fetched_at": getattr(getattr(fundamentals, "fetched_at", None), "isoformat", lambda: None)(),
            }

        if prediction is not None:
            details["learning"] = {
                "prob_pump": getattr(prediction, "prob_pump", 0.0),
                "prob_dump": getattr(prediction, "prob_dump", 0.0),
                "expected_max_up_24h": getattr(prediction, "expected_max_up_24h", 0.0),
                "expected_max_down_24h": getattr(prediction, "expected_max_down_24h", 0.0),
                "pump_probs": getattr(prediction, "pump_probs", {}),
                "dump_probs": getattr(prediction, "dump_probs", {}),
                "expected_max_up": getattr(prediction, "expected_max_up", {}),
                "expected_max_down": getattr(prediction, "expected_max_down", {}),
                "neighbors": (getattr(prediction, "neighbors", []) or [])[:10],
            }

        snapshot_text = ""
        try:
            snapshot_text = build_signal_snapshot(
                symbol=symbol,
                ts=ts,
                features=features,
                scores=scores,
                components=components,
                learning=prediction,
                fundamentals=fundamentals,
            )
        except Exception as e:  # noqa: BLE001
            logger.debug("build_signal_snapshot(with learning+fundamentals) failed: %s", e)
            try:
                snapshot_text = build_signal_snapshot(
                    symbol=symbol,
                    ts=ts,
                    features=features,
                    scores=scores,
                    components=components,
                    fundamentals=fundamentals,
                )
            except Exception as e2:  # noqa: BLE001
                logger.debug("build_signal_snapshot(without learning, with fundamentals) failed: %s", e2)
                try:
                    snapshot_text = build_signal_snapshot(
                        symbol=symbol,
                        ts=ts,
                        features=features,
                        scores=scores,
                        components=components,
                        learning=prediction,
                    )
                except Exception as e3:  # noqa: BLE001
                    logger.debug("build_signal_snapshot(legacy with learning) failed: %s", e3)
                    try:
                        snapshot_text = build_signal_snapshot(
                            symbol=symbol,
                            ts=ts,
                            features=features,
                            scores=scores,
                            components=components,
                        )
                    except Exception as e4:  # noqa: BLE001
                        logger.debug("build_signal_snapshot(legacy without learning) failed: %s", e4)
                        snapshot_text = ""

        if snapshot_text:
            details["snapshot"] = snapshot_text

        return Signal(
            symbol=symbol,
            ts=ts,
            scenario=scenario,
            score=_sf(score_value, 0.0),
            message=message,
            details=details,
            style=style,
            stage=stage,
            ttl_minutes=ttl_minutes,
            htf_trend=getattr(ctx, "htf_trend", None) if ctx is not None else None,
            market_regime=getattr(ctx, "market_regime", None) if ctx is not None else None,
            liquidity_tier=getattr(ctx, "liquidity_tier", None) if ctx is not None else None,
            spread_risk=getattr(ctx, "spread_risk", None) if ctx is not None else None,
            capacity_usdt=_sf(getattr(ctx, "capacity_usdt", 0.0)) if ctx is not None else 0.0,
            score_trend=_sf(getattr(components, "trend_score", 0.0)),
            score_orderflow=_sf(getattr(components, "orderflow_score", 0.0)),
            score_oi=_sf(getattr(components, "oi_score", 0.0)),
            score_liq=_sf(getattr(components, "liq_score", 0.0)),
        )