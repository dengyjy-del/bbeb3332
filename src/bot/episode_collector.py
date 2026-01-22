# src/bot/episode_collector.py
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Sequence, Tuple

from .bybit_api import BybitAPI
from .config import Settings
from .episode_store import EpisodeStore
from .fundamentals import FundamentalsService, FundamentalsSnapshot
from .learning import KNNLearningEngine, LearningPrediction
from .market_state import MarketState
from .models import FeatureSet, ScenarioScores, ScoreComponents, Signal

logger = logging.getLogger(__name__)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _sf(x: Any, default: float = 0.0) -> float:
    """Safe-float: защищает от None/NaN/inf."""
    try:
        if x is None:
            return default
        v = float(x)
        if v != v:  # NaN
            return default
        if v in (float("inf"), float("-inf")):
            return default
        return v
    except Exception:
        return default


def _scenario_to_str(scenario: Any) -> str:
    try:
        v = getattr(scenario, "value", None)
        if isinstance(v, str) and v:
            return v
    except Exception:
        pass
    return str(scenario) if scenario is not None else "unknown"


def _vol_regime_str(raw: Any) -> str:
    """
    Строковый режим волатильности: low/normal/high.
    В payload дополнительно хранится числовая версия ctx.market_volatility_regime.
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


def _get_attr_any(obj: Any, names: Tuple[str, ...], default: Any = None) -> Any:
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


def _get_long_short_ratios(fut: Any) -> Tuple[float, float, float]:
    """
    Best-effort extraction of Bybit long/short account ratios from FuturesFeatures.

    Contract target fields (after models.py + analytics.py updates):
      - fut.buy_ratio (aka buyRatio / long_ratio)
      - fut.sell_ratio (aka sellRatio / short_ratio)
      - fut.long_short_ratio (optional; can be computed)

    Returns:
      (buy_ratio, sell_ratio, long_short_ratio)

    Notes:
      - We keep defaults stable: buy/sell -> 0.0, ratio -> 1.0
      - We avoid inf/NaN poisoning via _sf.
    """
    buy = _get_attr_any(
        fut,
        (
            "buy_ratio",
            "buyRatio",
            "long_ratio",
            "longRatio",
            "ls_buy_ratio",
            "lsBuyRatio",
        ),
        None,
    )
    sell = _get_attr_any(
        fut,
        (
            "sell_ratio",
            "sellRatio",
            "short_ratio",
            "shortRatio",
            "ls_sell_ratio",
            "lsSellRatio",
        ),
        None,
    )
    ratio = _get_attr_any(
        fut,
        (
            "long_short_ratio",
            "longShortRatio",
            "ls_ratio",
            "lsRatio",
        ),
        None,
    )

    buy_f = _sf(buy, 0.0)
    sell_f = _sf(sell, 0.0)

    if ratio is None:
        # Neutral if missing / not computable
        if buy_f <= 0.0 and sell_f <= 0.0:
            ratio_f = 1.0
        elif sell_f <= 0.0:
            ratio_f = 1.0
        else:
            ratio_f = buy_f / sell_f
    else:
        ratio_f = _sf(ratio, 1.0)

    return buy_f, sell_f, _sf(ratio_f, 1.0)


def _pick_liq_usdt_pair(fut: Any) -> Tuple[float, float]:
    """
    Step 10: prefer 15m liquidation fields; keep 1m only as fallback.

    Canonical targets:
      - fut.liq_long_15m_usdt / fut.liq_short_15m_usdt

    Backward compatible fallbacks:
      - liq_long_15m / liq_short_15m
      - liq_long_1m_usdt / liq_short_1m_usdt
      - liq_long_1m / liq_short_1m
    """
    if fut is None:
        return 0.0, 0.0

    # Prefer 15m
    for a, b in (
        ("liq_long_15m_usdt", "liq_short_15m_usdt"),
        ("liq_long_15m", "liq_short_15m"),
        ("long_liquidation_volume_15m", "short_liquidation_volume_15m"),
        ("long_liq_15m_usdt", "short_liq_15m_usdt"),
    ):
        la = getattr(fut, a, None)
        lb = getattr(fut, b, None)
        if la is None or lb is None:
            continue
        L = _sf(la, 0.0)
        S = _sf(lb, 0.0)
        return L, S

    # Fallback to 1m (legacy)
    for a, b in (
        ("liq_long_1m_usdt", "liq_short_1m_usdt"),
        ("liq_long_1m", "liq_short_1m"),
        ("long_liquidation_volume_1m", "short_liquidation_volume_1m"),
    ):
        la = getattr(fut, a, None)
        lb = getattr(fut, b, None)
        if la is None or lb is None:
            continue
        L = _sf(la, 0.0)
        S = _sf(lb, 0.0)
        return L, S

    return 0.0, 0.0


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
    ШАГ 4: строгая синхронизация с src/bot/decision.py.

    Гарантируем:
      - присутствие gb.01..gb.59 (в корректном порядке) как ключей payload
      - fut.oi_usdt = fut.oi * pv.last_price
      - fut.oi_over_vol24h = oi_usdt / pv.volume_24h (Bybit vol24h USDT)
      - ctx.vol_regime (строка), ctx.market_volatility_regime (число)
      - fund.volume_24h_usd и fund.vol_mcap_24h_pct (если fund доступен)

    Step 10:
      - fut.liq_long_15m_usdt / fut.liq_short_15m_usdt
      - gb.44 хранит 15m L/S

    Block D (Long/Short ratio columns):
      - добавляем отдельные flat-ключи: ls_buy_ratio, ls_sell_ratio
      - также сохраняем fut.buy_ratio / fut.sell_ratio / fut.long_short_ratio (для совместимости/ML)
    """
    pv = features.price_volume
    dt = features.delta
    ob = features.orderbook
    fut = features.futures
    ctx = features.context
    vol = getattr(features, "volatility", None) or getattr(features, "vol", None)

    # --- базовые значения (как в decision.py) ---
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
    v2r = (
        _sf(getattr(vol, "volume_to_range_ratio", 0.0))
        if vol is not None
        else _sf(getattr(ctx, "volume_to_range_ratio", 0.0))
    )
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

    funding = _sf(getattr(fut, "funding_rate", 0.0))  # decimal fraction
    funding_ch_30m = _sf(getattr(fut, "funding_change_30m", 0.0))
    funding_turn_flag = bool(getattr(fut, "funding_turn_flag", False))

    basis = _sf(getattr(fut, "basis_percent", 0.0))
    basis_ch_15m = _sf(getattr(fut, "basis_change_15m", 0.0))

    # Liquidations: keep 1m for compatibility, prefer 15m for training/payload.
    liq_long_1m = _sf(getattr(fut, "liq_long_1m_usdt", 0.0))
    liq_short_1m = _sf(getattr(fut, "liq_short_1m_usdt", 0.0))
    liq_long_15m, liq_short_15m = _pick_liq_usdt_pair(fut)
    liq_total_15m = liq_long_15m + liq_short_15m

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

    # vol regime
    vol_regime_raw = getattr(ctx, "market_volatility_regime", None)
    vol_regime_s = _vol_regime_str(vol_regime_raw)
    if isinstance(vol_regime_raw, str):
        mvr_num = {"low": -1.0, "normal": 0.0, "high": 1.0}.get(vol_regime_raw.strip().lower(), 0.0)
    else:
        mvr_num = _sf(vol_regime_raw, 0.0)

    # htf trend + capacity
    htf_trend = getattr(ctx, "htf_trend", None)
    if htf_trend is not None:
        try:
            htf_trend = getattr(htf_trend, "value", htf_trend)
        except Exception:
            pass
    htf_trend_s = str(htf_trend).strip().lower() if htf_trend is not None else "na"
    capacity_usdt = _sf(getattr(ctx, "capacity_usdt", 0.0))

    # fundamentals
    mcap_usd = _sf(_fund_get_any(fund, ("market_cap_usd", "mcap_usd"), 0.0), 0.0)
    fdv_usd = _sf(
        _fund_get_any(fund, ("fdv_usd", "fully_diluted_market_cap_usd", "fully_diluted_market_cap"), 0.0),
        0.0,
    )
    age_days = _sf(_fund_get_any(fund, ("age_days", "asset_age_days"), 0.0), 0.0)
    rank = _sf(_fund_get_any(fund, ("rank", "cmc_rank"), 0.0), 0.0)
    cmc_vol24h_usd = _sf(_fund_get_any(fund, ("volume_24h_usd", "vol24h_usd", "volume_24h"), 0.0), 0.0)

    vol_mcap_24h_pct = _fund_get_any(fund, ("vol_mcap_24h_pct", "vol_mcap_24h_percent"), None)
    if vol_mcap_24h_pct is None:
        vol_mcap_24h_pct = (cmc_vol24h_usd / mcap_usd * 100.0) if mcap_usd > 0 else 0.0
    vol_mcap_24h_pct = _sf(vol_mcap_24h_pct, 0.0)

    # OI USDT + ratio
    oi_usdt = (oi_contracts * last_price) if (oi_contracts > 0 and last_price > 0) else 0.0
    oi_over_vol24h = (oi_usdt / vol24h_bybit) if vol24h_bybit > 0 else 0.0

    # Long/Short ratios (buy/sell)
    ls_buy, ls_sell, ls_ratio = _get_long_short_ratios(fut)

    # ------------------------------------------------------------------
    # Обновляем/добавляем канонические ключи (для совместимости)
    # ------------------------------------------------------------------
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

    # Block D: long/short ratios (flat keys for dedicated columns)
    payload["ls_buy_ratio"] = _sf(ls_buy, 0.0)
    payload["ls_sell_ratio"] = _sf(ls_sell, 0.0)
    # Also keep fut.* for ML/backward compatibility
    payload["fut.buy_ratio"] = _sf(ls_buy, 0.0)
    payload["fut.sell_ratio"] = _sf(ls_sell, 0.0)
    payload["fut.long_short_ratio"] = _sf(ls_ratio, 1.0)

    # Step 10: 15m liquidation fields (preferred for GB)
    payload["fut.liq_long_15m_usdt"] = liq_long_15m
    payload["fut.liq_short_15m_usdt"] = liq_short_15m
    payload["fut.liq_15m_total_usdt"] = liq_total_15m

    # Keep legacy 1m keys for compatibility / debugging
    payload["fut.liq_long_1m_usdt"] = liq_long_1m
    payload["fut.liq_short_1m_usdt"] = liq_short_1m

    payload["fut.oi_usdt"] = _sf(oi_usdt, 0.0)
    payload["fut.oi_over_vol24h"] = _sf(oi_over_vol24h, 0.0)

    payload["ctx.btc_ret_5m"] = btc_ret_5m
    payload["ctx.alt_btc_divergence_1h"] = alt_btc_div_1h
    payload["ctx.correlation_short_window"] = corr_short
    payload["ctx.market_volatility_regime"] = _sf(mvr_num, 0.0)
    payload["ctx.vol_regime"] = vol_regime_s
    payload["ctx.distance_to_recent_high"] = dist_hi
    payload["ctx.distance_to_recent_low"] = dist_lo
    payload["ctx.breakout_pressure"] = breakout_pressure
    payload["ctx.htf_trend"] = htf_trend_s
    payload["ctx.capacity_usdt"] = capacity_usdt

    payload["vol.sigma_15m"] = sigma_15m
    payload["vol.atr_15m"] = atr_15m
    payload["vol.compression"] = compression
    payload["vol.volume_to_range_ratio"] = v2r
    payload["vol.price_impact"] = price_impact

    payload["fund.market_cap_usd"] = mcap_usd
    payload["fund.fdv_usd"] = fdv_usd
    payload["fund.age_days"] = age_days
    payload["fund.rank"] = rank
    payload["fund.volume_24h_usd"] = cmc_vol24h_usd
    payload["fund.vol_mcap_24h_pct"] = vol_mcap_24h_pct

    # ------------------------------------------------------------------
    # gb.01..gb.59 (в порядке) — НЕ МЕНЯЕМ НУМЕРАЦИЮ
    # ------------------------------------------------------------------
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
    gb[_k(17, "reserved")] = None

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

    # Step 10: store 15m liquidations into GB slot (instead of 1m)
    gb[_k(44, "liq_15m_L_S_usdt")] = [liq_long_15m, liq_short_15m]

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


@dataclass(frozen=True)
class CollectedEpisode:
    """Результат сборки эпизода (для decision.py / signals.py)."""

    payload: Dict[str, Any]
    fund: Optional[FundamentalsSnapshot]
    prediction: Optional[LearningPrediction]


@dataclass
class EpisodeCollectorStats:
    episodes_added: int = 0
    fundamentals_tick_ok: bool = True
    episodes_labeled_tick_ok: bool = True
    learning_tick_ok: bool = True


class EpisodeCollector:
    """
    Сборщик эпизодов для EpisodeStore + (опционально) overlay от learning (kNN).

    Используется в двух режимах:
      A) decision/signals pipeline: collect(...) -> payload/fund/pred (+ запись в store)
      B) main loop background tick: tick(now=..., api=..., state=..., symbols=...)

    Важно:
      - tick() НЕ должен вызывать тяжелые операции дважды, если main.py уже обслуживает сервисы.
      - Поэтому есть флаг settings.episode_collector.service_tick_enabled (по умолчанию True).
    """

    def __init__(
        self,
        *,
        settings: Settings,
        store: EpisodeStore,
        fundamentals: Optional[FundamentalsService] = None,
        learning: Optional[KNNLearningEngine] = None,
        **kwargs: Any,
    ) -> None:
        self._settings = settings
        self._store = store
        self._fund = fundamentals
        self._learning = learning
        self._stats = EpisodeCollectorStats()

        self._service_tick_enabled: bool = bool(getattr(getattr(settings, "episode_collector", None), "service_tick_enabled", True))

    @property
    def stats(self) -> EpisodeCollectorStats:
        return self._stats

    # --------------------------------------------------------
    # Public API: main-loop background tick
    # --------------------------------------------------------

    def tick(
        self,
        *args: Any,
        now: Optional[datetime] = None,
        api: Optional[BybitAPI] = None,
        state: Optional[MarketState] = None,
        symbols: Optional[Sequence[str]] = None,
        **kwargs: Any,
    ) -> None:
        """
        Совместимость с main.py:
            collector.tick(now=now, api=api, state=state, symbols=settings.symbols)

        Делает:
          - (опц.) fundamentals.tick (если включено service_tick_enabled)
          - episode_store.tick (разметка)
          - learning.tick (рефреш kNN индекса)
        """
        now = now or _utc_now()
        symbols = list(symbols or getattr(self._settings, "symbols", []) or [])

        if self._service_tick_enabled and self._fund is not None and api is not None:
            try:
                self._fund.tick(now=now, symbols=symbols, api=api)
                self._stats.fundamentals_tick_ok = True
            except Exception as e:  # noqa: BLE001
                self._stats.fundamentals_tick_ok = False
                logger.debug("EpisodeCollector.fundamentals.tick failed: %s", e)

        if api is not None and state is not None:
            try:
                self._store.tick(now=now, api=api, state=state)
                self._stats.episodes_labeled_tick_ok = True
            except Exception as e:  # noqa: BLE001
                self._stats.episodes_labeled_tick_ok = False
                logger.debug("EpisodeCollector.episode_store.tick failed: %s", e)

        if self._learning is not None:
            try:
                self._learning.tick(now=now, symbols=symbols, api=api)
                self._stats.learning_tick_ok = True
            except Exception as e:  # noqa: BLE001
                self._stats.learning_tick_ok = False
                logger.debug("EpisodeCollector.learning.tick failed: %s", e)

    # --------------------------------------------------------
    # Public API: decision/signals pipeline
    # --------------------------------------------------------

    def collect(
        self,
        *,
        symbol: str,
        ts: Optional[datetime],
        scenario: Any,
        features: FeatureSet,
        scores: ScenarioScores,
        components: ScoreComponents,
        signal_score: Optional[float] = None,
        write_to_store: bool = True,
    ) -> CollectedEpisode:
        """
        Собрать эпизод + (опц.) kNN prediction.
        Если write_to_store=True — пишет в EpisodeStore.
        """
        ts = ts or _utc_now()
        fund = self._safe_get_fundamentals(symbol)

        payload = self._build_payload(
            symbol=symbol,
            ts=ts,
            scenario=scenario,
            features=features,
            scores=scores,
            components=components,
            fund=fund,
        )

        pred: Optional[LearningPrediction] = None
        if self._learning is not None:
            try:
                pred = self._learning.predict(payload)
            except Exception as e:  # noqa: BLE001
                logger.debug("learning.predict failed for %s: %s", symbol, e)
                pred = None

        if write_to_store:
            scenario_s = _scenario_to_str(scenario)
            try:
                logger.info("Episode add attempt: symbol=%s scenario=%s ts=%s", symbol, scenario_s, ts.isoformat())
                ep_id = self._store.add_episode(
                    symbol=symbol,
                    ts=ts,
                    scenario=scenario_s,
                    score=_sf(signal_score, 0.0),
                    payload=payload,
                )
                self._stats.episodes_added += 1
                logger.info("Episode added: id=%s symbol=%s scenario=%s ts=%s", ep_id, symbol, scenario_s, ts.isoformat())
            except Exception as e:  # noqa: BLE001
                logger.warning("EpisodeStore.add_episode failed: %s", e)

        return CollectedEpisode(payload=payload, fund=fund, prediction=pred)

    def on_signal(self, signal: Signal) -> None:
        """
        Опционально: если удобно писать эпизоды на уровне Signal.

        Ожидаем payload в details["episode_payload"].
        """
        try:
            payload = (signal.details or {}).get("episode_payload")
        except Exception:
            payload = None

        if not isinstance(payload, dict):
            return

        payload = dict(payload)  # shallow copy

        # Ensure meta flags exist even if upstream missed them
        ctx_spot = payload.get("ctx.spot_available")
        if "meta.spot_available" not in payload and ctx_spot is not None:
            payload["meta.spot_available"] = bool(ctx_spot)
        ctx_dq = payload.get("ctx.data_quality")
        if "meta.data_quality" not in payload and isinstance(ctx_dq, str) and ctx_dq:
            payload["meta.data_quality"] = str(ctx_dq)

        try:
            scenario_s = getattr(getattr(signal, "scenario", None), "value", None) or str(getattr(signal, "scenario", "unknown"))
            ts = getattr(signal, "ts", None)
            if not isinstance(ts, datetime):
                ts = _utc_now()

            logger.info("Episode add attempt: symbol=%s scenario=%s ts=%s", signal.symbol, scenario_s, ts.isoformat())
            ep_id = self._store.add_episode(
                symbol=signal.symbol,
                ts=ts,
                scenario=scenario_s,
                score=_sf(getattr(signal, "score", 0.0), 0.0),
                payload=payload,
            )
            self._stats.episodes_added += 1
            logger.info("Episode added: id=%s symbol=%s scenario=%s ts=%s", ep_id, signal.symbol, scenario_s, ts.isoformat())
        except Exception as e:  # noqa: BLE001
            logger.debug("EpisodeCollector.on_signal add_episode failed: %s", e)

    # --------------------------------------------------------
    # internals
    # --------------------------------------------------------

    def _safe_get_fundamentals(self, symbol: str) -> Optional[FundamentalsSnapshot]:
        if self._fund is None:
            return None
        try:
            return self._fund.get(symbol)
        except Exception as e:  # noqa: BLE001
            logger.debug("FundamentalsService.get failed for %s: %s", symbol, e)
            return None

    def _build_payload(
        self,
        *,
        symbol: str,
        ts: datetime,
        scenario: Any,
        features: FeatureSet,
        scores: ScenarioScores,
        components: ScoreComponents,
        fund: Optional[FundamentalsSnapshot],
    ) -> Dict[str, Any]:
        """
        Плоский payload под learning.py и EpisodeStore.

        ДОЛЖЕН быть синхронен с decision._build_episode_payload(...) + decision._ensure_episode_payload_keys(...).

        Block D: добавляем ls_buy_ratio / ls_sell_ratio как отдельные ключи в payload (для отдельных колонок).
        """
        pv = features.price_volume
        dt = features.delta
        ob = features.orderbook
        fut = features.futures
        ctx = features.context
        vol = getattr(features, "volatility", None) or getattr(features, "vol", None)

        # data quality meta
        spot_available = getattr(ctx, "spot_available", None)
        if spot_available is None:
            spot_available = True
        data_quality = getattr(ctx, "data_quality", None) or ("full" if bool(spot_available) else "partial")

        # best-effort 15m liq (even before ensure fills canonical keys)
        liq_long_15m, liq_short_15m = _pick_liq_usdt_pair(fut)

        # long/short ratios (best-effort)
        ls_buy, ls_sell, ls_ratio = _get_long_short_ratios(fut)

        payload: Dict[str, Any] = {
            "symbol": symbol,
            "ts": ts.isoformat(),
            "scenario": _scenario_to_str(scenario),
            "meta.spot_available": bool(spot_available),
            "meta.data_quality": str(data_quality),
            "ctx.spot_available": bool(spot_available),
            "ctx.data_quality": str(data_quality),
            # price/volume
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
            # volatility (минимум)
            "vol.sigma_15m": _sf(getattr(vol, "sigma_15m", 0.0)) if vol is not None else 0.0,
            "vol.atr_15m": _sf(getattr(vol, "atr_15m", 0.0)) if vol is not None else 0.0,
            "vol.compression": _sf(getattr(vol, "compression", 0.0)) if vol is not None else 0.0,
            "vol.volume_to_range_ratio": _sf(getattr(vol, "volume_to_range_ratio", 0.0)) if vol is not None else 0.0,
            "vol.price_impact": _sf(getattr(vol, "price_impact", 0.0)) if vol is not None else 0.0,
            # delta / orderflow (минимум)
            "dt.delta_5m": _sf(getattr(dt, "delta_5m", 0.0)),
            "dt.delta_60m": _sf(getattr(dt, "delta_60m", 0.0)),
            "dt.cum_delta_60m": _sf(getattr(dt, "cumulative_delta_60m", 0.0)),
            "dt.cvd_slope_30m": _sf(getattr(dt, "cvd_slope_30m", 0.0)),
            "dt.cvd_slope_60m": _sf(getattr(dt, "cvd_slope_60m", 0.0)),
            "dt.divergence_flags": _sf(getattr(dt, "divergence_flags", 0.0)),
            # orderbook
            "ob.bid_depth_near": _sf(getattr(ob, "bid_depth_near", 0.0)),
            "ob.ask_depth_near": _sf(getattr(ob, "ask_depth_near", 0.0)),
            "ob.spread_percent": _sf(getattr(ob, "spread_percent", 0.0)),
            "ob.depth_imbalance_near": _sf(getattr(ob, "depth_imbalance_near", 0.0)),
            "ob.wall_persistence_bid_s": _sf(getattr(ob, "wall_persistence_bid_s", 0.0)),
            "ob.wall_persistence_ask_s": _sf(getattr(ob, "wall_persistence_ask_s", 0.0)),
            "ob.wall_pull_event": _sf(getattr(ob, "wall_pull_event", 0.0)),
            "ob.depth_refill_rate": _sf(getattr(ob, "depth_refill_rate", 0.0)),
            # futures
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
            # Block D: flat keys for dedicated columns
            "ls_buy_ratio": _sf(ls_buy, 0.0),
            "ls_sell_ratio": _sf(ls_sell, 0.0),
            # also keep fut.* variants
            "fut.buy_ratio": _sf(ls_buy, 0.0),
            "fut.sell_ratio": _sf(ls_sell, 0.0),
            "fut.long_short_ratio": _sf(ls_ratio, 1.0),
            # Step 10: pre-seed 15m liq keys (ensure() will set canonical values again)
            "fut.liq_long_15m_usdt": liq_long_15m,
            "fut.liq_short_15m_usdt": liq_short_15m,
            # legacy 1m fields
            "fut.liq_long_1m_usdt": _sf(getattr(fut, "liq_long_1m_usdt", 0.0)),
            "fut.liq_short_1m_usdt": _sf(getattr(fut, "liq_short_1m_usdt", 0.0)),
            # context (минимум)
            "ctx.btc_ret_5m": _sf(getattr(ctx, "btc_ret_5m", 0.0)),
            "ctx.alt_btc_divergence_1h": _sf(getattr(ctx, "alt_btc_divergence_1h", 0.0)),
            "ctx.correlation_short_window": _sf(getattr(ctx, "correlation_short_window", 0.0)),
            "ctx.distance_to_recent_high": _sf(getattr(ctx, "distance_to_recent_high", 0.0)),
            "ctx.distance_to_recent_low": _sf(getattr(ctx, "distance_to_recent_low", 0.0)),
            "ctx.breakout_pressure": _sf(getattr(ctx, "breakout_pressure", 0.0)),
            # components
            "cmp.trend": _sf(getattr(components, "trend_score", 0.0)),
            "cmp.orderflow": _sf(getattr(components, "orderflow_score", 0.0)),
            "cmp.oi": _sf(getattr(components, "oi_score", 0.0)),
            "cmp.liq": _sf(getattr(components, "liq_score", 0.0)),
            # meta strength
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

        # fundamentals (минимум; расширение сделает ensure)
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

        # доводим payload до точного набора, как в decision.py
        return _ensure_episode_payload_keys(
            payload,
            symbol=symbol,
            ts=ts,
            scenario=scenario,
            features=features,
            fund=fund,
        )