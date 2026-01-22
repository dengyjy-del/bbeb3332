# src/bot/analytics.py
from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from statistics import mean, pstdev
from typing import Any, Dict, List, Optional, Tuple

from .config import Settings
from .market_state import MarketState
from .models import (
    ContextFeatures,
    DeltaFeatures,
    FeatureSet,
    FuturesFeatures,
    HTFTrend,
    InstrumentStatusCode,
    LiquidityTier,
    MarketRegime,
    OrderBookFeatures,
    PriceVolumeFeatures,
    ScenarioScores,
    ScenarioType,
    ScoreComponents,
    SpreadRisk,
    StatusFeatures,
    VolatilityFeatures,
)

# Optional import (avoid hard dependency / cycles if fundamentals module not present)
try:
    from .fundamentals import FundamentalsService  # noqa: F401
except Exception:  # noqa: BLE001
    FundamentalsService = None  # type: ignore[assignment]

# lazy fallback singleton (ONLY used if we can't find an already-created service)
_FUNDAMENTALS_SINGLETON: Optional[Any] = None


# ============================================================
#  PUBLIC API
# ============================================================


def _resolve_fundamentals_service(state: MarketState, settings: Settings) -> Optional[Any]:
    """
    Best-effort resolver to find an existing fundamentals service created by main.py.
    We avoid constructing a new provider unless we absolutely have to.

    Looks in:
      - state.fundamentals / state.fundamentals_service / state.services["fundamentals"]
      - settings.fundamentals_service / settings.services["fundamentals"]
    """
    # direct attributes
    for obj in (state, settings):
        for name in ("fundamentals", "fundamentals_service", "fundamentals_provider"):
            svc = getattr(obj, name, None)
            if svc is not None and hasattr(svc, "get_snapshot"):
                return svc

    # dict of services
    for obj in (state, settings):
        services = getattr(obj, "services", None)
        if isinstance(services, dict):
            for key in ("fundamentals", "fundamentals_service", "fundamentals_provider"):
                svc = services.get(key)
                if svc is not None and hasattr(svc, "get_snapshot"):
                    return svc

    return None


def _get_fundamentals_snapshot(
    symbol: str,
    now: datetime,
    state: MarketState,
    settings: Settings,
) -> Optional[Any]:
    """
    Fetch fundamentals snapshot and return it (or None). This is the "wire" into FeatureSet.

    Priority:
      1) Use an already-existing service resolved from state/settings.
      2) As a last resort, lazily create a singleton FundamentalsService(settings).
    """
    global _FUNDAMENTALS_SINGLETON  # noqa: PLW0603

    svc = _resolve_fundamentals_service(state, settings)
    if svc is None and FundamentalsService is not None:
        # last resort: build once and reuse
        if _FUNDAMENTALS_SINGLETON is None:
            try:
                _FUNDAMENTALS_SINGLETON = FundamentalsService(settings)  # type: ignore[misc]
            except Exception:
                _FUNDAMENTALS_SINGLETON = None
        svc = _FUNDAMENTALS_SINGLETON

    if svc is None:
        return None

    try:
        return svc.get_snapshot(symbol, now=now)
    except TypeError:
        try:
            return svc.get_snapshot(symbol)
        except Exception:
            return None
    except Exception:
        return None


def build_feature_set(
    symbol: str,
    now: Optional[datetime],
    state: MarketState,
    settings: Settings,
) -> FeatureSet:
    """
    Собирает полный FeatureSet по инструменту на текущий момент.

    ВАЖНО (perp-first):
    - pv.volume_24h должен быть "24h quote volume/turnover" по PERP (USDT),
      а не по spot. Spot можно использовать только как fallback если perp ticker пуст/сломался.
    - Если спот недоступен: это влияет на data_quality ("partial"), но НЕ должно
      обнулять pv.volume_24h.

    NEW:
    - BTC regime / corr / divergence берём из MarketState minute_closes/returns.
    - wall persistence / pull event берём из MarketState.get_wall_state().
    - liquidation 1m (L/S) берём из MarketState.get_liq_1m().
    - depth_refill_rate берём из MarketState.get_depth_refill_rate().
    - POC location берём из MarketState.get_poc() (poc_location 0..1).

    BLOCK C:
    - Long/Short (buy/sell) ratios берём из MarketState.get_long_short_ratios(symbol) (best effort).
    """
    now = now or datetime.now(timezone.utc)

    trades = state.get_trades(symbol)
    liqs = state.get_liquidations(symbol)
    orderbook = state.get_orderbook(symbol)
    oi_history = state.get_oi_history(symbol)
    funding_history = state.get_funding_history(symbol)
    basis_history = state.get_basis_history(symbol)

    perp_ticker = state.get_perp_ticker(symbol)
    spot_ticker = state.get_spot_ticker(symbol)

    # -------- spot availability / data quality --------
    spot_available = True
    try:
        spot_available = bool(state.is_spot_available(symbol))
    except Exception:
        spot_available = spot_ticker is not None

    data_quality = "full" if spot_available else "partial"

    price_volume = _calc_price_volume_features(
        symbol=symbol,
        now=now,
        trades=trades,
        spot_ticker=spot_ticker,  # fallback only
        perp_ticker=perp_ticker,  # primary for 24h quote volume
        state=state,
        spot_available=spot_available,
    )

    volatility = _calc_volatility_features(
        symbol=symbol,
        now=now,
        trades=trades,
        state=state,
        settings=settings,
    )

    delta = _calc_delta_features(
        symbol=symbol,
        now=now,
        trades=trades,
        pv=price_volume,
    )

    orderbook_features = _calc_orderbook_features(
        symbol=symbol,
        now=now,
        orderbook=orderbook,
        state=state,
    )

    futures = _calc_futures_features(
        symbol=symbol,
        now=now,
        pv=price_volume,
        perp_ticker=perp_ticker,
        oi_history=oi_history,
        funding_history=funding_history,
        basis_history=basis_history,
        liqs=liqs,
        state=state,
        settings=settings,
    )

    status = _calc_status_features(
        symbol=symbol,
        state=state,
        settings=settings,
        spot_available=spot_available,
        data_quality=data_quality,
    )

    context = _calc_context_features(
        symbol=symbol,
        now=now,
        pv=price_volume,
        vol=volatility,
        ob=orderbook_features,
        fut=futures,
        state=state,
        settings=settings,
        spot_available=spot_available,
        data_quality=data_quality,
    )

    fundamentals = _get_fundamentals_snapshot(
        symbol=symbol,
        now=now,
        state=state,
        settings=settings,
    )

    return FeatureSet(
        symbol=symbol,
        ts=now,
        price_volume=price_volume,
        volatility=volatility,
        delta=delta,
        orderbook=orderbook_features,
        futures=futures,
        status=status,
        context=context,
        fundamentals=fundamentals,
    )


def calc_scenario_scores(
    features: FeatureSet,
    settings: Settings,
) -> Tuple[ScenarioScores, Dict[ScenarioType, ScoreComponents]]:
    ts = features.ts
    symbol = features.symbol

    pump_start_score, pump_start_components = _score_pump_start(features, settings)
    pump_overheat_score, pump_overheat_components = _score_pump_overheat(features, settings)
    silent_accum_score, silent_accum_components = _score_silent_accumulation(features, settings)
    silent_distr_score, silent_distr_components = _score_silent_distribution(features, settings)
    dump_start_score, dump_start_components = _score_dump_start(features, settings)
    dump_overheat_score, dump_overheat_components = _score_dump_overheat(features, settings)
    short_trend_score, short_trend_components = _score_short_trend(features, settings)
    squeeze_risk_score, squeeze_risk_components = _score_short_squeeze_risk(features, settings)
    liq_slam_score, liq_slam_components = _score_liquidation_slam_short(features, settings)

    scores = ScenarioScores(
        symbol=symbol,
        ts=ts,
        pump_start_score=pump_start_score,
        pump_overheat_score=pump_overheat_score,
        silent_accumulation_score=silent_accum_score,
        silent_distribution_score=silent_distr_score,
        dump_start_score=dump_start_score,
        dump_overheat_score=dump_overheat_score,
        short_trend_score=short_trend_score,
        short_squeeze_risk_score=squeeze_risk_score,
        liquidation_slam_short_score=liq_slam_score,
    )

    components: Dict[ScenarioType, ScoreComponents] = {
        ScenarioType.PUMP_START: pump_start_components,
        ScenarioType.PUMP_OVERHEAT: pump_overheat_components,
        ScenarioType.SILENT_ACCUMULATION: silent_accum_components,
        ScenarioType.SILENT_DISTRIBUTION: silent_distr_components,
        ScenarioType.DUMP_START: dump_start_components,
        ScenarioType.DUMP_OVERHEAT: dump_overheat_components,
        ScenarioType.SHORT_TREND: short_trend_components,
        ScenarioType.SHORT_SQUEEZE_RISK: squeeze_risk_components,
        ScenarioType.LIQUIDATION_SLAM_SHORT: liq_slam_components,
    }
    return scores, components


def pick_best_scenario(scores: ScenarioScores, settings: Settings) -> Optional[ScenarioType]:
    th = settings.signal_limits.score_thresholds

    candidate_scores: Dict[ScenarioType, float] = {
        ScenarioType.PUMP_START: scores.pump_start_score if scores.pump_start_score >= th.pump_start else 0.0,
        ScenarioType.PUMP_OVERHEAT: scores.pump_overheat_score if scores.pump_overheat_score >= th.pump_overheat else 0.0,
        ScenarioType.SILENT_ACCUMULATION: scores.silent_accumulation_score if scores.silent_accumulation_score >= th.silent_accumulation else 0.0,
        ScenarioType.SILENT_DISTRIBUTION: scores.silent_distribution_score if scores.silent_distribution_score >= th.silent_distribution else 0.0,
        ScenarioType.DUMP_START: scores.dump_start_score if scores.dump_start_score >= th.dump_start else 0.0,
        ScenarioType.DUMP_OVERHEAT: scores.dump_overheat_score if scores.dump_overheat_score >= th.dump_overheat else 0.0,
        ScenarioType.SHORT_TREND: scores.short_trend_score if scores.short_trend_score >= th.short_trend else 0.0,
        ScenarioType.SHORT_SQUEEZE_RISK: scores.short_squeeze_risk_score if scores.short_squeeze_risk >= th.short_squeeze_risk else 0.0,
        ScenarioType.LIQUIDATION_SLAM_SHORT: scores.liquidation_slam_short_score if scores.liquidation_slam_short_score >= th.liquidation_slam_short else 0.0,
    }

    best_scenario = max(candidate_scores, key=candidate_scores.get)
    return best_scenario if candidate_scores[best_scenario] > 0.0 else None


# ============================================================
#  PRICE / VOLUME
# ============================================================


def _ticker_quote_volume_24h(ticker) -> float:
    """
    Унификация "24h объём в quote (USDT)".
    """
    if ticker is None:
        return 0.0

    def _get(obj, key: str):
        if isinstance(obj, dict):
            return obj.get(key)
        return getattr(obj, key, None)

    def _to_float(x) -> float:
        try:
            v = float(x)
            if v != v or math.isinf(v):  # NaN/inf
                return 0.0
            return v
        except Exception:
            return 0.0

    for k in (
        "turnover_24h",
        "turnover24h",
        "quote_turnover_24h",
        "quoteTurnover24h",
        "quoteTurnover",
        "quoteVolume24h",
        "quote_volume_24h",
        "quoteVolume",
    ):
        v = _get(ticker, k)
        if v is not None and v != "":
            vv = _to_float(v)
            if vv > 0:
                return vv

    for k in ("volume_24h", "volume24h", "volume"):
        v = _get(ticker, k)
        if v is not None and v != "":
            vv = _to_float(v)
            if vv > 0:
                return vv

    return 0.0


def _ticker_last_price(ticker) -> float:
    """
    Унификация "last price" (цена на момент расчёта).
    Нужна как pv.last_price (entry price) для episode_payload/GB/outcomes.
    """
    if ticker is None:
        return 0.0

    def _get(obj, key: str):
        if isinstance(obj, dict):
            return obj.get(key)
        return getattr(obj, key, None)

    def _to_float(x) -> float:
        try:
            v = float(x)
            if v != v or math.isinf(v):  # NaN/inf
                return 0.0
            return v
        except Exception:
            return 0.0

    for k in (
        "last_price",
        "lastPrice",
        "price",
        "mark_price",
        "markPrice",
    ):
        v = _get(ticker, k)
        if v is not None and v != "":
            vv = _to_float(v)
            if vv > 0:
                return vv

    return 0.0


def _calc_price_volume_features(
    symbol: str,
    now: datetime,
    trades,
    spot_ticker,
    perp_ticker,
    state: MarketState,
    spot_available: bool = True,
) -> PriceVolumeFeatures:
    windows = [1, 3, 5, 15, 30, 60, 180, 240, 1440]
    price_changes: Dict[int, float] = {}
    volumes: Dict[int, float] = {}

    for w in windows:
        ret, vol = _calc_return_and_volume_window(trades, now, minutes=w)
        price_changes[w] = ret
        volumes[w] = vol

    vol_30m = volumes.get(30, 0.0)
    vol_60m = volumes.get(60, 0.0)

    # --- 24h volume: PERP FIRST ---
    volume_24h = 0.0
    if perp_ticker is not None:
        volume_24h = _ticker_quote_volume_24h(perp_ticker)
    if volume_24h <= 0.0 and spot_ticker is not None:
        volume_24h = _ticker_quote_volume_24h(spot_ticker)

    avg_vol_60m_per_min = vol_60m / 60.0 if vol_60m > 0 else 0.0

    def spike(window: int) -> float:
        if avg_vol_60m_per_min <= 0:
            return 1.0
        base = avg_vol_60m_per_min * float(window)
        if base <= 0:
            return 1.0
        return volumes.get(window, 0.0) / base

    volume_spike_1m = spike(1)
    volume_spike_5m = spike(5)
    volume_spike_15m = spike(15)

    # -------- NEW: last_price (entry price) --------
    # Priority:
    #  1) last trade price from recent trades
    #  2) perp ticker last price
    #  3) spot ticker last price
    last_price_value = 0.0
    prices_60m = _extract_prices_window(trades, now, minutes=60)

    broke_high = False
    broke_low = False
    if prices_60m:
        last_price_value = float(prices_60m[-1])
        high_before = max(prices_60m[:-1]) if len(prices_60m) > 1 else last_price_value
        low_before = min(prices_60m[:-1]) if len(prices_60m) > 1 else last_price_value
        broke_high = last_price_value > float(high_before)
        broke_low = last_price_value < float(low_before)

    if last_price_value <= 0.0 and perp_ticker is not None:
        last_price_value = _ticker_last_price(perp_ticker)
    if last_price_value <= 0.0 and spot_ticker is not None:
        last_price_value = _ticker_last_price(spot_ticker)

    pvf = PriceVolumeFeatures(
        symbol=symbol,
        last_price=float(last_price_value),
        ret_1m=price_changes.get(1, 0.0),
        ret_3m=price_changes.get(3, 0.0),
        ret_5m=price_changes.get(5, 0.0),
        ret_15m=price_changes.get(15, 0.0),
        ret_60m=price_changes.get(60, 0.0),
        ret_180m=price_changes.get(180, 0.0),
        ret_240m=price_changes.get(240, 0.0),
        ret_1440m=price_changes.get(1440, 0.0),
        broke_local_high=broke_high,
        broke_local_low=broke_low,
        volume_1m=volumes.get(1, 0.0),
        volume_5m=volumes.get(5, 0.0),
        volume_15m=volumes.get(15, 0.0),
        volume_30m=vol_30m,
        volume_60m=vol_60m,
        volume_24h=volume_24h,
        volume_spike_1m=volume_spike_1m,
        volume_spike_5m=volume_spike_5m,
        volume_spike_15m=volume_spike_15m,
    )

    # -------- NEW: POC location (0..1) --------
    try:
        _loc, poc_price, high, low, trades_n = state.get_poc(symbol, now=now)
        poc_location = 0.0
        if trades_n > 0 and high > low and poc_price > 0:
            poc_location = (float(poc_price) - float(low)) / (float(high) - float(low))
            poc_location = max(0.0, min(1.0, float(poc_location)))
        else:
            poc_location = 0.0
        _maybe_set_dataclass_field(pvf, "poc_location", float(poc_location))
    except Exception:
        _maybe_set_dataclass_field(pvf, "poc_location", 0.0)

    return pvf


def _calc_return_and_volume_window(
    trades,
    now: datetime,
    minutes: int,
) -> Tuple[float, float]:
    if minutes <= 0:
        return 0.0, 0.0
    start = now - timedelta(minutes=minutes)
    window_trades = [t for t in trades if t.ts >= start]
    if not window_trades:
        return 0.0, 0.0

    first_price = window_trades[0].price
    last_price = window_trades[-1].price
    ret = (last_price / first_price - 1.0) * 100.0 if first_price > 0 else 0.0

    volume_quote = sum(t.quote_value for t in window_trades)
    return ret, volume_quote


def _extract_prices_window(trades, now: datetime, minutes: int) -> List[float]:
    start = now - timedelta(minutes=minutes)
    return [t.price for t in trades if t.ts >= start]


# ============================================================
#  VOLATILITY (?, ATR) + compression/absorption metrics
# ============================================================


def _calc_volatility_features(
    symbol: str,
    now: datetime,
    trades,
    state: MarketState,
    settings: Settings,
) -> VolatilityFeatures:
    """
    ?/ATR по минутным клоузам. Если доступны minute_closes из MarketState — используем их.
    Дополнительно считаем atr_15m/sigma_15m и compression.
    """
    minute_closes = []
    try:
        minute_closes = state.get_minute_closes(symbol)
    except Exception:
        minute_closes = []

    closes: List[float] = []
    if minute_closes:
        closes = [px for _, px in minute_closes if px and px > 0]
    else:
        # fallback: reconstruct from trades
        minute_prices: Dict[datetime, float] = {}
        for t in trades:
            minute_ts = t.ts.replace(second=0, microsecond=0)
            minute_prices[minute_ts] = t.price
        if minute_prices:
            minutes_sorted = sorted(minute_prices.keys())
            closes = [minute_prices[m] for m in minutes_sorted if minute_prices[m] > 0]

    if len(closes) < 3:
        return VolatilityFeatures(symbol=symbol)

    log_returns: List[float] = []
    abs_moves: List[float] = []
    for i in range(1, len(closes)):
        p0, p1 = closes[i - 1], closes[i]
        if p0 <= 0 or p1 <= 0:
            continue
        lr = math.log(p1 / p0)
        log_returns.append(lr)
        abs_moves.append(abs(p1 - p0))

    if not log_returns:
        return VolatilityFeatures(symbol=symbol)

    lr_15m = log_returns[-15:]
    abs_15m = abs_moves[-15:]
    lr_1h = log_returns[-60:]
    abs_1h = abs_moves[-60:]

    sigma_15m = pstdev(lr_15m) if len(lr_15m) > 1 else 0.0
    atr_15m = mean(abs_15m) if abs_15m else 0.0

    sigma_1h = pstdev(lr_1h) if len(lr_1h) > 1 else 0.0
    atr_1h = mean(abs_1h) if abs_1h else 0.0

    sigma_24h = pstdev(log_returns) if len(log_returns) > 1 else sigma_1h
    atr_24h = mean(abs_moves) if abs_moves else atr_1h

    move_sigma_1h = 0.0
    if len(closes) >= 6 and sigma_1h > 0:
        p0 = closes[-6]
        p1 = closes[-1]
        if p0 > 0 and p1 > 0:
            ret_5m = math.log(p1 / p0)
            move_sigma_1h = abs(ret_5m) / (sigma_1h * math.sqrt(5.0))

    move_sigma_24h = move_sigma_1h

    volf = VolatilityFeatures(
        symbol=symbol,
        sigma_1h=sigma_1h,
        sigma_24h=sigma_24h,
        atr_1h=atr_1h,
        atr_24h=atr_24h,
        move_sigma_score_1h=move_sigma_1h,
        move_sigma_score_24h=move_sigma_24h,
    )

    # compression: 0..1, where 1 = very compressed (atr_15m << atr_1h)
    eps = 1e-9
    compression = 0.0
    if atr_1h > eps:
        ratio = atr_15m / atr_1h
        compression = max(0.0, min(1.0, 1.0 - ratio))

    _maybe_set_dataclass_field(volf, "sigma_15m", float(sigma_15m))
    _maybe_set_dataclass_field(volf, "atr_15m", float(atr_15m))
    _maybe_set_dataclass_field(volf, "compression", float(compression))

    return volf


# ============================================================
#  DELTA / TAKERS + CVD slopes / divergence flags
# ============================================================


def _calc_delta_features(
    symbol: str,
    now: datetime,
    trades,
    pv: PriceVolumeFeatures,
) -> DeltaFeatures:
    df = DeltaFeatures(symbol=symbol)

    windows = [1, 5, 30, 60]
    buy_vol: Dict[int, float] = {}
    sell_vol: Dict[int, float] = {}

    for w in windows:
        b, s = _taker_volume_window(trades, now, minutes=w)
        buy_vol[w] = b
        sell_vol[w] = s

    df.taker_buy_volume_1m = buy_vol[1]
    df.taker_sell_volume_1m = sell_vol[1]
    df.taker_buy_volume_5m = buy_vol[5]
    df.taker_sell_volume_5m = sell_vol[5]
    df.taker_buy_volume_30m = buy_vol[30]
    df.taker_sell_volume_30m = sell_vol[30]
    df.taker_buy_volume_60m = buy_vol[60]
    df.taker_sell_volume_60m = sell_vol[60]

    df.delta_1m = buy_vol[1] - sell_vol[1]
    df.delta_5m = buy_vol[5] - sell_vol[5]
    df.delta_30m = buy_vol[30] - sell_vol[30]
    df.delta_60m = buy_vol[60] - sell_vol[60]

    df.cumulative_delta_60m = df.delta_60m

    whale_threshold = 10_000.0
    start_15m = now - timedelta(minutes=15)
    whales = [t for t in trades if t.ts >= start_15m and t.quote_value >= whale_threshold]
    df.whale_trades_count_15m = len(whales)
    df.whale_volume_15m = sum(t.quote_value for t in whales)

    df.buy_sell_ratio_5m = _ratio(buy_vol[5], sell_vol[5])
    df.buy_sell_ratio_60m = _ratio(buy_vol[60], sell_vol[60])

    total_5m = buy_vol[5] + sell_vol[5]
    df.sell_share_5m = (sell_vol[5] / total_5m) if total_5m > 0 else 0.5

    # -------- CVD slopes + divergence flags --------
    cvd_slope_30m, cvd_slope_60m, divergence_flags = _calc_cvd_slope_and_divergence(
        trades=trades,
        now=now,
        pv=pv,
    )
    _maybe_set_dataclass_field(df, "cvd_slope_30m", float(cvd_slope_30m))
    _maybe_set_dataclass_field(df, "cvd_slope_60m", float(cvd_slope_60m))
    _maybe_set_dataclass_field(df, "divergence_flags", int(divergence_flags))

    return df


def _taker_volume_window(
    trades,
    now: datetime,
    minutes: int,
) -> Tuple[float, float]:
    start = now - timedelta(minutes=minutes)
    buy = 0.0
    sell = 0.0
    for t in trades:
        if t.ts < start:
            continue
        if t.side == "Buy":
            buy += t.quote_value
        elif t.side == "Sell":
            sell += t.quote_value
    return buy, sell


def _ratio(a: float, b: float) -> float:
    if b <= 0.0 and a <= 0.0:
        return 1.0
    if b <= 0.0:
        return float("inf")
    return a / b


def _calc_cvd_slope_and_divergence(
    *,
    trades,
    now: datetime,
    pv: PriceVolumeFeatures,
) -> Tuple[float, float, int]:
    """
    Считаем CVD по минутам (quote delta), затем slope на 30m/60m.
    divergence_flags (bitmask):
      1 = price_up & cvd_down (30m)
      2 = price_down & cvd_up (30m)
    """
    start_60m = now - timedelta(minutes=60)
    minute_delta: Dict[datetime, float] = {}

    for t in trades:
        if t.ts < start_60m:
            continue
        mdt = t.ts.replace(second=0, microsecond=0)
        d = t.quote_value if t.side == "Buy" else (-t.quote_value if t.side == "Sell" else 0.0)
        minute_delta[mdt] = float(minute_delta.get(mdt, 0.0) + d)

    if len(minute_delta) < 10:
        return 0.0, 0.0, 0

    minutes_sorted = sorted(minute_delta.keys())
    deltas = [minute_delta[m] for m in minutes_sorted]

    cvd: List[float] = []
    s = 0.0
    for d in deltas:
        s += d
        cvd.append(s)

    def slope_last(n: int) -> float:
        if len(cvd) < max(8, n // 2):
            return 0.0
        y = cvd[-n:] if len(cvd) >= n else cvd[:]
        return _linear_regression_slope(list(range(len(y))), y)

    cvd_slope_30m = slope_last(30)
    cvd_slope_60m = slope_last(60)

    ret_30m, _ = _calc_return_and_volume_window(trades, now, minutes=30)

    flags = 0
    price_thr = 0.10  # 0.10% to ignore noise
    if ret_30m > price_thr and cvd_slope_30m < 0:
        flags |= 1
    if ret_30m < -price_thr and cvd_slope_30m > 0:
        flags |= 2

    return float(cvd_slope_30m), float(cvd_slope_60m), int(flags)


def _linear_regression_slope(x: List[float], y: List[float]) -> float:
    """
    OLS slope for y = a + b*x.
    """
    n = len(x)
    if n < 2:
        return 0.0
    mx = sum(x) / n
    my = sum(y) / n
    num = 0.0
    den = 0.0
    for xi, yi in zip(x, y):
        dx = xi - mx
        num += dx * (yi - my)
        den += dx * dx
    if den <= 0:
        return 0.0
    return num / den


# ============================================================
#  ORDERBOOK + wall persistence / pull events + refill rate
# ============================================================


def _calc_orderbook_features(
    symbol: str,
    now: datetime,
    orderbook,
    state: MarketState,
) -> OrderBookFeatures:
    obf = OrderBookFeatures(symbol=symbol)

    # NEW: depth_refill_rate even if we don't have current snapshot (it is maintained by MarketState)
    try:
        _maybe_set_dataclass_field(obf, "depth_refill_rate", float(state.get_depth_refill_rate(symbol)))
    except Exception:
        _maybe_set_dataclass_field(obf, "depth_refill_rate", 0.0)

    if orderbook is None or not orderbook.bids.levels or not orderbook.asks.levels:
        # even if no snapshot — still try to expose wall state (will be zeros)
        try:
            ws = state.get_wall_state(symbol, now=now)
            _maybe_set_dataclass_field(obf, "wall_persistence_bid_s", float(ws.bid_persistence_s))
            _maybe_set_dataclass_field(obf, "wall_persistence_ask_s", float(ws.ask_persistence_s))
            _maybe_set_dataclass_field(obf, "wall_pull_event", bool(ws.pull_event))
            _maybe_set_dataclass_field(obf, "wall_pull_side", ws.pull_side)
        except Exception:
            pass
        return obf

    best_bid = orderbook.bids.levels[0][0]
    best_ask = orderbook.asks.levels[0][0]
    if best_bid <= 0 or best_ask <= 0:
        return obf

    mid = (best_bid + best_ask) / 2.0
    spread = best_ask - best_bid
    obf.spread_percent = (spread / mid * 100.0) if mid > 0 else 0.0

    band = 0.005  # ±0.5%
    bid_depth_near = 0.0
    ask_depth_near = 0.0

    bid_volumes: List[float] = []
    for price, _, quote in orderbook.bids.levels:
        if abs(price - mid) / mid <= band:
            bid_depth_near += quote
            bid_volumes.append(quote)

    ask_volumes: List[float] = []
    for price, _, quote in orderbook.asks.levels:
        if abs(price - mid) / mid <= band:
            ask_depth_near += quote
            ask_volumes.append(quote)

    obf.bid_depth_near = bid_depth_near
    obf.ask_depth_near = ask_depth_near

    total_depth = bid_depth_near + ask_depth_near
    obf.depth_imbalance_near = (bid_depth_near / total_depth) if total_depth > 0 else 0.5

    def detect_wall(volumes: List[float]) -> Tuple[bool, float]:
        if not volumes:
            return False, 0.0
        avg = sum(volumes) / len(volumes)
        if avg <= 0:
            return False, 0.0
        threshold = avg * 3.0
        max_vol = max(volumes)
        return (max_vol >= threshold), (max_vol if max_vol >= threshold else 0.0)

    obf.has_bid_walls, obf.bid_wall_size = detect_wall(bid_volumes)
    obf.has_ask_walls, obf.ask_wall_size = detect_wall(ask_volumes)

    # wall persistence / pull event from MarketState
    try:
        ws = state.get_wall_state(symbol, now=now)
        _maybe_set_dataclass_field(obf, "wall_persistence_bid_s", float(ws.bid_persistence_s))
        _maybe_set_dataclass_field(obf, "wall_persistence_ask_s", float(ws.ask_persistence_s))
        _maybe_set_dataclass_field(obf, "wall_pull_event", bool(ws.pull_event))
        _maybe_set_dataclass_field(obf, "wall_pull_side", ws.pull_side)
    except Exception:
        pass

    return obf


# ============================================================
#  FUTURES / PERPS + OI patterns + funding turn/change + liq 1m
# ============================================================


def _finite_float(x: Any, default: float = 0.0) -> float:
    try:
        v = float(x)
        if v != v or math.isinf(v):
            return float(default)
        return v
    except Exception:
        return float(default)


def _get_long_short_from_state(
    state: MarketState,
    symbol: str,
    now: datetime,
) -> Tuple[float, float, float]:
    """
    Best-effort resolver for Bybit long/short (account) ratios from MarketState.

    Expected contract (per plan):
      state.get_long_short_ratios(symbol) -> (buy_ratio, sell_ratio, long_short_ratio)

    Safe defaults:
      (0.0, 0.0, 1.0)
    """
    default = (0.0, 0.0, 1.0)

    fn_candidates = [
        getattr(state, "get_long_short_ratios", None),
        getattr(state, "get_long_short_ratio", None),
    ]
    fn = next((f for f in fn_candidates if callable(f)), None)
    if fn is None:
        return default

    try:
        res = fn(symbol)  # type: ignore[misc]
    except TypeError:
        try:
            res = fn(symbol, now=now)  # type: ignore[misc]
        except Exception:
            return default
    except Exception:
        return default

    try:
        buy_ratio, sell_ratio, ls_ratio = res
    except Exception:
        return default

    br = max(0.0, _finite_float(buy_ratio, 0.0))
    sr = max(0.0, _finite_float(sell_ratio, 0.0))

    # prefer provided ratio; otherwise compute
    lr = _finite_float(ls_ratio, 0.0)
    if lr <= 0.0:
        if sr > 0.0:
            lr = br / sr
        else:
            lr = 1.0

    # cap extreme outliers to avoid inf/nan in downstream (dataset/formatting)
    if lr != lr or math.isinf(lr):
        lr = 1.0
    lr = max(0.0, min(100.0, float(lr)))

    return float(br), float(sr), float(lr)


def _calc_futures_features(
    symbol: str,
    now: datetime,
    pv: PriceVolumeFeatures,
    perp_ticker,
    oi_history: List[Tuple[datetime, float]],
    funding_history: List[Tuple[datetime, float]],
    basis_history: List[Tuple[datetime, float]],  # basis_percent history
    liqs,
    state: MarketState,
    settings: Settings,
) -> FuturesFeatures:
    ff = FuturesFeatures(symbol=symbol)

    # -------- current snapshot (from ticker) --------
    if perp_ticker is not None:
        ff.open_interest = getattr(perp_ticker, "open_interest", 0.0) or 0.0
        ff.funding_rate = getattr(perp_ticker, "funding_rate", 0.0) or 0.0

        if getattr(perp_ticker, "basis_rate", None) is not None:
            ff.basis_percent = float(perp_ticker.basis_rate) * 100.0
        elif getattr(perp_ticker, "basis", None) is not None and getattr(perp_ticker, "last_price", 0.0) > 0:
            ff.basis_percent = float(perp_ticker.basis) / float(perp_ticker.last_price) * 100.0

    ff.open_interest_change_5m = _percent_change_from_history(oi_history, now, minutes=5)
    ff.open_interest_change_15m = _percent_change_from_history(oi_history, now, minutes=15)
    ff.open_interest_change_60m = _percent_change_from_history(oi_history, now, minutes=60)
    ff.open_interest_zscore = _z_score_latest(oi_history)

    ff.funding_extreme_score = _z_score_latest(funding_history)
    ff.basis_change_15m = _absolute_change_from_history(basis_history, now, minutes=15)

    # -------- BLOCK C: long/short (buy/sell) ratios from MarketState --------
    # Safe defaults: buy=0, sell=0, ratio=1.0
    try:
        buy_ratio, sell_ratio, long_short_ratio = _get_long_short_from_state(state, symbol, now)
    except Exception:
        buy_ratio, sell_ratio, long_short_ratio = 0.0, 0.0, 1.0

    _maybe_set_dataclass_field(ff, "buy_ratio", float(buy_ratio))
    _maybe_set_dataclass_field(ff, "sell_ratio", float(sell_ratio))
    ff.long_short_ratio = float(long_short_ratio) if long_short_ratio > 0 else 1.0

    # funding change / turn
    funding_change_30m = _absolute_change_from_history(funding_history, now, minutes=30)
    _maybe_set_dataclass_field(ff, "funding_change_30m", float(funding_change_30m))

    funding_turn_flag = _detect_funding_turn(funding_history, now=now, settings=settings)
    _maybe_set_dataclass_field(ff, "funding_turn_flag", bool(funding_turn_flag))

    # OI-to-price ratios + accumulation score
    oi_to_price_15m = _safe_ratio(ff.open_interest_change_15m, pv.ret_15m, denom_floor=0.10, cap=100.0)
    oi_to_price_60m = _safe_ratio(ff.open_interest_change_60m, pv.ret_60m, denom_floor=0.10, cap=100.0)
    _maybe_set_dataclass_field(ff, "oi_to_price_ratio_15m", float(oi_to_price_15m))
    _maybe_set_dataclass_field(ff, "oi_to_price_ratio_60m", float(oi_to_price_60m))

    oi_acc_score = _oi_accumulation_score(
        oi_change_60m=ff.open_interest_change_60m,
        price_ret_60m=pv.ret_60m,
        settings=settings,
    )
    _maybe_set_dataclass_field(ff, "oi_accumulation_score", float(oi_acc_score))

    # -------- legacy liquidations (5m/15m) --------
    start_5m = now - timedelta(minutes=5)
    start_15m = now - timedelta(minutes=15)
    long_liq_5m = short_liq_5m = 0.0
    long_liq_15m = short_liq_15m = 0.0

    for ev in liqs:
        if ev.ts < start_15m:
            continue

        # allLiquidation: Buy -> liquidation of long; Sell -> liquidation of short
        if ev.side == "Buy":
            long_liq_15m += ev.quote_value
            if ev.ts >= start_5m:
                long_liq_5m += ev.quote_value
        elif ev.side == "Sell":
            short_liq_15m += ev.quote_value
            if ev.ts >= start_5m:
                short_liq_5m += ev.quote_value

    ff.long_liquidation_volume_5m = long_liq_5m
    ff.short_liquidation_volume_5m = short_liq_5m
    ff.long_liquidation_volume_15m = long_liq_15m
    ff.short_liquidation_volume_15m = short_liq_15m

    # -------- NEW: liquidation 1m (L/S) from MarketState aggregator --------
    try:
        liq_long_1m, liq_short_1m = state.get_liq_1m(symbol, now=now)
        _maybe_set_dataclass_field(ff, "liq_long_1m_usdt", float(liq_long_1m))
        _maybe_set_dataclass_field(ff, "liq_short_1m_usdt", float(liq_short_1m))
    except Exception:
        _maybe_set_dataclass_field(ff, "liq_long_1m_usdt", 0.0)
        _maybe_set_dataclass_field(ff, "liq_short_1m_usdt", 0.0)

    return ff


def _detect_funding_turn(history: List[Tuple[datetime, float]], *, now: datetime, settings: Settings) -> bool:
    """
    funding_turn_flag: "перелом funding" — смена знака или резкий разворот.
    """
    if len(history) < 3:
        return False

    latest = history[-1][1]
    t0 = now - timedelta(minutes=30)

    prev: Optional[float] = None
    for ts, v in reversed(history):
        if ts <= t0:
            prev = v
            break
    if prev is None:
        prev = history[0][1]

    if latest == 0 or prev == 0:
        sign_change = (latest != 0) and (prev != 0) and (latest * prev < 0)
    else:
        sign_change = latest * prev < 0

    thr = float(
        getattr(getattr(settings, "context", None), "funding", None)
        and getattr(settings.context.funding, "turn_threshold", 0.0005)
        or 0.0005
    )
    change = latest - float(prev)

    if sign_change:
        return True
    if abs(change) >= thr and abs(latest) >= thr:
        return True
    return False


def _oi_accumulation_score(*, oi_change_60m: float, price_ret_60m: float, settings: Settings) -> float:
    """
    High when OI grows and price changes little.
    Defaults are intentionally conservative to avoid overfitting early.
    """
    price_thr = float(
        getattr(getattr(settings, "context", None), "oi_patterns", None)
        and getattr(settings.context.oi_patterns, "max_abs_price_move_percent", 1.0)
        or 1.0
    )
    oi_scale = float(
        getattr(getattr(settings, "context", None), "oi_patterns", None)
        and getattr(settings.context.oi_patterns, "oi_scale_percent", 10.0)
        or 10.0
    )

    if oi_change_60m <= 0:
        return 0.0

    abs_move = abs(price_ret_60m)
    if abs_move >= price_thr or price_thr <= 0:
        return 0.0

    oi_part = clamp01(oi_change_60m / max(oi_scale, 1e-9))
    price_part = clamp01(1.0 - (abs_move / max(price_thr, 1e-9)))
    return clamp01(oi_part * price_part)


def _safe_ratio(num: float, denom: float, *, denom_floor: float, cap: float) -> float:
    d = max(abs(denom), float(denom_floor))
    r = float(num) / d
    if cap > 0:
        r = max(-cap, min(cap, r))
    return r


def _percent_change_from_history(
    history: List[Tuple[datetime, float]],
    now: datetime,
    minutes: int,
) -> float:
    if not history:
        return 0.0
    start = now - timedelta(minutes=minutes)
    values = [(ts, v) for ts, v in history if ts >= start]
    if len(values) < 2:
        return 0.0
    v0 = values[0][1]
    v1 = values[-1][1]
    if v0 <= 0:
        return 0.0
    return (v1 / v0 - 1.0) * 100.0


def _absolute_change_from_history(
    history: List[Tuple[datetime, float]],
    now: datetime,
    minutes: int,
) -> float:
    if not history:
        return 0.0
    start = now - timedelta(minutes=minutes)
    values = [(ts, v) for ts, v in history if ts >= start]
    if len(values) < 2:
        return 0.0
    return float(values[-1][1] - values[0][1])


def _z_score_latest(history: List[Tuple[datetime, float]]) -> float:
    if len(history) < 8:
        return 0.0
    vals = [v for _, v in history]
    latest = vals[-1]
    mu = mean(vals)
    sigma = pstdev(vals)
    if sigma <= 0:
        return 0.0
    return (latest - mu) / sigma


# ============================================================
#  STATUS / DELIST / REDUCE-ONLY
# ============================================================


def _maybe_set_dataclass_field(obj, field: str, value) -> None:
    """
    Аккуратно (без падений) проставляет поле dataclass, если оно существует.
    """
    try:
        fields = getattr(obj, "__dataclass_fields__", None)
        if isinstance(fields, dict) and field in fields:
            setattr(obj, field, value)
    except Exception:
        return


def _calc_status_features(
    symbol: str,
    state: MarketState,
    settings: Settings,
    spot_available: bool,
    data_quality: str,
) -> StatusFeatures:
    spot_cat = settings.bybit.category_spot
    perp_cat = settings.bybit.category_perp

    info_perp = state.get_instrument_info(perp_cat, symbol)
    info_spot = state.get_instrument_info(spot_cat, symbol)

    raw = info_perp or info_spot or {}
    status_str = str(raw.get("status") or "Unknown")

    status_code = _map_status_code(status_str)
    is_trading = status_code == InstrumentStatusCode.TRADING

    max_leverage = None
    leverage_filter = raw.get("leverageFilter")
    if isinstance(leverage_filter, dict):
        leverage_str = leverage_filter.get("maxLeverage")
        if leverage_str is not None:
            try:
                max_leverage = float(leverage_str)
            except ValueError:
                max_leverage = None

    delist_soon = status_code not in (InstrumentStatusCode.TRADING, InstrumentStatusCode.PRE_LAUNCH)

    st = StatusFeatures(
        symbol=symbol,
        status_code=status_code,
        is_trading=is_trading,
        delist_soon=delist_soon,
        reduce_only_mode=False,
        max_leverage=max_leverage,
        has_recent_delist_announcement=False,
        has_recent_leverage_change_announcement=False,
    )

    _maybe_set_dataclass_field(st, "spot_available", bool(spot_available))
    _maybe_set_dataclass_field(st, "data_quality", str(data_quality))
    return st


def _map_status_code(status_str: str) -> InstrumentStatusCode:
    s = status_str.lower()
    if s == "trading":
        return InstrumentStatusCode.TRADING
    if s == "prelaunch":
        return InstrumentStatusCode.PRE_LAUNCH
    if s == "settling":
        return InstrumentStatusCode.SETTLING
    if s == "delivering":
        return InstrumentStatusCode.DELIVERING
    if s == "closed":
        return InstrumentStatusCode.CLOSED
    return InstrumentStatusCode.UNKNOWN


# ============================================================
#  CONTEXT + BTC regime/corr/divergence + absorption + stops
# ============================================================


def _calc_context_features(
    symbol: str,
    now: datetime,
    pv: PriceVolumeFeatures,
    vol: VolatilityFeatures,
    ob: OrderBookFeatures,
    fut: FuturesFeatures,
    state: MarketState,
    settings: Settings,
    spot_available: bool,
    data_quality: str,
) -> ContextFeatures:
    ctx_cfg = settings.context

    # ----- HTF trend -----
    htf_cfg = ctx_cfg.htf_trend
    ret_4h = pv.ret_240m
    ret_24h = pv.ret_1440m

    if ret_4h >= htf_cfg.up_ret_4h_threshold_percent or ret_24h >= htf_cfg.up_ret_24h_threshold_percent:
        htf_trend = HTFTrend.UP
    elif ret_4h <= htf_cfg.down_ret_4h_threshold_percent or ret_24h <= htf_cfg.down_ret_24h_threshold_percent:
        htf_trend = HTFTrend.DOWN
    elif abs(ret_4h) <= htf_cfg.range_max_abs_4h_percent and abs(ret_24h) <= htf_cfg.range_max_abs_24h_percent:
        htf_trend = HTFTrend.RANGE
    else:
        htf_trend = HTFTrend.RANGE

    # ----- market regime -----
    mr_cfg = ctx_cfg.market_regime
    ret_60m = pv.ret_60m
    if vol.move_sigma_score_1h >= mr_cfg.breakout_move_sigma_1h and pv.volume_spike_5m >= mr_cfg.breakout_volume_spike_5m:
        market_regime = MarketRegime.BREAKOUT
    elif abs(ret_60m) <= mr_cfg.chop_max_abs_ret_60m_percent and vol.sigma_1h <= mr_cfg.chop_max_sigma_1h:
        market_regime = MarketRegime.CHOP
    else:
        market_regime = MarketRegime.NORMAL

    # ----- liquidity tiers -----
    lq_cfg = ctx_cfg.liquidity_quality
    vol24 = pv.volume_24h
    depth = ob.bid_depth_near + ob.ask_depth_near
    spread = ob.spread_percent

    if vol24 >= lq_cfg.high_volume_24h_usdt and depth >= lq_cfg.high_depth_usdt:
        liquidity_tier = LiquidityTier.HIGH
    elif vol24 >= lq_cfg.mid_volume_24h_usdt and depth >= lq_cfg.mid_depth_usdt:
        liquidity_tier = LiquidityTier.MID
    else:
        liquidity_tier = LiquidityTier.LOW

    if spread <= 0:
        spread_risk = SpreadRisk.NORMAL
    elif spread <= lq_cfg.spread_normal_max_percent:
        spread_risk = SpreadRisk.NORMAL
    elif spread <= lq_cfg.spread_high_max_percent:
        spread_risk = SpreadRisk.HIGH
    else:
        spread_risk = SpreadRisk.EXTREME

    base_on_depth = depth * 0.2
    base_on_volume = vol24 * 0.01
    candidates = [x for x in (base_on_depth, base_on_volume) if x > 0]
    capacity_usdt = max(100.0, min(candidates)) if candidates else 0.0

    ctx = ContextFeatures(
        symbol=symbol,
        ts=now,
        htf_trend=htf_trend,
        htf_ret_4h=ret_4h,
        htf_ret_24h=ret_24h,
        market_regime=market_regime,
        liquidity_tier=liquidity_tier,
        spread_risk=spread_risk,
        capacity_usdt=capacity_usdt,
    )

    _maybe_set_dataclass_field(ctx, "spot_available", bool(spot_available))
    _maybe_set_dataclass_field(ctx, "data_quality", str(data_quality))

    # ----- BTC/market context -----
    ref_cfg = getattr(ctx_cfg, "market_reference", None)
    ref_symbol = str(getattr(ref_cfg, "reference_symbol", "BTCUSDT")).strip() if ref_cfg is not None else "BTCUSDT"
    corr_window_m = int(getattr(ref_cfg, "correlation_window_minutes", 60)) if ref_cfg is not None else 60

    btc_ret_5m = _safe_state_return(state, ref_symbol, minutes=5)
    btc_ret_1h = _safe_state_return(state, ref_symbol, minutes=60)
    btc_ret_4h = _safe_state_return(state, ref_symbol, minutes=240)

    _maybe_set_dataclass_field(ctx, "btc_ret_5m", float(btc_ret_5m))
    _maybe_set_dataclass_field(ctx, "btc_ret_1h", float(btc_ret_1h))
    _maybe_set_dataclass_field(ctx, "btc_ret_4h", float(btc_ret_4h))

    alt_btc_div_1h = float(pv.ret_60m - btc_ret_1h)
    _maybe_set_dataclass_field(ctx, "alt_btc_divergence_1h", float(alt_btc_div_1h))

    corr = _rolling_corr_minute_returns(state, symbol, ref_symbol, window_minutes=corr_window_m)
    _maybe_set_dataclass_field(ctx, "correlation_short_window", float(corr))

    mvr = _market_volatility_regime_from_btc(state, ref_symbol, window_minutes=max(60, corr_window_m))
    _maybe_set_dataclass_field(ctx, "market_volatility_regime", mvr)

    sec_symbol = str(getattr(ref_cfg, "secondary_symbol", "")).strip() if ref_cfg is not None else ""
    include_sec = bool(getattr(ref_cfg, "include_secondary", True)) if ref_cfg is not None else True
    if include_sec and sec_symbol:
        eth_ret_1h = _safe_state_return(state, sec_symbol, minutes=60)
        eth_ret_4h = _safe_state_return(state, sec_symbol, minutes=240)
        _maybe_set_dataclass_field(ctx, "eth_ret_1h", float(eth_ret_1h))
        _maybe_set_dataclass_field(ctx, "eth_ret_4h", float(eth_ret_4h))

    # ----- absorption/stealth metrics -----
    range_proxy = float(getattr(vol, "atr_1h", 0.0) or 0.0)
    if range_proxy <= 0:
        range_proxy = abs(float(pv.ret_60m))
    volume_to_range_ratio = (pv.volume_60m / range_proxy) if range_proxy > 0 else 0.0

    v5 = float(pv.volume_5m or 0.0)
    denom_m = (v5 / 1_000_000.0) if v5 > 0 else 0.0
    price_impact = (abs(float(pv.ret_5m)) / denom_m) if denom_m > 0 else 0.0

    compression = float(getattr(vol, "compression", 0.0) or 0.0)

    _maybe_set_dataclass_field(vol, "volume_to_range_ratio", float(volume_to_range_ratio))
    _maybe_set_dataclass_field(vol, "price_impact", float(price_impact))
    _maybe_set_dataclass_field(ctx, "volume_to_range_ratio", float(volume_to_range_ratio))
    _maybe_set_dataclass_field(ctx, "price_impact", float(price_impact))
    _maybe_set_dataclass_field(ctx, "compression", float(compression))

    # ----- stop-map surrogates -----
    dist_high, dist_low, breakout_pressure = _stop_map_surrogates_from_trades(
        state=state,
        symbol=symbol,
        now=now,
        pv=pv,
        settings=settings,
    )
    _maybe_set_dataclass_field(ctx, "distance_to_recent_high", float(dist_high))
    _maybe_set_dataclass_field(ctx, "distance_to_recent_low", float(dist_low))
    _maybe_set_dataclass_field(ctx, "breakout_pressure", float(breakout_pressure))

    return ctx


def _safe_state_return(state: MarketState, symbol: str, *, minutes: int) -> float:
    try:
        return float(state.get_return_percent(symbol, minutes))
    except Exception:
        return 0.0


def _rolling_corr_minute_returns(
    state: MarketState,
    symbol_a: str,
    symbol_b: str,
    *,
    window_minutes: int,
) -> float:
    """
    Pearson correlation of minute-to-minute returns between symbol_a and symbol_b.
    Uses intersection of minute timestamps.
    """
    w = max(10, int(window_minutes))

    try:
        a = state.get_minute_closes(symbol_a)
        b = state.get_minute_closes(symbol_b)
    except Exception:
        return 0.0

    if len(a) < 12 or len(b) < 12:
        return 0.0

    ra = _minute_returns_map(a, max_points=w + 2)
    rb = _minute_returns_map(b, max_points=w + 2)

    common = sorted(set(ra.keys()) & set(rb.keys()))
    if len(common) < 10:
        return 0.0

    common = common[-w:]
    xa = [ra[t] for t in common]
    xb = [rb[t] for t in common]
    return float(_pearson_corr(xa, xb))


def _minute_returns_map(
    closes: List[Tuple[datetime, float]],
    *,
    max_points: int,
) -> Dict[datetime, float]:
    out: Dict[datetime, float] = {}
    if not closes:
        return out

    data = closes[-max_points:] if len(closes) > max_points else closes[:]
    for i in range(1, len(data)):
        _t0, p0 = data[i - 1]
        t1, p1 = data[i]
        if p0 and p0 > 0 and p1 and p1 > 0:
            out[t1] = (p1 / p0 - 1.0) * 100.0
    return out


def _pearson_corr(x: List[float], y: List[float]) -> float:
    n = min(len(x), len(y))
    if n < 3:
        return 0.0
    x = x[-n:]
    y = y[-n:]
    mx = sum(x) / n
    my = sum(y) / n
    num = 0.0
    dx2 = 0.0
    dy2 = 0.0
    for xi, yi in zip(x, y):
        dx = xi - mx
        dy = yi - my
        num += dx * dy
        dx2 += dx * dx
        dy2 += dy * dy
    den = math.sqrt(dx2 * dy2)
    if den <= 0:
        return 0.0
    return max(-1.0, min(1.0, num / den))


def _market_volatility_regime_from_btc(state: MarketState, btc_symbol: str, *, window_minutes: int) -> str:
    """
    Простая классификация волатильности рынка по BTC minute returns.
    Output: "low" | "normal" | "high"
    """
    w = max(30, int(window_minutes))
    try:
        closes = state.get_minute_closes(btc_symbol)
    except Exception:
        return "normal"

    if len(closes) < 80:
        return "normal"

    rmap = _minute_returns_map(closes, max_points=max(240, w + 2))
    rts = sorted(rmap.keys())
    if len(rts) < 60:
        return "normal"

    short = [rmap[t] for t in rts[-w:]] if len(rts) >= w else [rmap[t] for t in rts]
    long = [rmap[t] for t in rts[-240:]] if len(rts) >= 240 else [rmap[t] for t in rts]

    if len(short) < 20 or len(long) < 40:
        return "normal"

    s_short = pstdev(short) if len(short) > 1 else 0.0
    s_long = pstdev(long) if len(long) > 1 else 0.0
    if s_long <= 0:
        return "normal"

    ratio = s_short / s_long
    if ratio >= 1.5:
        return "high"
    if ratio <= 0.7:
        return "low"
    return "normal"


def _stop_map_surrogates_from_trades(
    *,
    state: MarketState,
    symbol: str,
    now: datetime,
    pv: PriceVolumeFeatures,
    settings: Settings,
) -> Tuple[float, float, float]:
    """
    distance_to_recent_high/low + breakout_pressure.
    distance_* in % (positive).
    breakout_pressure: 0..1 (heuristic).
    """
    closes = []
    try:
        mc = state.get_minute_closes(symbol)
        closes = [px for _, px in mc if px and px > 0]
    except Exception:
        closes = []

    if not closes:
        return 0.0, 0.0, 0.0

    n_4h = 240
    if len(closes) >= 30:
        win = closes[-n_4h:] if len(closes) >= n_4h else closes[-60:]
    else:
        win = closes[:]

    if not win:
        return 0.0, 0.0, 0.0

    last = win[-1]
    if last <= 0:
        return 0.0, 0.0, 0.0

    hi = max(win)
    lo = min(win)
    dist_high = ((hi - last) / last * 100.0) if hi > 0 else 0.0
    dist_low = ((last - lo) / last * 100.0) if lo > 0 else 0.0

    stop_cfg = getattr(getattr(settings, "context", None), "stop_map", None)
    thr = float(getattr(stop_cfg, "distance_threshold_percent", 0.5)) if stop_cfg is not None else 0.5
    thr = max(0.05, thr)

    vol_conf = min(2.0, float(pv.volume_spike_5m or 1.0)) / 2.0
    ph = max(0.0, min(1.0, 1.0 - (dist_high / thr))) * vol_conf if dist_high <= thr else 0.0
    pl = max(0.0, min(1.0, 1.0 - (dist_low / thr))) * vol_conf if dist_low <= thr else 0.0
    breakout_pressure = max(ph, pl)

    return float(dist_high), float(dist_low), float(breakout_pressure)


# ============================================================
#  SCORING HELPERS
# ============================================================


def _make_components(
    features: FeatureSet,
    scenario: ScenarioType,
    trend_score: float,
    orderflow_score: float,
    oi_score: float,
    liq_score: float,
    total_score: float,
) -> ScoreComponents:
    return ScoreComponents(
        symbol=features.symbol,
        ts=features.ts,
        scenario=scenario,
        trend_score=clamp01(trend_score),
        orderflow_score=clamp01(orderflow_score),
        oi_score=clamp01(oi_score),
        liq_score=clamp01(liq_score),
        total_score=clamp01(total_score),
    )


def _apply_regime_multiplier(
    total: float,
    context: ContextFeatures,
) -> float:
    if context.market_regime == MarketRegime.BREAKOUT:
        return clamp01(total * 1.1)
    if context.market_regime == MarketRegime.CHOP:
        return clamp01(total * 0.8)
    return total


# ============================================================
#  SCORING: 9 SCENARIOS
# ============================================================

# NOTE:
# Скоринги ниже оставлены по смыслу как были, чтобы не менять поведение модели/сигналов на этом шаге.


def _score_pump_start(features: FeatureSet, settings: Settings) -> Tuple[float, ScoreComponents]:
    cfg = settings.scenarios.pump_start
    pv = features.price_volume
    dt = features.delta
    ob = features.orderbook
    fut = features.futures
    ctx = features.context

    target_move = cfg.min_return_1_5m_percent
    short_move = max(pv.ret_5m, pv.ret_3m, pv.ret_1m)
    base_trend = clamp01(short_move / target_move) if target_move > 0 else 0.0

    if ctx.htf_trend == HTFTrend.UP:
        trend_score = base_trend * 1.2
    elif ctx.htf_trend == HTFTrend.DOWN:
        trend_score = base_trend * 0.7
    else:
        trend_score = base_trend

    _ = clamp01(pv.volume_spike_5m / cfg.min_volume_spike_5m) if cfg.min_volume_spike_5m > 0 else 0.0

    oi_raw = fut.open_interest_change_15m
    oi_score = clamp01(oi_raw / cfg.min_oi_change_10m_percent) if cfg.min_oi_change_10m_percent > 0 else 0.0

    delta_ratio = dt.buy_sell_ratio_5m if dt.buy_sell_ratio_5m != float("inf") else 10.0
    orderflow_score = clamp01(delta_ratio / cfg.min_delta_ratio) if cfg.min_delta_ratio > 0 else 0.0

    total_depth = ob.bid_depth_near + ob.ask_depth_near
    bid_dom = (ob.bid_depth_near / total_depth) if total_depth > 0 else 0.5
    liq_orderbook = clamp01((bid_dom - 0.5) * 2.0)

    if ctx.liquidity_tier == LiquidityTier.HIGH:
        liq_score = liq_orderbook * 1.1
    elif ctx.liquidity_tier == LiquidityTier.LOW:
        liq_score = liq_orderbook * 0.8
    else:
        liq_score = liq_orderbook

    funding_penalty = 1.0
    if cfg.max_funding_abs > 0 and abs(fut.funding_rate) > cfg.max_funding_abs and abs(fut.funding_rate) > 0:
        funding_penalty = max(0.5, cfg.max_funding_abs / abs(fut.funding_rate))

    raw_total = 0.35 * trend_score + 0.25 * orderflow_score + 0.25 * oi_score + 0.15 * liq_score
    raw_total = clamp01(raw_total * funding_penalty)
    total = _apply_regime_multiplier(raw_total, ctx)

    return total, _make_components(
        features=features,
        scenario=ScenarioType.PUMP_START,
        trend_score=trend_score,
        orderflow_score=orderflow_score,
        oi_score=oi_score,
        liq_score=liq_score,
        total_score=total,
    )


def _score_pump_overheat(features: FeatureSet, settings: Settings) -> Tuple[float, ScoreComponents]:
    cfg = settings.scenarios.pump_overheat
    pv = features.price_volume
    dt = features.delta
    ob = features.orderbook
    fut = features.futures
    ctx = features.context

    target_move = cfg.min_return_15_60m_percent
    ret_60 = pv.ret_60m
    base_trend = clamp01(ret_60 / target_move) if target_move > 0 else 0.0

    if ctx.htf_trend == HTFTrend.DOWN:
        trend_score = base_trend * 1.1
    elif ctx.htf_trend == HTFTrend.UP:
        trend_score = base_trend * 0.9
    else:
        trend_score = base_trend

    _ = clamp01(pv.volume_spike_5m / cfg.min_volume_spike_total) if cfg.min_volume_spike_total > 0 else 0.0

    oi_score = clamp01(fut.open_interest_change_60m / cfg.min_oi_total_increase_percent) if cfg.min_oi_total_increase_percent > 0 else 0.0

    funding_score = clamp01(abs(fut.funding_extreme_score) / cfg.funding_extreme_threshold) if cfg.funding_extreme_threshold > 0 else 0.0
    basis_score = clamp01(abs(fut.basis_percent) / cfg.basis_extreme_percent) if cfg.basis_extreme_percent > 0 else 0.0
    oi_score_combined = clamp01(0.6 * oi_score + 0.2 * funding_score + 0.2 * basis_score)

    delta_60 = dt.delta_60m
    delta_5 = dt.delta_5m
    if delta_60 > 0:
        if delta_5 <= 0:
            orderflow_score = 1.0
        else:
            ratio = delta_5 / delta_60
            orderflow_score = clamp01((1.0 - ratio) * 2.0)
    else:
        orderflow_score = 0.0

    total_depth = ob.bid_depth_near + ob.ask_depth_near
    ask_dom = (ob.ask_depth_near / total_depth) if total_depth > 0 else 0.5
    liq_score = clamp01((ask_dom - 0.5) * 2.0)

    raw_total = 0.30 * trend_score + 0.25 * orderflow_score + 0.30 * oi_score_combined + 0.15 * liq_score
    total = _apply_regime_multiplier(raw_total, ctx)

    return total, _make_components(
        features=features,
        scenario=ScenarioType.PUMP_OVERHEAT,
        trend_score=trend_score,
        orderflow_score=orderflow_score,
        oi_score=oi_score_combined,
        liq_score=liq_score,
        total_score=total,
    )


def _score_silent_accumulation(features: FeatureSet, settings: Settings) -> Tuple[float, ScoreComponents]:
    cfg = settings.scenarios.silent_accumulation
    pv = features.price_volume
    dt = features.delta
    ob = features.orderbook
    fut = features.futures
    ctx = features.context

    max_move = cfg.max_price_change_60m_percent
    abs_move = abs(pv.ret_60m)
    base_trend = clamp01((max_move - abs_move) / max_move) if max_move > 0 else 0.0

    if ctx.htf_trend == HTFTrend.UP:
        trend_score = base_trend * 1.1
    elif ctx.htf_trend == HTFTrend.DOWN:
        trend_score = base_trend * 0.8
    else:
        trend_score = base_trend

    oi_score = clamp01(fut.open_interest_change_60m / cfg.min_oi_change_60m_percent) if cfg.min_oi_change_60m_percent > 0 else 0.0
    orderflow_score = clamp01(dt.cumulative_delta_60m / cfg.min_positive_cum_delta_units) if dt.cumulative_delta_60m > 0 else 0.0

    total_depth = ob.bid_depth_near + ob.ask_depth_near
    bid_ratio = (ob.bid_depth_near / total_depth) if total_depth > 0 else 0.5
    liq_orderbook = clamp01((bid_ratio - 0.5) * 2.0)

    liq_score = liq_orderbook * 1.1 if ctx.liquidity_tier == LiquidityTier.HIGH else liq_orderbook

    raw_total = 0.30 * trend_score + 0.30 * oi_score + 0.25 * orderflow_score + 0.15 * liq_score
    total = _apply_regime_multiplier(raw_total, ctx)

    return total, _make_components(
        features=features,
        scenario=ScenarioType.SILENT_ACCUMULATION,
        trend_score=trend_score,
        orderflow_score=orderflow_score,
        oi_score=oi_score,
        liq_score=liq_score,
        total_score=total,
    )


def _score_silent_distribution(features: FeatureSet, settings: Settings) -> Tuple[float, ScoreComponents]:
    cfg = settings.scenarios.silent_distribution
    pv = features.price_volume
    dt = features.delta
    ob = features.orderbook
    fut = features.futures
    st = features.status
    ctx = features.context

    max_move = cfg.max_price_change_60m_percent
    abs_move = abs(pv.ret_60m)
    base_trend = clamp01((max_move - abs_move) / max_move) if max_move > 0 else 0.0

    if ctx.htf_trend == HTFTrend.DOWN:
        trend_score = base_trend * 1.2
    elif ctx.htf_trend == HTFTrend.UP:
        trend_score = base_trend * 0.8
    else:
        trend_score = base_trend

    oi_drop = -fut.open_interest_change_60m
    oi_score = clamp01(oi_drop / cfg.min_oi_drop_60m_percent) if cfg.min_oi_drop_60m_percent > 0 else 0.0
    orderflow_score = clamp01(-dt.cumulative_delta_60m / cfg.min_negative_cum_delta_units) if dt.cumulative_delta_60m < 0 else 0.0

    total_depth = ob.bid_depth_near + ob.ask_depth_near
    ask_ratio = (ob.ask_depth_near / total_depth) if total_depth > 0 else 0.5
    liq_orderbook = clamp01((ask_ratio - 0.5) * 2.0)

    status_bonus = 0.3 if cfg.watch_delist_announcements and (not st.is_trading or st.delist_soon) else 0.0
    liq_score = clamp01(liq_orderbook + status_bonus)

    raw_total = 0.25 * trend_score + 0.25 * oi_score + 0.25 * orderflow_score + 0.25 * liq_score
    total = _apply_regime_multiplier(raw_total, ctx)

    return total, _make_components(
        features=features,
        scenario=ScenarioType.SILENT_DISTRIBUTION,
        trend_score=trend_score,
        orderflow_score=orderflow_score,
        oi_score=oi_score,
        liq_score=liq_score,
        total_score=total,
    )


def _score_dump_start(features: FeatureSet, settings: Settings) -> Tuple[float, ScoreComponents]:
    cfg = settings.scenarios.dump_start
    pv = features.price_volume
    dt = features.delta
    ob = features.orderbook
    fut = features.futures
    ctx = features.context

    target_down = cfg.min_return_1_5m_down_percent
    short_move = min(pv.ret_5m, pv.ret_3m, pv.ret_1m)
    base_trend = clamp01(short_move / target_down) if target_down < 0 and short_move < 0 else 0.0

    if ctx.htf_trend == HTFTrend.DOWN:
        trend_score = base_trend * 1.2
    elif ctx.htf_trend == HTFTrend.UP:
        trend_score = base_trend * 0.8
    else:
        trend_score = base_trend

    vol_score = clamp01(pv.volume_spike_5m / cfg.min_volume_spike_5m) if cfg.min_volume_spike_5m > 0 else 0.0

    oi_raw = fut.open_interest_change_5m
    if cfg.min_oi_change_5m_percent <= 0:
        oi_score = 1.0 if oi_raw >= 0 else 0.0
    else:
        oi_score = clamp01(oi_raw / cfg.min_oi_change_5m_percent) if oi_raw >= cfg.min_oi_change_5m_percent else 0.0

    orderflow_score = clamp01(-dt.delta_5m / cfg.min_negative_delta_5m_units) if dt.delta_5m < 0 else 0.0

    total_depth = ob.bid_depth_near + ob.ask_depth_near
    ask_ratio = (ob.ask_depth_near / total_depth) if total_depth > 0 else 0.5
    depth_ratio = ob.ask_depth_near / max(ob.bid_depth_near, 1e-9)
    liq_score = max(
        clamp01((ask_ratio - 0.5) * 2.0),
        clamp01(depth_ratio / cfg.min_ask_over_bid_depth_ratio) if cfg.min_ask_over_bid_depth_ratio > 0 else 0.0,
    )

    raw_total = 0.30 * trend_score + 0.20 * vol_score + 0.25 * orderflow_score + 0.25 * oi_score
    total = _apply_regime_multiplier(raw_total, ctx)

    return total, _make_components(
        features=features,
        scenario=ScenarioType.DUMP_START,
        trend_score=trend_score,
        orderflow_score=orderflow_score,
        oi_score=oi_score,
        liq_score=liq_score,
        total_score=total,
    )


def _score_dump_overheat(features: FeatureSet, settings: Settings) -> Tuple[float, ScoreComponents]:
    cfg = settings.scenarios.dump_overheat
    pv = features.price_volume
    ob = features.orderbook
    fut = features.futures
    ctx = features.context

    target_down = cfg.min_return_15_60m_down_percent
    ret_60 = pv.ret_60m
    trend_score = clamp01(ret_60 / target_down) if target_down < 0 and ret_60 < 0 else 0.0

    vol_score = clamp01(pv.volume_spike_15m / cfg.min_volume_spike_15m) if cfg.min_volume_spike_15m > 0 else 0.0
    oi_score = clamp01(fut.open_interest_change_15m / cfg.min_oi_increase_15m_percent) if cfg.min_oi_increase_15m_percent > 0 else 0.0

    liq_score = clamp01(fut.long_liquidation_volume_15m / cfg.min_long_liq_15m_usdt) if cfg.min_long_liq_15m_usdt > 0 else 0.0
    if ob.spread_percent > 0 and cfg.spread_widening_threshold_percent > 0 and ob.spread_percent > cfg.spread_widening_threshold_percent:
        liq_score = clamp01(liq_score * 1.1)

    raw_total = 0.25 * trend_score + 0.25 * vol_score + 0.30 * oi_score + 0.20 * liq_score
    total = _apply_regime_multiplier(raw_total, ctx)

    return total, _make_components(
        features=features,
        scenario=ScenarioType.DUMP_OVERHEAT,
        trend_score=trend_score,
        orderflow_score=0.0,
        oi_score=oi_score,
        liq_score=liq_score,
        total_score=total,
    )


def _score_short_trend(features: FeatureSet, settings: Settings) -> Tuple[float, ScoreComponents]:
    cfg = settings.scenarios.short_trend
    pv = features.price_volume
    fut = features.futures
    ctx = features.context

    trend_60 = clamp01(pv.ret_60m / cfg.min_ret_60m_down_percent) if cfg.min_ret_60m_down_percent < 0 and pv.ret_60m <= cfg.min_ret_60m_down_percent else 0.0
    trend_180 = clamp01(pv.ret_180m / cfg.min_ret_180m_down_percent) if cfg.min_ret_180m_down_percent < 0 and pv.ret_180m <= cfg.min_ret_180m_down_percent else 0.0
    base_trend = max(trend_60, trend_180)

    if ctx.htf_trend == HTFTrend.DOWN:
        trend_score = base_trend * 1.2
    elif ctx.htf_trend == HTFTrend.UP:
        trend_score = base_trend * 0.7
    else:
        trend_score = base_trend

    vol_penalty = 1.0 if pv.volume_spike_5m <= cfg.max_volume_spike_5m else 0.7

    if fut.funding_rate <= cfg.min_negative_funding_rate:
        oi_score = clamp01(abs(fut.funding_rate) / abs(cfg.min_negative_funding_rate)) if cfg.min_negative_funding_rate != 0 else 0.0
    else:
        oi_score = 0.0

    trend_score *= vol_penalty

    raw_total = 0.6 * trend_score + 0.3 * oi_score
    total = _apply_regime_multiplier(raw_total, ctx)

    return total, _make_components(
        features=features,
        scenario=ScenarioType.SHORT_TREND,
        trend_score=trend_score,
        orderflow_score=0.0,
        oi_score=oi_score,
        liq_score=0.0,
        total_score=total,
    )


def _score_short_squeeze_risk(features: FeatureSet, settings: Settings) -> Tuple[float, ScoreComponents]:
    cfg = settings.scenarios.short_squeeze_risk
    pv = features.price_volume
    fut = features.futures
    ctx = features.context

    trend_score = clamp01(pv.ret_240m / cfg.min_ret_240m_down_percent) if cfg.min_ret_240m_down_percent < 0 and pv.ret_240m <= cfg.min_ret_240m_down_percent else 0.0

    funding_z = fut.funding_extreme_score
    oi_score_funding = clamp01(abs(funding_z) / cfg.min_funding_zscore) if cfg.min_funding_zscore > 0 and funding_z <= -cfg.min_funding_zscore else 0.0

    oi_z = fut.open_interest_zscore
    oi_score_oi = clamp01(oi_z / cfg.min_oi_zscore) if cfg.min_oi_zscore > 0 and oi_z >= cfg.min_oi_zscore else 0.0

    oi_score = clamp01(0.6 * oi_score_oi + 0.4 * oi_score_funding)

    vol_ok = 1.0 if pv.volume_spike_5m <= cfg.max_volume_spike_5m else 0.7
    bounce_ok = 1.0 if pv.ret_5m >= cfg.min_short_term_bounce_ret_5m_percent else 0.0

    raw_total = (0.4 * trend_score + 0.4 * oi_score + 0.2 * bounce_ok) * vol_ok
    total = _apply_regime_multiplier(raw_total, ctx)

    return total, _make_components(
        features=features,
        scenario=ScenarioType.SHORT_SQUEEZE_RISK,
        trend_score=trend_score,
        orderflow_score=0.0,
        oi_score=oi_score,
        liq_score=0.0,
        total_score=total,
    )


def _score_liquidation_slam_short(features: FeatureSet, settings: Settings) -> Tuple[float, ScoreComponents]:
    cfg = settings.scenarios.liquidation_slam_short
    pv = features.price_volume
    dt = features.delta
    fut = features.futures
    ctx = features.context

    liq_score = clamp01(fut.long_liquidation_volume_5m / cfg.min_long_liq_5m_usdt) if cfg.min_long_liq_5m_usdt > 0 else 0.0
    vol_score = clamp01(pv.volume_spike_5m / cfg.min_volume_spike_5m) if cfg.min_volume_spike_5m > 0 else 0.0

    oi_score = 1.0 if fut.open_interest_change_5m >= -cfg.max_oi_drop_5m_percent else 0.0

    sell_share = dt.sell_share_5m
    orderflow_score = clamp01((sell_share - cfg.min_sell_share_5m) / (1.0 - cfg.min_sell_share_5m + 1e-9)) if sell_share >= cfg.min_sell_share_5m else 0.0
    orderflow_delta = clamp01(-dt.delta_5m / cfg.min_negative_delta_5m_units) if dt.delta_5m < 0 else 0.0
    orderflow_combined = clamp01(0.6 * orderflow_score + 0.4 * orderflow_delta)

    raw_total = 0.25 * vol_score + 0.30 * liq_score + 0.25 * oi_score + 0.20 * orderflow_combined
    total = _apply_regime_multiplier(raw_total, ctx)

    return total, _make_components(
        features=features,
        scenario=ScenarioType.LIQUIDATION_SLAM_SHORT,
        trend_score=0.0,
        orderflow_score=orderflow_combined,
        oi_score=oi_score,
        liq_score=liq_score,
        total_score=total,
    )


# ============================================================
#  Misc helpers
# ============================================================


def clamp01(x: float) -> float:
    if math.isnan(x) or math.isinf(x):
        return 0.0
    if x < 0.0:
        return 0.0
    if x > 1.0:
        return 1.0
    return x