# src/bot/config.py
from __future__ import annotations

import os
import math
import re
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml
from pydantic import BaseModel, Field, model_validator

# ============================================================
#  Shared helpers
# ============================================================


def _clamp01(x: float) -> float:
    return float(max(0.0, min(1.0, float(x))))


def _as_prob01(v: Any, default: float) -> float:
    """
    Normalizes "probability-like" values:
      - Accepts 0..1 as-is
      - Accepts 1..100 as percent (divides by 100)
      - Then clamps to [0..1]

    Examples:
      0.05 -> 0.05
      5    -> 0.05
      120  -> 1.0 (clamped)
      -1   -> 0.0 (clamped)
    """
    try:
        x = float(v)
    except Exception:
        x = float(default)
    if x > 1.0 and x <= 100.0:
        x = x / 100.0
    return _clamp01(x)


# ============================================================
#  Pydantic models (config schema)
# ============================================================


class GeneralSettings(BaseModel):
    network: str = "mainnet"  # mainnet|testnet
    poll_interval_seconds: float = 2.0
    history_window_minutes: int = 60 * 24  # default 1 day


# ----------------------------
# NEW: symbols hot-reload (top-level symbols_reload.*)
# ----------------------------


class SymbolsReloadSettings(BaseModel):
    """
    NEW: hot-reload   (symbols_reload.*)

         -.      main.py/market_state.py.
    """

    enabled: bool = False

    # config | file
    source: str = "config"

    # ,  source=file
    file_path: str = "data/symbols.yaml"
    # yaml_list | txt_lines
    file_format: str = "yaml_list"

    reload_interval_seconds: int = 30

    #     - (unsubscribe  WS   )
    apply_removals: bool = False

    # /
    normalize_uppercase: bool = True
    dedup: bool = True


@model_validator(mode="before")
@classmethod
def _merge_policy_engine_into_policy(cls, values: Any) -> Any:
    """
    Backward/forward compatibility:
      - if user provides gb_trading.policy_engine.*, merge missing keys into gb_trading.policy.*
      - if gb_trading.policy is absent, use policy_engine as policy.
    """
    if not isinstance(values, dict):
        return values
    pol = values.get("policy")
    pol_eng = values.get("policy_engine")

    if isinstance(pol_eng, dict):
        if pol is None:
            values["policy"] = dict(pol_eng)
        elif isinstance(pol, dict):
            for k, v in pol_eng.items():
                pol.setdefault(k, v)
    return values

    @model_validator(mode="after")
    def _sanitize(self) -> "SymbolsReloadSettings":
        self.enabled = bool(self.enabled)

        self.source = str(self.source or "config").strip().lower() or "config"
        if self.source not in ("config", "file"):
            self.source = "config"

        self.file_path = str(self.file_path or "data/symbols.yaml").strip() or "data/symbols.yaml"
        self.file_format = str(self.file_format or "yaml_list").strip().lower() or "yaml_list"
        if self.file_format not in ("yaml_list", "txt_lines"):
            self.file_format = "yaml_list"

        try:
            self.reload_interval_seconds = int(float(self.reload_interval_seconds))
        except Exception:
            self.reload_interval_seconds = 30
        self.reload_interval_seconds = int(max(1, self.reload_interval_seconds))

        self.apply_removals = bool(self.apply_removals)
        self.normalize_uppercase = bool(self.normalize_uppercase)
        self.dedup = bool(self.dedup)

        return self


class LiquidityFilters(BaseModel):
    min_24h_quote_volume_usdt: float = 50_000.0
    min_orderbook_depth_usdt: float = 5_000.0
    max_spread_percent: float = 3.0


class ScoreThresholds(BaseModel):
    pump_start: float = 0.7
    pump_overheat: float = 0.7
    silent_accumulation: float = 0.7
    silent_distribution: float = 0.7
    dump_start: float = 0.7
    dump_overheat: float = 0.7
    short_trend: float = 0.7
    short_squeeze_risk: float = 0.7
    liquidation_slam_short: float = 0.7


class SignalLimits(BaseModel):
    max_signals_per_minute_total: int = 30
    min_seconds_between_signals_per_symbol: int = 60
    score_thresholds: ScoreThresholds = Field(default_factory=ScoreThresholds)


# ----------------------------
# Microstructure / streams aggregation settings
# ----------------------------


class LiquidationsSettings(BaseModel):
    """
      .

    Backward-compat:
      - liq_window_seconds ( ) .

    New:
      - windows_seconds:     ( [60,300,900]).
      - signal_window_seconds:     .
      - gb_window_seconds:     GB/episodes.
    """

    # legacy
    liq_window_seconds: int = 60

    # new
    windows_seconds: List[int] = Field(default_factory=lambda: [60, 300, 900])
    signal_window_seconds: int = 900
    gb_window_seconds: int = 900

    liq_min_event_usdt: float = 0.0

    @model_validator(mode="after")
    def _sanitize(self) -> "LiquidationsSettings":
        self.liq_window_seconds = int(max(1, self.liq_window_seconds))

        ws: List[int] = []
        for x in (self.windows_seconds or []):
            try:
                i = int(float(x))
                if i > 0:
                    ws.append(i)
            except Exception:
                continue
        if not ws:
            ws = [self.liq_window_seconds]
        ws = sorted(list(dict.fromkeys(ws)))  # unique + stable
        self.windows_seconds = ws

        self.signal_window_seconds = int(max(1, self.signal_window_seconds))
        self.gb_window_seconds = int(max(1, self.gb_window_seconds))

        # ensure chosen windows are in windows_seconds
        if self.signal_window_seconds not in self.windows_seconds:
            self.windows_seconds = sorted(self.windows_seconds + [self.signal_window_seconds])
        if self.gb_window_seconds not in self.windows_seconds:
            self.windows_seconds = sorted(self.windows_seconds + [self.gb_window_seconds])

        self.liq_min_event_usdt = float(max(0.0, self.liq_min_event_usdt))
        return self


class OrderbookVelocitySettings(BaseModel):
    """
     "refill rate"  bid-depth.
    refill_window_seconds:   ( 60).
    refill_hit_threshold_usdt:  bid_depth,   "".
    refill_max_lag_ms:     ""    refill.
    """

    refill_window_seconds: int = 60
    refill_hit_threshold_usdt: float = 2_000.0
    refill_max_lag_ms: int = 500


class PocClusteringSettings(BaseModel):
    """
     POC/  publicTrade.
    poc_window_seconds:  ( 300).
    poc_price_bin_bps:     bps (10..25 ).
    poc_min_trades:    ,   POC .
    trade_buffer_maxlen:       ( ).
    """

    poc_window_seconds: int = 300
    poc_price_bin_bps: int = 15
    poc_min_trades: int = 50
    trade_buffer_maxlen: int = 20_000


# ----------------------------
# Scenario configs
# ----------------------------


class PumpStartCfg(BaseModel):
    min_return_1_5m_percent: float = 2.1
    max_return_lookback_minutes: int = 60
    min_volume_spike_5m: float = 3.0
    min_oi_change_10m_percent: float = 10.0
    min_delta_ratio: float = 2.0
    # funding_rate      (0.0025 == 0.25%)
    max_funding_abs: float = 0.005


class PumpOverheatCfg(BaseModel):
    min_return_15_60m_percent: float = 50.0
    min_volume_spike_total: float = 5.0
    min_oi_total_increase_percent: float = 50.0
    # z-score
    funding_extreme_threshold: float = 2.0
    basis_extreme_percent: float = 2.0
    delta_reversal_lookback_minutes: int = 15


class SilentAccumCfg(BaseModel):
    max_price_change_60m_percent: float = 3.0
    min_oi_change_60m_percent: float = 5.0
    min_positive_cum_delta_units: float = 1.0
    min_bid_wall_ratio: float = 1.5


class SilentDistrCfg(BaseModel):
    max_price_change_60m_percent: float = 5.0
    min_oi_drop_60m_percent: float = 10.0
    min_negative_cum_delta_units: float = 1.0
    min_ask_wall_ratio: float = 1.5
    watch_delist_announcements: bool = True


class DumpStartCfg(BaseModel):
    min_return_1_5m_down_percent: float = -2.7
    min_volume_spike_5m: float = 5.0
    min_negative_delta_5m_units: float = 1.0
    min_oi_change_5m_percent: float = 0.0
    min_ask_over_bid_depth_ratio: float = 1.3


class DumpOverheatCfg(BaseModel):
    min_return_15_60m_down_percent: float = -3.0
    min_volume_spike_15m: float = 5.0
    min_oi_increase_15m_percent: float = 10.0
    min_long_liq_15m_usdt: float = 500_000.0
    spread_widening_threshold_percent: float = 1.5


class ShortTrendCfg(BaseModel):
    max_volume_spike_5m: float = 3.0
    min_ret_60m_down_percent: float = -2.0
    min_ret_180m_down_percent: float = -5.0
    # funding_rate
    min_negative_funding_rate: float = -0.002


class ShortSqueezeRiskCfg(BaseModel):
    min_ret_240m_down_percent: float = -5.0
    min_funding_zscore: float = 2.0
    min_oi_zscore: float = 2.0
    max_volume_spike_5m: float = 3.0
    min_short_term_bounce_ret_5m_percent: float = 0.2


class LiquidationSlamShortCfg(BaseModel):
    min_long_liq_5m_usdt: float = 200_000.0
    min_volume_spike_5m: float = 4.0
    max_oi_drop_5m_percent: float = 5.0
    min_sell_share_5m: float = 0.75
    min_negative_delta_5m_units: float = 1.0


class ScenariosSettings(BaseModel):
    pump_start: PumpStartCfg = Field(default_factory=PumpStartCfg)
    pump_overheat: PumpOverheatCfg = Field(default_factory=PumpOverheatCfg)
    silent_accumulation: SilentAccumCfg = Field(default_factory=SilentAccumCfg)
    silent_distribution: SilentDistrCfg = Field(default_factory=SilentDistrCfg)
    dump_start: DumpStartCfg = Field(default_factory=DumpStartCfg)
    dump_overheat: DumpOverheatCfg = Field(default_factory=DumpOverheatCfg)
    short_trend: ShortTrendCfg = Field(default_factory=ShortTrendCfg)
    short_squeeze_risk: ShortSqueezeRiskCfg = Field(default_factory=ShortSqueezeRiskCfg)
    liquidation_slam_short: LiquidationSlamShortCfg = Field(default_factory=LiquidationSlamShortCfg)


# ----------------------------
# Context / market-reference configs
# ----------------------------


class HTFTrendCfg(BaseModel):
    up_ret_4h_threshold_percent: float = 3.0
    down_ret_4h_threshold_percent: float = -3.0
    up_ret_24h_threshold_percent: float = 10.0
    down_ret_24h_threshold_percent: float = -10.0
    range_max_abs_4h_percent: float = 2.0
    range_max_abs_24h_percent: float = 5.0


class MarketRegimeCfg(BaseModel):
    breakout_move_sigma_1h: float = 2.0
    breakout_volume_spike_5m: float = 3.0
    chop_max_abs_ret_60m_percent: float = 1.0
    chop_max_sigma_1h: float = 0.5


class LiquidityQualityCfg(BaseModel):
    high_volume_24h_usdt: float = 5_000_000.0
    mid_volume_24h_usdt: float = 500_000.0
    high_depth_usdt: float = 100_000.0
    mid_depth_usdt: float = 10_000.0
    spread_normal_max_percent: float = 0.5
    spread_high_max_percent: float = 1.5


class MarketReferenceCfg(BaseModel):
    """
        (BTC regime / divergence / corr).
    :       MarketState      Settings.symbols.
    """

    reference_symbol: str = "BTCUSDT"
    secondary_symbol: Optional[str] = "ETHUSDT"
    include_secondary: bool = True


class CorrelationCfg(BaseModel):
    window_minutes: int = 60
    min_points: int = 20


class CompressionCfg(BaseModel):
    short_minutes: int = 15
    long_minutes: int = 60


class VolatilityRegimeCfg(BaseModel):
    low_sigma_1h: float = 0.6
    high_sigma_1h: float = 1.5
    extreme_sigma_1h: float = 3.0


class OrderBookWallsCfg(BaseModel):
    wall_threshold_usdt: float = 25_000.0
    min_persistence_seconds: int = 60
    pull_window_seconds: int = 120
    cooldown_seconds: int = 180
    near_band_percent: float = 0.5


class StopMapCfg(BaseModel):
    recent_extrema_minutes: int = 240
    breakout_band_percent: float = 0.5


class AbsorptionCfg(BaseModel):
    price_impact_norm_usdt: float = 1_000_000.0


class ContextSettings(BaseModel):
    htf_trend: HTFTrendCfg = Field(default_factory=HTFTrendCfg)
    market_regime: MarketRegimeCfg = Field(default_factory=MarketRegimeCfg)
    liquidity_quality: LiquidityQualityCfg = Field(default_factory=LiquidityQualityCfg)

    market_reference: MarketReferenceCfg = Field(default_factory=MarketReferenceCfg)
    correlation: CorrelationCfg = Field(default_factory=CorrelationCfg)
    compression: CompressionCfg = Field(default_factory=CompressionCfg)
    volatility_regime: VolatilityRegimeCfg = Field(default_factory=VolatilityRegimeCfg)
    orderbook_walls: OrderBookWallsCfg = Field(default_factory=OrderBookWallsCfg)
    stop_map: StopMapCfg = Field(default_factory=StopMapCfg)
    absorption: AbsorptionCfg = Field(default_factory=AbsorptionCfg)


# ----------------------------
# Bybit / watchdog / outputs / logging
# ----------------------------


class RestRateLimitsSettings(BaseModel):
    enabled: bool = False
    max_calls_per_second: int = 8
    max_calls_per_minute: int = 300

    @model_validator(mode="after")
    def _sanitize(self) -> "RestRateLimitsSettings":
        self.max_calls_per_second = int(max(1, self.max_calls_per_second))
        self.max_calls_per_minute = int(max(10, self.max_calls_per_minute))
        return self


class RestRetrySettings(BaseModel):
    """
    NEW:  retry- (bybit.rest_retry.*)

    non_retryable_ret_codes  Bybit retCode,   permanent ( 10001).
    """

    enabled: bool = True
    max_attempts: int = 3  #
    backoff_base_seconds: float = 0.5
    backoff_max_seconds: float = 6.0
    jitter_ratio: float = 0.25

    non_retryable_ret_codes: List[int] = Field(default_factory=lambda: [10001])
    non_retryable_http_statuses: List[int] = Field(default_factory=lambda: [400, 401, 403, 404])

    @model_validator(mode="after")
    def _sanitize(self) -> "RestRetrySettings":
        self.max_attempts = int(max(1, self.max_attempts))
        self.backoff_base_seconds = float(max(0.01, self.backoff_base_seconds))
        self.backoff_max_seconds = float(max(self.backoff_base_seconds, self.backoff_max_seconds))
        self.jitter_ratio = float(max(0.0, min(1.0, self.jitter_ratio)))

        nr: List[int] = []
        for x in (self.non_retryable_ret_codes or []):
            try:
                nr.append(int(float(x)))
            except Exception:
                continue
        self.non_retryable_ret_codes = sorted(list(dict.fromkeys(nr)))  # unique

        hs: List[int] = []
        for x in (self.non_retryable_http_statuses or []):
            try:
                hs.append(int(float(x)))
            except Exception:
                continue
        self.non_retryable_http_statuses = sorted(list(dict.fromkeys(hs)))
        return self


class SpotAvailabilitySettings(BaseModel):
    """
    NEW:   spot- (bybit.spot_availability.*)

    negative_cache_ttl_seconds    spot_available=False  10001.
    """

    enabled: bool = True
    negative_cache_ttl_seconds: int = 86400
    positive_cache_ttl_seconds: int = 3600

    persist_enabled: bool = False
    persist_path: str = "data/spot_availability_cache.json"

    max_probe_per_tick: int = 20

    @model_validator(mode="after")
    def _sanitize(self) -> "SpotAvailabilitySettings":
        self.negative_cache_ttl_seconds = int(max(60, self.negative_cache_ttl_seconds))
        self.positive_cache_ttl_seconds = int(max(60, self.positive_cache_ttl_seconds))
        self.persist_path = str(self.persist_path or "data/spot_availability_cache.json")
        self.max_probe_per_tick = int(max(1, self.max_probe_per_tick))
        return self


class WSStreamsSettings(BaseModel):
    """
    NEW:   (bybit.ws_limits.streams.*)
    :     ,     .
    """

    trades: bool = True
    orderbook: bool = True
    ticker: bool = True
    kline: bool = True
    all_liquidation: bool = True

    @model_validator(mode="after")
    def _sanitize(self) -> "WSStreamsSettings":
        self.trades = bool(self.trades)
        self.orderbook = bool(self.orderbook)
        self.ticker = bool(self.ticker)
        self.kline = bool(self.kline)
        self.all_liquidation = bool(self.all_liquidation)
        return self


class WSSubscriptionLimitsSettings(BaseModel):
    """
    NEW:  WS-/  (bybit.ws_limits.*)

      "policy"  main.py (  ,   universe   subscribe_*).
    """

    enabled: bool = False

    max_trades_symbols: Optional[int] = 40
    max_orderbook_symbols: Optional[int] = 40

    max_ticker_symbols: Optional[int] = None
    max_kline_symbols: Optional[int] = None

    whitelist_symbols: List[str] = Field(default_factory=list)
    blacklist_symbols: List[str] = Field(default_factory=list)
    priority_symbols: List[str] = Field(default_factory=lambda: ["BTCUSDT", "ETHUSDT"])

    streams: WSStreamsSettings = Field(default_factory=WSStreamsSettings)

    @model_validator(mode="after")
    def _sanitize(self) -> "WSSubscriptionLimitsSettings":
        self.enabled = bool(self.enabled)

        def _san_int(v: Optional[int]) -> Optional[int]:
            if v is None:
                return None
            try:
                i = int(float(v))
                return int(max(1, i))
            except Exception:
                return None

        self.max_trades_symbols = _san_int(self.max_trades_symbols)
        self.max_orderbook_symbols = _san_int(self.max_orderbook_symbols)
        self.max_ticker_symbols = _san_int(self.max_ticker_symbols)
        self.max_kline_symbols = _san_int(self.max_kline_symbols)

        def _san_syms(xs: List[str]) -> List[str]:
            out: List[str] = []
            for s in (xs or []):
                ss = str(s or "").strip()
                if not ss:
                    continue
                out.append(ss)
            return list(dict.fromkeys(out))  # unique, stable

        self.whitelist_symbols = _san_syms(self.whitelist_symbols)
        self.blacklist_symbols = _san_syms(self.blacklist_symbols)
        self.priority_symbols = _san_syms(self.priority_symbols)

        try:
            self.streams._sanitize()
        except Exception:
            pass

        return self


# ----------------------------
# NEW: Bybit long/short ratio settings (bybit.long_short_ratio.*)
# ----------------------------


class BybitLongShortRatioSettings(BaseModel):
    """
    NEW:   long/short ratio (account ratio)  Bybit (bybit.long_short_ratio.*)
    """

    enabled: bool = True

    category: str = "linear"
    period: str = "5min"

    ttl_seconds: int = 60
    stale_grace_seconds: int = 300

    max_symbols_per_refresh: int = 50
    per_symbol_min_interval_seconds: int = 10

    @model_validator(mode="after")
    def _sanitize(self) -> "BybitLongShortRatioSettings":
        self.enabled = bool(self.enabled)

        self.category = str(self.category or "linear").strip().lower() or "linear"
        self.period = str(self.period or "5min").strip() or "5min"

        try:
            self.ttl_seconds = int(float(self.ttl_seconds))
        except Exception:
            self.ttl_seconds = 60
        self.ttl_seconds = int(max(1, self.ttl_seconds))

        try:
            self.stale_grace_seconds = int(float(self.stale_grace_seconds))
        except Exception:
            self.stale_grace_seconds = 300
        self.stale_grace_seconds = int(max(0, self.stale_grace_seconds))

        try:
            self.max_symbols_per_refresh = int(float(self.max_symbols_per_refresh))
        except Exception:
            self.max_symbols_per_refresh = 50
        self.max_symbols_per_refresh = int(max(1, self.max_symbols_per_refresh))

        try:
            self.per_symbol_min_interval_seconds = int(float(self.per_symbol_min_interval_seconds))
        except Exception:
            self.per_symbol_min_interval_seconds = 10
        self.per_symbol_min_interval_seconds = int(max(0, self.per_symbol_min_interval_seconds))

        return self


class BybitSettings(BaseModel):
    category_spot: str = "spot"
    category_perp: str = "linear"

    # WS lifecycle / reconnect
    ws_reconnect_delay_seconds: int = 5
    ws_ping_interval_seconds: float = 15.0
    ws_ping_timeout_seconds: float = 10.0

    orderbook_depth: int = 50

    # REST legacy
    rest_timeout_seconds: int = 5
    max_rest_retries: int = 3  # legacy (   )

    # NEW: WS stale / restart cooldown
    ws_stale_seconds: int = 45
    ws_restart_cooldown_seconds: int = 30

    # NEW: WS liveness (  WS-)
    ws_any_message_stale_seconds: int = 45

    # NEW: long/short ratio settings
    long_short_ratio: BybitLongShortRatioSettings = Field(default_factory=BybitLongShortRatioSettings)

    # NEW: ws subscription limits / selector policy
    ws_limits: WSSubscriptionLimitsSettings = Field(default_factory=WSSubscriptionLimitsSettings)

    # NEW: retry policy (  bybit_api.py)
    rest_retry: RestRetrySettings = Field(default_factory=RestRetrySettings)

    # NEW: spot availability cache / probing policy
    spot_availability: SpotAvailabilitySettings = Field(default_factory=SpotAvailabilitySettings)

    # (optional) REST soft rate limits
    rest_rate_limits: RestRateLimitsSettings = Field(default_factory=RestRateLimitsSettings)

    @model_validator(mode="after")
    def _sanitize(self) -> "BybitSettings":
        self.ws_reconnect_delay_seconds = int(max(0, self.ws_reconnect_delay_seconds))
        self.rest_timeout_seconds = int(max(1, self.rest_timeout_seconds))
        self.max_rest_retries = int(max(0, self.max_rest_retries))

        self.ws_ping_interval_seconds = float(max(1.0, self.ws_ping_interval_seconds))
        self.ws_ping_timeout_seconds = float(max(1.0, self.ws_ping_timeout_seconds))

        self.orderbook_depth = int(max(1, self.orderbook_depth))

        self.ws_stale_seconds = int(max(5, self.ws_stale_seconds))
        self.ws_restart_cooldown_seconds = int(max(0, self.ws_restart_cooldown_seconds))
        self.ws_any_message_stale_seconds = int(max(5, self.ws_any_message_stale_seconds))

        try:
            self.rest_rate_limits._sanitize()
        except Exception:
            pass
        try:
            self.rest_retry._sanitize()
        except Exception:
            pass
        try:
            self.spot_availability._sanitize()
        except Exception:
            pass
        try:
            self.ws_limits._sanitize()
        except Exception:
            pass
        try:
            self.long_short_ratio._sanitize()
        except Exception:
            pass

        # compat:  -  legacy max_rest_retries,  rest_retry.max_attempts
        if self.max_rest_retries > 0 and (self.rest_retry.max_attempts <= 1):
            self.rest_retry.max_attempts = int(self.max_rest_retries)

        return self


class WatchdogSettings(BaseModel):
    """
    watchdog/health knobs (top-level: watchdog.*)
    """

    enabled: bool = True

    no_signals_seconds: int = 600
    no_market_updates_seconds: int = 90

    # "WS " =
    ws_any_message_stale_seconds: int = 45

    # diagnostic (  )
    ws_subscription_max_age_diagnostic_seconds: int = 600
    trigger_on_subscription_max_age: bool = False

    # legacy aliases / rate-limit reset storm
    ws_stale_seconds: int = 45
    ws_reset_cooldown_seconds: int = 30
    max_ws_resets_per_hour: int = 60

    action_on_stale: str = "reset_ws"  # reset_ws | restart_process | log_only
    action_on_no_signals: str = "reset_ws"  # reset_ws | restart_process | log_only

    @model_validator(mode="after")
    def _sanitize(self) -> "WatchdogSettings":
        self.no_signals_seconds = int(max(10, self.no_signals_seconds))
        self.no_market_updates_seconds = int(max(10, self.no_market_updates_seconds))

        self.ws_any_message_stale_seconds = int(max(5, self.ws_any_message_stale_seconds))
        self.ws_subscription_max_age_diagnostic_seconds = int(max(10, self.ws_subscription_max_age_diagnostic_seconds))
        self.trigger_on_subscription_max_age = bool(self.trigger_on_subscription_max_age)

        self.ws_stale_seconds = int(max(5, self.ws_stale_seconds))
        self.ws_reset_cooldown_seconds = int(max(0, self.ws_reset_cooldown_seconds))
        self.max_ws_resets_per_hour = int(max(1, self.max_ws_resets_per_hour))

        allowed = {"reset_ws", "restart_process", "log_only"}
        if self.action_on_stale not in allowed:
            self.action_on_stale = "reset_ws"
        if self.action_on_no_signals not in allowed:
            self.action_on_no_signals = "reset_ws"
        return self


class LoggingSettings(BaseModel):
    level: str = "INFO"
    json_format: bool = False
    log_to_file: bool = False
    file_name: Optional[str] = None
    max_file_size_mb: int = 20
    backup_count: int = 5


class OutputSettings(BaseModel):
    console_enabled: bool = True
    file_enabled: bool = False
    file_path: str = "signals.log"
    telegram_enabled: bool = False
    telegram_chat_id: Optional[str] = None


class TelegramSettings(BaseModel):
    """
      Telegram ( + retry),  outputs.py.
    """

    max_queue: int = 300
    resend_attempts: int = 6
    resend_backoff: float = 0.6
    timeout_seconds: float = 8.0
    backoff_max_seconds: float = 20.0

    @model_validator(mode="after")
    def _sanitize(self) -> "TelegramSettings":
        self.max_queue = int(max(1, self.max_queue))
        self.resend_attempts = int(max(0, self.resend_attempts))
        self.resend_backoff = float(max(0.01, self.resend_backoff))
        self.timeout_seconds = float(max(1.0, self.timeout_seconds))
        self.backoff_max_seconds = float(max(self.resend_backoff, self.backoff_max_seconds))
        return self


# ----------------------------
# Gradient Boosting (GB)  multi-bot telegram + training/predict knobs
# ----------------------------


class TelegramBotTarget(BaseModel):
    enabled: bool = True
    token: str = ""
    chat_id: str = ""
    message_thread_id: Optional[int] = None

    @model_validator(mode="after")
    def _sanitize(self) -> "TelegramBotTarget":
        self.enabled = bool(self.enabled)
        self.token = str(self.token or "")
        self.chat_id = str(self.chat_id or "")
        if self.message_thread_id is not None:
            try:
                self.message_thread_id = int(self.message_thread_id)
            except Exception:
                self.message_thread_id = None
        return self


class TelegramGBSettings(BaseModel):
    enabled: bool = False
    bot60: TelegramBotTarget = Field(default_factory=TelegramBotTarget)
    bot70: TelegramBotTarget = Field(default_factory=TelegramBotTarget)
    bot90: TelegramBotTarget = Field(default_factory=TelegramBotTarget)

    @model_validator(mode="after")
    def _sanitize(self) -> "TelegramGBSettings":
        self.enabled = bool(self.enabled)
        try:
            self.bot60._sanitize()
            self.bot70._sanitize()
            self.bot90._sanitize()
        except Exception:
            pass
        return self


class TelegramTradingSettings(BaseModel):
    """
    Telegram trading output settings.

    Supports BOTH formats for backward/forward compatibility:

    1) Flat (as in your config.yaml today):
       telegram_trading:
         enabled: true
         token: "..."
         chat_id: "..."
         message_thread_id: null

    2) Nested:
       telegram_trading:
         enabled: true
         bot:
           enabled: true
           token: "..."
           chat_id: "..."
           message_thread_id: null
    """

    enabled: bool = False

    # Flat fields (preferred by outputs.py extractor)
    token: str = ""
    chat_id: str = ""
    message_thread_id: Optional[int] = None

    # Backward/forward compat
    bot: TelegramBotTarget = Field(default_factory=TelegramBotTarget)

    @model_validator(mode="after")
    def _sanitize(self) -> "TelegramTradingSettings":
        self.enabled = bool(self.enabled)

        self.token = str(self.token or "")
        self.chat_id = str(self.chat_id or "")

        if self.message_thread_id is not None:
            try:
                self.message_thread_id = int(self.message_thread_id)
            except Exception:
                self.message_thread_id = None

        # sanitize bot
        try:
            self.bot._sanitize()
        except Exception:
            pass

        # If bot explicitly disabled -> disable whole trading output
        try:
            if getattr(self.bot, "enabled", True) is False:
                self.enabled = False
        except Exception:
            pass

        # Merge: prefer explicit flat values; otherwise take from bot
        if not self.token:
            self.token = str(getattr(self.bot, "token", "") or "")
        if not self.chat_id:
            self.chat_id = str(getattr(self.bot, "chat_id", "") or "")
        if self.message_thread_id is None:
            self.message_thread_id = getattr(self.bot, "message_thread_id", None)

        # Mirror back into bot so env-based code and future code paths stay consistent
        if self.token and not getattr(self.bot, "token", ""):
            self.bot.token = self.token
        if self.chat_id and not getattr(self.bot, "chat_id", ""):
            self.bot.chat_id = self.chat_id
        if self.message_thread_id is not None and getattr(self.bot, "message_thread_id", None) is None:
            self.bot.message_thread_id = self.message_thread_id

        return self


class TelegramMainSettings(BaseModel):
    """
    Telegram main output settings for metric snapshots.
    
    Sends general signal snapshots to a dedicated channel (-1003180335731).
    This is separate from:
      - telegram_gb: for GB routing (60/70/90 thresholds)
      - telegram_trading: for trading policy signals
    """
    
    enabled: bool = False
    
    # Flat fields for token/chat configuration
    token: str = ""
    chat_id: str = ""
    message_thread_id: Optional[int] = None
    
    @model_validator(mode="after")
    def _sanitize(self) -> "TelegramMainSettings":
        self.enabled = bool(self.enabled)
        self.token = str(self.token or "").strip()
        self.chat_id = str(self.chat_id or "").strip()
        
        if self.message_thread_id is not None:
            try:
                self.message_thread_id = int(self.message_thread_id)
            except (ValueError, TypeError):
                self.message_thread_id = None
        
        return self



class GBThresholds(BaseModel):
    t60: float = 0.60
    t70: float = 0.70
    t90: float = 0.90

    @model_validator(mode="after")
    def _sanitize(self) -> "GBThresholds":
        # NOTE: supports both fractions (0.05) and percents (5)
        self.t60 = _as_prob01(self.t60, 0.60)
        self.t70 = _as_prob01(self.t70, 0.70)
        self.t90 = _as_prob01(self.t90, 0.90)
        return self


class GBGridSettings(BaseModel):
    tp_grid_pct: List[float] = Field(default_factory=lambda: [0.5, 1.0, 1.5, 2.0, 3.0, 5.0])
    sl_grid_pct: List[float] = Field(default_factory=lambda: [0.3, 0.5, 0.8, 1.0, 1.5, 2.0])
    conservative_same_candle_lose: bool = True

    @model_validator(mode="after")
    def _sanitize(self) -> "GBGridSettings":
        self.tp_grid_pct = [float(x) for x in (self.tp_grid_pct or []) if float(x) > 0]
        self.sl_grid_pct = [float(x) for x in (self.sl_grid_pct or []) if float(x) > 0]
        if not self.tp_grid_pct:
            self.tp_grid_pct = [0.5, 1.0, 1.5, 2.0, 3.0, 5.0]
        if not self.sl_grid_pct:
            self.sl_grid_pct = [0.3, 0.5, 0.8, 1.0, 1.5, 2.0]
        return self


class GBTrainerSettings(BaseModel):
    enabled: bool = False

    retrain_every_hours: float = 6.0
    cooldown_hours: float = 0.0
    min_new_labeled: int = 200
    val_fraction: float = 0.2

    #
    max_rows_regression: Optional[int] = None
    max_rows_classifier_per_cell: Optional[int] = 4000

    # /
    artifacts_dir: str = "models/gb"  # legacy alias; trainer.py  gb.models_dir
    metadata_file: str = "metadata.json"

    # CatBoost params
    catboost_iterations: int = 800
    catboost_depth: int = 8
    catboost_learning_rate: float = 0.05
    catboost_loss_reg: str = "RMSE"
    catboost_loss_cls: str = "Logloss"

    # rolling/guardrails
    min_signals_for_rolling: int = 200

    # async training knobs (Windows-safe)
    async_enabled: bool = True
    async_mode: str = "process"  # process (Windows) | thread
    async_poll_seconds: float = 2.0
    max_train_minutes: int = 30
    status_file: str = "train_status.json"
    skip_labeling_while_training: bool = False
    block_main_while_training: bool = False

    # two-stage (touch + barrier_cond)
    use_touch_model: bool = True
    touch_positive_kinds: List[str] = Field(default_factory=lambda: ["tp", "sl", "both"])
    touch_negative_kind: str = "none"
    barrier_train_only_touch: bool = True

    # source of touch label
    touch_label_source: str = "hit_kind"

    @model_validator(mode="after")
    def _sanitize(self) -> "GBTrainerSettings":
        self.retrain_every_hours = float(max(0.1, self.retrain_every_hours))
        self.cooldown_hours = float(max(0.0, self.cooldown_hours))
        self.min_new_labeled = int(max(1, self.min_new_labeled))
        self.val_fraction = float(max(0.01, min(0.49, self.val_fraction)))

        self.catboost_iterations = int(max(50, self.catboost_iterations))
        self.catboost_depth = int(max(2, min(16, self.catboost_depth)))
        self.catboost_learning_rate = float(max(1e-4, min(1.0, self.catboost_learning_rate)))

        if self.max_rows_regression is not None:
            try:
                self.max_rows_regression = int(self.max_rows_regression)
            except Exception:
                self.max_rows_regression = None

        if self.max_rows_classifier_per_cell is not None:
            try:
                self.max_rows_classifier_per_cell = int(self.max_rows_classifier_per_cell)
            except Exception:
                self.max_rows_classifier_per_cell = 4000

        self.metadata_file = str(self.metadata_file or "metadata.json")
        self.artifacts_dir = str(self.artifacts_dir or "models/gb")
        self.min_signals_for_rolling = int(max(1, self.min_signals_for_rolling))

        # async sanitize
        self.async_enabled = bool(self.async_enabled)
        self.async_mode = str(self.async_mode or "process").strip().lower() or "process"
        if self.async_mode not in ("process", "thread"):
            self.async_mode = "process"
        self.async_poll_seconds = float(max(0.2, self.async_poll_seconds))
        self.max_train_minutes = int(max(1, self.max_train_minutes))
        self.status_file = str(self.status_file or "train_status.json")
        self.skip_labeling_while_training = bool(self.skip_labeling_while_training)
        self.block_main_while_training = bool(self.block_main_while_training)

        # two-stage sanitize
        self.use_touch_model = bool(self.use_touch_model)
        self.barrier_train_only_touch = bool(self.barrier_train_only_touch)

        def _norm_kinds(xs: List[str]) -> List[str]:
            out: List[str] = []
            for x in (xs or []):
                s = str(x or "").strip().lower()
                if not s:
                    continue
                out.append(s)
            return list(dict.fromkeys(out))

        self.touch_positive_kinds = _norm_kinds(self.touch_positive_kinds)
        if not self.touch_positive_kinds:
            self.touch_positive_kinds = ["tp", "sl", "both"]

        self.touch_negative_kind = str(self.touch_negative_kind or "none").strip().lower() or "none"
        self.touch_label_source = str(self.touch_label_source or "hit_kind").strip() or "hit_kind"

        return self


class GBPredictorSettings(BaseModel):
    enabled: bool = False

    tp_from_mfe_coef: float = 0.70
    sl_from_mae_coef: float = 1.00

    # defaults (yaml  )
    min_tp_pct: float = 0.2
    max_tp_pct: float = 8.0
    min_sl_pct: float = 0.2
    max_sl_pct: float = 8.0

    allow_pick_best_horizon: bool = True

    # two-stage inference knobs
    use_touch_inference: bool = True
    touch_gate_min_prob: float = 0.0

    @model_validator(mode="after")
    def _sanitize(self) -> "GBPredictorSettings":
        self.tp_from_mfe_coef = float(max(0.05, min(5.0, self.tp_from_mfe_coef)))
        self.sl_from_mae_coef = float(max(0.05, min(5.0, self.sl_from_mae_coef)))

        self.min_tp_pct = float(max(0.0, self.min_tp_pct))
        self.max_tp_pct = float(max(self.min_tp_pct, self.max_tp_pct))

        self.min_sl_pct = float(max(0.0, self.min_sl_pct))
        self.max_sl_pct = float(max(self.min_sl_pct, self.max_sl_pct))

        self.use_touch_inference = bool(self.use_touch_inference)
        self.touch_gate_min_prob = float(max(0.0, min(1.0, self.touch_gate_min_prob)))

        return self


# ----------------------------
# NEW: GB router settings (gb.router.*)
# ----------------------------


class GBRouterSettings(BaseModel):
    """
    router policy (gb.router.*)

    route_metric:
      - p_win      = p_touch * p_win_cond
      - p_win_cond = P(TP | touch=1)
    """

    route_metric: str = "p_win"  # p_win | p_win_cond

    threshold_p60: float = 0.60
    threshold_p70: float = 0.70
    threshold_p90: float = 0.90

    @model_validator(mode="after")
    def _sanitize(self) -> "GBRouterSettings":
        self.route_metric = str(self.route_metric or "p_win").strip().lower() or "p_win"
        if self.route_metric not in ("p_win", "p_win_cond"):
            self.route_metric = "p_win"

        # NOTE: supports both fractions (0.05) and percents (5)
        self.threshold_p60 = _as_prob01(self.threshold_p60, 0.60)
        self.threshold_p70 = _as_prob01(self.threshold_p70, 0.70)
        self.threshold_p90 = _as_prob01(self.threshold_p90, 0.90)
        return self


class GBSettings(BaseModel):
    enabled: bool = False

    horizons_minutes: List[int] = Field(default_factory=lambda: [5, 15, 60, 240, 1440, 4320])
    candle_timeframe: str = "1"

    # canonical (backward-compat):
    threshold_p60: float = 0.60
    threshold_p70: float = 0.70
    threshold_p90: float = 0.90

    models_dir: str = "models/gb"

    grid_version: str = "v1"
    grid_by_horizon: Dict[str, GBGridSettings] = Field(default_factory=dict)

    label_per_tick: int = 50
    label_min_age_minutes: int = 6
    label_max_candles: int = 6000
    label_prefer_perp: bool = True

    include_top_factors_in_msg: bool = True
    include_model_version_in_msg: bool = True
    route_fanout: bool = False

    thresholds: GBThresholds = Field(default_factory=GBThresholds)

    grid: GBGridSettings = Field(default_factory=GBGridSettings)
    tp_grid_pct: List[float] = Field(default_factory=list)
    sl_grid_pct: List[float] = Field(default_factory=list)
    conservative_same_candle_lose: bool = True

    trainer: GBTrainerSettings = Field(default_factory=GBTrainerSettings)
    predictor: GBPredictorSettings = Field(default_factory=GBPredictorSettings)

    # router policy (optional)
    router: Optional[GBRouterSettings] = None

    min_rr: float = 0.8
    max_rr: float = 6.0
    score_mode: str = "expected_edge"
    top_factors_enabled: bool = False
    top_factors_k: int = 6

    @staticmethod
    def _normalize_horizon_key(k: Any) -> Optional[str]:
        if k is None:
            return None
        s = str(k).strip()
        if not s:
            return None
        try:
            i = int(float(s))
            if i <= 0:
                return None
            return str(i)
        except Exception:
            pass
        if s.isdigit():
            i = int(s)
            if i <= 0:
                return None
            return str(i)
        return None

    @model_validator(mode="after")
    def _sanitize_and_compat(self) -> "GBSettings":
        self.horizons_minutes = [int(max(1, int(x))) for x in (self.horizons_minutes or [])]
        if not self.horizons_minutes:
            self.horizons_minutes = [5, 15, 60, 240, 1440, 4320]

        self.candle_timeframe = str(self.candle_timeframe or "1").strip() or "1"

        # 1)   : thresholds.*  fallback
        self.threshold_p60 = float(self.threshold_p60 if self.threshold_p60 is not None else self.thresholds.t60)
        self.threshold_p70 = float(self.threshold_p70 if self.threshold_p70 is not None else self.thresholds.t70)
        self.threshold_p90 = float(self.threshold_p90 if self.threshold_p90 is not None else self.thresholds.t90)

        # IMPORTANT: support 5/8/12 as percents (and 0.05/0.08/0.12 as fractions)
        self.threshold_p60 = _as_prob01(self.threshold_p60, 0.60)
        self.threshold_p70 = _as_prob01(self.threshold_p70, 0.70)
        self.threshold_p90 = _as_prob01(self.threshold_p90, 0.90)

        # 2)   gb.router.*,    (   )
        if self.router is not None:
            try:
                self.router._sanitize()
            except Exception:
                pass
            self.threshold_p60 = _as_prob01(self.router.threshold_p60, self.threshold_p60)
            self.threshold_p70 = _as_prob01(self.router.threshold_p70, self.threshold_p70)
            self.threshold_p90 = _as_prob01(self.router.threshold_p90, self.threshold_p90)

        self.grid_version = str(self.grid_version or "v1").strip() or "v1"

        norm_grid_by_h: Dict[str, GBGridSettings] = {}
        if isinstance(self.grid_by_horizon, dict) and self.grid_by_horizon:
            for k, v in self.grid_by_horizon.items():
                hk = self._normalize_horizon_key(k)
                if hk is None:
                    continue
                if isinstance(v, dict):
                    try:
                        v = GBGridSettings.model_validate(v)
                    except Exception:
                        continue
                if not isinstance(v, GBGridSettings):
                    continue
                try:
                    v._sanitize()
                except Exception:
                    pass
                if not v.tp_grid_pct or not v.sl_grid_pct:
                    continue
                norm_grid_by_h[hk] = v
        self.grid_by_horizon = norm_grid_by_h

        if not self.tp_grid_pct:
            self.tp_grid_pct = list(self.grid.tp_grid_pct or [])
        if not self.sl_grid_pct:
            self.sl_grid_pct = list(self.grid.sl_grid_pct or [])

        self.tp_grid_pct = [float(x) for x in (self.tp_grid_pct or []) if float(x) > 0]
        self.sl_grid_pct = [float(x) for x in (self.sl_grid_pct or []) if float(x) > 0]
        if not self.tp_grid_pct:
            self.tp_grid_pct = [0.5, 1.0, 1.5, 2.0, 3.0, 5.0]
        if not self.sl_grid_pct:
            self.sl_grid_pct = [0.3, 0.5, 0.8, 1.0, 1.5, 2.0]

        self.conservative_same_candle_lose = bool(self.grid.conservative_same_candle_lose)

        self.models_dir = str(self.models_dir or "models/gb")

        self.label_per_tick = int(max(1, self.label_per_tick))
        self.label_min_age_minutes = int(max(0, self.label_min_age_minutes))
        self.label_max_candles = int(max(10, self.label_max_candles))

        self.min_rr = float(max(0.0, self.min_rr))
        self.max_rr = float(max(self.min_rr, self.max_rr))
        self.top_factors_k = int(max(1, self.top_factors_k))
        self.score_mode = str(self.score_mode or "expected_edge").strip() or "expected_edge"

        try:
            self.thresholds._sanitize()
            self.grid._sanitize()
            self.trainer._sanitize()
            self.predictor._sanitize()
        except Exception:
            pass

        #  router thresholds ( router ,    )
        if self.router is not None:
            self.router.threshold_p60 = self.threshold_p60
            self.router.threshold_p70 = self.threshold_p70
            self.router.threshold_p90 = self.threshold_p90

        return self


# ----------------------------
# NEW: GB Trading (tickets/policy)    (gb_trading.*)
# ----------------------------


class TicketSettings(BaseModel):
    scope: str = "symbol"  # symbol
    max_active_per_symbol: int = 1
    stable_best_required: int = 3
    allow_updates: bool = True
    allow_flips: bool = True
    update_min_delta_tp_pct: float = 2.0
    update_min_delta_sl_pct: float = 2.0

    @model_validator(mode="after")
    def _sanitize(self) -> "TicketSettings":
        self.scope = str(self.scope or "symbol").strip().lower() or "symbol"
        if self.scope not in ("symbol",):
            self.scope = "symbol"
        self.max_active_per_symbol = int(max(1, self.max_active_per_symbol))
        self.stable_best_required = int(max(1, self.stable_best_required))
        self.allow_updates = bool(self.allow_updates)
        self.allow_flips = bool(self.allow_flips)
        self.update_min_delta_tp_pct = float(max(0.0, self.update_min_delta_tp_pct))
        self.update_min_delta_sl_pct = float(max(0.0, self.update_min_delta_sl_pct))
        return self


class UtilitySettings(BaseModel):
    fees_bps: float = 8.0
    slippage_bps: float = 5.0
    time_cost_bps_per_hour: float = 0.5
    update_penalty_bps: float = 2.0
    flip_penalty_bps: float = 12.0
    prefer_large_moves_power: float = 1.15

    # Policy training utility modifiers
    ttl_close_penalty_multiplier: float = 0.3
    tp_hit_bonus_multiplier: float = 1.5
    sl_hit_penalty_multiplier: float = 0.7

    @model_validator(mode="after")
    def _sanitize(self) -> "UtilitySettings":
        self.fees_bps = float(max(0.0, self.fees_bps))
        self.slippage_bps = float(max(0.0, self.slippage_bps))
        self.time_cost_bps_per_hour = float(max(0.0, self.time_cost_bps_per_hour))
        self.update_penalty_bps = float(max(0.0, self.update_penalty_bps))
        self.flip_penalty_bps = float(max(0.0, self.flip_penalty_bps))
        self.prefer_large_moves_power = float(max(0.1, self.prefer_large_moves_power))
        self.ttl_close_penalty_multiplier = float(max(0.0, min(1.0, self.ttl_close_penalty_multiplier)))
        self.tp_hit_bonus_multiplier = float(max(1.0, min(3.0, self.tp_hit_bonus_multiplier)))
        self.sl_hit_penalty_multiplier = float(max(0.0, min(1.0, self.sl_hit_penalty_multiplier)))
        return self


class GBPolicySettings(BaseModel):
    """
    GB trading policy settings (gb_trading.policy.*)

    This object is passed into TicketEngine and therefore MUST expose the exact knobs
    TicketEngine reads (min_edge_to_open, min_score_to_open, min_update_interval_seconds, etc.).

    It also keeps the high-level policy mode (bootstrap|ml) and ML artifacts directory.

    Backward/forward compatibility:
      - Alternative section gb_trading.policy_engine.* (same schema) is supported by GBTradingSettings
        and will be merged into gb_trading.policy if present.
    """

    # policy mode
    mode: str = "bootstrap"  # bootstrap | ml
    ml_enabled: bool = False
    models_dir: str = "models/gb_policy"

    # TicketEngine thresholds / guards
    min_edge_to_open: float = 0.0
    min_score_to_open: float = 0.0
    min_confidence_to_open: float = 0.0

    update_min_edge_delta: float = 0.01
    update_min_score_delta: float = 0.01
    min_update_interval_seconds: float = 60.0

    big_update_edge_delta: float = 0.05
    flip_min_edge_advantage: float = 0.03
    min_confidence_to_flip: float = 0.0

    close_on_ttl: bool = True
    close_on_tp_sl: bool = True

    @model_validator(mode="after")
    def _sanitize(self) -> "GBPolicySettings":
        self.mode = str(self.mode or "bootstrap").strip().lower() or "bootstrap"
        if self.mode not in ("bootstrap", "ml"):
            self.mode = "bootstrap"

        self.ml_enabled = bool(self.ml_enabled)
        # convenience: mode=ml implies ml_enabled
        if self.mode == "ml":
            self.ml_enabled = True

        self.models_dir = str(self.models_dir or "models/gb_policy")

        # thresholds (edge/score can be negative -> allow; just ensure finite floats)
        def _finite_float(x: Any, default: float) -> float:
            try:
                v = float(x)
                if math.isfinite(v):
                    return v
            except Exception:
                pass
            return float(default)

        self.min_edge_to_open = _finite_float(self.min_edge_to_open, 0.0)
        self.min_score_to_open = _finite_float(self.min_score_to_open, 0.0)

        # confidence is probability-like: supports 0..1 and 0..100
        self.min_confidence_to_open = _as_prob01(self.min_confidence_to_open, 0.0)
        self.min_confidence_to_flip = _as_prob01(self.min_confidence_to_flip, 0.0)

        # deltas must be >= 0
        self.update_min_edge_delta = float(max(0.0, _finite_float(self.update_min_edge_delta, 0.01)))
        self.update_min_score_delta = float(max(0.0, _finite_float(self.update_min_score_delta, 0.01)))
        self.big_update_edge_delta = float(max(0.0, _finite_float(self.big_update_edge_delta, 0.05)))
        self.flip_min_edge_advantage = _finite_float(self.flip_min_edge_advantage, 0.03)

        # interval must be >= 0
        self.min_update_interval_seconds = float(max(0.0, _finite_float(self.min_update_interval_seconds, 60.0)))

        self.close_on_ttl = bool(self.close_on_ttl)
        self.close_on_tp_sl = bool(self.close_on_tp_sl)
        return self


class TrainingControllerSettings(BaseModel):
    enabled: bool = True
    min_new_labeled: int = 500
    min_train_interval_minutes: int = 360
    max_train_minutes: int = 30
    accept_min_utility_improvement: float = 0.0
    rollback_on_degradation: bool = True

    @model_validator(mode="after")
    def _sanitize(self) -> "TrainingControllerSettings":
        self.enabled = bool(self.enabled)
        self.min_new_labeled = int(max(1, self.min_new_labeled))
        self.min_train_interval_minutes = int(max(1, self.min_train_interval_minutes))
        self.max_train_minutes = int(max(1, self.max_train_minutes))
        self.accept_min_utility_improvement = float(self.accept_min_utility_improvement)
        self.rollback_on_degradation = bool(self.rollback_on_degradation)
        return self


class GBTradingSettings(BaseModel):
    enabled: bool = False
    db_path: str = "data/gb_trading.sqlite"
    allowed_horizons_minutes: List[int] = Field(default_factory=lambda: [240, 1440, 4320])

    tickets: TicketSettings = Field(default_factory=TicketSettings)
    utility: UtilitySettings = Field(default_factory=UtilitySettings)
    policy: GBPolicySettings = Field(default_factory=GBPolicySettings)
    # Optional alias section (gb_trading.policy_engine.*); merged into policy on load
    policy_engine: Optional[GBPolicySettings] = None
    training_controller: TrainingControllerSettings = Field(default_factory=TrainingControllerSettings)

    @model_validator(mode="after")
    def _sanitize(self) -> "GBTradingSettings":
        self.enabled = bool(self.enabled)
        self.db_path = str(self.db_path or "data/gb_trading.sqlite")
        self.allowed_horizons_minutes = [int(max(1, int(x))) for x in (self.allowed_horizons_minutes or [])]
        if not self.allowed_horizons_minutes:
            self.allowed_horizons_minutes = [240, 1440, 4320]

        try:
            self.tickets._sanitize()
            self.utility._sanitize()

            self.policy._sanitize()
            if self.policy_engine is not None:
                try:
                    self.policy_engine._sanitize()
                except Exception:
                    pass

                # If router still reads gb_trading.policy first, ensure engine knobs are present there.
                engine_fields = [
                    "min_edge_to_open",
                    "min_score_to_open",
                    "min_confidence_to_open",
                    "update_min_edge_delta",
                    "update_min_score_delta",
                    "min_update_interval_seconds",
                    "big_update_edge_delta",
                    "flip_min_edge_advantage",
                    "min_confidence_to_flip",
                    "close_on_ttl",
                    "close_on_tp_sl",
                ]
                p_set = set(getattr(self.policy, "model_fields_set", set()) or set())
                pe_set = set(getattr(self.policy_engine, "model_fields_set", set()) or set())
                for f in engine_fields:
                    if f not in p_set and f in pe_set:
                        try:
                            setattr(self.policy, f, getattr(self.policy_engine, f))
                        except Exception:
                            continue

            self.training_controller._sanitize()
        except Exception:
            pass
        return self


# ----------------------------
# External fundamentals APIs
# ----------------------------


class FundamentalsSettings(BaseModel):
    coinranking_enabled: bool = True
    coinranking_base_url: str = "https://api.coinranking.com/v2"
    coinranking_api_key: str = ""
    coinranking_timeout_seconds: float = 8.0
    coinranking_refresh_seconds: float = 300.0

    cmc_enabled: bool = True
    cmc_base_url: str = "https://pro-api.coinmarketcap.com/v1"
    cmc_api_key: str = ""
    cmc_timeout_seconds: float = 8.0
    cmc_refresh_seconds: float = 300.0
    cmc_ttl_seconds: float = 3600.0
    cmc_info_ttl_seconds: float = 86400.0

    cryptocompare_enabled: bool = True
    cryptocompare_base_url: str = "https://min-api.cryptocompare.com"
    cryptocompare_api_key: str = ""
    cryptocompare_timeout_seconds: float = 8.0
    cryptocompare_refresh_seconds: float = 300.0


    # Bybit fundamentals (CMC replacement)
    bybit_fundamentals_enabled: bool = False
    bybit_fundamentals_refresh_seconds: float = 300.0
    bybit_fundamentals_ttl_seconds: float = 3600.0

    symbol_overrides: Dict[str, str] = Field(default_factory=dict)


# ----------------------------
# Episodes store / learning
# ----------------------------


class EpisodeStoreSettings(BaseModel):
    db_path: str = "data/episodes.sqlite"

    label_per_tick: int = 3
    label_every_seconds: float = 15.0

    label_timeframe_minutes: int = 5
    label_timeframe: Optional[str] = None


class GradientLabelingSettings(BaseModel):
    enabled: bool = False
    label_per_tick: int = 3
    label_every_seconds: float = 15.0

    horizons_minutes: List[int] = Field(default_factory=lambda: [5, 15, 60, 240, 1440, 4320])

    max_candles_limit: int = 1000
    timeframe_minutes: int = 5
    timeframe: Optional[str] = None


class GradientStoreSettings(BaseModel):
    enabled: bool = True
    db_path: str = "data/gb_trading.sqlite"
    features_version: str = "v1"

    dedup_window_seconds: int = 60
    esc_min_time_seconds: int = 5

    esc_oi_change_abs_percent: float = 1.5
    esc_oi_zscore_abs: float = 1.0
    esc_vol_spike_ratio: float = 1.5
    esc_price_move_abs_percent: float = 0.5
    esc_liq_burst_usdt: float = 50_000.0
    esc_depth_refill_rate_rel: float = 0.5

    log_insert_attempts: bool = False
    log_payload_missing: bool = True
    log_duplicate_reasons: bool = True
    log_price_tasks: bool = False

    track_future_prices: bool = True
    horizons_minutes: List[int] = Field(default_factory=lambda: [5, 15, 60, 240, 1440, 4320])
    tick_batch_size: int = 100
    max_task_attempts: int = 30

    price_tracking_rest_fallback: bool = True

    labeling: GradientLabelingSettings = Field(default_factory=GradientLabelingSettings)

    # Backward-compat aliases
    price_tracking_enabled: Optional[bool] = None
    price_tracking_horizons_minutes: Optional[List[int]] = None
    price_tracking_max_per_tick: Optional[int] = None

    @model_validator(mode="after")
    def _compat_apply_aliases(self) -> "GradientStoreSettings":
        if self.price_tracking_enabled is not None:
            self.track_future_prices = bool(self.price_tracking_enabled)

        if self.price_tracking_horizons_minutes:
            self.horizons_minutes = list(self.price_tracking_horizons_minutes)

        if self.price_tracking_max_per_tick is not None:
            self.tick_batch_size = max(1, int(self.price_tracking_max_per_tick))

        if not self.horizons_minutes:
            self.horizons_minutes = [5, 15, 60, 240, 1440, 4320]

        self.tick_batch_size = max(1, int(self.tick_batch_size))
        self.max_task_attempts = max(1, int(self.max_task_attempts))
        self.dedup_window_seconds = max(1, int(self.dedup_window_seconds))
        self.esc_min_time_seconds = max(0, int(self.esc_min_time_seconds))
        self.features_version = str(self.features_version or "v1")
        return self


class LearningSettings(BaseModel):
    enabled: bool = True

    knn_k: int = 30
    min_neighbors: int = 10

    pump_threshold_percent: float = 30.0
    dump_threshold_percent: float = 20.0

    feature_keys: Optional[List[str]] = None

    index_refresh_seconds: float = 60.0
    index_max_episodes: int = 5000


class EpisodeCollectorSettings(BaseModel):
    service_tick_enabled: bool = True


# ============================================================
#  Top-level Settings
# ============================================================


class Settings(BaseModel):
    symbols: List[str] = Field(default_factory=list)

    # symbols hot-reload contract
    symbols_reload: SymbolsReloadSettings = Field(default_factory=SymbolsReloadSettings)

    general: GeneralSettings = Field(default_factory=GeneralSettings)
    timeframes: List[str] = Field(default_factory=lambda: ["1", "3", "5", "15", "60", "240", "1440"])
    liquidity_filters: LiquidityFilters = Field(default_factory=LiquidityFilters)
    signal_limits: SignalLimits = Field(default_factory=SignalLimits)
    scenarios: ScenariosSettings = Field(default_factory=ScenariosSettings)
    context: ContextSettings = Field(default_factory=ContextSettings)

    bybit: BybitSettings = Field(default_factory=BybitSettings)

    watchdog: WatchdogSettings = Field(default_factory=WatchdogSettings)

    telegram: TelegramSettings = Field(default_factory=TelegramSettings)

    logging: LoggingSettings = Field(default_factory=LoggingSettings)
    output: OutputSettings = Field(default_factory=OutputSettings)

    # microstructure services
    liquidations: LiquidationsSettings = Field(default_factory=LiquidationsSettings)
    orderbook_velocity: OrderbookVelocitySettings = Field(default_factory=OrderbookVelocitySettings)
    poc: PocClusteringSettings = Field(default_factory=PocClusteringSettings)

    fundamentals: FundamentalsSettings = Field(default_factory=FundamentalsSettings)
    episode_store: EpisodeStoreSettings = Field(default_factory=EpisodeStoreSettings)

    gradient_store: GradientStoreSettings = Field(default_factory=GradientStoreSettings)
    learning: LearningSettings = Field(default_factory=LearningSettings)

    gb: GBSettings = Field(default_factory=GBSettings)
    telegram_gb: TelegramGBSettings = Field(default_factory=TelegramGBSettings)

    # NEW: trading-/
    gb_trading: GBTradingSettings = Field(default_factory=GBTradingSettings)
    telegram_trading: TelegramTradingSettings = Field(default_factory=TelegramTradingSettings)

    telegram_main: TelegramMainSettings = Field(default_factory=TelegramMainSettings)

    episode_collector: EpisodeCollectorSettings = Field(default_factory=EpisodeCollectorSettings)

    # credentials / legacy fields
    bybit_api_key: Optional[str] = None
    bybit_api_secret: Optional[str] = None
    telegram_bot_token: Optional[str] = None
    bybit_network: str = "mainnet"

    @property
    def network(self) -> str:
        return self.bybit_network or self.general.network


# ============================================================
#  Loading helpers
# ============================================================


_ENV_PLACEHOLDER_RE = re.compile(r"^\$\{([A-Z0-9_]+)\}$")


def _read_text_file(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _load_yaml(path: Path) -> Dict[str, Any]:
    data = yaml.safe_load(_read_text_file(path))
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Config YAML must be a mapping at top-level: {path}")
    return data


def _try_load_dotenv(dotenv_path: Path) -> None:
    if not dotenv_path.exists():
        return

    try:
        from dotenv import load_dotenv  # type: ignore

        load_dotenv(dotenv_path, override=False)
        return
    except Exception:
        pass

    for raw_line in _read_text_file(dotenv_path).splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        os.environ.setdefault(k, v)


def _resolve_default_config_path() -> Path:
    env_path = os.environ.get("CONFIG_PATH")
    if env_path:
        return Path(env_path).expanduser().resolve()

    cwd = Path.cwd()
    p1 = cwd / "config.yaml"
    if p1.exists():
        return p1

    p2 = cwd.parent / "config.yaml"
    if p2.exists():
        return p2

    return Path(__file__).resolve().parents[2] / "config.yaml"


def _resolve_default_dotenv_path() -> Path:
    env_path = os.environ.get("DOTENV_PATH")
    if env_path:
        return Path(env_path).expanduser().resolve()

    cwd = Path.cwd()
    p1 = cwd / ".env"
    if p1.exists():
        return p1

    p2 = cwd.parent / ".env"
    if p2.exists():
        return p2

    return Path(__file__).resolve().parents[2] / ".env"


def _parse_bool_env(v: Optional[str]) -> Optional[bool]:
    if v is None:
        return None
    s = str(v).strip().lower()
    if s in ("1", "true", "yes", "y", "on"):
        return True
    if s in ("0", "false", "no", "n", "off"):
        return False
    return None


def _parse_csv_ints(v: Optional[str]) -> Optional[List[int]]:
    if not v:
        return None
    try:
        parts = [p.strip() for p in str(v).split(",") if p.strip()]
        res = [int(float(p)) for p in parts]
        return res or None
    except Exception:
        return None


def _parse_csv_floats(v: Optional[str]) -> Optional[List[float]]:
    if not v:
        return None
    try:
        parts = [p.strip() for p in str(v).split(",") if p.strip()]
        res = [float(p) for p in parts]
        return res or None
    except Exception:
        return None


def _parse_csv_strings(v: Optional[str]) -> Optional[List[str]]:
    if not v:
        return None
    try:
        parts = [p.strip() for p in str(v).split(",")]
        res = [p for p in parts if p]
        return res or None
    except Exception:
        return None


def _expand_env_placeholders(obj: Any) -> Any:
    """
       "${ENV_VAR}"  config.yaml.
     ENV_VAR    ,    .
    """
    if isinstance(obj, dict):
        return {k: _expand_env_placeholders(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_expand_env_placeholders(v) for v in obj]
    if isinstance(obj, str):
        m = _ENV_PLACEHOLDER_RE.match(obj.strip())
        if m:
            key = m.group(1)
            if key in os.environ:
                return os.environ.get(key, "")
        return obj
    return obj


def _normalize_logging_config_dict(cfg: Dict[str, Any]) -> Dict[str, Any]:
    log_cfg = cfg.get("logging")
    if isinstance(log_cfg, dict) and "json" in log_cfg and "json_format" not in log_cfg:
        log_cfg["json_format"] = bool(log_cfg.pop("json"))
    return cfg


def _apply_env_overrides(settings: Settings) -> Settings:
    # creds
    settings.bybit_api_key = os.environ.get("BYBIT_API_KEY") or settings.bybit_api_key
    settings.bybit_api_secret = os.environ.get("BYBIT_API_SECRET") or settings.bybit_api_secret

    # network
    net = os.environ.get("BYBIT_NETWORK") or os.environ.get("NETWORK")
    if net:
        settings.general.network = net
        settings.bybit_network = net
    else:
        settings.bybit_network = settings.bybit_network or settings.general.network
        settings.general.network = settings.general.network or settings.bybit_network

    # telegram (legacy single bot)
    settings.telegram_bot_token = os.environ.get("TELEGRAM_BOT_TOKEN") or settings.telegram_bot_token
    if not settings.output.telegram_chat_id:
        settings.output.telegram_chat_id = os.environ.get("TELEGRAM_CHAT_ID") or settings.output.telegram_chat_id

    # fundamentals keys
    if not settings.fundamentals.coinranking_api_key:
        settings.fundamentals.coinranking_api_key = os.environ.get("COINRANKING_API_KEY") or ""
    if not settings.fundamentals.cryptocompare_api_key:
        settings.fundamentals.cryptocompare_api_key = os.environ.get("CRYPTOCOMPARE_API_KEY") or ""
    if not settings.fundamentals.cmc_api_key:
        settings.fundamentals.cmc_api_key = (
            os.environ.get("CMC_API_KEY") or os.environ.get("COINMARKETCAP_API_KEY") or ""
        )

    # ------------------------------------------------------------
    # symbols hot-reload
    # ------------------------------------------------------------
    v = os.environ.get("SYMBOLS_RELOAD_ENABLED")
    b = _parse_bool_env(v) if v is not None else None
    if b is not None:
        settings.symbols_reload.enabled = b

    v = os.environ.get("SYMBOLS_RELOAD_SOURCE")
    if v:
        settings.symbols_reload.source = str(v).strip().lower()

    v = os.environ.get("SYMBOLS_RELOAD_FILE_PATH")
    if v:
        settings.symbols_reload.file_path = str(v).strip()

    v = os.environ.get("SYMBOLS_RELOAD_FILE_FORMAT")
    if v:
        settings.symbols_reload.file_format = str(v).strip().lower()

    v = os.environ.get("SYMBOLS_RELOAD_INTERVAL_SECONDS")
    if v:
        try:
            settings.symbols_reload.reload_interval_seconds = int(float(v))
        except Exception:
            pass

    v = os.environ.get("SYMBOLS_RELOAD_APPLY_REMOVALS")
    b = _parse_bool_env(v) if v is not None else None
    if b is not None:
        settings.symbols_reload.apply_removals = b

    # ------------------------------------------------------------
    # episode labeling timeframe env (legacy)
    # ------------------------------------------------------------
    tfm = os.environ.get("EPISODE_LABEL_TIMEFRAME_MINUTES")
    if tfm:
        try:
            settings.episode_store.label_timeframe_minutes = max(1, int(tfm))
        except Exception:
            pass

    tf = os.environ.get("EPISODE_LABEL_TIMEFRAME")
    if tf and not settings.episode_store.label_timeframe:
        settings.episode_store.label_timeframe = str(tf).strip() or None

    if settings.episode_store.label_timeframe is not None:
        try:
            settings.episode_store.label_timeframe_minutes = max(1, int(float(settings.episode_store.label_timeframe)))
        except Exception:
            pass

    # ------------------------------------------------------------
    # Bybit WS knobs
    # ------------------------------------------------------------
    v = os.environ.get("BYBIT_WS_STALE_SECONDS")
    if v:
        try:
            settings.bybit.ws_stale_seconds = int(float(v))
        except Exception:
            pass

    v = os.environ.get("BYBIT_WS_ANY_MESSAGE_STALE_SECONDS")
    if v:
        try:
            settings.bybit.ws_any_message_stale_seconds = int(float(v))
        except Exception:
            pass

    v = os.environ.get("BYBIT_WS_RESTART_COOLDOWN_SECONDS")
    if v:
        try:
            settings.bybit.ws_restart_cooldown_seconds = int(float(v))
        except Exception:
            pass

    # ------------------------------------------------------------
    # Bybit long/short ratio
    # ------------------------------------------------------------
    v = os.environ.get("BYBIT_LS_RATIO_ENABLED")
    b = _parse_bool_env(v) if v is not None else None
    if b is not None:
        settings.bybit.long_short_ratio.enabled = b

    v = os.environ.get("BYBIT_LS_RATIO_CATEGORY")
    if v:
        settings.bybit.long_short_ratio.category = str(v).strip().lower()

    v = os.environ.get("BYBIT_LS_RATIO_PERIOD")
    if v:
        settings.bybit.long_short_ratio.period = str(v).strip()

    v = os.environ.get("BYBIT_LS_RATIO_TTL_SECONDS")
    if v:
        try:
            settings.bybit.long_short_ratio.ttl_seconds = int(float(v))
        except Exception:
            pass

    v = os.environ.get("BYBIT_LS_RATIO_STALE_GRACE_SECONDS")
    if v:
        try:
            settings.bybit.long_short_ratio.stale_grace_seconds = int(float(v))
        except Exception:
            pass

    v = os.environ.get("BYBIT_LS_RATIO_MAX_SYMBOLS_PER_REFRESH")
    if v:
        try:
            settings.bybit.long_short_ratio.max_symbols_per_refresh = int(float(v))
        except Exception:
            pass

    v = os.environ.get("BYBIT_LS_RATIO_PER_SYMBOL_MIN_INTERVAL_SECONDS")
    if v:
        try:
            settings.bybit.long_short_ratio.per_symbol_min_interval_seconds = int(float(v))
        except Exception:
            pass

    # ------------------------------------------------------------
    # Bybit WS limits (selector policy)
    # ------------------------------------------------------------
    v = os.environ.get("BYBIT_WS_LIMITS_ENABLED")
    b = _parse_bool_env(v) if v is not None else None
    if b is not None:
        settings.bybit.ws_limits.enabled = b

    v = os.environ.get("BYBIT_WS_MAX_TRADES_SYMBOLS")
    if v:
        try:
            settings.bybit.ws_limits.max_trades_symbols = int(float(v))
        except Exception:
            pass

    v = os.environ.get("BYBIT_WS_MAX_ORDERBOOK_SYMBOLS")
    if v:
        try:
            settings.bybit.ws_limits.max_orderbook_symbols = int(float(v))
        except Exception:
            pass

    v = os.environ.get("BYBIT_WS_WHITELIST_SYMBOLS")
    xs = _parse_csv_strings(v)
    if xs:
        settings.bybit.ws_limits.whitelist_symbols = xs

    v = os.environ.get("BYBIT_WS_BLACKLIST_SYMBOLS")
    xs = _parse_csv_strings(v)
    if xs:
        settings.bybit.ws_limits.blacklist_symbols = xs

    v = os.environ.get("BYBIT_WS_PRIORITY_SYMBOLS")
    xs = _parse_csv_strings(v)
    if xs:
        settings.bybit.ws_limits.priority_symbols = xs

    for env_k, attr in (
        ("BYBIT_WS_STREAM_TRADES", "trades"),
        ("BYBIT_WS_STREAM_ORDERBOOK", "orderbook"),
        ("BYBIT_WS_STREAM_TICKER", "ticker"),
        ("BYBIT_WS_STREAM_KLINE", "kline"),
        ("BYBIT_WS_STREAM_ALL_LIQUIDATION", "all_liquidation"),
    ):
        v = os.environ.get(env_k)
        b = _parse_bool_env(v) if v is not None else None
        if b is not None:
            setattr(settings.bybit.ws_limits.streams, attr, b)

    # ------------------------------------------------------------
    # Bybit REST retry policy
    # ------------------------------------------------------------
    v = os.environ.get("BYBIT_REST_RETRY_ENABLED")
    b = _parse_bool_env(v) if v is not None else None
    if b is not None:
        settings.bybit.rest_retry.enabled = b

    v = os.environ.get("BYBIT_REST_RETRY_MAX_ATTEMPTS")
    if v:
        try:
            settings.bybit.rest_retry.max_attempts = int(float(v))
        except Exception:
            pass

    v = os.environ.get("BYBIT_REST_RETRY_BACKOFF_BASE_SECONDS")
    if v:
        try:
            settings.bybit.rest_retry.backoff_base_seconds = float(v)
        except Exception:
            pass

    v = os.environ.get("BYBIT_REST_RETRY_BACKOFF_MAX_SECONDS")
    if v:
        try:
            settings.bybit.rest_retry.backoff_max_seconds = float(v)
        except Exception:
            pass

    v = os.environ.get("BYBIT_REST_RETRY_JITTER_RATIO")
    if v:
        try:
            settings.bybit.rest_retry.jitter_ratio = float(v)
        except Exception:
            pass

    v = os.environ.get("BYBIT_REST_RETRY_NON_RETRYABLE_RET_CODES")
    nr = _parse_csv_ints(v)
    if nr:
        settings.bybit.rest_retry.non_retryable_ret_codes = nr

    # ------------------------------------------------------------
    # Spot availability cache
    # ------------------------------------------------------------
    v = os.environ.get("BYBIT_SPOT_AVAILABILITY_ENABLED")
    b = _parse_bool_env(v) if v is not None else None
    if b is not None:
        settings.bybit.spot_availability.enabled = b

    v = os.environ.get("BYBIT_SPOT_NEGATIVE_CACHE_TTL_SECONDS")
    if v:
        try:
            settings.bybit.spot_availability.negative_cache_ttl_seconds = int(float(v))
        except Exception:
            pass

    v = os.environ.get("BYBIT_SPOT_POSITIVE_CACHE_TTL_SECONDS")
    if v:
        try:
            settings.bybit.spot_availability.positive_cache_ttl_seconds = int(float(v))
        except Exception:
            pass

    v = os.environ.get("BYBIT_SPOT_MAX_PROBE_PER_TICK")
    if v:
        try:
            settings.bybit.spot_availability.max_probe_per_tick = int(float(v))
        except Exception:
            pass

    # ------------------------------------------------------------
    # REST soft limits
    # ------------------------------------------------------------
    v = os.environ.get("BYBIT_REST_RATE_LIMITS_ENABLED")
    b = _parse_bool_env(v) if v is not None else None
    if b is not None:
        settings.bybit.rest_rate_limits.enabled = b

    v = os.environ.get("BYBIT_REST_MAX_CALLS_PER_SECOND")
    if v:
        try:
            settings.bybit.rest_rate_limits.max_calls_per_second = int(float(v))
        except Exception:
            pass

    v = os.environ.get("BYBIT_REST_MAX_CALLS_PER_MINUTE")
    if v:
        try:
            settings.bybit.rest_rate_limits.max_calls_per_minute = int(float(v))
        except Exception:
            pass

    # ------------------------------------------------------------
    # Watchdog knobs
    # ------------------------------------------------------------
    v = os.environ.get("WATCHDOG_ENABLED")
    b = _parse_bool_env(v) if v is not None else None
    if b is not None:
        settings.watchdog.enabled = b

    v = os.environ.get("WATCHDOG_NO_SIGNALS_SECONDS")
    if v:
        try:
            settings.watchdog.no_signals_seconds = int(float(v))
        except Exception:
            pass

    v = os.environ.get("WATCHDOG_NO_MARKET_UPDATES_SECONDS")
    if v:
        try:
            settings.watchdog.no_market_updates_seconds = int(float(v))
        except Exception:
            pass

    v = os.environ.get("WATCHDOG_WS_ANY_MESSAGE_STALE_SECONDS")
    if v:
        try:
            settings.watchdog.ws_any_message_stale_seconds = int(float(v))
        except Exception:
            pass

    v = os.environ.get("WATCHDOG_WS_STALE_SECONDS")
    if v:
        try:
            settings.watchdog.ws_stale_seconds = int(float(v))
        except Exception:
            pass

    v = os.environ.get("WATCHDOG_WS_SUBSCRIPTION_MAX_AGE_DIAGNOSTIC_SECONDS")
    if v:
        try:
            settings.watchdog.ws_subscription_max_age_diagnostic_seconds = int(float(v))
        except Exception:
            pass

    v = os.environ.get("WATCHDOG_TRIGGER_ON_SUBSCRIPTION_MAX_AGE")
    b = _parse_bool_env(v) if v is not None else None
    if b is not None:
        settings.watchdog.trigger_on_subscription_max_age = b

    v = os.environ.get("WATCHDOG_WS_RESET_COOLDOWN_SECONDS")
    if v:
        try:
            settings.watchdog.ws_reset_cooldown_seconds = int(float(v))
        except Exception:
            pass

    v = os.environ.get("WATCHDOG_ACTION_ON_STALE")
    if v:
        settings.watchdog.action_on_stale = str(v).strip()

    v = os.environ.get("WATCHDOG_ACTION_ON_NO_SIGNALS")
    if v:
        settings.watchdog.action_on_no_signals = str(v).strip()

    # ------------------------------------------------------------
    # Liquidations window overrides
    # ------------------------------------------------------------
    v = os.environ.get("LIQ_SIGNAL_WINDOW_SECONDS")
    if v:
        try:
            settings.liquidations.signal_window_seconds = int(float(v))
        except Exception:
            pass

    v = os.environ.get("LIQ_GB_WINDOW_SECONDS")
    if v:
        try:
            settings.liquidations.gb_window_seconds = int(float(v))
        except Exception:
            pass

    v = os.environ.get("LIQ_WINDOWS_SECONDS")
    ws = _parse_csv_ints(v)
    if ws:
        settings.liquidations.windows_seconds = ws

    # ------------------------------------------------------------
    # Telegram
    # ------------------------------------------------------------
    v = os.environ.get("TELEGRAM_MAX_QUEUE")
    if v:
        try:
            settings.telegram.max_queue = int(float(v))
        except Exception:
            pass

    v = os.environ.get("TELEGRAM_RESEND_ATTEMPTS")
    if v:
        try:
            settings.telegram.resend_attempts = int(float(v))
        except Exception:
            pass

    v = os.environ.get("TELEGRAM_RESEND_BACKOFF")
    if v:
        try:
            settings.telegram.resend_backoff = float(v)
        except Exception:
            pass

    v = os.environ.get("TELEGRAM_TIMEOUT_SECONDS")
    if v:
        try:
            settings.telegram.timeout_seconds = float(v)
        except Exception:
            pass

    v = os.environ.get("TELEGRAM_BACKOFF_MAX_SECONDS")
    if v:
        try:
            settings.telegram.backoff_max_seconds = float(v)
        except Exception:
            pass

    # ------------------------------------------------------------
    # GradientStore overrides
    # ------------------------------------------------------------
    gs_enabled = _parse_bool_env(os.environ.get("GRADIENT_STORE_ENABLED"))
    if gs_enabled is not None:
        settings.gradient_store.enabled = gs_enabled

    gs_db_path = os.environ.get("GRADIENT_STORE_DB_PATH")
    if gs_db_path:
        settings.gradient_store.db_path = gs_db_path

    v = os.environ.get("GRADIENT_STORE_HORIZONS_MINUTES")
    horizons = _parse_csv_ints(v)
    if horizons:
        settings.gradient_store.horizons_minutes = horizons

    v = os.environ.get("GRADIENT_STORE_TICK_BATCH_SIZE")
    if v:
        try:
            settings.gradient_store.tick_batch_size = max(1, int(float(v)))
        except Exception:
            pass

    # ------------------------------------------------------------
    # GB module overrides
    # ------------------------------------------------------------
    gb_enabled = _parse_bool_env(os.environ.get("GB_ENABLED") or os.environ.get("GB_MODULE_ENABLED"))
    if gb_enabled is not None:
        settings.gb.enabled = gb_enabled

    gb_h = _parse_csv_ints(os.environ.get("GB_HORIZONS_MINUTES") or os.environ.get("GB_HORIZONS"))
    if gb_h:
        settings.gb.horizons_minutes = gb_h

    for env_k, attr in (("GB_P60", "threshold_p60"), ("GB_P70", "threshold_p70"), ("GB_P90", "threshold_p90")):
        v = os.environ.get(env_k)
        if v:
            try:
                setattr(settings.gb, attr, float(v))
            except Exception:
                pass

    for env_k, attr in (("GB_T60", "t60"), ("GB_T70", "t70"), ("GB_T90", "t90")):
        v = os.environ.get(env_k)
        if v:
            try:
                setattr(settings.gb.thresholds, attr, float(v))
            except Exception:
                pass

    v = os.environ.get("GB_ROUTE_METRIC") or os.environ.get("GB_ROUTER_ROUTE_METRIC")
    if v:
        if settings.gb.router is None:
            settings.gb.router = GBRouterSettings()
        settings.gb.router.route_metric = str(v).strip().lower()

    v = os.environ.get("GB_ROUTER_P60")
    if v:
        try:
            if settings.gb.router is None:
                settings.gb.router = GBRouterSettings()
            settings.gb.router.threshold_p60 = float(v)
        except Exception:
            pass

    v = os.environ.get("GB_ROUTER_P70")
    if v:
        try:
            if settings.gb.router is None:
                settings.gb.router = GBRouterSettings()
            settings.gb.router.threshold_p70 = float(v)
        except Exception:
            pass

    v = os.environ.get("GB_ROUTER_P90")
    if v:
        try:
            if settings.gb.router is None:
                settings.gb.router = GBRouterSettings()
            settings.gb.router.threshold_p90 = float(v)
        except Exception:
            pass

    v = os.environ.get("GB_TP_GRID_PCT")
    tp_grid = _parse_csv_floats(v)
    if tp_grid:
        settings.gb.tp_grid_pct = tp_grid
        settings.gb.grid.tp_grid_pct = tp_grid

    v = os.environ.get("GB_SL_GRID_PCT")
    sl_grid = _parse_csv_floats(v)
    if sl_grid:
        settings.gb.sl_grid_pct = sl_grid
        settings.gb.grid.sl_grid_pct = sl_grid

    v = os.environ.get("GB_MODELS_DIR") or os.environ.get("GB_ARTIFACTS_DIR")
    if v:
        settings.gb.models_dir = str(v).strip() or settings.gb.models_dir
        settings.gb.trainer.artifacts_dir = settings.gb.models_dir

    v = os.environ.get("GB_TRAINER_ENABLED")
    b = _parse_bool_env(v) if v is not None else None
    if b is not None:
        settings.gb.trainer.enabled = b

    v = os.environ.get("GB_PREDICTOR_ENABLED")
    b = _parse_bool_env(v) if v is not None else None
    if b is not None:
        settings.gb.predictor.enabled = b

    # GB trainer async overrides
    v = os.environ.get("GB_TRAINER_ASYNC_ENABLED")
    b = _parse_bool_env(v) if v is not None else None
    if b is not None:
        settings.gb.trainer.async_enabled = b

    v = os.environ.get("GB_TRAINER_ASYNC_MODE")
    if v:
        settings.gb.trainer.async_mode = str(v).strip().lower()

    v = os.environ.get("GB_TRAINER_ASYNC_POLL_SECONDS")
    if v:
        try:
            settings.gb.trainer.async_poll_seconds = float(v)
        except Exception:
            pass

    v = os.environ.get("GB_TRAINER_MAX_TRAIN_MINUTES")
    if v:
        try:
            settings.gb.trainer.max_train_minutes = int(float(v))
        except Exception:
            pass

    v = os.environ.get("GB_TRAINER_STATUS_FILE")
    if v:
        settings.gb.trainer.status_file = str(v).strip()

    v = os.environ.get("GB_TRAINER_SKIP_LABELING_WHILE_TRAINING")
    b = _parse_bool_env(v) if v is not None else None
    if b is not None:
        settings.gb.trainer.skip_labeling_while_training = b

    v = os.environ.get("GB_TRAINER_BLOCK_MAIN_WHILE_TRAINING")
    b = _parse_bool_env(v) if v is not None else None
    if b is not None:
        settings.gb.trainer.block_main_while_training = b

    # Two-stage env overrides
    v = os.environ.get("GB_TRAINER_USE_TOUCH_MODEL")
    b = _parse_bool_env(v) if v is not None else None
    if b is not None:
        settings.gb.trainer.use_touch_model = b

    v = os.environ.get("GB_TRAINER_BARRIER_TRAIN_ONLY_TOUCH")
    b = _parse_bool_env(v) if v is not None else None
    if b is not None:
        settings.gb.trainer.barrier_train_only_touch = b

    v = os.environ.get("GB_TRAINER_TOUCH_POSITIVE_KINDS")
    xs = _parse_csv_strings(v)
    if xs:
        settings.gb.trainer.touch_positive_kinds = xs

    v = os.environ.get("GB_TRAINER_TOUCH_NEGATIVE_KIND")
    if v:
        settings.gb.trainer.touch_negative_kind = str(v).strip()

    v = os.environ.get("GB_PREDICTOR_USE_TOUCH_INFERENCE")
    b = _parse_bool_env(v) if v is not None else None
    if b is not None:
        settings.gb.predictor.use_touch_inference = b

    v = os.environ.get("GB_PREDICTOR_TOUCH_GATE_MIN_PROB")
    if v:
        try:
            settings.gb.predictor.touch_gate_min_prob = float(v)
        except Exception:
            pass

    # ------------------------------------------------------------
    # telegram_gb toggles + targets
    # ------------------------------------------------------------
    v = os.environ.get("TELEGRAM_GB_ENABLED")
    b = _parse_bool_env(v) if v is not None else None
    if b is not None:
        settings.telegram_gb.enabled = b

    common_chat = os.environ.get("TELEGRAM_GB_CHAT_ID") or ""

    tok = os.environ.get("TELEGRAM_GB60_TOKEN") or os.environ.get("TELEGRAM_GB_BOT60_TOKEN")
    chat = os.environ.get("TELEGRAM_GB60_CHAT_ID") or common_chat
    thr = os.environ.get("TELEGRAM_GB60_THREAD_ID")
    en = _parse_bool_env(os.environ.get("TELEGRAM_GB60_ENABLED"))
    if tok:
        settings.telegram_gb.bot60.token = tok
    if chat:
        settings.telegram_gb.bot60.chat_id = chat
    if thr:
        try:
            settings.telegram_gb.bot60.message_thread_id = int(thr)
        except Exception:
            pass
    if en is not None:
        settings.telegram_gb.bot60.enabled = en

    tok = os.environ.get("TELEGRAM_GB70_TOKEN") or os.environ.get("TELEGRAM_GB_BOT70_TOKEN")
    chat = os.environ.get("TELEGRAM_GB70_CHAT_ID") or common_chat
    thr = os.environ.get("TELEGRAM_GB70_THREAD_ID")
    en = _parse_bool_env(os.environ.get("TELEGRAM_GB70_ENABLED"))
    if tok:
        settings.telegram_gb.bot70.token = tok
    if chat:
        settings.telegram_gb.bot70.chat_id = chat
    if thr:
        try:
            settings.telegram_gb.bot70.message_thread_id = int(thr)
        except Exception:
            pass
    if en is not None:
        settings.telegram_gb.bot70.enabled = en

    tok = os.environ.get("TELEGRAM_GB90_TOKEN") or os.environ.get("TELEGRAM_GB_BOT90_TOKEN")
    chat = os.environ.get("TELEGRAM_GB90_CHAT_ID") or common_chat
    thr = os.environ.get("TELEGRAM_GB90_THREAD_ID")
    en = _parse_bool_env(os.environ.get("TELEGRAM_GB90_ENABLED"))
    if tok:
        settings.telegram_gb.bot90.token = tok
    if chat:
        settings.telegram_gb.bot90.chat_id = chat
    if thr:
        try:
            settings.telegram_gb.bot90.message_thread_id = int(thr)
        except Exception:
            pass
    if en is not None:
        settings.telegram_gb.bot90.enabled = en

    # ------------------------------------------------------------
    # NEW: telegram_trading toggles + target
    # ------------------------------------------------------------
    v = os.environ.get("TELEGRAM_TRADING_ENABLED")
    b = _parse_bool_env(v) if v is not None else None
    if b is not None:
        settings.telegram_trading.enabled = b

    v = os.environ.get("TELEGRAM_TRADING_BOT_ENABLED")
    b = _parse_bool_env(v) if v is not None else None
    if b is not None:
        settings.telegram_trading.bot.enabled = b

    v = os.environ.get("TELEGRAM_TRADING_TOKEN")
    if v:
        settings.telegram_trading.bot.token = str(v).strip()

    v = os.environ.get("TELEGRAM_TRADING_CHAT_ID")
    if v:
        settings.telegram_trading.bot.chat_id = str(v).strip()

    v = os.environ.get("TELEGRAM_TRADING_THREAD_ID")
    if v:
        try:
            settings.telegram_trading.bot.message_thread_id = int(float(v))
        except Exception:
            pass

    # ------------------------------------------------------------
    # NEW: gb_trading core overrides
    # ------------------------------------------------------------
    v = os.environ.get("GB_TRADING_ENABLED")
    b = _parse_bool_env(v) if v is not None else None
    if b is not None:
        settings.gb_trading.enabled = b

    v = os.environ.get("GB_TRADING_DB_PATH")
    if v:
        settings.gb_trading.db_path = str(v).strip()

    v = os.environ.get("GB_TRADING_ALLOWED_HORIZONS_MINUTES")
    hs = _parse_csv_ints(v)
    if hs:
        settings.gb_trading.allowed_horizons_minutes = hs

    v = os.environ.get("GB_TRADING_POLICY_MODE")
    if v:
        settings.gb_trading.policy.mode = str(v).strip().lower()

    v = os.environ.get("GB_TRADING_POLICY_ML_ENABLED")
    b = _parse_bool_env(v) if v is not None else None
    if b is not None:
        settings.gb_trading.policy.ml_enabled = b

    v = os.environ.get("GB_TRADING_POLICY_MODELS_DIR")
    if v:
        settings.gb_trading.policy.models_dir = str(v).strip()



    # TicketEngine policy knobs (env overrides)
    def _env_float(keys: List[str]) -> Optional[float]:
        for k in keys:
            vv = os.environ.get(k)
            if vv is None or str(vv).strip() == "":
                continue
            try:
                return float(vv)
            except Exception:
                continue
        return None

    def _env_bool(keys: List[str]) -> Optional[bool]:
        for k in keys:
            vv = os.environ.get(k)
            if vv is None:
                continue
            bb = _parse_bool_env(vv)
            if bb is not None:
                return bb
        return None

    fv = _env_float(["GB_TRADING_MIN_EDGE_TO_OPEN", "GB_TRADING_POLICY_MIN_EDGE_TO_OPEN"])
    if fv is not None:
        settings.gb_trading.policy.min_edge_to_open = fv

    fv = _env_float(["GB_TRADING_MIN_SCORE_TO_OPEN", "GB_TRADING_POLICY_MIN_SCORE_TO_OPEN"])
    if fv is not None:
        settings.gb_trading.policy.min_score_to_open = fv

    fv = _env_float(["GB_TRADING_MIN_CONFIDENCE_TO_OPEN", "GB_TRADING_POLICY_MIN_CONFIDENCE_TO_OPEN"])
    if fv is not None:
        settings.gb_trading.policy.min_confidence_to_open = fv

    fv = _env_float(["GB_TRADING_UPDATE_MIN_EDGE_DELTA", "GB_TRADING_POLICY_UPDATE_MIN_EDGE_DELTA"])
    if fv is not None:
        settings.gb_trading.policy.update_min_edge_delta = fv

    fv = _env_float(["GB_TRADING_UPDATE_MIN_SCORE_DELTA", "GB_TRADING_POLICY_UPDATE_MIN_SCORE_DELTA"])
    if fv is not None:
        settings.gb_trading.policy.update_min_score_delta = fv

    fv = _env_float(["GB_TRADING_MIN_UPDATE_INTERVAL_SECONDS", "GB_TRADING_POLICY_MIN_UPDATE_INTERVAL_SECONDS"])
    if fv is not None:
        settings.gb_trading.policy.min_update_interval_seconds = fv

    fv = _env_float(["GB_TRADING_BIG_UPDATE_EDGE_DELTA", "GB_TRADING_POLICY_BIG_UPDATE_EDGE_DELTA"])
    if fv is not None:
        settings.gb_trading.policy.big_update_edge_delta = fv

    fv = _env_float(["GB_TRADING_FLIP_MIN_EDGE_ADVANTAGE", "GB_TRADING_POLICY_FLIP_MIN_EDGE_ADVANTAGE"])
    if fv is not None:
        settings.gb_trading.policy.flip_min_edge_advantage = fv

    fv = _env_float(["GB_TRADING_MIN_CONFIDENCE_TO_FLIP", "GB_TRADING_POLICY_MIN_CONFIDENCE_TO_FLIP"])
    if fv is not None:
        settings.gb_trading.policy.min_confidence_to_flip = fv

    bv = _env_bool(["GB_TRADING_CLOSE_ON_TTL", "GB_TRADING_POLICY_CLOSE_ON_TTL"])
    if bv is not None:
        settings.gb_trading.policy.close_on_ttl = bv

    bv = _env_bool(["GB_TRADING_CLOSE_ON_TP_SL", "GB_TRADING_POLICY_CLOSE_ON_TP_SL"])
    if bv is not None:
        settings.gb_trading.policy.close_on_tp_sl = bv
    # normalize validators (pydantic after hooks are not rerun here)
    try:
        settings.gb._sanitize_and_compat()
        settings.gradient_store._compat_apply_aliases()
        settings.bybit._sanitize()
        settings.telegram._sanitize()
        settings.watchdog._sanitize()
        settings.liquidations._sanitize()
        settings.symbols_reload._sanitize()
        settings.telegram_gb._sanitize()
        settings.telegram_trading._sanitize()
        try:
            settings.telegram_main._sanitize()
        except Exception:
            pass
        settings.gb_trading._sanitize()
    except Exception:
        pass

    return settings


def load_settings(config_path: Optional[str] = None) -> Settings:
    dotenv_path = _resolve_default_dotenv_path()
    _try_load_dotenv(dotenv_path)

    path = Path(config_path).expanduser().resolve() if config_path else _resolve_default_config_path()
    if not path.exists():
        raise FileNotFoundError(
            f"config.yaml not found. Looked at: {path}. Set CONFIG_PATH env var to an explicit path."
        )

    raw = _load_yaml(path)
    raw = _expand_env_placeholders(raw)
    raw = _normalize_logging_config_dict(raw)

    settings = Settings.model_validate(raw)
    settings = _apply_env_overrides(settings)

    # ============================================================
    # NEW: telegram_main settings (for metric snapshots)
    # ============================================================
    tg_main_raw = raw.get("telegram_main", {})
    if isinstance(tg_main_raw, dict):
        if "enabled" in tg_main_raw:
            try:
                settings.telegram_main.enabled = bool(tg_main_raw.get("enabled", False))
            except Exception:
                pass

        if "token" in tg_main_raw:
            tok = tg_main_raw.get("token", "")
            if tok:
                settings.telegram_main.token = str(tok).strip()

        if "chat_id" in tg_main_raw:
            cid = tg_main_raw.get("chat_id", "")
            if cid:
                settings.telegram_main.chat_id = str(cid).strip()

        if "message_thread_id" in tg_main_raw:
            v = tg_main_raw.get("message_thread_id")
            if v is not None:
                try:
                    settings.telegram_main.message_thread_id = int(float(v))
                except (ValueError, TypeError):
                    settings.telegram_main.message_thread_id = None


    if not settings.symbols:
        warnings.warn("Settings.symbols is empty: bot will do nothing.", stacklevel=2)

    return settings
