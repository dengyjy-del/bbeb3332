# src/bot/models.py
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    # Avoid runtime import cycles (fundamentals -> models in some call paths)
    from .fundamentals import FundamentalsSnapshot


# ============================================================
#  Enums
# ============================================================


class InstrumentStatusCode(Enum):
    TRADING = "Trading"
    PRE_LAUNCH = "PreLaunch"
    SETTLING = "Settling"
    DELIVERING = "Delivering"
    CLOSED = "Closed"
    UNKNOWN = "Unknown"


class ScenarioType(Enum):
    # Лонговые
    PUMP_START = "pump_start"
    PUMP_OVERHEAT = "pump_overheat"
    SILENT_ACCUMULATION = "silent_accumulation"
    SILENT_DISTRIBUTION = "silent_distribution"

    # Шортовые / риск-сценарии
    DUMP_START = "dump_start"
    DUMP_OVERHEAT = "dump_overheat"
    SHORT_TREND = "short_trend"
    SHORT_SQUEEZE_RISK = "short_squeeze_risk"
    LIQUIDATION_SLAM_SHORT = "liquidation_slam_short"


class HTFTrend(Enum):
    UP = "up"
    DOWN = "down"
    RANGE = "range"


class MarketRegime(Enum):
    NORMAL = "normal"
    BREAKOUT = "breakout"
    CHOP = "chop"


class VolatilityRegime(Enum):
    """
    Режим волатильности "рынка" (обычно по BTC как референсу).
    Это НЕ жесткий фильтр, а контекстная фича.
    """

    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"
    EXTREME = "extreme"


class LiquidityTier(Enum):
    """
    Грубая классификация ликвидности / capacity.
    LOW используется в analytics.py/signals.py – важно, чтобы он был.
    """

    VERY_THIN = "very_thin"
    LOW = "low"
    MID = "mid"
    HIGH = "high"
    DEEP = "deep"


class SpreadRisk(Enum):
    NORMAL = "normal"
    HIGH = "high"
    EXTREME = "extreme"


class SignalStyle(Enum):
    SCALP = "scalp"
    SWING = "swing"
    CONTEXT = "context"  # контекстные сигналы (short_squeeze_risk и т.п.)


class SignalStage(Enum):
    EARLY = "early"
    MATURE = "mature"
    LATE = "late"


# ============================================================
#  Feature blocks
# ============================================================


@dataclass
class PriceVolumeFeatures:
    """
    Фичи цены и объёма по споту (на базе трейдов).
    """

    symbol: str

    # ------------------------------------------------------------
    # NEW: "entry/spot last" price at feature build time
    # Нужна как "цена входа" на момент сигнала для дальнейшего
    # трекинга outcome (5m/15m/1h/4h/24h) и для выгрузки в GB-таблицу.
    # ------------------------------------------------------------
    last_price: float = 0.0

    # Returns (в %)
    ret_1m: float = 0.0
    ret_3m: float = 0.0
    ret_5m: float = 0.0
    ret_15m: float = 0.0
    ret_60m: float = 0.0
    ret_180m: float = 0.0  # ~3h
    ret_240m: float = 0.0  # ~4h
    ret_1440m: float = 0.0  # ~24h

    broke_local_high: bool = False
    broke_local_low: bool = False

    # Объёмы (quote, обычно в USDT)
    volume_1m: float = 0.0
    volume_5m: float = 0.0
    volume_15m: float = 0.0
    volume_30m: float = 0.0
    volume_60m: float = 0.0
    volume_24h: float = 0.0

    # Volume spikes (текущее / среднее за 60m)
    volume_spike_1m: float = 1.0
    volume_spike_5m: float = 1.0
    volume_spike_15m: float = 1.0

    # "Stop liquidity map" суррогаты (в % от цены)
    # Дистанция до недавних экстремумов (окно задаётся в analytics.py)
    distance_to_recent_high: float = 0.0
    distance_to_recent_low: float = 0.0

    # Давление на пробой (нормированная метрика 0..1 или около того)
    breakout_pressure: float = 0.0

    # ------------------------------------------------------------
    # Cluster/Footprint surrogate (POC location)
    # 0..1: 0=near low of window, 1=near high of window, 0.5=middle
    # ------------------------------------------------------------
    poc_location: float = 0.0

    # --- Convenience aliases for downstream formatting / payload mapping ---
    @property
    def ret_4h(self) -> float:
        return float(getattr(self, "ret_240m", 0.0))

    @property
    def ret_24h(self) -> float:
        return float(getattr(self, "ret_1440m", 0.0))

    @property
    def vol24h(self) -> float:
        return float(getattr(self, "volume_24h", 0.0))


@dataclass
class VolatilityFeatures:
    """
    Грубая оценка ?/ATR по минутным клоузам + метрики "compression/absorption".
    """

    symbol: str

    # Волатильность (в %)
    sigma_15m: float = 0.0
    sigma_1h: float = 0.0
    sigma_24h: float = 0.0

    # ATR-подобные оценки (в %)
    atr_15m: float = 0.0
    atr_1h: float = 0.0
    atr_24h: float = 0.0

    # Насколько текущий 5m move аномален
    move_sigma_score_1h: float = 0.0
    move_sigma_score_24h: float = 0.0

    # Absorption / stealth accumulation метрики
    # volume_to_range_ratio: "много объёма, мало движения" (объём / ATR или объём / |ret|)
    volume_to_range_ratio: float = 0.0

    # price_impact: сколько % движения на единицу объёма (обычно нормируется на 1M USDT)
    price_impact: float = 0.0

    # compression: сжатие волатильности перед импульсом (например atr_15m / atr_1h)
    compression: float = 0.0


@dataclass
class DeltaFeatures:
    """
    Тейкеры и дельта по потокам сделок.
    """

    symbol: str

    # taker volumes за окна (quote)
    taker_buy_volume_1m: float = 0.0
    taker_sell_volume_1m: float = 0.0
    taker_buy_volume_5m: float = 0.0
    taker_sell_volume_5m: float = 0.0
    taker_buy_volume_30m: float = 0.0
    taker_sell_volume_30m: float = 0.0
    taker_buy_volume_60m: float = 0.0
    taker_sell_volume_60m: float = 0.0

    # ? = buy - sell
    delta_1m: float = 0.0
    delta_5m: float = 0.0
    delta_30m: float = 0.0
    delta_60m: float = 0.0

    cumulative_delta_60m: float = 0.0

    # whales
    whale_trades_count_15m: int = 0
    whale_volume_15m: float = 0.0

    # buy/sell ratio
    buy_sell_ratio_5m: float = 1.0
    buy_sell_ratio_60m: float = 1.0

    # Дополнительно: доля продаж в 5m
    sell_share_5m: float = 0.5

    # CVD divergences
    cvd_slope_30m: float = 0.0
    cvd_slope_60m: float = 0.0

    # Флаги дивергенций price vs CVD (JSON-friendly)
    # Пример ключей: {"price_up_cvd_down": True, "price_down_cvd_up": False, "flat_price_cvd_down": True}
    divergence_flags: Dict[str, bool] = field(default_factory=dict)


@dataclass
class OrderBookFeatures:
    """
    Стакан перпа в ближней окрестности mid.
    """

    symbol: str

    spread_percent: float = 0.0

    bid_depth_near: float = 0.0
    ask_depth_near: float = 0.0
    depth_imbalance_near: float = 0.5  # доля bid

    has_bid_walls: bool = False
    bid_wall_size: float = 0.0
    has_ask_walls: bool = False
    ask_wall_size: float = 0.0

    # Wall persistence / spoofing proxies
    # Сколько секунд "держится" заметная стена (в рамках выбранного критерия в analytics/market_state)
    wall_persistence_bid_s: float = 0.0
    wall_persistence_ask_s: float = 0.0

    # "Стена исчезла и пошло движение" (событие/флаг)
    wall_pull_event: bool = False
    wall_pull_side: Optional[str] = None  # "bid" / "ask" / None

    # ------------------------------------------------------------
    # Orderbook velocity surrogate
    # "Refill rate" — как быстро возвращается bid-depth после ударов
    # (единицы определим позже; здесь просто float-контракт)
    # ------------------------------------------------------------
    depth_refill_rate: float = 0.0


@dataclass
class FuturesFeatures:
    """
    Фичи по перпам: OI, funding, basis, ликвидации.

    IMPORTANT (Блок C):
      - добавлены buy/sell ratio как отдельные поля (best-effort, могут быть 0.0)
      - long_short_ratio остаётся как агрегатный коэффициент
    """

    symbol: str

    open_interest: float = 0.0
    open_interest_change_5m: float = 0.0
    open_interest_change_15m: float = 0.0
    open_interest_change_60m: float = 0.0

    # Насколько текущий OI выбивается от своей истории
    open_interest_zscore: float = 0.0

    funding_rate: float = 0.0
    funding_extreme_score: float = 0.0

    # Funding regime shift
    funding_change_30m: float = 0.0
    funding_turn_flag: bool = False

    basis_percent: float = 0.0
    basis_change_15m: float = 0.0

    # ------------------------------------------------------------
    # NEW: Bybit Long/Short (account) ratios
    # buy_ratio  ~ long ratio (в терминах Bybit endpoint)
    # sell_ratio ~ short ratio (в терминах Bybit endpoint)
    #
    # Дефолты безопасные: 0.0 означает "нет данных/не обновили"
    # ------------------------------------------------------------
    buy_ratio: float = 0.0
    sell_ratio: float = 0.0

    # Агрегатный коэффициент (обычно buy/sell). Дефолт 1.0 — нейтрально.
    long_short_ratio: float = 1.0

    # Compatibility aliases (на случай разных названий в других местах кода)
    @property
    def long_ratio(self) -> float:
        return float(getattr(self, "buy_ratio", 0.0))

    @property
    def short_ratio(self) -> float:
        return float(getattr(self, "sell_ratio", 0.0))

    @property
    def buyRatio(self) -> float:
        return float(getattr(self, "buy_ratio", 0.0))

    @property
    def sellRatio(self) -> float:
        return float(getattr(self, "sell_ratio", 0.0))

    long_liquidation_volume_5m: float = 0.0
    short_liquidation_volume_5m: float = 0.0
    long_liquidation_volume_15m: float = 0.0
    short_liquidation_volume_15m: float = 0.0

    # ------------------------------------------------------------
    # NEW: liquidations 1m (USDT notional)
    # liq_long_1m_usdt  — объём ликвидаций лонгов (принудительные продажи)
    # liq_short_1m_usdt — объём ликвидаций шортов (принудительные покупки)
    # ------------------------------------------------------------
    liq_long_1m_usdt: float = 0.0
    liq_short_1m_usdt: float = 0.0

    # OI accumulation / "набор позы под ковром"
    # Отношение изменения OI к изменению цены (по окнам)
    oi_to_price_ratio_15m: float = 0.0
    oi_to_price_ratio_60m: float = 0.0

    # Сводная оценка "OI растёт при слабом движении цены"
    oi_accumulation_score: float = 0.0


@dataclass
class StatusFeatures:
    """
    Статус инструмента (по instruments-info).
    """

    symbol: str

    status_code: InstrumentStatusCode = InstrumentStatusCode.UNKNOWN
    is_trading: bool = True
    delist_soon: bool = False
    reduce_only_mode: bool = False
    max_leverage: Optional[float] = None

    has_recent_delist_announcement: bool = False
    has_recent_leverage_change_announcement: bool = False


@dataclass
class ContextFeatures:
    """
    Макроконтекст по инструменту:
      - HTF-тренд,
      - режим рынка,
      - BTC/ETH фон,
      - качество ликвидности / capacity,
      - дивергенции относительно BTC (для классификации, не как жесткий фильтр).
    """

    symbol: str
    ts: datetime  # момент расчёта контекста

    # HTF returns и тренд
    htf_ret_4h: float = 0.0
    htf_ret_24h: float = 0.0
    htf_trend: HTFTrend = HTFTrend.RANGE

    # Режим рынка (локальный по символу, существующая логика)
    market_regime: MarketRegime = MarketRegime.NORMAL

    # Market volatility regime (обычно по BTC)
    market_volatility_regime: VolatilityRegime = VolatilityRegime.NORMAL

    # Контекст BTC/ETH (в %)
    btc_ret_5m: float = 0.0
    btc_ret_1h: float = 0.0
    btc_ret_4h: float = 0.0
    eth_ret_1h: float = 0.0
    eth_ret_4h: float = 0.0

    # Divergence / correlation относительно BTC
    alt_btc_divergence_1h: float = 0.0  # ret_symbol_1h - ret_btc_1h
    correlation_short_window: float = 0.0  # скользящая корреляция returns (symbol vs BTC)

    # Ликвидность / capacity
    liquidity_tier: LiquidityTier = LiquidityTier.MID
    spread_risk: SpreadRisk = SpreadRisk.NORMAL
    capacity_usdt: float = 0.0  # комфортный оценочный размер входа


# ============================================================
#  Score decomposition
# ============================================================


@dataclass
class ScoreComponents:
    """
    Разложение итогового score на слои:
      - total_score: итоговый скор по сценарию
      - trend_score: HTF / price / вола
      - orderflow_score: дельта, buy/sell, whales
      - oi_score: OI, funding, basis
      - liq_score: стакан + ликвидации

    Важно:
    - Имеет поля с суффиксом _score (как в analytics.py)
    - Есть property-алиасы trend/orderflow/oi/liq для удобства и обратной совместимости.
    """

    symbol: str = ""
    ts: Optional[datetime] = None
    scenario: Optional[ScenarioType] = None

    # Итоговый скор по сценарию
    total_score: float = 0.0

    # Компоненты
    trend_score: float = 0.0
    orderflow_score: float = 0.0
    oi_score: float = 0.0
    liq_score: float = 0.0

    @property
    def trend(self) -> float:
        return self.trend_score

    @property
    def orderflow(self) -> float:
        return self.orderflow_score

    @property
    def oi(self) -> float:
        return self.oi_score

    @property
    def liq(self) -> float:
        return self.liq_score


@dataclass
class ScenarioScores:
    """
    Все скоринги по сценариям для конкретного символа в момент времени.
    """

    symbol: str
    ts: datetime

    pump_start_score: float = 0.0
    pump_overheat_score: float = 0.0
    silent_accumulation_score: float = 0.0
    silent_distribution_score: float = 0.0
    dump_start_score: float = 0.0
    dump_overheat_score: float = 0.0
    short_trend_score: float = 0.0
    short_squeeze_risk_score: float = 0.0
    liquidation_slam_short_score: float = 0.0

    pump_start_components: ScoreComponents = field(default_factory=ScoreComponents)
    pump_overheat_components: ScoreComponents = field(default_factory=ScoreComponents)
    silent_accumulation_components: ScoreComponents = field(default_factory=ScoreComponents)
    silent_distribution_components: ScoreComponents = field(default_factory=ScoreComponents)
    dump_start_components: ScoreComponents = field(default_factory=ScoreComponents)
    dump_overheat_components: ScoreComponents = field(default_factory=ScoreComponents)
    short_trend_components: ScoreComponents = field(default_factory=ScoreComponents)
    short_squeeze_risk_components: ScoreComponents = field(default_factory=ScoreComponents)
    liquidation_slam_short_components: ScoreComponents = field(default_factory=ScoreComponents)

    # --- Backward-compatible aliases (old naming without "_score") ---
    @property
    def pump_start(self) -> float:
        return float(getattr(self, "pump_start_score", 0.0))

    @property
    def pump_overheat(self) -> float:
        return float(getattr(self, "pump_overheat_score", 0.0))

    @property
    def silent_accumulation(self) -> float:
        return float(getattr(self, "silent_accumulation_score", 0.0))

    @property
    def silent_distribution(self) -> float:
        return float(getattr(self, "silent_distribution_score", 0.0))

    @property
    def dump_start(self) -> float:
        return float(getattr(self, "dump_start_score", 0.0))

    @property
    def dump_overheat(self) -> float:
        return float(getattr(self, "dump_overheat_score", 0.0))

    @property
    def short_trend(self) -> float:
        return float(getattr(self, "short_trend_score", 0.0))

    @property
    def short_squeeze_risk(self) -> float:
        return float(getattr(self, "short_squeeze_risk_score", 0.0))

    @property
    def liquidation_slam_short(self) -> float:
        return float(getattr(self, "liquidation_slam_short_score", 0.0))


# ============================================================
#  Global features bundle
# ============================================================


@dataclass
class FeatureSet:
    """
    Полный набор фич по инструменту на момент времени ts.
    """

    symbol: str
    ts: datetime

    price_volume: PriceVolumeFeatures
    volatility: VolatilityFeatures
    delta: DeltaFeatures
    orderbook: OrderBookFeatures
    futures: FuturesFeatures
    status: StatusFeatures

    # HTF-тренд / BTC/ETH / режим / liquidity
    context: Optional[ContextFeatures] = None

    # Fundamentals snapshot (CMC / fallbacks). Wired in analytics.py builder.
    fundamentals: Optional["FundamentalsSnapshot"] = None


# ============================================================
#  Signal model
# ============================================================


@dataclass
class Signal:
    """
    Итоговый сигнал, который уходит в outputs (console/file/Telegram).
    """

    symbol: str
    ts: datetime
    scenario: ScenarioType
    score: float
    message: str

    # Детали в машинно-читаемом формате
    details: Dict[str, Any]

    # UX-атрибуты
    style: SignalStyle = SignalStyle.SCALP
    stage: SignalStage = SignalStage.MATURE
    ttl_minutes: int = 15

    # Контекст (для удобства на стороне потребителя)
    htf_trend: HTFTrend = HTFTrend.RANGE
    market_regime: MarketRegime = MarketRegime.NORMAL
    liquidity_tier: LiquidityTier = LiquidityTier.MID
    spread_risk: SpreadRisk = SpreadRisk.NORMAL
    capacity_usdt: float = 0.0

    # Разложение score по слоям (для выбранного сценария, плоско)
    score_trend: float = 0.0
    score_orderflow: float = 0.0
    score_oi: float = 0.0
    score_liq: float = 0.0

    # Полное разложение score объектом
    score_components: Optional[ScoreComponents] = None

    def short_label(self) -> str:
        """
        Короткий идентификатор сигнала для логов/заголовка в Telegram.
        Пример: "ALCHUSDT – pump_start (LONG)".
        """
        scen = self.scenario

        if scen in (ScenarioType.PUMP_START, ScenarioType.SILENT_ACCUMULATION):
            direction = "LONG"
        elif scen in (
            ScenarioType.PUMP_OVERHEAT,
            ScenarioType.SILENT_DISTRIBUTION,
            ScenarioType.DUMP_START,
            ScenarioType.DUMP_OVERHEAT,
            ScenarioType.SHORT_TREND,
            ScenarioType.LIQUIDATION_SLAM_SHORT,
        ):
            direction = "SHORT"
        else:
            # short_squeeze_risk – скорее риск-сигнал
            direction = "RISK"

        return f"{self.symbol} – {self.scenario.value} ({direction})"