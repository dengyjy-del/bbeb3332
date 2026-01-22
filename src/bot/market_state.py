# src/bot/market_state.py
from __future__ import annotations

import logging
import math
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Deque, Dict, List, Optional, Set, Tuple

from .bybit_api import BybitAPI
from .config import Settings

logger = logging.getLogger(__name__)


# ==========================
#  Internal helper models
# ==========================


@dataclass(frozen=True)
class WsTrade:
    """
    Минимальная структура трейда из WebSocket publicTrade.
    """

    symbol: str
    side: str  # "Buy" / "Sell"
    price: float
    size: float
    quote_value: float
    ts: datetime


@dataclass(frozen=True)
class LiquidationEvent:
    """
    Ликвидация из allLiquidation потока.
    S: "Buy" / "Sell" (как в Bybit stream).
    """

    symbol: str
    side: str  # "Buy" / "Sell"
    price: float
    size: float
    quote_value: float
    ts: datetime


@dataclass(frozen=True)
class OrderbookSide:
    """
    Упрощённое представление стакана для одной стороны.
    levels: список (price, size, quote_value), отсортированный по цене:
      - bids: по убыванию
      - asks: по возрастанию
    """

    levels: Tuple[Tuple[float, float, float], ...]  # (price, size, quote_value)


@dataclass(frozen=True)
class OrderbookSnapshot:
    """
    Локальный снимок стакана.
    """

    symbol: str
    bids: OrderbookSide
    asks: OrderbookSide
    ts: datetime
    depth: int


@dataclass(frozen=True)
class TickerSnapshot:
    """
    Данные из REST get_tickers() (24h статистика + best bid/ask).
    """

    symbol: str
    category: str  # "spot", "linear", ...
    ts_exchange: datetime
    last_price: float
    volume_24h: float
    turnover_24h: float
    open_interest: Optional[float] = None
    funding_rate: Optional[float] = None
    basis: Optional[float] = None
    basis_rate: Optional[float] = None
    bid_price: Optional[float] = None
    bid_size: Optional[float] = None
    ask_price: Optional[float] = None
    ask_size: Optional[float] = None


@dataclass(frozen=True)
class WallStateSnapshot:
    """
    Снимок состояния "стен" для аналитики (wall_persistence / wall_pull_event).
    Все поля JSON-friendly.
    """

    symbol: str
    ts: datetime

    bid_wall_size: float = 0.0
    ask_wall_size: float = 0.0
    bid_persistence_s: float = 0.0
    ask_persistence_s: float = 0.0

    pull_event: bool = False
    pull_side: Optional[str] = None  # "bid" | "ask" | None


@dataclass
class _WallState:
    """
    Внутреннее состояние для wall persistence.
    """

    bid_wall_size: float = 0.0
    ask_wall_size: float = 0.0
    bid_since: Optional[datetime] = None
    ask_since: Optional[datetime] = None

    last_pull_event_ts: Optional[datetime] = None
    last_pull_side: Optional[str] = None
    last_event_emitted_ts: Optional[datetime] = None  # для cooldown


@dataclass
class _RefillState:
    """
    Внутреннее состояние для расчёта depth_refill_rate.
    """

    prev_bid_depth_near: float = 0.0
    last_hit_mono: Optional[float] = None  # time.monotonic() when "hit" detected

    # rolling sums over refill_window_seconds
    eaten_events: Deque[Tuple[float, float]] = None  # (mono_ts, eaten_usdt)
    refilled_events: Deque[Tuple[float, float]] = None  # (mono_ts, refilled_usdt)

    def __post_init__(self) -> None:
        if self.eaten_events is None:
            self.eaten_events = deque()
        if self.refilled_events is None:
            self.refilled_events = deque()


@dataclass
class _LsRatioCache:
    """
    Кэш account buy/sell ratio (long/short) по символу.
    """

    buy_ratio: Optional[float] = None
    sell_ratio: Optional[float] = None
    long_short_ratio: Optional[float] = None

    ts_mono: float = 0.0  # last success fetch monotonic timestamp
    next_retry_mono: float = 0.0  # throttle failures / schedule next fetch
    period: Optional[str] = None
    last_error: Optional[str] = None


# ==========================
#  MarketState
# ==========================


class MarketState:
    """
    Сбор и хранение *сырых* данных рынка (без бизнес-логики).

    Добавлено:
      - Long/Short (account buy/sell ratio) cache + TTL обновление (best effort)
      - apply_universe(new_symbols) для hot reload списка тикеров без рестарта (subscribe only for NEW symbols)

    Ключевые правки по устойчивости (WS watchdog + REST):
      1) update_from_rest(): НЕ держим глобальный lock во время сетевых REST вызовов,
         чтобы WS callbacks не "замирали" из-за долгого REST.
      2) WS health: критерий "WS жив" — по последнему ЛЮБОМУ WS сообщению (last_any_seen),
         а "молчащие подписки" (max-age) — это диагностика/лог, НЕ триггер ресета.
      3) WS subscriptions: поддержка whitelist/blacklist и лимитов по кол-ву символов
         (max_trades_symbols / max_orderbook_symbols / max_liquidations_symbols) — через конфиг,
         с безопасными getattr() для обратной совместимости.
    """

    def __init__(self, settings: Settings, api: BybitAPI) -> None:
        self._settings = settings
        self._api = api

        self._history_window_sec = int(settings.general.history_window_minutes * 60)

        # thread-safety: WS callbacks + main loop
        self._lock = threading.RLock()

        # Universe (primary scan symbols) – используется для REST и для hot reload
        base_symbols = [str(s).strip() for s in (settings.symbols or []) if str(s).strip()]
        base_symbols = self._apply_symbol_filters(base_symbols)
        self._universe_symbols: List[str] = list(base_symbols)
        self._universe_symbols_set: Set[str] = set(self._universe_symbols)

        # --- WebSocket data ---
        self._trades: Dict[str, Deque[WsTrade]] = defaultdict(deque)
        self._liquidations: Dict[str, Deque[LiquidationEvent]] = defaultdict(deque)
        self._orderbooks: Dict[str, OrderbookSnapshot] = {}

        # --- REST data ---
        self._tickers: Dict[str, Dict[str, TickerSnapshot]] = defaultdict(dict)
        self._instruments_info: Dict[str, Dict[str, dict]] = defaultdict(dict)

        # Histories (for z-scores / changes)
        self._oi_history: Dict[str, Deque[Tuple[datetime, float]]] = defaultdict(deque)
        self._funding_history: Dict[str, Deque[Tuple[datetime, float]]] = defaultdict(deque)
        self._basis_history: Dict[str, Deque[Tuple[datetime, float]]] = defaultdict(deque)  # basis_percent

        # минутные close по trades (для BTC regime / corr / volatility)
        self._minute_closes: Dict[str, Deque[Tuple[datetime, float]]] = defaultdict(deque)
        self._minute_bucket_dt: Dict[str, datetime] = {}
        self._minute_bucket_close: Dict[str, float] = {}

        # wall persistence state (по orderbook snapshot-ам)
        self._wall_state: Dict[str, _WallState] = defaultdict(_WallState)

        # refill rate state (по bid_depth_near)
        self._refill_state: Dict[str, _RefillState] = defaultdict(_RefillState)

        # POC rolling buffer + bin volumes
        self._primary_symbols_set = set(self._universe_symbols)
        self._poc_trades: Dict[str, Deque[Tuple[datetime, float, int, float]]] = defaultdict(deque)
        self._poc_bin_vol: Dict[str, Dict[int, float]] = defaultdict(dict)

        # Diagnostics
        self._ws_counters: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self._ws_last_seen: Dict[str, Dict[str, datetime]] = defaultdict(dict)

        # NEW: global WS liveness marker (последнее ЛЮБОЕ WS событие)
        self._ws_last_any_seen: Optional[datetime] = None

        # last REST update timestamps
        self._last_tickers_update: float = 0.0
        self._last_instruments_update: float = 0.0

        # update intervals
        self._tickers_update_interval = max(1.0, float(settings.general.poll_interval_seconds))
        self._instruments_update_interval = 300.0  # 5 minutes

        # -------- spot availability cache --------
        self._spot_available: Dict[str, bool] = {}  # symbol -> bool
        self._spot_unavailable_reason: Dict[str, str] = {}  # symbol -> reason text
        self._spot_next_probe_mono: Dict[str, float] = {}  # symbol -> time.monotonic() timestamp
        self._spot_last_probe_mono: Dict[str, float] = {}  # symbol -> time.monotonic()
        self._log_last_mono: Dict[str, float] = {}

        # Global switch: allow disabling spot probing entirely (optional, backward-compatible).
        self._spot_probe_enabled: bool = bool(getattr(getattr(settings, "general", None), "spot_probe_enabled", True))

        # how often we re-probe spot for "unavailable" symbols (default: 24h)
        self._spot_unavailable_ttl_sec: float = float(
            getattr(getattr(settings, "general", None), "spot_unavailable_ttl_seconds", 86400.0)
        )
        self._spot_unavailable_ttl_sec = max(3600.0, self._spot_unavailable_ttl_sec)  # min 1h

        # optional: retry interval after transient spot errors (not "unsupported")
        self._spot_error_retry_interval_sec: float = float(
            getattr(getattr(settings, "general", None), "spot_error_retry_interval_seconds", 60.0)
        )
        self._spot_error_retry_interval_sec = max(10.0, self._spot_error_retry_interval_sec)

        # log throttle for repeated spot warnings
        self._spot_log_throttle_sec: float = float(
            getattr(getattr(settings, "general", None), "spot_unavailable_log_throttle_seconds", 300.0)
        )
        self._spot_log_throttle_sec = max(30.0, self._spot_log_throttle_sec)

        # --- microstructure config values ---
        self._liq_window_sec: int = int(getattr(getattr(settings, "liquidations", None), "liq_window_seconds", 60))
        self._liq_window_sec = max(10, self._liq_window_sec)
        self._liq_min_event_usdt: float = float(
            getattr(getattr(settings, "liquidations", None), "liq_min_event_usdt", 0.0)
        )
        self._liq_min_event_usdt = max(0.0, self._liq_min_event_usdt)

        self._refill_window_sec: int = int(
            getattr(getattr(settings, "orderbook_velocity", None), "refill_window_seconds", 60)
        )
        self._refill_window_sec = max(10, self._refill_window_sec)
        self._refill_hit_threshold_usdt: float = float(
            getattr(getattr(settings, "orderbook_velocity", None), "refill_hit_threshold_usdt", 2000.0)
        )
        self._refill_hit_threshold_usdt = max(0.0, self._refill_hit_threshold_usdt)
        self._refill_max_lag_ms: int = int(
            getattr(getattr(settings, "orderbook_velocity", None), "refill_max_lag_ms", 500)
        )
        self._refill_max_lag_ms = max(0, self._refill_max_lag_ms)

        self._poc_window_sec: int = int(getattr(getattr(settings, "poc", None), "poc_window_seconds", 300))
        self._poc_window_sec = max(30, self._poc_window_sec)
        self._poc_price_bin_bps: int = int(getattr(getattr(settings, "poc", None), "poc_price_bin_bps", 15))
        self._poc_price_bin_bps = max(1, self._poc_price_bin_bps)
        self._poc_min_trades: int = int(getattr(getattr(settings, "poc", None), "poc_min_trades", 50))
        self._poc_min_trades = max(0, self._poc_min_trades)
        self._trade_buffer_maxlen: int = int(getattr(getattr(settings, "poc", None), "trade_buffer_maxlen", 20000))
        self._trade_buffer_maxlen = max(1000, self._trade_buffer_maxlen)

        # Depth "near" band percent: используем тот же band, что и в orderbook_walls
        self._near_band_percent: float = float(getattr(self._settings.context.orderbook_walls, "near_band_percent", 0.5))
        self._near_band_percent = max(0.05, self._near_band_percent)

        # reference symbols
        self._reference_primary: str = str(getattr(settings.context.market_reference, "reference_symbol", "BTCUSDT")).strip()
        self._reference_secondary: Optional[str] = None
        include_secondary = bool(getattr(settings.context.market_reference, "include_secondary", True))
        sec = getattr(settings.context.market_reference, "secondary_symbol", None)
        if include_secondary and sec:
            self._reference_secondary = str(sec).strip() or None

        # ------------------------------------------------------------
        # WS health watchdog settings
        # ------------------------------------------------------------
        bybit_cfg = getattr(self._settings, "bybit", None)
        self._ws_stale_seconds: float = float(getattr(bybit_cfg, "ws_stale_seconds", 90.0))
        self._ws_stale_seconds = max(10.0, self._ws_stale_seconds)

        self._ws_restart_cooldown_seconds: float = float(getattr(bybit_cfg, "ws_restart_cooldown_seconds", 180.0))
        self._ws_restart_cooldown_seconds = max(10.0, self._ws_restart_cooldown_seconds)

        self._ws_startup_grace_seconds: float = float(getattr(bybit_cfg, "ws_startup_grace_seconds", 45.0))
        self._ws_startup_grace_seconds = max(5.0, self._ws_startup_grace_seconds)

        self._ws_watchdog_min_tick_seconds: float = float(getattr(bybit_cfg, "ws_watchdog_min_tick_seconds", 5.0))
        self._ws_watchdog_min_tick_seconds = max(1.0, self._ws_watchdog_min_tick_seconds)

        # NEW: diagnostic-only warning throttle for "silent subscriptions"
        self._ws_silent_warn_throttle_seconds: float = float(getattr(bybit_cfg, "ws_silent_warn_throttle_seconds", 60.0))
        self._ws_silent_warn_throttle_seconds = max(5.0, self._ws_silent_warn_throttle_seconds)
        self._ws_last_silent_warn_mono: float = 0.0

        # Runtime state
        self._ws_started_mono: float = time.monotonic()
        self._ws_last_restart_mono: float = 0.0
        self._ws_last_watchdog_tick_mono: float = 0.0

        self._ws_restart_requested: bool = False
        self._ws_restart_reason: Optional[str] = None
        self._ws_restart_requests_total: int = 0

        # for diagnostics
        self._ws_primary_symbols: List[str] = list(self._universe_symbols)
        self._ws_trade_symbols: List[str] = []
        self._ws_liq_symbols: List[str] = []

        # ------------------------------------------------------------
        # NEW: Long/Short (account buy/sell ratio) cache settings
        # ------------------------------------------------------------
        ls_cfg = (
            getattr(self._settings, "long_short_ratio", None)
            or getattr(getattr(self._settings, "bybit", None), "long_short_ratio", None)
            or getattr(self._settings, "ls_ratio", None)
        )
        self._ls_enabled: bool = bool(getattr(ls_cfg, "enabled", True)) if ls_cfg is not None else True

        self._ls_period: str = str(getattr(ls_cfg, "period", "5min")) if ls_cfg is not None else "5min"

        self._ls_ttl_seconds: float = float(
            getattr(ls_cfg, "ttl_seconds", getattr(ls_cfg, "cache_ttl_seconds", 60.0)) if ls_cfg is not None else 60.0
        )
        self._ls_ttl_seconds = max(5.0, self._ls_ttl_seconds)

        self._ls_fail_retry_seconds: float = float(
            getattr(
                ls_cfg,
                "fail_retry_seconds",
                getattr(ls_cfg, "error_retry_seconds", min(30.0, self._ls_ttl_seconds / 2.0)),
            )
            if ls_cfg is not None
            else min(30.0, self._ls_ttl_seconds / 2.0)
        )
        self._ls_fail_retry_seconds = max(2.0, self._ls_fail_retry_seconds)

        self._ls_max_updates_per_tick: int = int(
            getattr(ls_cfg, "max_symbols_per_tick", getattr(ls_cfg, "max_updates_per_tick", 3)) if ls_cfg is not None else 3
        )
        self._ls_max_updates_per_tick = max(0, self._ls_max_updates_per_tick)

        self._ls_cache: Dict[str, _LsRatioCache] = {}
        self._ls_rr_queue: Deque[str] = deque()
        self._ls_rr_set: Set[str] = set()
        self._ls_last_tick_mono: float = 0.0
        self._ls_min_tick_interval_seconds: float = float(getattr(ls_cfg, "min_tick_interval_seconds", 0.5)) if ls_cfg is not None else 0.5
        self._ls_min_tick_interval_seconds = max(0.0, self._ls_min_tick_interval_seconds)

        for s in self._universe_symbols:
            self._ls_rr_queue.append(s)
            self._ls_rr_set.add(s)

        # If probing disabled: mark all spot unavailable immediately to ensure perp-only.
        if not self._spot_probe_enabled:
            for sym in self._universe_symbols:
                self._spot_available[sym] = False
                self._spot_unavailable_reason[sym] = "spot_probe_disabled"
                self._spot_next_probe_mono[sym] = time.monotonic() + self._spot_unavailable_ttl_sec

        self._start_websocket_subscriptions()

    # ============================================================
    #  Public methods for main loop
    # ============================================================

    def update_from_rest(self) -> None:
        """
        IMPORTANT: сетевые REST вызовы выполняем БЕЗ глобального self._lock,
        чтобы WS callbacks не блокировались (и не происходил искусственный "stale WS").
        """
        now = time.time()

        do_tickers = (now - self._last_tickers_update) >= self._tickers_update_interval
        do_instruments = (now - self._last_instruments_update) >= self._instruments_update_interval

        if do_tickers:
            try:
                self._refresh_tickers()
            finally:
                self._last_tickers_update = now

        if do_instruments:
            try:
                self._refresh_instruments_info()
            finally:
                self._last_instruments_update = now

        # NEW: best-effort long/short ratios refresh (bounded per tick)
        try:
            self._refresh_long_short_ratios_best_effort()
        except Exception as e:  # noqa: BLE001
            logger.debug("Long/Short ratios refresh tick failed (ignored): %s", e)

        with self._lock:
            self._prune_histories_locked()

    # ============================================================
    #  Hot reload universe (Block F - step 4 add-on)
    # ============================================================

    def apply_universe(self, new_symbols: List[str]) -> None:
        """
        Hot reload списка тикеров без рестарта.

        Политика:
          - новые символы: добавляем во внутренний universe + подписываемся на WS (best effort, только add)
          - удалённые символы: убираем из universe (WS unsubscribe не делаем, чтобы не ломать потоки)
        """
        raw = [str(s).strip() for s in (new_symbols or []) if str(s).strip()]
        raw = self._apply_symbol_filters(raw)

        with self._lock:
            old = list(self._universe_symbols)
            old_set = set(old)

        new_set = set(raw)
        added = [s for s in raw if s not in old_set]
        removed = [s for s in old if s not in new_set]

        with self._lock:
            self._universe_symbols = list(raw)
            self._universe_symbols_set = set(raw)
            self._primary_symbols_set = set(raw)

            # Spot probe defaults for new symbols
            if not self._spot_probe_enabled:
                for sym in added:
                    self._spot_available[sym] = False
                    self._spot_unavailable_reason[sym] = "spot_probe_disabled"
                    self._spot_next_probe_mono[sym] = time.monotonic() + self._spot_unavailable_ttl_sec

            # Ensure internal per-symbol containers exist for new symbols (optional but helps avoid key churn)
            for sym in added:
                _ = self._trades[sym]
                _ = self._liquidations[sym]
                _ = self._oi_history[sym]
                _ = self._funding_history[sym]
                _ = self._basis_history[sym]
                _ = self._minute_closes[sym]
                _ = self._wall_state[sym]
                _ = self._refill_state[sym]
                _ = self._poc_trades[sym]
                _ = self._poc_bin_vol[sym]
                _ = self._ws_counters[sym]
                _ = self._ws_last_seen[sym]

            # Update LS RR queue membership
            for sym in added:
                if sym not in self._ls_rr_set:
                    self._ls_rr_queue.append(sym)
                    self._ls_rr_set.add(sym)

            if removed:
                for sym in removed:
                    self._ls_rr_set.discard(sym)
                self._ls_rr_queue = deque([s for s in self._ls_rr_queue if s in self._ls_rr_set])

        # WS subscribe for newly added symbols (respect caps; subscribe-only)
        self._subscribe_universe_delta(added_symbols=added)

        if added or removed:
            logger.info("Universe updated: total=%s added=%s removed=%s", len(raw), len(added), len(removed))
            if added:
                logger.info("Universe added symbols: %s", added[:50])
            if removed:
                logger.info("Universe removed symbols: %s", removed[:50])

    def _subscribe_universe_delta(self, *, added_symbols: List[str]) -> None:
        """
        Subscribe WS for newly added symbols only (no unsubscribe).
        Respects the same capping/filtering logic as initial subscriptions.
        """
        if not added_symbols:
            return

        added_set = set(added_symbols)

        with self._lock:
            primary_symbols = list(self._universe_symbols)

        desired_trade, desired_ob, desired_liq = self._build_ws_universes(primary_symbols)

        # Only subscribe symbols that are (a) desired by caps, and (b) newly added, and (c) not already subscribed.
        with self._lock:
            cur_trade = set(self._ws_trade_symbols or [])
            cur_ob = set(self._ws_primary_symbols or [])
            cur_liq = set(self._ws_liq_symbols or [])

        to_trade = [s for s in desired_trade if s in added_set and s not in cur_trade]
        to_ob = [s for s in desired_ob if s in added_set and s not in cur_ob]
        to_liq = [s for s in desired_liq if s in added_set and s not in cur_liq]

        # Update diagnostic lists to the newly desired universes (so metrics show the actual intended universe)
        with self._lock:
            self._ws_trade_symbols = list(desired_trade)
            self._ws_primary_symbols = list(desired_ob)
            self._ws_liq_symbols = list(desired_liq)

        depth = int(getattr(self._settings.bybit, "orderbook_depth", 50))

        for symbol in to_trade:
            try:
                self._api.subscribe_trades(
                    category=self._settings.bybit.category_perp,
                    symbol=symbol,
                    callback=self._on_trade_message,
                )
            except Exception as e:  # noqa: BLE001
                logger.exception("apply_universe: failed to subscribe trades for %s: %s", symbol, e)

        for symbol in to_ob:
            try:
                self._api.subscribe_orderbook(
                    category=self._settings.bybit.category_perp,
                    symbol=symbol,
                    depth=depth,
                    callback=self._on_orderbook_message,
                )
            except Exception as e:  # noqa: BLE001
                logger.exception("apply_universe: failed to subscribe orderbook for %s: %s", symbol, e)

        for symbol in to_liq:
            try:
                self._api.subscribe_all_liquidations(
                    symbol=symbol,
                    callback=self._on_liquidation_message,
                )
            except Exception as e:  # noqa: BLE001
                logger.exception("apply_universe: failed to subscribe allLiquidation for %s: %s", symbol, e)

    # ---- WS watchdog API (called by main loop) ----

    def ws_health_tick(self, *, now: Optional[datetime] = None) -> bool:
        """
        Возвращает True, если MarketState запросил WS reset.

        Политика:
          - reset триггерится ТОЛЬКО если "нет ни одного WS сообщения" слишком долго (last_any_seen stale).
          - если есть свежие WS сообщения, но некоторые подписки молчат — это только диагностика/лог (без reset).
        """
        now_dt = now or datetime.now(timezone.utc)
        now_m = time.monotonic()

        if (now_m - self._ws_last_watchdog_tick_mono) < self._ws_watchdog_min_tick_seconds:
            return False
        self._ws_last_watchdog_tick_mono = now_m

        if (now_m - self._ws_started_mono) < self._ws_startup_grace_seconds:
            return False

        if self._ws_restart_requested:
            return False

        if self._ws_last_restart_mono > 0.0 and (now_m - self._ws_last_restart_mono) < self._ws_restart_cooldown_seconds:
            return False

        stale_reason = self._detect_ws_stale_reason(now_dt=now_dt, now_m=now_m)
        if not stale_reason:
            return False

        with self._lock:
            if self._ws_restart_requested:
                return False
            self._ws_restart_requested = True
            self._ws_restart_reason = stale_reason
            self._ws_restart_requests_total += 1

        logger.warning("WS health: stale detected -> requesting WS reset. reason=%s", stale_reason)
        return True

    # --- compatibility helpers (main.py tries multiple names) ---

    def pop_ws_restart_request(self) -> Optional[str]:
        with self._lock:
            if not self._ws_restart_requested:
                return None
            reason = self._ws_restart_reason or "stale_ws"
            self._ws_restart_requested = False
            self._ws_restart_reason = None
            return reason

    def pop_ws_reset_request(self) -> Optional[str]:
        return self.pop_ws_restart_request()

    def on_ws_restarted(self, *args, **kwargs) -> None:
        now_m = time.monotonic()
        with self._lock:
            self._ws_started_mono = now_m
            self._ws_last_restart_mono = now_m
            self._ws_last_any_seen = None
        logger.info("WS health: on_ws_restarted() acknowledged. watchdog grace=%ss", self._ws_startup_grace_seconds)

    def get_ws_stream_age_seconds(self, symbol: str, stream: str, *, now: Optional[datetime] = None) -> Optional[float]:
        sym = str(symbol).strip()
        now_dt = now or datetime.now(timezone.utc)
        with self._lock:
            dt = self._ws_last_seen.get(sym, {}).get(str(stream))
        if dt is None:
            return None
        try:
            return float((now_dt - dt).total_seconds())
        except Exception:
            return None

    def get_ws_any_last_seen(self) -> Optional[datetime]:
        with self._lock:
            return self._ws_last_any_seen

    def get_ws_any_age_seconds(self, *, now: Optional[datetime] = None) -> Optional[float]:
        now_dt = now or datetime.now(timezone.utc)
        with self._lock:
            dt = self._ws_last_any_seen
        if dt is None:
            return None
        try:
            return float((now_dt - dt).total_seconds())
        except Exception:
            return None

    def get_ws_health_metrics(self, *, now: Optional[datetime] = None) -> Dict[str, object]:
        """
        Метрики, которые удобно логировать/показывать в heartbeat.

        ws_any_age_s:
          возраст последнего ЛЮБОГО WS сообщения (критерий "WS жив")
        ws_max_stream_age_s:
          худший возраст среди ожидаемых streams (только диагностика)
        ws_min_stream_age_s:
          лучший возраст среди ожидаемых streams (только диагностика)
        """
        now_dt = now or datetime.now(timezone.utc)
        now_m = time.monotonic()

        with self._lock:
            any_age = None
            if self._ws_last_any_seen is not None:
                try:
                    any_age = float((now_dt - self._ws_last_any_seen).total_seconds())
                except Exception:
                    any_age = None

            primary = list(self._ws_primary_symbols)
            trade_syms = list(self._ws_trade_symbols) if self._ws_trade_symbols else sorted(
                set(primary + [s for s in self.get_reference_symbols() if s])
            )

            ages: List[float] = []
            silent: List[str] = []

            for sym in trade_syms:
                dt_tr = self._ws_last_seen.get(sym, {}).get("trades")
                if dt_tr is None:
                    silent.append(f"{sym}:trades:none")
                else:
                    try:
                        ages.append(float((now_dt - dt_tr).total_seconds()))
                    except Exception:
                        pass

            for sym in primary:
                dt_ob = self._ws_last_seen.get(sym, {}).get("orderbook")
                if dt_ob is None:
                    silent.append(f"{sym}:orderbook:none")
                else:
                    try:
                        ages.append(float((now_dt - dt_ob).total_seconds()))
                    except Exception:
                        pass

                dt_lq = self._ws_last_seen.get(sym, {}).get("liquidations")
                if dt_lq is None:
                    silent.append(f"{sym}:liquidations:none")
                else:
                    try:
                        ages.append(float((now_dt - dt_lq).total_seconds()))
                    except Exception:
                        pass

            ws_max = max(ages) if ages else None
            ws_min = min(ages) if ages else None

            return {
                "ws_any_age_s": any_age,
                "ws_max_stream_age_s": ws_max,
                "ws_min_stream_age_s": ws_min,
                "ws_silent_streams_sample": silent[:20],
                "ws_silent_streams_count": len(silent),
                "ws_seconds_since_start_or_restart": float(max(0.0, now_m - self._ws_started_mono)),
                "ws_seconds_since_last_restart": float(max(0.0, now_m - self._ws_last_restart_mono))
                if self._ws_last_restart_mono > 0
                else None,
            }

    def get_ws_watchdog_status(self) -> Dict[str, object]:
        now_m = time.monotonic()
        with self._lock:
            return {
                "ws_stale_seconds": float(self._ws_stale_seconds),
                "ws_restart_cooldown_seconds": float(self._ws_restart_cooldown_seconds),
                "ws_startup_grace_seconds": float(self._ws_startup_grace_seconds),
                "ws_restart_requested": bool(self._ws_restart_requested),
                "ws_restart_reason": self._ws_restart_reason,
                "ws_restart_requests_total": int(self._ws_restart_requests_total),
                "ws_seconds_since_start_or_restart": float(max(0.0, now_m - self._ws_started_mono)),
                "ws_seconds_since_last_restart": float(max(0.0, now_m - self._ws_last_restart_mono))
                if self._ws_last_restart_mono > 0
                else None,
            }

    def _detect_ws_stale_reason(self, *, now_dt: datetime, now_m: float) -> Optional[str]:
        stale_sec = float(self._ws_stale_seconds)

        # 0) Primary liveness: last ANY WS message
        with self._lock:
            newest = self._ws_last_any_seen
            if newest is None:
                for _sym, m in self._ws_last_seen.items():
                    for _k, dt in (m or {}).items():
                        if dt is None:
                            continue
                        if newest is None or dt > newest:
                            newest = dt

        if newest is None:
            return f"ws:any_no_messages stale>={stale_sec:.0f}s"

        try:
            any_age = float((now_dt - newest).total_seconds())
        except Exception:
            any_age = float("inf")

        if any_age >= stale_sec:
            return f"ws:any_stale newest_age={any_age:.1f}s stale>={stale_sec:.0f}s"

        # 1) Diagnostic-only: какие stream'ы молчат (НЕ триггерим reset)
        self._maybe_warn_on_silent_streams(now_dt=now_dt, now_m=now_m)

        return None

    def _maybe_warn_on_silent_streams(self, *, now_dt: datetime, now_m: float) -> None:
        if (now_m - self._ws_last_silent_warn_mono) < self._ws_silent_warn_throttle_seconds:
            return

        with self._lock:
            primary = list(self._ws_primary_symbols)
            ref = [s for s in self.get_reference_symbols() if s]
            trade_symbols = sorted(set(primary + ref))
            self._ws_trade_symbols = trade_symbols

            silent: List[str] = []
            ages: List[Tuple[str, float]] = []

            for sym in trade_symbols:
                dt_tr = self._ws_last_seen.get(sym, {}).get("trades")
                if dt_tr is None:
                    silent.append(f"{sym}:trades:none")
                else:
                    try:
                        ages.append((f"{sym}:trades", float((now_dt - dt_tr).total_seconds())))
                    except Exception:
                        pass

            for sym in primary:
                dt_ob = self._ws_last_seen.get(sym, {}).get("orderbook")
                if dt_ob is None:
                    silent.append(f"{sym}:orderbook:none")
                else:
                    try:
                        ages.append((f"{sym}:orderbook", float((now_dt - dt_ob).total_seconds())))
                    except Exception:
                        pass

                dt_lq = self._ws_last_seen.get(sym, {}).get("liquidations")
                if dt_lq is None:
                    silent.append(f"{sym}:liquidations:none")
                else:
                    try:
                        ages.append((f"{sym}:liquidations", float((now_dt - dt_lq).total_seconds())))
                    except Exception:
                        pass

        ages_sorted = sorted(ages, key=lambda x: x[1], reverse=True)[:10]
        if silent or ages_sorted:
            self._ws_last_silent_warn_mono = now_m
            worst = ", ".join([f"{k}={v:.1f}s" for k, v in ages_sorted])
            silent_sample = ", ".join(silent[:10]) if silent else ""
            logger.info(
                "WS diag: silent/old streams (no reset). silent_count=%s silent_sample=%s worst_ages=%s",
                len(silent),
                silent_sample,
                worst,
            )

    # ============================================================
    #  Accessors (for analytics.py)
    # ============================================================

    def get_universe_symbols(self) -> List[str]:
        with self._lock:
            return list(self._universe_symbols)

    def get_reference_symbols(self) -> List[str]:
        out = [self._reference_primary]
        if self._reference_secondary:
            out.append(self._reference_secondary)
        return [s for s in out if s]

    def is_spot_available(self, symbol: str) -> bool:
        sym = str(symbol).strip()
        with self._lock:
            return bool(self._spot_available.get(sym, True))

    def get_spot_unavailable_reason(self, symbol: str) -> Optional[str]:
        sym = str(symbol).strip()
        with self._lock:
            return self._spot_unavailable_reason.get(sym)

    def get_long_short_ratios(self, symbol: str) -> Tuple[Optional[float], Optional[float], Optional[float]]:
        """
        Account buy/sell ratios (best effort, cached).
        Returns: (buy_ratio, sell_ratio, long_short_ratio)
        """
        sym = str(symbol).strip()
        with self._lock:
            st = self._ls_cache.get(sym)
            if st is None:
                return None, None, None
            return st.buy_ratio, st.sell_ratio, st.long_short_ratio

    def get_trades(self, symbol: str) -> List[WsTrade]:
        sym = str(symbol).strip()
        with self._lock:
            return list(self._trades.get(sym, []))

    def get_reference_trades(self, symbol: str) -> List[WsTrade]:
        return self.get_trades(symbol)

    def get_liquidations(self, symbol: str) -> List[LiquidationEvent]:
        sym = str(symbol).strip()
        with self._lock:
            return list(self._liquidations.get(sym, []))

    def get_liq_1m(self, symbol: str, *, now: Optional[datetime] = None) -> Tuple[float, float]:
        """
        Агрегат ликвидаций за окно liq_window_seconds (по умолчанию 60 сек).

        Возвращает:
          (liq_long_1m_usdt, liq_short_1m_usdt)

        Маппинг side (S):
          S == "Buy"  -> liquidated longs
          S == "Sell" -> liquidated shorts
        """
        sym = str(symbol).strip()
        now_dt = now or datetime.now(timezone.utc)
        cutoff = now_dt.timestamp() - float(self._liq_window_sec)

        liq_long = 0.0
        liq_short = 0.0

        with self._lock:
            dq = self._liquidations.get(sym)
            if not dq:
                return 0.0, 0.0

            for ev in dq:
                if ev.ts.timestamp() < cutoff:
                    continue
                qv = float(ev.quote_value or 0.0)
                if self._liq_min_event_usdt > 0.0 and qv < self._liq_min_event_usdt:
                    continue

                if str(ev.side) == "Buy":
                    liq_long += qv
                elif str(ev.side) == "Sell":
                    liq_short += qv

        return float(liq_long), float(liq_short)

    def get_orderbook(self, symbol: str) -> Optional[OrderbookSnapshot]:
        sym = str(symbol).strip()
        with self._lock:
            return self._orderbooks.get(sym)

    def get_depth_refill_rate(self, symbol: str) -> float:
        sym = str(symbol).strip()
        now_m = time.monotonic()
        with self._lock:
            st = self._refill_state.get(sym)
            if st is None:
                return 0.0
            self._prune_refill_events_locked(st, now_m)
            total_refilled = sum(v for _t, v in st.refilled_events)
        if self._refill_window_sec <= 0:
            return 0.0
        return float(total_refilled) / float(self._refill_window_sec)

    def get_poc(self, symbol: str, *, now: Optional[datetime] = None) -> Tuple[float, float, float, float, int]:
        sym = str(symbol).strip()
        now_dt = now or datetime.now(timezone.utc)
        with self._lock:
            dq = self._poc_trades.get(sym)
            if not dq:
                return 0.0, 0.0, 0.0, 0.0, 0

            self._prune_poc_locked(sym, now_dt)
            dq = self._poc_trades.get(sym)
            if not dq:
                return 0.0, 0.0, 0.0, 0.0, 0

            trades_n = len(dq)
            low = min(px for _ts, px, _bin, _qv in dq)
            high = max(px for _ts, px, _bin, _qv in dq)

            if trades_n < self._poc_min_trades:
                return 0.0, 0.0, float(high), float(low), int(trades_n)

            bins = self._poc_bin_vol.get(sym) or {}
            if not bins:
                return 0.0, 0.0, float(high), float(low), int(trades_n)

            poc_bin = max(bins.items(), key=lambda kv: float(kv[1]))[0]
            poc_price = _poc_bin_to_price(poc_bin, self._poc_price_bin_bps)

            loc = 0.0
            if high > low and poc_price > 0:
                loc = (poc_price - low) / (high - low)
                loc = max(0.0, min(1.0, float(loc)))

            return float(loc), float(poc_price), float(high), float(low), int(trades_n)

    def get_ticker(self, category: str, symbol: str) -> Optional[TickerSnapshot]:
        sym = str(symbol).strip()
        with self._lock:
            return self._tickers.get(category, {}).get(sym)

    def get_spot_ticker(self, symbol: str) -> Optional[TickerSnapshot]:
        return self.get_ticker(self._settings.bybit.category_spot, symbol)

    def get_perp_ticker(self, symbol: str) -> Optional[TickerSnapshot]:
        return self.get_ticker(self._settings.bybit.category_perp, symbol)

    def get_any_ticker(self, symbol: str, *, prefer_spot: bool = True) -> Optional[TickerSnapshot]:
        sym = str(symbol).strip()
        if prefer_spot and self.is_spot_available(sym):
            st = self.get_spot_ticker(sym)
            if st is not None:
                return st
        return self.get_perp_ticker(sym)

    def get_oi_history(self, symbol: str) -> List[Tuple[datetime, float]]:
        sym = str(symbol).strip()
        with self._lock:
            return list(self._oi_history.get(sym, []))

    def get_funding_history(self, symbol: str) -> List[Tuple[datetime, float]]:
        sym = str(symbol).strip()
        with self._lock:
            return list(self._funding_history.get(sym, []))

    def get_basis_history(self, symbol: str) -> List[Tuple[datetime, float]]:
        sym = str(symbol).strip()
        with self._lock:
            return list(self._basis_history.get(sym, []))

    def get_instrument_info(self, category: str, symbol: str) -> Optional[dict]:
        sym = str(symbol).strip()
        with self._lock:
            return self._instruments_info.get(category, {}).get(sym)

    def get_minute_closes(self, symbol: str) -> List[Tuple[datetime, float]]:
        sym = str(symbol).strip()
        with self._lock:
            return list(self._minute_closes.get(sym, []))

    def get_return_percent(self, symbol: str, minutes: int) -> float:
        sym = str(symbol).strip()
        mins = max(1, int(minutes))
        with self._lock:
            closes = self._minute_closes.get(sym)
            if not closes or len(closes) < 2:
                return 0.0

            last_price = closes[-1][1]
            if last_price <= 0:
                return 0.0

            last_minute = closes[-1][0]
            target = last_minute.timestamp() - (mins * 60.0)
            prev_price: Optional[float] = None
            for dt, px in reversed(closes):
                if dt.timestamp() <= target:
                    prev_price = px
                    break
            if prev_price is None or prev_price <= 0:
                return 0.0

            return (last_price / prev_price - 1.0) * 100.0

    def get_wall_state(self, symbol: str, *, now: Optional[datetime] = None) -> WallStateSnapshot:
        sym = str(symbol).strip()
        now_dt = now or datetime.now(timezone.utc)

        with self._lock:
            st = self._wall_state.get(sym) or _WallState()
            bid_persist = (now_dt - st.bid_since).total_seconds() if st.bid_since else 0.0
            ask_persist = (now_dt - st.ask_since).total_seconds() if st.ask_since else 0.0

            pull_window_s = float(getattr(self._settings.context.orderbook_walls, "pull_window_seconds", 120))
            pull_event = False
            pull_side: Optional[str] = None
            if st.last_pull_event_ts is not None:
                age = (now_dt - st.last_pull_event_ts).total_seconds()
                if 0.0 <= age <= pull_window_s:
                    pull_event = True
                    pull_side = st.last_pull_side

            return WallStateSnapshot(
                symbol=sym,
                ts=now_dt,
                bid_wall_size=float(st.bid_wall_size or 0.0),
                ask_wall_size=float(st.ask_wall_size or 0.0),
                bid_persistence_s=float(max(0.0, bid_persist)),
                ask_persistence_s=float(max(0.0, ask_persist)),
                pull_event=pull_event,
                pull_side=pull_side,
            )

    def get_ws_counters(self, symbol: str) -> Dict[str, int]:
        sym = str(symbol).strip()
        with self._lock:
            return dict(self._ws_counters.get(sym, {}))

    def get_ws_last_seen(self, symbol: str) -> Dict[str, datetime]:
        sym = str(symbol).strip()
        with self._lock:
            return dict(self._ws_last_seen.get(sym, {}))

    # ============================================================
    #  WebSocket subscriptions
    # ============================================================

    def _get_list_cfg(self, obj: object, *names: str) -> List[str]:
        for n in names:
            try:
                v = getattr(obj, n, None)
            except Exception:
                v = None
            if v is None:
                continue
            if isinstance(v, str):
                s = v.strip()
                return [s] if s else []
            if isinstance(v, (list, tuple, set)):
                out = []
                for x in v:
                    try:
                        xs = str(x).strip()
                    except Exception:
                        continue
                    if xs:
                        out.append(xs)
                return out
        return []

    def _get_int_cfg(self, obj: object, name: str, default: int) -> int:
        try:
            v = getattr(obj, name, None)
            if v is None:
                return int(default)
            return int(float(v))
        except Exception:
            return int(default)

    def _apply_symbol_filters(self, symbols: List[str]) -> List[str]:
        by = getattr(self._settings, "bybit", None)
        gen = getattr(self._settings, "general", None)

        whitelist = (
            self._get_list_cfg(by, "ws_symbols_whitelist", "symbols_whitelist", "whitelist", "ws_whitelist")
            or self._get_list_cfg(gen, "symbols_whitelist", "whitelist")
        )
        blacklist = (
            self._get_list_cfg(by, "ws_symbols_blacklist", "symbols_blacklist", "blacklist", "ws_blacklist")
            or self._get_list_cfg(gen, "symbols_blacklist", "blacklist")
        )

        sset = [s for s in (symbols or []) if str(s).strip()]

        # dedup preserve order
        seen = set()
        ordered: List[str] = []
        for s in sset:
            if s in seen:
                continue
            seen.add(s)
            ordered.append(s)

        if whitelist:
            w = set(whitelist)
            ordered = [s for s in ordered if s in w]
        if blacklist:
            b = set(blacklist)
            ordered = [s for s in ordered if s not in b]

        return ordered

    def _cap_symbols(self, symbols: List[str], cap: int, *, keep_first: Optional[List[str]] = None) -> List[str]:
        cap = int(cap)
        if cap <= 0 or len(symbols) <= cap:
            return symbols

        keep_first = keep_first or []
        kept: List[str] = []
        seen = set()

        for s in keep_first:
            if s in symbols and s not in seen:
                kept.append(s)
                seen.add(s)

        for s in symbols:
            if s in seen:
                continue
            kept.append(s)
            seen.add(s)
            if len(kept) >= cap:
                break

        return kept[:cap]

    def _build_ws_universes(self, primary_symbols: List[str]) -> Tuple[List[str], List[str], List[str]]:
        by = getattr(self._settings, "bybit", None)

        primary_symbols = [str(s).strip() for s in (primary_symbols or []) if str(s).strip()]
        primary_symbols = self._apply_symbol_filters(primary_symbols)

        ref_symbols = [s for s in self.get_reference_symbols() if s]
        ref_symbols = self._apply_symbol_filters(ref_symbols)

        max_trades = self._get_int_cfg(by, "max_trades_symbols", 0) if by is not None else 0
        max_orderbook = self._get_int_cfg(by, "max_orderbook_symbols", 0) if by is not None else 0
        max_liq = self._get_int_cfg(by, "max_liquidations_symbols", 0) if by is not None else 0

        trade_universe: List[str] = []
        for s in (ref_symbols + primary_symbols):
            if s and s not in trade_universe:
                trade_universe.append(s)

        if max_trades > 0:
            trade_universe = self._cap_symbols(trade_universe, max_trades, keep_first=ref_symbols)

        if max_orderbook > 0:
            primary_symbols_ob = self._cap_symbols(primary_symbols, max_orderbook, keep_first=[])
        else:
            primary_symbols_ob = list(primary_symbols)

        if max_liq > 0:
            primary_symbols_liq = self._cap_symbols(primary_symbols, max_liq, keep_first=[])
        else:
            primary_symbols_liq = list(primary_symbols)

        return list(trade_universe), list(primary_symbols_ob), list(primary_symbols_liq)

    def _start_websocket_subscriptions(self) -> None:
        trade_universe, primary_symbols_ob, primary_symbols_liq = self._build_ws_universes(self._universe_symbols)

        self._ws_primary_symbols = list(primary_symbols_ob)
        self._ws_trade_symbols = list(trade_universe)
        self._ws_liq_symbols = list(primary_symbols_liq)

        logger.info("Starting WebSocket subscriptions:")
        logger.info("  trades symbols (%s): %s", len(trade_universe), trade_universe)
        ref_symbols = [s for s in self.get_reference_symbols() if s]
        if ref_symbols:
            logger.info("  reference symbols: %s", ref_symbols)
        logger.info("  orderbook symbols (%s): %s", len(primary_symbols_ob), primary_symbols_ob)
        logger.info("  liquidations symbols (%s): %s", len(primary_symbols_liq), primary_symbols_liq)

        depth = int(getattr(self._settings.bybit, "orderbook_depth", 50))

        for symbol in trade_universe:
            try:
                self._api.subscribe_trades(
                    category=self._settings.bybit.category_perp,
                    symbol=symbol,
                    callback=self._on_trade_message,
                )
            except Exception as e:  # noqa: BLE001
                logger.exception("Failed to subscribe trades for %s: %s", symbol, e)

        for symbol in primary_symbols_ob:
            try:
                self._api.subscribe_orderbook(
                    category=self._settings.bybit.category_perp,
                    symbol=symbol,
                    depth=depth,
                    callback=self._on_orderbook_message,
                )
            except Exception as e:  # noqa: BLE001
                logger.exception("Failed to subscribe orderbook for %s: %s", symbol, e)

        for symbol in primary_symbols_liq:
            try:
                self._api.subscribe_all_liquidations(
                    symbol=symbol,
                    callback=self._on_liquidation_message,
                )
            except Exception as e:  # noqa: BLE001
                logger.exception("Failed to subscribe allLiquidation for %s: %s", symbol, e)

    # ============================================================
    #  WebSocket callbacks
    # ============================================================

    def _touch_ws_any_locked(self, ts: datetime) -> None:
        if self._ws_last_any_seen is None or ts > self._ws_last_any_seen:
            self._ws_last_any_seen = ts

    def _on_trade_message(self, msg: dict) -> None:
        try:
            data = msg.get("data") or []
            if not isinstance(data, list):
                return

            ts_msg = msg.get("ts")
            ts_msg_dt = _ms_to_dt(ts_msg) if ts_msg is not None else datetime.now(timezone.utc)

            with self._lock:
                for t in data:
                    symbol = str(t.get("s") or "").strip()
                    if not symbol:
                        continue

                    side = str(t.get("S") or "")
                    price_str = t.get("p")
                    size_str = t.get("v")
                    if price_str is None or size_str is None:
                        continue

                    price = _safe_float(price_str)
                    size = _safe_float(size_str)
                    if price <= 0.0 or size <= 0.0:
                        continue

                    quote_value = price * size

                    ts_trade_ms = t.get("T")
                    ts_trade = _ms_to_dt(ts_trade_ms) if ts_trade_ms is not None else ts_msg_dt

                    trade = WsTrade(
                        symbol=symbol,
                        side=side,
                        price=price,
                        size=size,
                        quote_value=quote_value,
                        ts=ts_trade,
                    )

                    dq = self._trades[symbol]
                    dq.append(trade)
                    self._prune_deque_by_time_locked(dq, key=lambda tr: tr.ts)

                    self._update_minute_close_locked(symbol=symbol, ts=ts_trade, price=price)

                    if symbol in self._primary_symbols_set:
                        self._push_poc_trade_locked(symbol, ts_trade, price, quote_value)

                    self._ws_counters[symbol]["trades"] += 1
                    self._ws_last_seen[symbol]["trades"] = ts_trade
                    self._touch_ws_any_locked(ts_trade)

        except Exception as e:  # noqa: BLE001
            logger.exception("Error in trade WS callback: %s (msg=%s)", e, msg)

    def _on_orderbook_message(self, msg: dict) -> None:
        try:
            ob_type = msg.get("type")
            data = msg.get("data") or {}
            symbol = str(data.get("s") or "").strip()
            if not symbol:
                return

            depth = _extract_depth_from_topic(msg.get("topic"))
            ts_msg = msg.get("ts")
            ts_dt = _ms_to_dt(ts_msg) if ts_msg is not None else datetime.now(timezone.utc)

            with self._lock:
                if ob_type == "snapshot" or symbol not in self._orderbooks:
                    bids_levels = _parse_ob_levels(data.get("b") or [], is_bid=True)
                    asks_levels = _parse_ob_levels(data.get("a") or [], is_bid=False)

                    self._orderbooks[symbol] = OrderbookSnapshot(
                        symbol=symbol,
                        bids=OrderbookSide(levels=tuple(bids_levels)),
                        asks=OrderbookSide(levels=tuple(asks_levels)),
                        ts=ts_dt,
                        depth=depth,
                    )
                else:
                    current = self._orderbooks.get(symbol)
                    if current is None:
                        return

                    bids_map = {p: (p, s, q) for p, s, q in current.bids.levels}
                    asks_map = {p: (p, s, q) for p, s, q in current.asks.levels}

                    for price_str, size_str in data.get("b") or []:
                        price = _safe_float(price_str)
                        size = _safe_float(size_str)
                        if price <= 0.0:
                            continue
                        if size <= 0.0:
                            bids_map.pop(price, None)
                        else:
                            bids_map[price] = (price, size, price * size)

                    for price_str, size_str in data.get("a") or []:
                        price = _safe_float(price_str)
                        size = _safe_float(size_str)
                        if price <= 0.0:
                            continue
                        if size <= 0.0:
                            asks_map.pop(price, None)
                        else:
                            asks_map[price] = (price, size, price * size)

                    bids_levels = sorted(bids_map.values(), key=lambda x: x[0], reverse=True)
                    asks_levels = sorted(asks_map.values(), key=lambda x: x[0])

                    self._orderbooks[symbol] = OrderbookSnapshot(
                        symbol=symbol,
                        bids=OrderbookSide(levels=tuple(bids_levels)),
                        asks=OrderbookSide(levels=tuple(asks_levels)),
                        ts=ts_dt,
                        depth=depth,
                    )

                snap = self._orderbooks.get(symbol)
                if snap is not None:
                    self._update_wall_state_locked(symbol, snap, ts_dt)

                    bid_depth_near, _ask_depth_near = _calc_depth_near(snap, band_percent=self._near_band_percent)
                    self._update_refill_state_locked(symbol, bid_depth_near)

                self._ws_counters[symbol]["orderbook"] += 1
                self._ws_last_seen[symbol]["orderbook"] = ts_dt
                self._touch_ws_any_locked(ts_dt)

        except Exception as e:  # noqa: BLE001
            logger.exception("Error in orderbook WS callback: %s (msg=%s)", e, msg)

    def _on_liquidation_message(self, msg: dict) -> None:
        try:
            data = msg.get("data") or []
            if not isinstance(data, list):
                return

            ts_msg = msg.get("ts")
            ts_msg_dt = _ms_to_dt(ts_msg) if ts_msg is not None else datetime.now(timezone.utc)

            with self._lock:
                for liq in data:
                    symbol = str(liq.get("s") or "").strip()
                    if not symbol:
                        continue

                    side = str(liq.get("S") or "")
                    price_str = liq.get("p")
                    size_str = liq.get("v")
                    if price_str is None or size_str is None:
                        continue

                    price = _safe_float(price_str)
                    size = _safe_float(size_str)
                    if price <= 0.0 or size <= 0.0:
                        continue

                    quote_value = price * size
                    if self._liq_min_event_usdt > 0.0 and quote_value < self._liq_min_event_usdt:
                        continue

                    ts_trade_ms = liq.get("T")
                    ts_trade = _ms_to_dt(ts_trade_ms) if ts_trade_ms is not None else ts_msg_dt

                    ev = LiquidationEvent(
                        symbol=symbol,
                        side=side,
                        price=price,
                        size=size,
                        quote_value=quote_value,
                        ts=ts_trade,
                    )

                    dq = self._liquidations[symbol]
                    dq.append(ev)
                    self._prune_liquidations_locked(symbol, now=ts_trade)

                    self._ws_counters[symbol]["liquidations"] += 1
                    self._ws_last_seen[symbol]["liquidations"] = ts_trade
                    self._touch_ws_any_locked(ts_trade)

        except Exception as e:  # noqa: BLE001
            logger.exception("Error in allLiquidation WS callback: %s (msg=%s)", e, msg)

    # ============================================================
    #  Long/Short ratio (account buy/sell) cache
    # ============================================================

    def _refresh_long_short_ratios_best_effort(self) -> None:
        if not self._ls_enabled or self._ls_max_updates_per_tick <= 0:
            return

        now_m = time.monotonic()
        if self._ls_min_tick_interval_seconds > 0 and (now_m - self._ls_last_tick_mono) < self._ls_min_tick_interval_seconds:
            return
        self._ls_last_tick_mono = now_m

        with self._lock:
            symbols = list(self._universe_symbols)

            for s in symbols:
                if s not in self._ls_rr_set:
                    self._ls_rr_queue.append(s)
                    self._ls_rr_set.add(s)

            if self._ls_rr_queue:
                self._ls_rr_queue = deque([s for s in self._ls_rr_queue if s in self._ls_rr_set])
            rr_queue = deque(self._ls_rr_queue)

        if not rr_queue:
            return

        attempts = 0
        max_attempts = int(self._ls_max_updates_per_tick)

        while attempts < max_attempts and rr_queue:
            sym = rr_queue.popleft()
            rr_queue.append(sym)

            with self._lock:
                st = self._ls_cache.get(sym)

                if st is not None and now_m < float(st.next_retry_mono or 0.0):
                    continue

                if st is not None and st.ts_mono > 0.0:
                    if (now_m - float(st.ts_mono)) < float(self._ls_ttl_seconds):
                        continue

            attempts += 1
            self._fetch_and_store_account_ratio(sym)

        with self._lock:
            self._ls_rr_queue = rr_queue

    def _fetch_and_store_account_ratio(self, symbol: str) -> None:
        sym = str(symbol).strip()
        now_m = time.monotonic()

        period = self._ls_period
        perp_cat = self._settings.bybit.category_perp  # usually "linear"

        try:
            resp = self._call_account_ratio_best_effort(category=perp_cat, symbol=sym, period=period)
            buy, sell = _parse_account_ratio_response(resp)
            if buy is None and sell is None:
                raise RuntimeError("account_ratio empty response (no buy/sell)")

            ratio = None
            if buy is not None and sell is not None and sell > 0:
                ratio = float(buy) / float(sell)

            with self._lock:
                st = self._ls_cache.get(sym) or _LsRatioCache()
                st.buy_ratio = float(buy) if buy is not None else None
                st.sell_ratio = float(sell) if sell is not None else None
                st.long_short_ratio = float(ratio) if ratio is not None and ratio > 0 else None
                st.ts_mono = now_m
                st.next_retry_mono = now_m + float(self._ls_ttl_seconds)
                st.period = period
                st.last_error = None
                self._ls_cache[sym] = st

        except Exception as e:  # noqa: BLE001
            err = str(e)[:500]
            with self._lock:
                st = self._ls_cache.get(sym) or _LsRatioCache()
                st.last_error = err
                st.next_retry_mono = now_m + float(self._ls_fail_retry_seconds)
                st.period = period
                self._ls_cache[sym] = st

            self._log_throttled(
                key=f"ls_ratio_fetch_fail:{sym}",
                every_sec=60.0,
                level="warning",
                msg="Failed to refresh account buy/sell ratio for %s (period=%s): %s",
                args=(sym, period, err),
            )

    def _call_account_ratio_best_effort(self, *, category: str, symbol: str, period: str) -> dict:
        fn = getattr(self._api, "get_account_ratio", None)
        if callable(fn):
            try:
                return fn(category=category, symbol=symbol, period=period)  # type: ignore[misc]
            except TypeError:
                return fn(category=category, symbol=symbol, interval=period)  # type: ignore[misc]

        fn = getattr(self._api, "get_account_long_short_ratio", None)
        if callable(fn):
            try:
                return fn(category=category, symbol=symbol, period=period)  # type: ignore[misc]
            except TypeError:
                return fn(category=category, symbol=symbol, interval=period)  # type: ignore[misc]

        fn = getattr(self._api, "get_long_short_ratio", None)
        if callable(fn):
            try:
                return fn(category=category, symbol=symbol, period=period)  # type: ignore[misc]
            except TypeError:
                return fn(category=category, symbol=symbol)  # type: ignore[misc]

        raise RuntimeError("BybitAPI has no account ratio method (get_account_ratio missing)")

    # ============================================================
    #  POC buffer logic (rolling publicTrade clustering)
    # ============================================================

    @staticmethod
    def _as_dt(x: object) -> datetime:
        if isinstance(x, datetime):
            return x
        if isinstance(x, (int, float)):
            return (
                datetime.fromtimestamp(x / 1000.0, tz=timezone.utc)
                if x > 1e12
                else datetime.fromtimestamp(x, tz=timezone.utc)
            )
        return datetime.now(timezone.utc)

    def _push_poc_trade_locked(self, symbol: str, ts: datetime, price: float, quote_value: float) -> None:
        sym = str(symbol).strip()
        bin_idx = _poc_price_to_bin(price, self._poc_price_bin_bps)
        dq = self._poc_trades[sym]
        dq.append((ts, float(price), int(bin_idx), float(quote_value)))

        bins = self._poc_bin_vol[sym]
        bins[bin_idx] = float(bins.get(bin_idx, 0.0)) + float(quote_value)

        self._prune_poc_locked(sym, now=self._as_dt(ts))

    def _prune_poc_locked(self, symbol: str, now: datetime) -> None:
        sym = str(symbol).strip()
        dq = self._poc_trades.get(sym)
        if not dq:
            return

        cutoff = now.timestamp() - float(self._poc_window_sec)
        bins = self._poc_bin_vol.get(sym)
        if bins is None:
            bins = {}
            self._poc_bin_vol[sym] = bins

        while dq and dq[0][0].timestamp() < cutoff:
            _old_ts, _old_px, old_bin, old_qv = dq.popleft()
            if old_bin in bins:
                bins[old_bin] = float(bins.get(old_bin, 0.0)) - float(old_qv)
                if bins[old_bin] <= 1e-12:
                    bins.pop(old_bin, None)

        while len(dq) > self._trade_buffer_maxlen:
            _old_ts, _old_px, old_bin, old_qv = dq.popleft()
            if old_bin in bins:
                bins[old_bin] = float(bins.get(old_bin, 0.0)) - float(old_qv)
                if bins[old_bin] <= 1e-12:
                    bins.pop(old_bin, None)

        self._poc_trades[sym] = dq
        self._poc_bin_vol[sym] = bins

    # ============================================================
    #  Refill-rate logic
    # ============================================================

    def _update_refill_state_locked(self, symbol: str, bid_depth_near: float) -> None:
        sym = str(symbol).strip()
        st = self._refill_state[sym]
        now_m = time.monotonic()

        prev = float(st.prev_bid_depth_near or 0.0)
        cur = float(bid_depth_near or 0.0)

        drop = prev - cur
        if prev > 0.0 and drop >= self._refill_hit_threshold_usdt:
            st.last_hit_mono = now_m
            st.eaten_events.append((now_m, float(max(0.0, drop))))

        inc = cur - prev
        if inc > 0.0 and st.last_hit_mono is not None and self._refill_max_lag_ms > 0:
            lag_ms = (now_m - st.last_hit_mono) * 1000.0
            if 0.0 <= lag_ms <= float(self._refill_max_lag_ms):
                st.refilled_events.append((now_m, float(inc)))

        st.prev_bid_depth_near = cur

        self._prune_refill_events_locked(st, now_m)
        self._refill_state[sym] = st

    def _prune_refill_events_locked(self, st: _RefillState, now_m: float) -> None:
        cutoff = now_m - float(self._refill_window_sec)
        while st.eaten_events and st.eaten_events[0][0] < cutoff:
            st.eaten_events.popleft()
        while st.refilled_events and st.refilled_events[0][0] < cutoff:
            st.refilled_events.popleft()

    # ============================================================
    #  Minute closes aggregation
    # ============================================================

    def _update_minute_close_locked(self, *, symbol: str, ts: datetime, price: float) -> None:
        sym = str(symbol).strip()
        minute_dt = ts.replace(second=0, microsecond=0)

        prev_minute = self._minute_bucket_dt.get(sym)
        if prev_minute is None:
            self._minute_bucket_dt[sym] = minute_dt
            self._minute_bucket_close[sym] = price
            return

        if minute_dt == prev_minute:
            self._minute_bucket_close[sym] = price
            return

        prev_close = float(self._minute_bucket_close.get(sym, price))
        dq = self._minute_closes[sym]
        dq.append((prev_minute, prev_close))
        self._prune_deque_by_time_locked(dq, key=lambda p: p[0])

        self._minute_bucket_dt[sym] = minute_dt
        self._minute_bucket_close[sym] = price

    # ============================================================
    #  Wall persistence logic
    # ============================================================

    def _update_wall_state_locked(self, symbol: str, ob: OrderbookSnapshot, ts: datetime) -> None:
        sym = str(symbol).strip()
        cfg = self._settings.context.orderbook_walls

        wall_threshold = float(getattr(cfg, "wall_threshold_usdt", 25_000.0))
        near_band_percent = float(getattr(cfg, "near_band_percent", 0.5))
        min_persist_s = float(getattr(cfg, "min_persistence_seconds", 60))
        cooldown_s = float(getattr(cfg, "cooldown_seconds", 180))

        best_bid = ob.bids.levels[0][0] if ob.bids.levels else 0.0
        best_ask = ob.asks.levels[0][0] if ob.asks.levels else 0.0
        if best_bid <= 0.0 or best_ask <= 0.0:
            return
        mid = (best_bid + best_ask) / 2.0
        if mid <= 0.0:
            return

        bid_wall_size = _max_wall_in_band(ob.bids.levels, mid, near_band_percent)
        ask_wall_size = _max_wall_in_band(ob.asks.levels, mid, near_band_percent)

        bid_present = bid_wall_size >= wall_threshold
        ask_present = ask_wall_size >= wall_threshold

        st = self._wall_state[sym]

        if bid_present:
            st.bid_wall_size = float(bid_wall_size)
            if st.bid_since is None:
                st.bid_since = ts
        else:
            if st.bid_since is not None:
                lived = (ts - st.bid_since).total_seconds()
                if lived >= min_persist_s:
                    self._emit_wall_pull_event_locked(sym, side="bid", ts=ts, st=st, cooldown_s=cooldown_s)
            st.bid_since = None
            st.bid_wall_size = float(bid_wall_size)

        if ask_present:
            st.ask_wall_size = float(ask_wall_size)
            if st.ask_since is None:
                st.ask_since = ts
        else:
            if st.ask_since is not None:
                lived = (ts - st.ask_since).total_seconds()
                if lived >= min_persist_s:
                    self._emit_wall_pull_event_locked(sym, side="ask", ts=ts, st=st, cooldown_s=cooldown_s)
            st.ask_since = None
            st.ask_wall_size = float(ask_wall_size)

        self._wall_state[sym] = st

    def _emit_wall_pull_event_locked(self, symbol: str, *, side: str, ts: datetime, st: _WallState, cooldown_s: float) -> None:
        if st.last_event_emitted_ts is not None:
            if (ts - st.last_event_emitted_ts).total_seconds() < cooldown_s:
                return

        st.last_pull_event_ts = ts
        st.last_pull_side = side
        st.last_event_emitted_ts = ts
        self._wall_state[symbol] = st

    # ============================================================
    #  REST helpers (NO network calls under global lock)
    # ============================================================

    def _should_probe_spot(self, symbol: str) -> bool:
        if not self._spot_probe_enabled:
            return False

        sym = str(symbol).strip()
        m = time.monotonic()
        with self._lock:
            next_probe = float(self._spot_next_probe_mono.get(sym, 0.0))
            if m < next_probe:
                return False
            return True

    def _set_next_spot_probe(self, symbol: str, after_sec: float) -> None:
        sym = str(symbol).strip()
        m = time.monotonic()
        with self._lock:
            self._spot_next_probe_mono[sym] = m + max(0.0, float(after_sec))

    def _refresh_tickers(self) -> None:
        with self._lock:
            symbols = list(self._universe_symbols)
        symbols = self._apply_symbol_filters(symbols)

        spot_cat = self._settings.bybit.category_spot
        perp_cat = self._settings.bybit.category_perp

        # --- spot (не держим lock во время network) ---
        if self._spot_probe_enabled:
            for symbol in symbols:
                if not self._should_probe_spot(symbol):
                    continue

                try:
                    resp = self._api.get_tickers(category=spot_cat, symbol=symbol)
                    with self._lock:
                        self._spot_last_probe_mono[symbol] = time.monotonic()

                    if _is_bybit_not_supported(resp):
                        self._mark_spot_unavailable(symbol, reason=_bybit_err_text(resp))
                        self._set_next_spot_probe(symbol, self._spot_unavailable_ttl_sec)
                        continue

                    snap = _parse_ticker_response(resp, category=spot_cat, symbol=symbol)
                    if snap is not None:
                        self._mark_spot_available(symbol)
                        with self._lock:
                            self._tickers[spot_cat][symbol] = snap
                        self._set_next_spot_probe(symbol, 0.0)

                except Exception as e:  # noqa: BLE001
                    if _exc_is_bybit_not_supported(e):
                        self._mark_spot_unavailable(symbol, reason=str(e))
                        self._set_next_spot_probe(symbol, self._spot_unavailable_ttl_sec)
                        continue

                    self._log_throttled(
                        key=f"spot_refresh_exc:{symbol}",
                        every_sec=self._spot_log_throttle_sec,
                        level="warning",
                        msg="Failed to refresh spot ticker for %s: %s",
                        args=(symbol, e),
                    )
                    self._set_next_spot_probe(symbol, self._spot_error_retry_interval_sec)

        # --- perp (не держим lock во время network) ---
        for symbol in symbols:
            try:
                resp = self._api.get_tickers(category=perp_cat, symbol=symbol)
                snap = _parse_ticker_response(resp, category=perp_cat, symbol=symbol)
                if snap is None:
                    continue

                ts = snap.ts_exchange
                with self._lock:
                    self._tickers[perp_cat][symbol] = snap

                    if snap.open_interest is not None and snap.open_interest > 0:
                        dq_oi = self._oi_history[symbol]
                        dq_oi.append((ts, snap.open_interest))
                        self._prune_deque_by_time_locked(dq_oi, key=lambda p: p[0])

                    if snap.funding_rate is not None:
                        dq_f = self._funding_history[symbol]
                        dq_f.append((ts, snap.funding_rate))
                        self._prune_deque_by_time_locked(dq_f, key=lambda p: p[0])

                    basis_percent = None
                    if snap.basis_rate is not None:
                        basis_percent = snap.basis_rate * 100.0
                    elif snap.basis is not None and snap.last_price > 0:
                        basis_percent = (snap.basis / snap.last_price) * 100.0

                    if basis_percent is not None:
                        dq_b = self._basis_history[symbol]
                        dq_b.append((ts, float(basis_percent)))
                        self._prune_deque_by_time_locked(dq_b, key=lambda p: p[0])

            except Exception as e:  # noqa: BLE001
                logger.warning("Failed to refresh perp ticker for %s: %s", symbol, e)

    def _mark_spot_unavailable(self, symbol: str, *, reason: str) -> None:
        sym = str(symbol).strip()
        with self._lock:
            prev = self._spot_available.get(sym, True)
            self._spot_available[sym] = False
            self._spot_unavailable_reason[sym] = reason

        self._log_throttled(
            key=f"spot_unavailable:{sym}",
            every_sec=self._spot_log_throttle_sec,
            level="warning",
            msg="Spot is unavailable for %s (will use perp only). Reason: %s",
            args=(sym, reason),
        )

        if prev:
            logger.info("Spot availability changed: %s -> False", sym)

    def _mark_spot_available(self, symbol: str) -> None:
        sym = str(symbol).strip()
        with self._lock:
            prev = self._spot_available.get(sym, True)
            self._spot_available[sym] = True
            self._spot_unavailable_reason.pop(sym, None)

        if prev is False:
            logger.info("Spot availability changed: %s -> True", sym)

    def _log_throttled(self, *, key: str, every_sec: float, level: str, msg: str, args: tuple) -> None:
        m = time.monotonic()
        with self._lock:
            last = self._log_last_mono.get(key, 0.0)
            if (m - last) < every_sec:
                return
            self._log_last_mono[key] = m

        if level == "warning":
            logger.warning(msg, *args)
        elif level == "info":
            logger.info(msg, *args)
        elif level == "error":
            logger.error(msg, *args)
        else:
            logger.debug(msg, *args)

    def _refresh_instruments_info(self) -> None:
        spot_cat = self._settings.bybit.category_spot
        perp_cat = self._settings.bybit.category_perp
        with self._lock:
            symbols = set(self._universe_symbols)

        for category in (spot_cat, perp_cat):
            try:
                resp = self._api.get_instruments_info(category=category)
            except Exception as e:  # noqa: BLE001
                logger.warning("Failed to get instruments-info for category=%s: %s", category, e)
                continue

            result = resp.get("result") or {}
            lst = result.get("list") or [] if isinstance(result, dict) else []
            cat_map: Dict[str, dict] = {}
            for item in lst:
                sym = str(item.get("symbol") or "").strip()
                if sym and sym in symbols:
                    cat_map[sym] = item

            with self._lock:
                self._instruments_info[category] = cat_map

    # ============================================================
    #  Pruning helpers
    # ============================================================

    def _prune_histories_locked(self) -> None:
        for dq in self._trades.values():
            self._prune_deque_by_time_locked(dq, key=lambda tr: tr.ts)

        now_dt = datetime.now(timezone.utc)
        for sym in list(self._liquidations.keys()):
            self._prune_liquidations_locked(sym, now=now_dt)

        for dq in self._oi_history.values():
            self._prune_deque_by_time_locked(dq, key=lambda p: p[0])

        for dq in self._funding_history.values():
            self._prune_deque_by_time_locked(dq, key=lambda p: p[0])

        for dq in self._basis_history.values():
            self._prune_deque_by_time_locked(dq, key=lambda p: p[0])

        for dq in self._minute_closes.values():
            self._prune_deque_by_time_locked(dq, key=lambda p: p[0])

        for sym in list(self._poc_trades.keys()):
            self._prune_poc_locked(sym, now=now_dt)

        now_m = time.monotonic()
        for st in self._refill_state.values():
            self._prune_refill_events_locked(st, now_m)

    def _prune_liquidations_locked(self, symbol: str, *, now: Optional[datetime] = None) -> None:
        sym = str(symbol).strip()
        dq = self._liquidations.get(sym)
        if not dq:
            return
        now_dt = now or datetime.now(timezone.utc)
        cutoff = now_dt.timestamp() - float(self._liq_window_sec)
        while dq and dq[0].ts.timestamp() < cutoff:
            dq.popleft()
        self._liquidations[sym] = dq

    def _prune_deque_by_time_locked(self, dq: Deque, key: Callable) -> None:
        if not dq:
            return
        cutoff_ts = datetime.now(timezone.utc).timestamp() - self._history_window_sec
        cutoff_dt = datetime.fromtimestamp(cutoff_ts, tz=timezone.utc)
        while dq and key(dq[0]) < cutoff_dt:
            dq.popleft()


# ==========================
#  Utility functions
# ==========================


def _ms_to_dt(ms: int | float | str | None) -> datetime:
    if ms is None:
        return datetime.now(timezone.utc)
    if isinstance(ms, str):
        try:
            ms = float(ms)
        except ValueError:
            return datetime.now(timezone.utc)
    return datetime.fromtimestamp(float(ms) / 1000.0, tz=timezone.utc)


def _safe_float(value: Optional[str] | float | int) -> float:
    try:
        if value is None:
            return 0.0
        return float(value)
    except Exception:
        return 0.0


def _extract_depth_from_topic(topic: Optional[str]) -> int:
    if not topic:
        return 0
    parts = topic.split(".")
    if len(parts) < 2:
        return 0
    try:
        return int(parts[1])
    except ValueError:
        return 0


def _parse_ob_levels(raw: list, *, is_bid: bool) -> List[Tuple[float, float, float]]:
    out: List[Tuple[float, float, float]] = []
    for it in raw:
        if not isinstance(it, (list, tuple)) or len(it) < 2:
            continue
        price = _safe_float(it[0])
        size = _safe_float(it[1])
        if price <= 0.0 or size <= 0.0:
            continue
        out.append((price, size, price * size))
    out.sort(key=lambda x: x[0], reverse=is_bid)
    return out


def _max_wall_in_band(levels: Tuple[Tuple[float, float, float], ...], mid: float, band_percent: float) -> float:
    if not levels or mid <= 0:
        return 0.0
    band = float(band_percent)
    if band <= 0:
        return 0.0

    max_q = 0.0
    for price, _size, quote_value in levels:
        if price <= 0:
            continue
        dist_pct = abs(price - mid) / mid * 100.0
        if dist_pct <= band:
            if quote_value > max_q:
                max_q = float(quote_value)
    return max_q


def _calc_depth_near(ob: OrderbookSnapshot, *, band_percent: float) -> Tuple[float, float]:
    if not ob.bids.levels or not ob.asks.levels:
        return 0.0, 0.0
    best_bid = ob.bids.levels[0][0]
    best_ask = ob.asks.levels[0][0]
    if best_bid <= 0.0 or best_ask <= 0.0:
        return 0.0, 0.0
    mid = (best_bid + best_ask) / 2.0
    if mid <= 0.0:
        return 0.0, 0.0

    b = float(band_percent)
    bid_sum = 0.0
    ask_sum = 0.0

    for price, _size, qv in ob.bids.levels:
        if price <= 0:
            continue
        if abs(price - mid) / mid * 100.0 <= b:
            bid_sum += float(qv)

    for price, _size, qv in ob.asks.levels:
        if price <= 0:
            continue
        if abs(price - mid) / mid * 100.0 <= b:
            ask_sum += float(qv)

    return float(bid_sum), float(ask_sum)


def _poc_price_to_bin(price: float, bin_bps: int) -> int:
    px = float(price)
    if px <= 0.0:
        return 0
    step = max(1, int(bin_bps)) / 10000.0
    step = max(step, 1e-6)
    log_step = math.log1p(step)
    if log_step <= 0:
        return 0
    return int(round(math.log(px) / log_step))


def _poc_bin_to_price(bin_idx: int, bin_bps: int) -> float:
    step = max(1, int(bin_bps)) / 10000.0
    step = max(step, 1e-6)
    log_step = math.log1p(step)
    try:
        return float(math.exp(float(bin_idx) * log_step))
    except Exception:
        return 0.0


def _is_bybit_not_supported(resp: dict) -> bool:
    try:
        rc = resp.get("retCode", resp.get("ret_code"))
        rm = str(resp.get("retMsg", resp.get("ret_msg", "")) or "")
        if rc in (10001, "10001"):
            return True
        if "not supported" in rm.lower():
            return True
        if "unsupported" in rm.lower():
            return True
        return False
    except Exception:
        return False


def _exc_is_bybit_not_supported(exc: Exception) -> bool:
    try:
        rc = getattr(exc, "ret_code", None)
        if rc is not None:
            try:
                if int(rc) == 10001:
                    return True
            except Exception:
                pass

        s = str(exc) or ""
        s_low = s.lower()
        if "10001" in s_low and ("not supported" in s_low or "unsupported" in s_low):
            return True
        if "not supported symbols" in s_low:
            return True
        if "retcode=10001" in s_low or "ret_code=10001" in s_low:
            return True
        return False
    except Exception:
        return False


def _bybit_err_text(resp: dict) -> str:
    rc = resp.get("retCode", resp.get("ret_code"))
    rm = resp.get("retMsg", resp.get("ret_msg"))
    return f"retCode={rc} retMsg={rm}"


def _parse_ticker_response(resp: dict, category: str, symbol: str) -> Optional[TickerSnapshot]:
    try:
        result = resp.get("result") or {}
        lst = result.get("list") or []
        if not lst:
            return None

        item = lst[0]
        if item.get("symbol") != symbol:
            for it in lst:
                if it.get("symbol") == symbol:
                    item = it
                    break

        ts_exchange = _ms_to_dt(resp.get("time"))

        last_price = _safe_float(item.get("lastPrice"))
        volume24h = _safe_float(item.get("volume24h"))
        turnover24h = _safe_float(item.get("turnover24h"))

        open_interest: Optional[float] = None
        funding_rate: Optional[float] = None
        basis: Optional[float] = None
        basis_rate: Optional[float] = None

        if category in ("linear", "inverse", "option"):
            oi_v = item.get("openInterest")
            if oi_v not in (None, ""):
                oi_f = _safe_float(oi_v)
                open_interest = oi_f if oi_f > 0 else None

            fr_v = item.get("fundingRate")
            if fr_v not in (None, ""):
                funding_rate = float(_safe_float(fr_v))

            basis_v = item.get("basis")
            if basis_v not in (None, ""):
                basis_f = _safe_float(basis_v)
                basis = basis_f if basis_f != 0.0 else 0.0

            basis_rate_v = item.get("basisRate")
            if basis_rate_v not in (None, ""):
                basis_rate = float(_safe_float(basis_rate_v))

        bid_price = _safe_float(item.get("bid1Price")) if item.get("bid1Price") not in (None, "") else None
        ask_price = _safe_float(item.get("ask1Price")) if item.get("ask1Price") not in (None, "") else None
        bid_size = _safe_float(item.get("bid1Size")) if item.get("bid1Size") not in (None, "") else None
        ask_size = _safe_float(item.get("ask1Size")) if item.get("ask1Size") not in (None, "") else None

        return TickerSnapshot(
            symbol=symbol,
            category=category,
            ts_exchange=ts_exchange,
            last_price=last_price,
            volume_24h=volume24h,
            turnover_24h=turnover24h,
            open_interest=open_interest,
            funding_rate=funding_rate,
            basis=basis,
            basis_rate=basis_rate,
            bid_price=bid_price,
            bid_size=bid_size,
            ask_price=ask_price,
            ask_size=ask_size,
        )
    except Exception as e:  # noqa: BLE001
        logger.warning("Failed to parse ticker response for %s/%s: %s", category, symbol, e)
        return None


def _parse_account_ratio_response(resp: Any) -> Tuple[Optional[float], Optional[float]]:
    """
    Best-effort parser for Bybit account ratio response:
      - expects result.list[0] with keys like buyRatio/sellRatio (strings or numbers)
    """
    if not isinstance(resp, dict):
        return None, None

    rs = resp
    if "result" in rs and isinstance(rs["result"], dict):
        rs = rs["result"]

    lst = None
    if isinstance(rs, dict):
        if "list" in rs and isinstance(rs["list"], list):
            lst = rs["list"]
        elif "data" in rs and isinstance(rs["data"], list):
            lst = rs["data"]

    item: Any = None
    if isinstance(lst, list) and lst:
        item = lst[0]
    elif isinstance(rs, dict):
        item = rs

    if not isinstance(item, dict):
        return None, None

    buy = item.get("buyRatio", item.get("buy_ratio", item.get("buy")))
    sell = item.get("sellRatio", item.get("sell_ratio", item.get("sell")))

    buy_f = None
    sell_f = None

    try:
        if buy not in (None, ""):
            buy_f = float(buy)
    except Exception:
        buy_f = None

    try:
        if sell not in (None, ""):
            sell_f = float(sell)
    except Exception:
        sell_f = None

    if buy_f is not None and buy_f <= 0:
        buy_f = None
    if sell_f is not None and sell_f <= 0:
        sell_f = None

    return buy_f, sell_f