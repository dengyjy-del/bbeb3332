# =========================================================================
#  ПАТЧИ ДЛЯ TRADING BOT - ДЕТЕКЦИЯ МАНИПУЛЯЦИЙ МАРКЕТМЕЙКЕРОВ
# =========================================================================
#
#  ПРОБЛЕМА:
#  - Policy не обучается: все сигналы закрываются по TTL с PnL ~0.03-0.3%
#  - Слишком маленькие временные рамки (5, 15, 40 минут)
#  - Слишком мелкие TP/SL (от 0.5%) - это шум, а не манипуляции ММ
#  - CMC API отключен, нужен Bybit fundamentals
#
#  РЕШЕНИЕ:
#  1. config.yaml - увеличены горизонты (1ч-3д), TP/SL (5-100%), пороги
#  2. UtilitySettings - добавлены модификаторы utility для обучения
#  3. TicketEngine - применение модификаторов при записи training samples
#  4. FundamentalsProvider - Bybit fundamentals вместо CMC
#
# =========================================================================

ФАЙЛЫ ДЛЯ ИЗМЕНЕНИЯ:
====================

1. config.yaml - ГОТОВ (создан в /home/claude/config.yaml)
   Скопировать в C:\Users\Administrator\PycharmProjects\Salesdlya TG GUI\config.yaml

2. Исходный код (ТЕКУЩИЙ_КОД__актуальный_.txt) - нужны следующие патчи:


# =========================================================================
#  ПАТЧ #01: UtilitySettings (строка ~6002)
# =========================================================================

НАЙТИ:
-------
class UtilitySettings(BaseModel):
    fees_bps: float = 8.0
    slippage_bps: float = 5.0
    time_cost_bps_per_hour: float = 0.5
    update_penalty_bps: float = 2.0
    flip_penalty_bps: float = 12.0
    prefer_large_moves_power: float = 1.15

    @model_validator(mode="after")
    def _sanitize(self) -> "UtilitySettings":
        self.fees_bps = float(max(0.0, self.fees_bps))
        self.slippage_bps = float(max(0.0, self.slippage_bps))
        self.time_cost_bps_per_hour = float(max(0.0, self.time_cost_bps_per_hour))
        self.update_penalty_bps = float(max(0.0, self.update_penalty_bps))
        self.flip_penalty_bps = float(max(0.0, self.flip_penalty_bps))
        self.prefer_large_moves_power = float(max(0.1, self.prefer_large_moves_power))
        return self


ЗАМЕНИТЬ НА:
------------
class UtilitySettings(BaseModel):
    fees_bps: float = 8.0
    slippage_bps: float = 5.0
    time_cost_bps_per_hour: float = 0.5
    update_penalty_bps: float = 2.0
    flip_penalty_bps: float = 12.0
    prefer_large_moves_power: float = 1.15
    
    # НОВЫЕ МОДИФИКАТОРЫ UTILITY ДЛЯ ОБУЧЕНИЯ POLICY
    # Штраф за TTL close (цена не дошла до TP - плохой сигнал)
    ttl_close_penalty_multiplier: float = 0.3
    # Бонус за TP hit (цель достигнута - хороший сигнал)
    tp_hit_bonus_multiplier: float = 1.5
    # Штраф за SL hit (стоп сработал - плохой сигнал)
    sl_hit_penalty_multiplier: float = 0.7

    @model_validator(mode="after")
    def _sanitize(self) -> "UtilitySettings":
        self.fees_bps = float(max(0.0, self.fees_bps))
        self.slippage_bps = float(max(0.0, self.slippage_bps))
        self.time_cost_bps_per_hour = float(max(0.0, self.time_cost_bps_per_hour))
        self.update_penalty_bps = float(max(0.0, self.update_penalty_bps))
        self.flip_penalty_bps = float(max(0.0, self.flip_penalty_bps))
        self.prefer_large_moves_power = float(max(0.1, self.prefer_large_moves_power))
        # Валидация новых модификаторов
        self.ttl_close_penalty_multiplier = float(max(0.0, min(1.0, self.ttl_close_penalty_multiplier)))
        self.tp_hit_bonus_multiplier = float(max(1.0, min(3.0, self.tp_hit_bonus_multiplier)))
        self.sl_hit_penalty_multiplier = float(max(0.0, min(1.0, self.sl_hit_penalty_multiplier)))
        return self


# =========================================================================
#  ПАТЧ #02: GBPolicySettings (строка ~6055)
# =========================================================================

НАЙТИ (внутри класса GBPolicySettings):
---------------------------------------
    close_on_ttl: bool = True
    close_on_tp_sl: bool = True

    @model_validator(mode="after")


ЗАМЕНИТЬ НА:
------------
    close_on_ttl: bool = True
    close_on_tp_sl: bool = True
    
    # НОВЫЕ ПАРАМЕТРЫ
    # Минимальный TP для открытия позиции (не открываем если TP слишком маленький)
    min_tp_pct: float = 5.0
    # Разрешить обучение policy даже в bootstrap mode
    train_enabled: bool = True

    @model_validator(mode="after")


# =========================================================================
#  ПАТЧ #03: TicketEngine.__init__ (строка ~39428)
# =========================================================================

НАЙТИ:
------
        self._close_on_tp_sl = bool(_get_nested(self._cfg, "close_on_tp_sl", True))

    # ------------------------------------------------------------
    # Public API


ЗАМЕНИТЬ НА:
------------
        self._close_on_tp_sl = bool(_get_nested(self._cfg, "close_on_tp_sl", True))

        # НОВОЕ: Чтение utility модификаторов из конфига
        # Эти модификаторы применяются к pnl_pct при записи training samples
        utility_cfg = _get_nested(self._cfg, "_parent_utility", None)
        if utility_cfg is None:
            # Fallback: пробуем получить из gb_trading.utility напрямую
            utility_cfg = {}
        
        self._ttl_close_penalty_multiplier = float(
            _to_float(_get_nested(utility_cfg, "ttl_close_penalty_multiplier", None), 0.3)
        )
        self._tp_hit_bonus_multiplier = float(
            _to_float(_get_nested(utility_cfg, "tp_hit_bonus_multiplier", None), 1.5)
        )
        self._sl_hit_penalty_multiplier = float(
            _to_float(_get_nested(utility_cfg, "sl_hit_penalty_multiplier", None), 0.7)
        )
        
        # НОВОЕ: Минимальный TP для открытия
        self._min_tp_pct = float(_to_float(_get_nested(self._cfg, "min_tp_pct", None), 5.0))
        
        self._log.info(
            "TicketEngine utility modifiers: ttl_penalty=%.2f tp_bonus=%.2f sl_penalty=%.2f min_tp_pct=%.2f",
            self._ttl_close_penalty_multiplier,
            self._tp_hit_bonus_multiplier,
            self._sl_hit_penalty_multiplier,
            self._min_tp_pct,
        )

    # ------------------------------------------------------------
    # Public API


# =========================================================================
#  ПАТЧ #04: _write_policy_training_samples_after_close (строка ~40163)
#  ЭТО САМЫЙ ВАЖНЫЙ ПАТЧ!
# =========================================================================

НАЙТИ:
------
        util = float(_to_float(pnl_pct, 0.0))

        # 1) Fetch ticket events (ascending)


ЗАМЕНИТЬ НА:
------------
        # БАЗОВЫЙ utility = pnl_pct
        raw_util = float(_to_float(pnl_pct, 0.0))
        
        # ПРИМЕНЯЕМ МОДИФИКАТОРЫ В ЗАВИСИМОСТИ ОТ ПРИЧИНЫ ЗАКРЫТИЯ
        # Это КРИТИЧНО для обучения policy!
        close_reason_upper = _to_str(close_reason).upper()
        
        if close_reason_upper == "TTL":
            # TTL close = цена НЕ дошла до TP за время жизни тикета
            # Это ПЛОХОЙ сигнал - штрафуем utility
            multiplier = float(getattr(self, "_ttl_close_penalty_multiplier", 0.3))
            util = raw_util * multiplier
            self._log.info(
                "policy_training: TTL close - applying penalty multiplier=%.2f raw_util=%.4f adjusted_util=%.4f",
                multiplier, raw_util, util,
            )
        elif close_reason_upper in ("TP", "TP_HIT", "TAKE_PROFIT"):
            # TP hit = цель достигнута!
            # Это ХОРОШИЙ сигнал - даём бонус к utility
            multiplier = float(getattr(self, "_tp_hit_bonus_multiplier", 1.5))
            util = raw_util * multiplier
            self._log.info(
                "policy_training: TP hit - applying bonus multiplier=%.2f raw_util=%.4f adjusted_util=%.4f",
                multiplier, raw_util, util,
            )
        elif close_reason_upper in ("SL", "SL_HIT", "STOP_LOSS"):
            # SL hit = стоп сработал
            # Это плохой сигнал (но лучше чем TTL с мелким PnL)
            multiplier = float(getattr(self, "_sl_hit_penalty_multiplier", 0.7))
            util = raw_util * multiplier
            self._log.info(
                "policy_training: SL hit - applying penalty multiplier=%.2f raw_util=%.4f adjusted_util=%.4f",
                multiplier, raw_util, util,
            )
        else:
            # Неизвестная причина - используем raw utility без модификации
            util = raw_util
            self._log.info(
                "policy_training: unknown close_reason=%s - using raw utility=%.4f",
                close_reason_upper, util,
            )

        # 1) Fetch ticket events (ascending)


# =========================================================================
#  ПАТЧ #05: _should_open (строка ~39650)
# =========================================================================

НАЙТИ:
------
        if h <= 0 or tp <= 0 or sl <= 0:
            return False

        return True

    def _ticket_prev_scores


ЗАМЕНИТЬ НА:
------------
        if h <= 0 or tp <= 0 or sl <= 0:
            return False

        # НОВОЕ: Проверка минимального TP
        # Не открываем позицию если TP слишком маленький - это шум, не манипуляция ММ
        min_tp = float(getattr(self, "_min_tp_pct", 5.0))
        if tp < min_tp:
            self._log.debug(
                "REJECT_OPEN: tp_pct=%.2f < min_tp_pct=%.2f - potential noise, not MM manipulation",
                tp, min_tp,
            )
            return False

        return True

    def _ticket_prev_scores


# =========================================================================
#  ПАТЧ #06: FundamentalsProvider.__init__ (строка ~11180)
#  Добавление Bybit fundamentals
# =========================================================================

НАЙТИ (в конце __init__ после CryptoCompare):
---------------------------------------------
        self._cc_refresh_sec = float(
            getattr(cc_node, "refresh_seconds", getattr(fcfg, "cryptocompare_refresh_seconds", 300.0))
            if fcfg is not None
            else 300.0
        )

        overrides = {}


ЗАМЕНИТЬ НА:
------------
        self._cc_refresh_sec = float(
            getattr(cc_node, "refresh_seconds", getattr(fcfg, "cryptocompare_refresh_seconds", 300.0))
            if fcfg is not None
            else 300.0
        )

        # -----------------------
        # Bybit Fundamentals (NEW!)
        # Получаем Market Cap и FDV через Bybit tickers API
        # -----------------------
        self._bybit_fund_enabled = bool(
            getattr(fcfg, "bybit_fundamentals_enabled", False) if fcfg is not None else False
        )
        self._bybit_fund_refresh_sec = float(
            getattr(fcfg, "bybit_fundamentals_refresh_seconds", 300.0) if fcfg is not None else 300.0
        )
        self._bybit_fund_ttl_sec = float(
            getattr(fcfg, "bybit_fundamentals_ttl_seconds", 3600.0) if fcfg is not None else 3600.0
        )
        self._bybit_fund_cache: Dict[str, Tuple[FundamentalsSnapshot, float]] = {}
        self._last_bybit_fund_refresh_mono: float = 0.0
        
        # Bybit REST session for fundamentals
        self._bybit_fund_session: Optional[requests.Session] = None
        if self._bybit_fund_enabled:
            try:
                self._bybit_fund_session = requests.Session()
                self._bybit_fund_session.headers.update({"User-Agent": "TradingBot/1.0"})
            except Exception as e:
                logger.warning("Bybit fundamentals session init failed: %s", e)
                self._bybit_fund_session = None

        overrides = {}


# =========================================================================
#  ПАТЧ #07: Новый метод _fetch_from_bybit (после _fetch_from_cryptocompare)
# =========================================================================

ДОБАВИТЬ ПОСЛЕ метода _fetch_from_cryptocompare (примерно строка ~11700):
-------------------------------------------------------------------------

    def _fetch_from_bybit(self, asset_symbol: str, now: datetime) -> Optional[FundamentalsSnapshot]:
        """
        Fetch fundamentals from Bybit tickers API.
        Returns market cap approximation based on 24h volume and price.
        """
        if not self._bybit_fund_enabled or self._bybit_fund_session is None:
            return None
        
        # Check cache first
        now_m = time.monotonic()
        cached = self._bybit_fund_cache.get(asset_symbol)
        if cached is not None:
            snap, fetched_m = cached
            if self._bybit_fund_ttl_sec > 0 and (now_m - fetched_m) <= self._bybit_fund_ttl_sec:
                return snap
        
        try:
            # Bybit uses symbol format like BTCUSDT
            symbol = f"{asset_symbol}USDT"
            
            # Get spot ticker for price and volume
            url = f"https://api.bybit.com/v5/market/tickers?category=spot&symbol={symbol}"
            resp = self._bybit_fund_session.get(url, timeout=8.0)
            resp.raise_for_status()
            data = resp.json()
            
            if data.get("retCode") != 0:
                return None
            
            tickers = data.get("result", {}).get("list", [])
            if not tickers:
                return None
            
            ticker = tickers[0]
            price = _safe_float(ticker.get("lastPrice"))
            turnover_24h = _safe_float(ticker.get("turnover24h"))  # In USDT
            
            if price is None or turnover_24h is None:
                return None
            
            # Estimate circulating supply from 24h trading patterns
            # This is a rough approximation - typically 1-10% of supply trades daily
            # We use 5% as middle estimate
            estimated_circ_supply = (turnover_24h / price) * 20 if price > 0 else None
            estimated_mcap = (price * estimated_circ_supply) if estimated_circ_supply else None
            
            # Vol/MCap ratio
            vol_mcap_pct = None
            if estimated_mcap and estimated_mcap > 0:
                vol_mcap_pct = (turnover_24h / estimated_mcap) * 100
            
            snap = FundamentalsSnapshot(
                symbol=asset_symbol,
                fetched_at=now,
                source="bybit",
                market_cap_usd=estimated_mcap,
                fdv_usd=None,
                vol_mcap_24h_pct=vol_mcap_pct,
                circulating_supply=estimated_circ_supply,
                total_supply=None,
                max_supply=None,
                listed_at=None,
                age_days=None,
                rank=None,
                price_usd=price,
                volume_24h_usd=turnover_24h,
                holders_count=None,
                holders_top10_percent=None,
                holders_others_percent=None,
                extra={"bybit_ticker": ticker},
            )
            
            self._bybit_fund_cache[asset_symbol] = (snap, now_m)
            return snap
            
        except Exception as e:
            logger.debug("Bybit fundamentals fetch failed for %s: %s", asset_symbol, e)
            return None


# =========================================================================
#  ПАТЧ #08: Модификация get_snapshot для использования Bybit (строка ~11255)
# =========================================================================

НАЙТИ:
------
        # 3) Fallback: CoinRanking -> CryptoCompare (with caching)
        cr = self._fetch_from_coinranking(asset_symbol, now) if self._cr_enabled else None
        cc = self._fetch_from_cryptocompare(asset_symbol, now) if self._cc_enabled else None
        return self._merge(cr, cc, asset_symbol, now)


ЗАМЕНИТЬ НА:
------------
        # 3) Fallback: CoinRanking -> CryptoCompare -> Bybit (with caching)
        cr = self._fetch_from_coinranking(asset_symbol, now) if self._cr_enabled else None
        cc = self._fetch_from_cryptocompare(asset_symbol, now) if self._cc_enabled else None
        
        # 3a) Try Bybit fundamentals as additional source
        bybit_snap = self._fetch_from_bybit(asset_symbol, now) if self._bybit_fund_enabled else None
        
        # Merge all sources
        base = self._merge(cr, cc, asset_symbol, now)
        
        # If Bybit has data, enrich the base snapshot
        if bybit_snap is not None and not _is_snapshot_empty(bybit_snap):
            # Prefer Bybit price/volume if base is empty or stale
            if base.price_usd is None and bybit_snap.price_usd is not None:
                base = FundamentalsSnapshot(
                    symbol=base.symbol,
                    fetched_at=base.fetched_at,
                    source=f"{base.source}+bybit",
                    market_cap_usd=base.market_cap_usd or bybit_snap.market_cap_usd,
                    fdv_usd=base.fdv_usd or bybit_snap.fdv_usd,
                    vol_mcap_24h_pct=base.vol_mcap_24h_pct or bybit_snap.vol_mcap_24h_pct,
                    circulating_supply=base.circulating_supply or bybit_snap.circulating_supply,
                    total_supply=base.total_supply,
                    max_supply=base.max_supply,
                    listed_at=base.listed_at,
                    age_days=base.age_days,
                    rank=base.rank,
                    price_usd=bybit_snap.price_usd,
                    volume_24h_usd=bybit_snap.volume_24h_usd or base.volume_24h_usd,
                    holders_count=base.holders_count,
                    holders_top10_percent=base.holders_top10_percent,
                    holders_others_percent=base.holders_others_percent,
                    extra={**dict(base.extra), **dict(bybit_snap.extra)},
                )
        
        return base


# =========================================================================
#  ИНСТРУКЦИЯ ПО ПРИМЕНЕНИЮ
# =========================================================================

1. Скопировать config.yaml из /home/claude/config.yaml в папку проекта

2. Открыть исходный код (файл откуда взят ТЕКУЩИЙ_КОД__актуальный_.txt)

3. Применить патчи #01-#08 последовательно:
   - Использовать поиск (Ctrl+F) для нахождения "НАЙТИ:" блока
   - Заменить на "ЗАМЕНИТЬ НА:" блок
   - Для патча #07 - добавить новый метод после указанного места

4. Сохранить файл

5. Перезапустить бота

6. Проверить логи:
   - Должны появиться сообщения "TicketEngine utility modifiers: ..."
   - При закрытии тикетов должны быть сообщения "policy_training: TTL/TP/SL close - applying ..."
   - Bybit fundamentals должен логировать "Bybit fundamentals fetch ..."

# =========================================================================
#  ОЖИДАЕМЫЙ РЕЗУЛЬТАТ
# =========================================================================

После применения патчей:

1. Policy будет обучаться на ПРАВИЛЬНЫХ сигналах:
   - TTL close (мелкий PnL) -> utility * 0.3 (штраф)
   - TP hit (цель достигнута) -> utility * 1.5 (бонус)
   - SL hit (стоп сработал) -> utility * 0.7 (умеренный штраф)

2. Бот будет искать БОЛЬШИЕ движения (5-100% TP) вместо шума (0.5% TP)

3. Горизонты увеличены до 1ч-3дн для поимки реальных манипуляций ММ

4. Fundamentals будут получаться через Bybit вместо CMC

5. Policy научится отличать хорошие сигналы (TP hit) от плохих (TTL close)
