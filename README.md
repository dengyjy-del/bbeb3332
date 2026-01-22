# Bybit Signals Bot (Scenarios + Episodes + kNN + GB Pipeline)

Бот мониторит выбранные фьючерсные пары на Bybit (USDT Perpetual / linear), в реальном времени собирает рыночные данные (трейды, стакан, ликвидации, OI, funding, basis, объёмы), рассчитывает набор признаков и публикует **сценарные сигналы** (LONG/SHORT идеи) с подробным snapshot.

Дополнительно бот:
- ведёт **базу эпизодов** (SQLite) для истории сигналов и признаков,
- использует **kNN-learning overlay** (по аналогам из истории),
- ведёт отдельную **GB-базу (GradientStore)** и готовит данные под обучение (outcomes + barrier-based labels),
- (опционально) запускает полный **GB-пайплайн**: разметка → датасет → обучение → предикт TP/SL → роутинг в 3 TG-бота (60/70/90).

> Важно: исследовательский инструмент. Не является финансовой рекомендацией. Всегда используйте риск-менеджмент.

---

## Что бот делает

### 1) Сбор данных (Bybit)

**WebSocket (V5):**
- `trade`: поток сделок (orderflow, delta)
- `orderbook` (depth=50): глубина, spread, imbalance, walls
- `liquidation`: ликвидации (агрегации по окнам)

**REST (периодически):**
- тикеры/статусы
- Open Interest (OI) и изменения
- funding rate, basis и динамика
- доп. поля состояния рынка

### 2) Feature Engineering (FeatureSet)

По каждому `symbol` строится `FeatureSet`, включающий (в типичном виде):

- **Price/Volume**: ретёрны 1m/3m/5m/15m/60m/180m/240m/1440m, `volume_24h`, `volume_spike_*`
- **Orderflow/Delta**: delta 5m/60m, cumulative delta 60m, CVD slope, divergence flags
- **Futures**: OI, ΔOI 5m/15m/60m, `oi_zscore`, funding+basis и их изменения, liquidation 1m
- **Orderbook**: bid/ask depth near, spread, imbalance, refill rate, wall persistence/pull
- **Context**: BTC ret/divergence/corr, HTF trend, volatility regime, capacity, расстояния до high/low и т.п.
- **Fundamentals (опционально)**: mcap/fdv/age/rank + `volume_24h_usd`, `vol_mcap_24h_pct`

### 3) Сценарный скоринг и DecisionEngine

Дальше:
- рассчитываются scores по сценариям,
- выбирается лучший сценарий при прохождении порогов,
- применяются фильтры ликвидности и антиспам,
- формируется `Signal` (текст + детали + snapshot),
- в `Signal.details` может быть вложен `episode_payload` (плоские фичи).

### 4) EpisodeStore + kNN overlay (Learning)

В `episode_store.sqlite` пишутся эпизоды (история сигналов и фич). После разметки эпизодов по будущим движениям kNN:
- ищет похожие эпизоды (neighbors),
- оценивает вероятности pump/dump,
- даёт ожидаемые экстремумы.

kNN — это **надстройка** поверх правил, а не замена сценарного детектора.

---

## Сигналы (Scenario Types)

1) **PUMP_START** (LONG) — ранний импульс вверх, подтверждение по объёму/OI/дельте/стакану.  
2) **PUMP_OVERHEAT** (SHORT/TP) — перегрев пампа, вероятность отката.  
3) **SILENT_ACCUMULATION** (LONG/inside) — признаки накопления при умеренной цене.  
4) **SILENT_DISTRIBUTION** (SHORT) — признаки разгрузки/давления предложения.  
5) **DUMP_START** (SHORT) — старт дампа на малых ТФ + подтверждения.  
6) **DUMP_OVERHEAT** (late/bounce risk) — дамп уже произошёл, риск отскока.  
7) **SHORT_TREND** — устойчивый даун-тренд без “взрыва”.  
8) **SHORT_SQUEEZE_RISK** — риск выноса вверх при crowded shorts.  
9) **LIQUIDATION_SLAM_SHORT** — удар ликвидациями (лонги) + импульс вниз.

---

## Структура сигнала (что вы увидите)

Каждый сигнал включает:
- заголовок: `SYMBOL — scenario (LONG/SHORT)` + `score`,
- ключевые причины (move/volume/OI/funding/basis/delta/ob),
- (опционально) fundamentals,
- (опционально) Learning(kNN),
- Context: HTF/regime/liquidity/spread_risk/capacity + style/stage/TTL,
- Components: `trend / orderflow / OI / liq`,
- Snapshot: диагностическая карточка (plain text),
- `details.episode_payload`: плоский payload фич (важно для GradientStore/GB).

---

## Данные для обучения: GradientStore (Step 5)

`gradient_store.sqlite` — отдельная база под GBDT-пайплайн.

### Таблица `episodes`
Цель — хранить **строго** фичи `gb.01..gb.59` + служебные поля:
- `timestamp_ms`
- `entry_price`
- `oi_usdt`
- `oi_over_vol24h`

Эпизоды пишутся на событие `on_signal(...)`, а `tick(...)` обслуживает очередь будущих цен/сроков созревания.

### Таблица `outcomes` (или `episode_outcomes`)
Хранит по каждому эпизоду и горизонту **MFE/MAE**:
- горизонты: `5/15/60/240/1440` минут
- `mfe_pct` (max favorable excursion)
- `mae_pct` (max adverse excursion)

### Таблица `barrier_labels` (или `barrier_grid`)
Barrier-based метки на сетке TP/SL:
- `tp_pct`, `sl_pct`, `horizon_min`, `side`
- `label_win` (TP hit before SL)
- **консервативное правило**: если в одной свече достигнуты TP и SL — считаем `lose`.

---

## GB Pipeline (опционально, но целевой)

Пайплайн разбит на сервисы (файлы указаны в ТЗ):

1) `gb/labeler.py`  
   Забирает эпизоды без outcomes, тянет свечи, считает MFE/MAE и barrier-labels, пишет в `outcomes`/`barrier_labels`.

2) `gb/dataset.py`  
   Сборка датасета из SQLite:
   - `X`: 59 фич (+ опционально служебные)
   - `Y`: MFE/MAE регрессии и/или barrier win/lose классификация

3) `gb/trainer.py`  
   Обучает модели (CatBoost):
   - регрессии MFE/MAE (в т.ч. квантильные/по горизонтам),
   - классификатор `P(TP before SL)` (TP/SL подаются как входные параметры),
   - сохраняет артефакты: `models/gb/*.cbm` + `metadata.json`.

4) `gb/monitor.py`  
   Rolling-статистика качества по Bot60/Bot70/Bot90, триггеры retrain.

5) `gb/predictor.py`  
   На вход свежий `episode_payload` → на выход:
   - `side`, `H`,
   - прогноз MFE/MAE,
   - построение `TP/SL`,
   - `p_win = P(TP before SL)`.

6) `gb/router.py`  
   Роутит сообщение в один/несколько TG-ботов по порогам:
   - Bot60: `P >= T60`
   - Bot70: `P >= T70`
   - Bot90: `P >= T90`
   Параллельно пишет событие в monitor.

### Интеграция в runtime (main loop)
Порядок в цикле (как в ТЗ):
1) `gradient_store.tick(...)`
2) `gb_labeler.tick(...)`
3) `gb_trainer.maybe_train(...)`
4) на каждом сигнале:
   - `gb_predictor.predict(...)`
   - `gb_router.route_and_send(...)`

---

## Outputs

Поддерживаются:
- **Console**: stdout
- **File**: лог в файл
- **Telegram (legacy)**: один токен/чат через `output.*`
- **Telegram GB (3 бота)**: секция `telegram_gb` (Bot60/Bot70/Bot90)

---

## Установка

### 1) Python venv (Windows PowerShell)
```powershell
cd "C:\Users\Administrator\PycharmProjects\Salesdlya TG GUI"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
