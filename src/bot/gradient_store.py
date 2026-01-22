# src/bot/gradient_store.py
from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .config import Settings
from .models import Signal

logger = logging.getLogger(__name__)

_EPS = 1e-12

# ============================================================
# helpers
# ============================================================


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _utc_ms(dt: Optional[datetime] = None) -> int:
    d = dt or _utc_now()
    return int(d.timestamp() * 1000)


def _utc_s() -> int:
    return int(time.time())


def _as_enum_value(x: Any, default: str = "na") -> str:
    try:
        v = getattr(x, "value", None)
        if isinstance(v, str) and v:
            return v
    except Exception:
        pass
    if x is None:
        return default
    s = str(x).strip()
    return s if s else default


def _sf(x: Any, default: float = 0.0) -> float:
    try:
        if x is None:
            return float(default)
        if isinstance(x, bool):
            return float(default)
        v = float(x)
        if v != v:  # NaN
            return float(default)
        if v in (float("inf"), float("-inf")):
            return float(default)
        return v
    except Exception:
        return float(default)


def _si(x: Any, default: int = 0) -> int:
    try:
        if x is None:
            return int(default)
        if isinstance(x, bool):
            return int(default)
        return int(float(x))
    except Exception:
        return int(default)


def _get(payload: Any, key: str, default: Any = None) -> Any:
    """
    Get by exact key OR dotted-path (payload["a"]["b"]).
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


def _safe_ratio(num: Optional[float], den: Optional[float], *, eps: float = _EPS) -> Optional[float]:
    if num is None or den is None:
        return None
    d = float(den)
    if abs(d) <= eps:
        d = eps
    return float(num) / d


def _abs_diff_ge(a: Optional[float], b: Optional[float], thr: float) -> bool:
    if a is None or b is None:
        return False
    try:
        return abs(float(a) - float(b)) >= float(thr)
    except Exception:
        return False


def _rel_diff_ge(a: Optional[float], b: Optional[float], thr_rel: float, *, eps: float = _EPS) -> bool:
    if a is None or b is None:
        return False
    try:
        denom = abs(float(b))
        if denom <= eps:
            denom = eps
        return abs(float(a) - float(b)) / denom >= float(thr_rel)
    except Exception:
        return False


def _jsonify_scalar_or_text(v: Any) -> Any:
    """
    Для таблицы episodes допускаем только скаляры/текст.
    Если прилетает list/dict — сериализуем в компактный JSON (TEXT).
    """
    if v is None:
        return None
    if isinstance(v, (int, float, str)):
        return v
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, (list, dict, tuple)):
        try:
            return json.dumps(v, ensure_ascii=False, separators=(",", ":"))
        except Exception:
            return str(v)
    return str(v)


def _table_exists(conn: sqlite3.Connection, table: str) -> bool:
    try:
        r = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name=? LIMIT 1",
            (table,),
        ).fetchone()
        return r is not None
    except Exception:
        return False


def _table_columns(conn: sqlite3.Connection, table: str) -> Dict[str, str]:
    try:
        rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
        # row fields: cid, name, type, notnull, dflt_value, pk
        return {str(r[1]): str(r[2]) for r in rows}
    except Exception:
        return {}


def _table_info(conn: sqlite3.Connection, table: str) -> Dict[str, Dict[str, Any]]:
    """
    Returns: col_name -> {"type":..., "notnull":0/1, "dflt_value":..., "pk":0/1}
    """
    out: Dict[str, Dict[str, Any]] = {}
    try:
        rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
        for r in rows or []:
            name = str(r[1])
            out[name] = {
                "type": str(r[2]) if r[2] is not None else "",
                "notnull": int(r[3] or 0),
                "dflt_value": r[4],
                "pk": int(r[5] or 0),
            }
    except Exception:
        return {}
    return out


def _table_sql(conn: sqlite3.Connection, table: str) -> str:
    try:
        r = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name=? LIMIT 1",
            (table,),
        ).fetchone()
        if r and r[0]:
            return str(r[0])
    except Exception:
        pass
    return ""


def _has_default(dflt_value: Any) -> bool:
    if dflt_value is None:
        return False
    s = str(dflt_value).strip()
    return bool(s)


def _coltype_for_add(old_type: str) -> str:
    """
    PRAGMA table_info.type does not include NOT NULL/DEFAULT constraints, so it's safe for ALTER TABLE ADD COLUMN.
    If it is empty -> default to TEXT.
    """
    t = (old_type or "").strip()
    return t if t else "TEXT"


def _parse_json_list2(v: Any) -> Optional[Tuple[float, float]]:
    """
    Accepts JSON TEXT like "[123,456]" or python list/tuple.
    Returns (L,S) if can parse, else None.
    """
    try:
        if v is None:
            return None
        if isinstance(v, (list, tuple)) and len(v) >= 2:
            return float(_sf(v[0], 0.0)), float(_sf(v[1], 0.0))
        if isinstance(v, str):
            s = v.strip()
            if not s:
                return None
            if s.startswith("[") and s.endswith("]"):
                arr = json.loads(s)
                if isinstance(arr, list) and len(arr) >= 2:
                    return float(_sf(arr[0], 0.0)), float(_sf(arr[1], 0.0))
        return None
    except Exception:
        return None


def _ensure_columns(conn: sqlite3.Connection, table: str, required: Sequence[Tuple[str, str]]) -> None:
    """
    Idempotent additive migration: add missing columns with ALTER TABLE.
    Does NOT attempt to change types or constraints.
    """
    cols = _table_columns(conn, table)
    for name, typ in required:
        if name in cols:
            continue
        try:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {typ};")
        except Exception as e:
            # If startup races or column already exists in another thread/process, ignore safely.
            logger.debug("GradientStore ALTER TABLE add column failed: %s.%s (%s)", table, name, e)


def _find_project_root(start_file: Path) -> Path:
    """
    Resolve project root consistently for all components.
    We prefer a directory that contains:
      - config.yaml (project-level config)
      - src/ (source tree)
    Fallbacks: pyproject.toml / .git
    Finally: .../root where this file is under root/src/bot/...
    """
    try:
        start = start_file.resolve()
    except Exception:
        start = start_file

    # check parents from nearest to farthest
    for p in [start.parent, *start.parents]:
        try:
            if (p / "src").is_dir() and (p / "config.yaml").is_file():
                return p
            if (p / "pyproject.toml").is_file():
                return p
            if (p / ".git").exists():
                return p
        except Exception:
            continue

    # structural fallback: root/src/bot/gradient_store.py -> parents[2] == root
    try:
        return start.parents[2]
    except Exception:
        return start.parent


# ============================================================
# episodes schema (GB features) + explicit liq_15m columns + long/short columns
# ============================================================

_EP_EXTRA_COLS: List[Tuple[str, str]] = [
    ("ls_buy_ratio", "REAL"),
    ("ls_sell_ratio", "REAL"),
    ("liq_15m_long_usdt", "REAL"),
    ("liq_15m_short_usdt", "REAL"),
    ("liq_15m_total_usdt", "REAL"),
]

_GB_COLS: List[Tuple[str, str]] = [
    ("gb_01_symbol", "TEXT"),
    ("gb_02_scenario", "TEXT"),
    ("gb_03_ts_iso", "TEXT"),
    ("gb_04_move_60m_pct", "REAL"),
    ("gb_05_move_180m_pct", "REAL"),
    ("gb_06_vol_spike_5m", "REAL"),
    ("gb_07_funding_pct", "REAL"),
    ("gb_08_oi_change_60m_pct", "REAL"),
    ("gb_09_corr_btc", "REAL"),
    ("gb_10_mcap_usd", "REAL"),
    ("gb_11_age_days", "REAL"),
    ("gb_12_rank", "REAL"),
    ("gb_13_btc_ret_5m_pct", "REAL"),
    ("gb_14_alt_btc_div_1h_pct", "REAL"),
    ("gb_15_corr_short", "REAL"),
    ("gb_16_vol_regime", "TEXT"),
    ("gb_17_reserved", "TEXT"),
    ("gb_18_ret_1m_3m_5m_pct", "TEXT"),
    ("gb_19_ret_15m_60m_pct", "TEXT"),
    ("gb_20_ret_4h_24h_pct", "TEXT"),
    ("gb_21_vol24h_bybit_usdt", "REAL"),
    ("gb_22_vol_spike_1m_5m_15m", "TEXT"),
    ("gb_23_poc_location", "REAL"),
    ("gb_24_compression", "REAL"),
    ("gb_25_volume_to_range_ratio", "REAL"),
    ("gb_26_price_impact", "REAL"),
    ("gb_27_atr_15m", "REAL"),
    ("gb_28_sigma_15m", "REAL"),
    ("gb_29_delta_5m", "REAL"),
    ("gb_30_delta_60m", "REAL"),
    ("gb_31_cum_delta_60m", "REAL"),
    ("gb_32_cvd_slope_30m_60m", "TEXT"),
    ("gb_33_div_flags", "REAL"),
    ("gb_34_oi_contracts", "REAL"),
    ("gb_35_d_oi_5m_15m_60m_pct", "TEXT"),
    ("gb_36_oi_z", "REAL"),
    ("gb_37_oi_to_price_15m_60m", "TEXT"),
    ("gb_38_oi_acc", "REAL"),
    ("gb_39_funding_pct_repeat", "REAL"),
    ("gb_40_d_funding_30m", "REAL"),
    ("gb_41_turn", "TEXT"),
    ("gb_42_basis_pct", "REAL"),
    ("gb_43_d_basis_15m", "REAL"),
    ("gb_44_liq_15m_L_S_usdt", "TEXT"),
    ("gb_45_wall_persist_bid_ask_s", "TEXT"),
    ("gb_46_wall_pull", "REAL"),
    ("gb_47_dist_to_high_low", "TEXT"),
    ("gb_48_breakout_pressure", "REAL"),
    ("gb_49_bid_depth_usdt", "REAL"),
    ("gb_50_ask_depth_usdt", "REAL"),
    ("gb_51_spread_pct", "REAL"),
    ("gb_52_imbalance", "REAL"),
    ("gb_53_refill_rate", "REAL"),
    ("gb_54_htf_trend", "TEXT"),
    ("gb_55_htf_ret_4h_24h_pct", "TEXT"),
    ("gb_56_capacity_usdt", "REAL"),
    ("gb_57_fdv_usd", "REAL"),
    ("gb_58_vol24h_cmc_usd", "REAL"),
    ("gb_59_vol_mcap_24h_pct", "REAL"),
]


def _episodes_schema_sql(table: str) -> str:
    extra_cols = ",".join([f"{name} {typ}" for name, typ in _EP_EXTRA_COLS])
    gb_cols = ",".join([f"{name} {typ}" for name, typ in _GB_COLS])
    idx_name = f"idx_{table}_symbol_scenario_ts"
    return f"""
    CREATE TABLE IF NOT EXISTS {table} (
      timestamp_ms INTEGER NOT NULL,
      entry_price REAL,
      oi_usdt REAL,
      oi_over_vol24h REAL,
      {extra_cols},
      {gb_cols},
      PRIMARY KEY (timestamp_ms, gb_01_symbol, gb_02_scenario)
    );

    CREATE INDEX IF NOT EXISTS {idx_name}
      ON {table}(gb_01_symbol, gb_02_scenario, timestamp_ms);
    """


# ============================================================
# price_points v2
# ============================================================

_PRICE_POINTS_V2_SQL = """
CREATE TABLE IF NOT EXISTS price_points (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  symbol TEXT NOT NULL,
  scenario TEXT NOT NULL,
  timestamp_ms INTEGER NOT NULL,
  horizon_minutes INTEGER NOT NULL,
  due_ts_ms INTEGER NOT NULL,

  entry_price REAL,
  observed_price REAL,
  observed_ts_ms INTEGER,

  status TEXT NOT NULL DEFAULT 'pending',
  attempts INTEGER NOT NULL DEFAULT 0,
  last_try_ts_ms INTEGER,
  last_error TEXT,

  created_at INTEGER NOT NULL,

  UNIQUE(symbol, scenario, timestamp_ms, horizon_minutes)
);

CREATE INDEX IF NOT EXISTS idx_price_points_due_status
  ON price_points(status, due_ts_ms);

CREATE INDEX IF NOT EXISTS idx_price_points_symbol_due
  ON price_points(symbol, due_ts_ms);
"""


# ============================================================
# outcomes / barrier_labels schemas
# ============================================================

# IMPORTANT:
#  - computed_at is in milliseconds
#  - provide DEFAULT to prevent NOT NULL failures when some writer omits the field
#  - SQLite DEFAULT expression uses seconds; multiply to ms
_COMPUTED_AT_MS_DEFAULT_SQL = "DEFAULT (CAST(strftime('%s','now') AS INTEGER)*1000)"


def _outcomes_schema_sql(table: str) -> str:
    idx1 = f"idx_{table}_symbol_ts"
    idx2 = f"idx_{table}_status"
    return f"""
    CREATE TABLE IF NOT EXISTS {table} (
      symbol TEXT NOT NULL,
      scenario TEXT NOT NULL,
      timestamp_ms INTEGER NOT NULL,
      horizon_minutes INTEGER NOT NULL,

      entry_price REAL,
      max_price REAL,
      min_price REAL,
      max_up_pct REAL,
      max_down_pct REAL,

      last_price REAL,
      last_ts_ms INTEGER,

      status TEXT NOT NULL DEFAULT 'done',
      error TEXT,

      computed_at INTEGER NOT NULL {_COMPUTED_AT_MS_DEFAULT_SQL},

      PRIMARY KEY (symbol, scenario, timestamp_ms, horizon_minutes)
    );

    CREATE INDEX IF NOT EXISTS {idx1}
      ON {table}(symbol, timestamp_ms);

    CREATE INDEX IF NOT EXISTS {idx2}
      ON {table}(status);
    """


def _barrier_labels_schema_sql(table: str) -> str:
    idx1 = f"idx_{table}_symbol_ts"
    idx2 = f"idx_{table}_side_h"
    return f"""
    CREATE TABLE IF NOT EXISTS {table} (
      symbol TEXT NOT NULL,
      scenario TEXT NOT NULL,
      timestamp_ms INTEGER NOT NULL,
      horizon_minutes INTEGER NOT NULL,

      side TEXT NOT NULL,
      tp_pct REAL NOT NULL,
      sl_pct REAL NOT NULL,

      label INTEGER NOT NULL,
      decided_by TEXT NOT NULL,
      hit_kind TEXT,              -- optional convenience: 'tp'|'sl'|'both'|'none' (mirror of decided_by)
      touch_ts_ms INTEGER,

      computed_at INTEGER NOT NULL {_COMPUTED_AT_MS_DEFAULT_SQL},

      PRIMARY KEY (symbol, scenario, timestamp_ms, horizon_minutes, side, tp_pct, sl_pct)
    );

    CREATE INDEX IF NOT EXISTS {idx1}
      ON {table}(symbol, timestamp_ms);

    CREATE INDEX IF NOT EXISTS {idx2}
      ON {table}(side, horizon_minutes);
    """


# ============================================================
# stats
# ============================================================


@dataclass
class GradientStoreStats:
    seen_signals: int = 0
    payload_missing: int = 0
    inserted: int = 0
    duplicates: int = 0
    errors: int = 0

    # future-price tracking
    price_tasks_enqueued: int = 0
    price_tasks_completed: int = 0
    price_tasks_failed: int = 0
    price_tasks_skipped_no_price: int = 0

    # outcomes/labels
    outcomes_computed: int = 0
    outcomes_failed: int = 0
    barrier_rows_written: int = 0
    barrier_failed: int = 0


# ============================================================
# GradientStore
# ============================================================


class GradientStore:
    """
    episodes table contains:
      - timestamp_ms
      - entry_price
      - oi_usdt
      - oi_over_vol24h
      - ls_buy_ratio / ls_sell_ratio
      - liq_15m_long_usdt / liq_15m_short_usdt / liq_15m_total_usdt
      - gb_01..gb_59 columns

    Additionally:
      - outcomes: MFE/MAE per horizon
      - barrier_labels: TP/SL grid (first-touch)

    NOTE:
      - computed_at is stored in milliseconds.
      - schema migration ensures computed_at has a DEFAULT (ms) OR rebuilds table if drifted to NOT NULL without default.
    """

    _DEFAULT_TP_GRID_PCT: List[float] = [1.0, 2.0, 3.0, 5.0, 8.0, 13.0, 21.0]
    _DEFAULT_SL_GRID_PCT: List[float] = [0.5, 1.0, 2.0, 3.0, 5.0, 8.0]

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        gs = getattr(settings, "gradient_store", None)

        self._enabled = bool(getattr(gs, "enabled", False)) if gs else False
        self._db_path = str(getattr(gs, "db_path", "data/gradient_store.sqlite")) if gs else "data/gradient_store.sqlite"

        self._features_version = str(getattr(gs, "features_version", "v1") or "v1") if gs else "v1"

        # anti-spam/dedup
        self._dedup_window_seconds = int(getattr(gs, "dedup_window_seconds", 60)) if gs else 60
        self._esc_min_time_seconds = int(getattr(gs, "esc_min_time_seconds", 5)) if gs else 5
        self._esc_oi_change_abs_percent = float(getattr(gs, "esc_oi_change_abs_percent", 1.5)) if gs else 1.5
        self._esc_oi_zscore_abs = float(getattr(gs, "esc_oi_zscore_abs", 1.0)) if gs else 1.0
        self._esc_vol_spike_ratio = float(getattr(gs, "esc_vol_spike_ratio", 1.5)) if gs else 1.5
        self._esc_price_move_abs_percent = float(getattr(gs, "esc_price_move_abs_percent", 0.5)) if gs else 0.5
        self._esc_liq_burst_usdt = float(getattr(gs, "esc_liq_burst_usdt", 50_000.0)) if gs else 50_000.0
        self._esc_depth_refill_rate_rel = float(getattr(gs, "esc_depth_refill_rate_rel", 0.5)) if gs else 0.5

        # diagnostics
        self._log_insert_attempts = bool(getattr(gs, "log_insert_attempts", False)) if gs else False
        self._log_payload_missing = bool(getattr(gs, "log_payload_missing", True)) if gs else True
        self._log_duplicate_reasons = bool(getattr(gs, "log_duplicate_reasons", True)) if gs else True

        # --- future-price tracking ---
        pt_enabled = None
        if gs is not None:
            pt_enabled = getattr(gs, "track_future_prices", None)
            if pt_enabled is None:
                pt_enabled = getattr(gs, "price_tracking_enabled", None)
        if pt_enabled is None:
            pt_enabled = True
        self._price_tracking_enabled = bool(pt_enabled)

        pt_horizons = None
        if gs is not None:
            pt_horizons = getattr(gs, "horizons_minutes", None)
            if pt_horizons is None:
                pt_horizons = getattr(gs, "price_tracking_horizons_minutes", None)
        self._price_tracking_horizons_minutes = self._parse_horizons_minutes(
            pt_horizons,
            default=[5, 15, 60, 240, 1440],
        )

        pt_batch = None
        if gs is not None:
            pt_batch = getattr(gs, "tick_batch_size", None)
            if pt_batch is None:
                pt_batch = getattr(gs, "price_tracking_max_per_tick", None)
        self._price_tracking_max_per_tick = max(1, int(_si(pt_batch, 50) or 50))

        pt_rest_fb = getattr(gs, "price_tracking_rest_fallback", None) if gs is not None else None
        if pt_rest_fb is None:
            pt_rest_fb = True
        self._price_tracking_rest_fallback = bool(pt_rest_fb)

        cfg_max_attempts = getattr(gs, "max_task_attempts", None) if gs is not None else None
        self._max_task_attempts = int(_si(cfg_max_attempts, 30) or 30)
        self._backoff_base_ms = 2_000
        self._backoff_cap_ms = 60_000

        # --- outcomes/labeling (legacy; обычно выключено) ---
        labeling = getattr(gs, "labeling", None) if gs else None
        self._labeling_enabled = bool(getattr(labeling, "enabled", False)) if labeling else False
        self._label_per_tick = int(getattr(labeling, "label_per_tick", 3)) if labeling else 3
        self._label_every_seconds = float(getattr(labeling, "label_every_seconds", 15.0)) if labeling else 15.0

        self._label_horizons_minutes = self._parse_horizons_minutes(
            getattr(labeling, "horizons_minutes", None) if labeling else None,
            default=self._price_tracking_horizons_minutes or [5, 15, 60, 240, 1440],
        )

        self._kline_interval_minutes = 1
        self._max_candles_limit = int(getattr(labeling, "max_candles_limit", 5000)) if labeling else 5000

        self._tp_grid_pct = self._DEFAULT_TP_GRID_PCT[:]
        self._sl_grid_pct = self._DEFAULT_SL_GRID_PCT[:]

        # Exchange categories (Bybit-compatible; safe fallback for other APIs)
        by = getattr(settings, "bybit", None)
        self._cat_perp = str(getattr(by, "category_perp", "linear") or "linear").strip()
        self._cat_spot = str(getattr(by, "category_spot", "spot") or "spot").strip()

        self._lock = threading.Lock()
        self._conn: Optional[sqlite3.Connection] = None
        self._stats = GradientStoreStats()
        self._last_label_tick_s: float = 0.0

        if not self._enabled:
            logger.info("GradientStore disabled (gradient_store.enabled=false).")
            return

        self._init_db()

    @staticmethod
    def _parse_horizons_minutes(v: Any, *, default: List[int]) -> List[int]:
        if v is None:
            return list(default)
        if isinstance(v, (list, tuple)):
            out: List[int] = []
            for x in v:
                n = _si(x, 0)
                if n > 0:
                    out.append(n)
            return out or list(default)
        if isinstance(v, str):
            parts = [p.strip() for p in v.split(",") if p.strip()]
            out2: List[int] = []
            for p in parts:
                try:
                    n = int(float(p))
                    if n > 0:
                        out2.append(n)
                except Exception:
                    continue
            return out2 or list(default)
        return list(default)

    @property
    def enabled(self) -> bool:
        return bool(self._enabled and self._conn is not None)

    @property
    def stats(self) -> GradientStoreStats:
        return self._stats

    def _resolve_db_path(self) -> Path:
        """
        IMPORTANT: resolve relative db_path from PROJECT ROOT (not from src/).
        This eliminates the split-brain bug where some components write to:
          <root>/data/...
        while others write to:
          <root>/src/data/...
        """
        raw = os.path.expandvars(str(self._db_path or "")).strip() or "data/gradient_store.sqlite"
        p = Path(raw).expanduser()

        if p.is_absolute():
            return p.resolve()

        project_root = _find_project_root(Path(__file__))
        return (project_root / p).resolve()

    # ============================================================
    # DB init/migrations
    # ============================================================

    def _init_db(self) -> None:
        path = self._resolve_db_path()
        path.parent.mkdir(parents=True, exist_ok=True)

        conn = sqlite3.connect(str(path), check_same_thread=False)
        conn.row_factory = sqlite3.Row

        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA temp_store=MEMORY;")
            conn.execute("PRAGMA busy_timeout=5000;")
        except Exception as e:
            logger.debug("GradientStore PRAGMA failed (non-fatal): %s", e)

        # schema / migrations
        self._migrate_to_current_schema(conn)

        # outcomes / barrier labels tables (with computed_at DEFAULT in ms)
        self._ensure_outcomes_schema(conn)
        self._ensure_barrier_labels_schema(conn)

        # optional meta table for versioning
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS meta (
                  k TEXT PRIMARY KEY,
                  v TEXT
                );
                """
            )
            conn.execute("INSERT OR REPLACE INTO meta(k,v) VALUES('features_version', ?)", (self._features_version,))
        except Exception:
            pass

        conn.commit()
        self._conn = conn

        try:
            logger.info(
                "GradientStore DB ready: %s (configured db_path=%s)",
                str(path),
                str(self._db_path),
            )
        except Exception:
            logger.info("GradientStore DB ready: %s", str(path))

    def _migrate_to_current_schema(self, conn: sqlite3.Connection) -> None:
        """
        Ensures:
          - episodes: current required columns (rebuild if legacy)
          - price_points: v2 schema
        """
        if not _table_exists(conn, "episodes"):
            conn.executescript(_episodes_schema_sql("episodes"))
        else:
            cols = _table_columns(conn, "episodes")
            sql = _table_sql(conn, "episodes").upper()

            is_old = any(k in cols for k in ("payload_json", "episode_id", "score", "features_version", "created_at"))
            has_pk = "PRIMARY KEY" in sql
            has_core = all(k in cols for k in ("timestamp_ms", "entry_price", "oi_usdt", "oi_over_vol24h"))
            has_gb_min = all(k in cols for k in ("gb_01_symbol", "gb_02_scenario", "gb_03_ts_iso"))

            if is_old or (not has_pk) or (not has_core) or (not has_gb_min):
                logger.warning("GradientStore: migrating episodes table to current schema...")
                self._migrate_episodes_data_best_effort(conn, old_cols=cols)

            _ensure_columns(conn, "episodes", _EP_EXTRA_COLS)
            _ensure_columns(conn, "episodes", _GB_COLS)

            try:
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_episodes_symbol_scenario_ts ON episodes(gb_01_symbol, gb_02_scenario, timestamp_ms);"
                )
            except Exception:
                pass

        # price_points v2
        if _table_exists(conn, "price_points"):
            cols_pp = _table_columns(conn, "price_points")
            is_old_pp = "episode_id" in cols_pp
            has_v2 = all(k in cols_pp for k in ("symbol", "scenario", "timestamp_ms", "horizon_minutes", "due_ts_ms"))
            if is_old_pp or (not has_v2):
                try:
                    conn.execute("DROP TABLE IF EXISTS price_points;")
                except Exception:
                    pass
        conn.executescript(_PRICE_POINTS_V2_SQL)

    def _migrate_episodes_data_best_effort(self, conn: sqlite3.Connection, *, old_cols: Dict[str, str]) -> None:
        try:
            conn.execute("DROP TABLE IF EXISTS episodes_new;")
        except Exception:
            pass
        conn.executescript(_episodes_schema_sql("episodes_new"))

        can_read_payload = "payload_json" in old_cols
        can_read_ts = "timestamp_ms" in old_cols
        can_read_symbol = "symbol" in old_cols
        can_read_scenario = "scenario" in old_cols

        inserted = 0

        if can_read_payload and can_read_ts:
            try:
                cur = conn.execute(
                    "SELECT timestamp_ms, symbol, scenario, payload_json FROM episodes ORDER BY timestamp_ms ASC"
                )
                batch: List[Tuple[Any, ...]] = []
                for r in cur:
                    ts_ms = _si(r["timestamp_ms"], 0)
                    sym = str(r["symbol"] or "").strip() if can_read_symbol else ""
                    scn = str(r["scenario"] or "").strip() if can_read_scenario else ""
                    pj = r["payload_json"]

                    try:
                        payload = json.loads(pj) if isinstance(pj, str) and pj else {}
                    except Exception:
                        payload = {}

                    row = self._extract_episode_row_from_payload(
                        payload=payload,
                        ts_ms=ts_ms,
                        fallback_symbol=sym,
                        fallback_scenario=scn,
                    )
                    if row is None:
                        continue

                    batch.append(tuple(row.get(c) for c in self._episodes_columns_order()))
                    if len(batch) >= 500:
                        conn.executemany(self._episodes_insert_sql("episodes_new"), batch)
                        inserted += len(batch)
                        batch = []

                if batch:
                    conn.executemany(self._episodes_insert_sql("episodes_new"), batch)
                    inserted += len(batch)

            except Exception as e:
                logger.warning("GradientStore migration: payload_json replay failed: %s", e)
        else:
            logger.warning(
                "GradientStore migration: old episodes schema cannot be replayed (missing payload_json/timestamp_ms). "
                "Old episodes data will be dropped to enforce current schema."
            )

        try:
            conn.execute("DROP TABLE IF EXISTS episodes_old;")
        except Exception:
            pass
        try:
            conn.execute("ALTER TABLE episodes RENAME TO episodes_old;")
        except Exception:
            pass
        conn.execute("ALTER TABLE episodes_new RENAME TO episodes;")
        try:
            conn.execute("DROP TABLE IF EXISTS episodes_old;")
        except Exception:
            pass

        try:
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_episodes_symbol_scenario_ts ON episodes(gb_01_symbol, gb_02_scenario, timestamp_ms);"
            )
        except Exception:
            pass

        logger.warning("GradientStore migration complete. Reinserted episodes: %s", inserted)

    # ----------------------------
    # Outcomes schema migration
    # ----------------------------

    def _ensure_outcomes_schema(self, conn: sqlite3.Connection) -> None:
        """
        страховка: outcomes.computed_at должен иметь DEFAULT (ms) или хотя бы не блокировать вставки.
        Логика:
          - если таблицы нет -> создаём правильную
          - если computed_at нет -> ADD COLUMN ... NOT NULL DEFAULT (ms)
          - если computed_at есть, NOT NULL, но DEFAULT отсутствует -> rebuild таблицу с DEFAULT,
            сохраняя дополнительные колонки (best-effort)
        """
        table = "outcomes"
        if not _table_exists(conn, table):
            conn.executescript(_outcomes_schema_sql(table))
            return

        info = _table_info(conn, table)
        cols = set(info.keys())

        # Ensure some commonly-used columns exist (additive)
        required_additive: List[Tuple[str, str]] = [
            ("entry_price", "REAL"),
            ("max_price", "REAL"),
            ("min_price", "REAL"),
            ("max_up_pct", "REAL"),
            ("max_down_pct", "REAL"),
            ("last_price", "REAL"),
            ("last_ts_ms", "INTEGER"),
            ("status", "TEXT NOT NULL DEFAULT 'done'"),
            ("error", "TEXT"),
        ]
        _ensure_columns(conn, table, required_additive)

        if "computed_at" not in cols:
            try:
                conn.execute(
                    f"ALTER TABLE {table} ADD COLUMN computed_at INTEGER NOT NULL {_COMPUTED_AT_MS_DEFAULT_SQL};"
                )
            except Exception as e:
                logger.debug("GradientStore: add outcomes.computed_at failed (non-fatal): %s", e)
            return

        ca = info.get("computed_at", {})
        notnull = int(ca.get("notnull") or 0)
        dflt = ca.get("dflt_value")
        if notnull == 1 and not _has_default(dflt):
            self._rebuild_table_with_computed_at_default(
                conn=conn,
                table=table,
                create_sql=_outcomes_schema_sql,
            )

    # ----------------------------
    # Barrier labels schema migration (with computed_at insurance)
    # ----------------------------

    def _ensure_barrier_labels_schema(self, conn: sqlite3.Connection) -> None:
        """
        страховка: barrier_labels.computed_at должен иметь DEFAULT (ms) или хотя бы не блокировать вставки.
        Логика:
          - если таблицы нет -> создаём правильную
          - если computed_at нет -> ADD COLUMN ... NOT NULL DEFAULT (ms)
          - если computed_at есть, NOT NULL, но DEFAULT отсутствует -> rebuild таблицу с DEFAULT,
            сохраняя дополнительные колонки (best-effort)
        """
        table = "barrier_labels"
        if not _table_exists(conn, table):
            conn.executescript(_barrier_labels_schema_sql(table))
            return

        # minimal additive columns (non-breaking)
        required_additive: List[Tuple[str, str]] = [
            ("decided_by", "TEXT"),
            ("hit_kind", "TEXT"),
            ("touch_ts_ms", "INTEGER"),
        ]
        _ensure_columns(conn, table, required_additive)

        info = _table_info(conn, table)
        cols = set(info.keys())

        if "computed_at" not in cols:
            try:
                conn.execute(
                    f"ALTER TABLE {table} ADD COLUMN computed_at INTEGER NOT NULL {_COMPUTED_AT_MS_DEFAULT_SQL};"
                )
            except Exception as e:
                logger.debug("GradientStore: add barrier_labels.computed_at failed (non-fatal): %s", e)
            return

        ca = info.get("computed_at", {})
        notnull = int(ca.get("notnull") or 0)
        dflt = ca.get("dflt_value")
        if notnull == 1 and not _has_default(dflt):
            self._rebuild_table_with_computed_at_default(
                conn=conn,
                table=table,
                create_sql=_barrier_labels_schema_sql,
            )

    def _rebuild_table_with_computed_at_default(
        self,
        *,
        conn: sqlite3.Connection,
        table: str,
        create_sql: Any,
    ) -> None:
        """
        Generic rebuild:
          - creates <table>_new using create_sql (must include computed_at with DEFAULT ms)
          - adds back extra columns that existed in old table but are not in new schema (best-effort, nullable)
          - copies intersection columns
          - swaps tables
        """
        tmp = f"{table}_new"
        old = f"{table}_old"

        try:
            conn.execute("BEGIN IMMEDIATE;")
        except Exception:
            # DB busy: still attempt best-effort; SQLite will autocommit statements.
            pass

        try:
            try:
                conn.execute(f"DROP TABLE IF EXISTS {tmp};")
            except Exception:
                pass

            conn.executescript(create_sql(tmp))

            old_info = _table_info(conn, table)
            new_info = _table_info(conn, tmp)

            old_cols = list(old_info.keys())
            new_cols = list(new_info.keys())

            # Preserve extra columns from old that aren't present in the new base schema.
            extras = [c for c in old_cols if c not in new_cols]
            for c in extras:
                typ = _coltype_for_add(str(old_info.get(c, {}).get("type") or ""))
                try:
                    conn.execute(f"ALTER TABLE {tmp} ADD COLUMN {c} {typ};")
                except Exception:
                    pass

            # Refresh new columns after adding extras
            new_cols2 = list(_table_columns(conn, tmp).keys())
            common = [c for c in old_cols if c in new_cols2]

            if common:
                col_list = ", ".join(common)
                conn.execute(f"INSERT INTO {tmp} ({col_list}) SELECT {col_list} FROM {table};")

            try:
                conn.execute(f"DROP TABLE IF EXISTS {old};")
            except Exception:
                pass

            conn.execute(f"ALTER TABLE {table} RENAME TO {old};")
            conn.execute(f"ALTER TABLE {tmp} RENAME TO {table};")

            try:
                conn.execute(f"DROP TABLE IF EXISTS {old};")
            except Exception:
                pass

            conn.commit()
            logger.info("GradientStore: rebuilt %s with computed_at DEFAULT (ms).", table)
        except Exception as e:
            try:
                conn.rollback()
            except Exception:
                pass
            logger.warning("GradientStore: rebuild %s failed (kept old table): %s", table, e)
        finally:
            try:
                conn.execute("END;")
            except Exception:
                pass

    # ============================================================
    # lifecycle
    # ============================================================

    def close(self) -> None:
        with self._lock:
            if self._conn is None:
                return
            try:
                self._conn.execute("PRAGMA wal_checkpoint(FULL);")
                self._conn.commit()
            except Exception:
                pass
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

    # ============================================================
    # public API
    # ============================================================

    def on_signal(self, signal: Signal) -> None:
        if not self.enabled:
            return
        try:
            self.add_signal(signal)
        except Exception as e:
            self._stats.errors += 1
            logger.exception("GradientStore.on_signal failed: %s", e)

    def tick(
        self,
        *,
        now: Optional[datetime] = None,
        state: Optional[Any] = None,
        api: Optional[Any] = None,
        symbols: Optional[Sequence[str]] = None,
        **_: Any,
    ) -> None:
        if not self.enabled:
            return

        now = now or _utc_now()
        now_ms = _utc_ms(now)

        if self._price_tracking_enabled:
            self._tick_price_tasks(now_ms=now_ms, state=state, api=api, symbols=symbols)

        if self._labeling_enabled and api is not None:
            t = time.time()
            if (t - self._last_label_tick_s) >= float(self._label_every_seconds):
                self._last_label_tick_s = t
                try:
                    self._tick_outcomes_and_barriers(now_ms=now_ms, api=api)
                except Exception as e:
                    self._stats.errors += 1
                    logger.debug("GradientStore labeling tick failed: %s", e)

    # ============================================================
    # Step 2: future-price tasks
    # ============================================================

    def _tick_price_tasks(
        self,
        *,
        now_ms: int,
        state: Optional[Any],
        api: Optional[Any],
        symbols: Optional[Sequence[str]],
    ) -> None:
        with self._lock:
            if self._conn is None:
                return
            tasks = self._fetch_due_tasks_locked(now_ms=now_ms, batch=self._price_tracking_max_per_tick, symbols=symbols)

        if not tasks:
            return

        for t in tasks:
            task_id = _si(t.get("id"), 0)
            symbol = str(t.get("symbol") or "").strip()
            scenario = str(t.get("scenario") or "").strip()
            ts_ms = _si(t.get("timestamp_ms"), 0)

            if not symbol or not scenario or task_id <= 0 or ts_ms <= 0:
                continue

            attempts = _si(t.get("attempts"), 0)
            last_try = t.get("last_try_ts_ms")
            last_try_ms = _si(last_try, 0) if last_try is not None else None

            if last_try_ms is not None:
                wait_ms = self._task_backoff_ms(attempts)
                if (now_ms - last_try_ms) < wait_ms:
                    continue

            price, _src = self._get_live_price_ordered(symbol=symbol, state=state, api=api)

            if price is None:
                self._stats.price_tasks_skipped_no_price += 1
                self._fail_task(task_id=task_id, now_ms=now_ms, attempts=attempts, error="no_price")
                continue

            self._complete_task(task_id=task_id, now_ms=now_ms, attempts=attempts, observed_price=float(price))
            self._stats.price_tasks_completed += 1

    def _task_backoff_ms(self, attempts: int) -> int:
        a = max(0, int(attempts))
        ms = int(self._backoff_base_ms * (2 ** min(a, 6)))
        return min(ms, int(self._backoff_cap_ms))

    def _fail_task(self, *, task_id: int, now_ms: int, attempts: int, error: str) -> None:
        with self._lock:
            if self._conn is None:
                return
            try:
                next_attempts = int(attempts) + 1
                status = "pending"
                if next_attempts >= int(self._max_task_attempts):
                    status = "error"

                self._conn.execute(
                    """
                    UPDATE price_points
                    SET attempts = ?,
                        last_try_ts_ms = ?,
                        last_error = ?,
                        status = ?
                    WHERE id = ? AND status = 'pending'
                    """,
                    (int(next_attempts), int(now_ms), str(error)[:500], str(status), int(task_id)),
                )
                self._conn.commit()

                if status == "error":
                    self._stats.price_tasks_failed += 1
            except Exception as e:
                self._stats.errors += 1
                logger.debug("GradientStore fail_task failed: %s", e)

    def _complete_task(self, *, task_id: int, now_ms: int, attempts: int, observed_price: float) -> None:
        with self._lock:
            if self._conn is None:
                return
            try:
                next_attempts = int(attempts) + 1
                self._conn.execute(
                    """
                    UPDATE price_points
                    SET observed_price = ?,
                        observed_ts_ms = ?,
                        status = 'done',
                        last_try_ts_ms = ?,
                        attempts = ?,
                        last_error = NULL
                    WHERE id = ? AND status = 'pending'
                    """,
                    (float(observed_price), int(now_ms), int(now_ms), int(next_attempts), int(task_id)),
                )
                self._conn.commit()
            except Exception as e:
                self._stats.errors += 1
                logger.debug("GradientStore complete_task failed: %s", e)

    def _fetch_due_tasks_locked(
        self,
        *,
        now_ms: int,
        batch: int,
        symbols: Optional[Sequence[str]] = None,
    ) -> List[Dict[str, Any]]:
        if self._conn is None:
            return []

        sym_filter: Optional[List[str]] = None
        if symbols:
            sym_filter = [str(s).strip() for s in symbols if str(s).strip()]

        if sym_filter:
            placeholders = ",".join(["?"] * len(sym_filter))
            sql = f"""
            SELECT id, symbol, scenario, timestamp_ms, horizon_minutes, due_ts_ms, entry_price, attempts, last_try_ts_ms
            FROM price_points
            WHERE status = 'pending'
              AND due_ts_ms <= ?
              AND symbol IN ({placeholders})
            ORDER BY due_ts_ms ASC
            LIMIT ?
            """
            params: List[Any] = [int(now_ms), *sym_filter, int(batch)]
            rows = self._conn.execute(sql, params).fetchall()
        else:
            sql = """
            SELECT id, symbol, scenario, timestamp_ms, horizon_minutes, due_ts_ms, entry_price, attempts, last_try_ts_ms
            FROM price_points
            WHERE status = 'pending'
              AND due_ts_ms <= ?
            ORDER BY due_ts_ms ASC
            LIMIT ?
            """
            rows = self._conn.execute(sql, (int(now_ms), int(batch))).fetchall()

        return [dict(r) for r in rows] if rows else []

    # ============================================================
    # Outcomes + barrier labels (legacy; обычно выключено)
    # ============================================================

    def _tick_outcomes_and_barriers(self, *, now_ms: int, api: Any) -> None:
        if not self._label_horizons_minutes:
            return

        with self._lock:
            if self._conn is None:
                return
            candidates = self._select_due_outcome_candidates_locked(now_ms=now_ms, limit=self._label_per_tick)

        if not candidates:
            return

        for c in candidates:
            symbol = str(c["symbol"])
            scenario = str(c["scenario"])
            ts_ms = int(c["timestamp_ms"])
            entry_price = float(c["entry_price"]) if c["entry_price"] is not None else 0.0
            horizon = int(c["horizon_minutes"])

            if entry_price <= 0:
                self._write_outcome_error(symbol, scenario, ts_ms, horizon, "bad_entry_price")
                continue

            due_ms = ts_ms + horizon * 60_000
            klines = self._fetch_klines_window(
                api=api,
                symbol=symbol,
                start_ms=ts_ms,
                end_ms=due_ms,
                interval_minutes=self._kline_interval_minutes,
                max_limit=self._max_candles_limit,
            )

            if not klines:
                self._write_outcome_error(symbol, scenario, ts_ms, horizon, "no_klines")
                continue

            max_high = max(k["high"] for k in klines)
            min_low = min(k["low"] for k in klines)
            last_close = klines[-1]["close"]
            last_ts = int(klines[-1]["ts_ms"])

            max_up_pct = (max_high - entry_price) / entry_price * 100.0
            max_down_pct = (min_low - entry_price) / entry_price * 100.0

            self._write_outcome_done(
                symbol=symbol,
                scenario=scenario,
                timestamp_ms=ts_ms,
                horizon_minutes=horizon,
                entry_price=entry_price,
                max_price=max_high,
                min_price=min_low,
                max_up_pct=max_up_pct,
                max_down_pct=max_down_pct,
                last_price=last_close,
                last_ts_ms=last_ts,
            )
            self._stats.outcomes_computed += 1

            try:
                barrier_rows = self._compute_barrier_grid_for_episode(
                    symbol=symbol,
                    scenario=scenario,
                    timestamp_ms=ts_ms,
                    horizon_minutes=horizon,
                    entry_price=entry_price,
                    klines=klines,
                )
                if barrier_rows:
                    self._write_barrier_rows(barrier_rows)
                    self._stats.barrier_rows_written += len(barrier_rows)
            except Exception:
                self._stats.barrier_failed += 1
                logger.debug("Barrier labeling failed for %s %s ts=%s H=%s", symbol, scenario, ts_ms, horizon)

    def _select_due_outcome_candidates_locked(self, *, now_ms: int, limit: int) -> List[Dict[str, Any]]:
        if self._conn is None:
            return []

        unions = " UNION ALL ".join([f"SELECT {int(h)} AS h" for h in self._label_horizons_minutes])
        sql = f"""
        WITH horizons AS (
          {unions}
        )
        SELECT
          e.gb_01_symbol AS symbol,
          e.gb_02_scenario AS scenario,
          e.timestamp_ms AS timestamp_ms,
          e.entry_price AS entry_price,
          h.h AS horizon_minutes
        FROM episodes e
        JOIN horizons h
        LEFT JOIN outcomes o
          ON o.symbol = e.gb_01_symbol
         AND o.scenario = e.gb_02_scenario
         AND o.timestamp_ms = e.timestamp_ms
         AND o.horizon_minutes = h.h
        WHERE o.symbol IS NULL
          AND (e.timestamp_ms + h.h * 60000) <= ?
        ORDER BY e.timestamp_ms DESC
        LIMIT ?
        """
        rows = self._conn.execute(sql, (int(now_ms), int(limit))).fetchall()
        return [dict(r) for r in rows] if rows else []

    def _write_outcome_done(
        self,
        *,
        symbol: str,
        scenario: str,
        timestamp_ms: int,
        horizon_minutes: int,
        entry_price: float,
        max_price: float,
        min_price: float,
        max_up_pct: float,
        max_down_pct: float,
        last_price: float,
        last_ts_ms: int,
    ) -> None:
        with self._lock:
            if self._conn is None:
                return
            try:
                self._conn.execute(
                    """
                    INSERT OR REPLACE INTO outcomes
                      (symbol, scenario, timestamp_ms, horizon_minutes,
                       entry_price, max_price, min_price, max_up_pct, max_down_pct,
                       last_price, last_ts_ms,
                       status, error, computed_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'done', NULL, ?)
                    """,
                    (
                        symbol,
                        scenario,
                        int(timestamp_ms),
                        int(horizon_minutes),
                        float(entry_price),
                        float(max_price),
                        float(min_price),
                        float(max_up_pct),
                        float(max_down_pct),
                        float(last_price),
                        int(last_ts_ms),
                        int(_utc_ms()),
                    ),
                )
                self._conn.commit()
            except Exception:
                self._stats.outcomes_failed += 1
                self._stats.errors += 1

    def _write_outcome_error(self, symbol: str, scenario: str, ts_ms: int, h: int, err: str) -> None:
        with self._lock:
            if self._conn is None:
                return
            try:
                self._conn.execute(
                    """
                    INSERT OR REPLACE INTO outcomes
                      (symbol, scenario, timestamp_ms, horizon_minutes,
                       status, error, computed_at)
                    VALUES (?, ?, ?, ?, 'error', ?, ?)
                    """,
                    (symbol, scenario, int(ts_ms), int(h), str(err)[:500], int(_utc_ms())),
                )
                self._conn.commit()
                self._stats.outcomes_failed += 1
            except Exception:
                self._stats.errors += 1

    def _compute_barrier_grid_for_episode(
        self,
        *,
        symbol: str,
        scenario: str,
        timestamp_ms: int,
        horizon_minutes: int,
        entry_price: float,
        klines: List[Dict[str, float]],
    ) -> List[Tuple[Any, ...]]:
        out: List[Tuple[Any, ...]] = []
        computed_at = int(_utc_ms())

        for side in ("long", "short"):
            for tp in self._tp_grid_pct:
                for sl in self._sl_grid_pct:
                    label, decided_by, touch_ts = self._barrier_first_touch(
                        side=side,
                        entry_price=entry_price,
                        tp_pct=float(tp),
                        sl_pct=float(sl),
                        klines=klines,
                    )
                    hit_kind = str(decided_by or "none").strip().lower()
                    out.append(
                        (
                            symbol,
                            scenario,
                            int(timestamp_ms),
                            int(horizon_minutes),
                            side,
                            float(tp),
                            float(sl),
                            int(label),
                            str(decided_by),
                            hit_kind,
                            int(touch_ts) if touch_ts is not None else None,
                            computed_at,
                        )
                    )
        return out

    def _write_barrier_rows(self, rows: List[Tuple[Any, ...]]) -> None:
        with self._lock:
            if self._conn is None:
                return
            try:
                self._conn.executemany(
                    """
                    INSERT OR REPLACE INTO barrier_labels
                      (symbol, scenario, timestamp_ms, horizon_minutes,
                       side, tp_pct, sl_pct,
                       label, decided_by, hit_kind, touch_ts_ms, computed_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows,
                )
                self._conn.commit()
            except Exception:
                self._stats.errors += 1
                self._stats.barrier_failed += 1

    @staticmethod
    def _barrier_first_touch(
        *,
        side: str,
        entry_price: float,
        tp_pct: float,
        sl_pct: float,
        klines: List[Dict[str, float]],
    ) -> Tuple[int, str, Optional[int]]:
        if entry_price <= 0:
            return 0, "none", None

        side = (side or "").lower().strip()
        is_long = side != "short"

        if is_long:
            tp_price = entry_price * (1.0 + tp_pct / 100.0)
            sl_price = entry_price * (1.0 - sl_pct / 100.0)
            for c in klines:
                high = c["high"]
                low = c["low"]
                ts_ms = int(c["ts_ms"])
                hit_tp = high >= tp_price
                hit_sl = low <= sl_price
                if hit_tp and hit_sl:
                    return 0, "both", ts_ms
                if hit_sl:
                    return 0, "sl", ts_ms
                if hit_tp:
                    return 1, "tp", ts_ms
            return 0, "none", None

        tp_price = entry_price * (1.0 - tp_pct / 100.0)
        sl_price = entry_price * (1.0 + sl_pct / 100.0)
        for c in klines:
            high = c["high"]
            low = c["low"]
            ts_ms = int(c["ts_ms"])
            hit_tp = low <= tp_price
            hit_sl = high >= sl_price
            if hit_tp and hit_sl:
                return 0, "both", ts_ms
            if hit_sl:
                return 0, "sl", ts_ms
            if hit_tp:
                return 1, "tp", ts_ms
        return 0, "none", None

    # ============================================================
    # Klines fetch (best-effort, API-agnostic)
    # ============================================================

    def _fetch_klines_window(
        self,
        *,
        api: Any,
        symbol: str,
        start_ms: int,
        end_ms: int,
        interval_minutes: int,
        max_limit: int,
    ) -> List[Dict[str, float]]:
        interval_str = str(int(interval_minutes))

        def _iter_fetch(category: Optional[str]) -> List[Dict[str, float]]:
            fn_candidates = [
                getattr(api, "get_kline", None),
                getattr(api, "get_klines", None),
                getattr(api, "kline", None),
                getattr(api, "klines", None),
            ]
            fn = next((f for f in fn_candidates if callable(f)), None)
            if fn is None:
                return []

            out: List[Dict[str, float]] = []
            cur_start = int(start_ms)
            hard_guard = int(max_limit)

            while cur_start <= end_ms and len(out) < hard_guard:
                limit = min(1000, hard_guard - len(out))
                rs = None

                # Preferred kwargs style; then positional fallback
                try:
                    if category is not None:
                        rs = fn(category=category, symbol=symbol, interval=interval_str, start=cur_start, end=end_ms, limit=limit)
                    else:
                        rs = fn(symbol=symbol, interval=interval_str, start=cur_start, end=end_ms, limit=limit)
                except TypeError:
                    try:
                        if category is not None:
                            rs = fn(category, symbol, interval_str, cur_start, end_ms, limit)
                        else:
                            rs = fn(symbol, interval_str, cur_start, end_ms, limit)
                    except Exception:
                        rs = None
                except Exception:
                    rs = None

                rows = self._parse_kline_rows(rs)
                if not rows:
                    break

                rows.sort(key=lambda x: int(x["ts_ms"]))
                for r in rows:
                    ts = int(r["ts_ms"])
                    if ts < start_ms:
                        continue
                    if ts > end_ms:
                        break
                    if out and ts <= int(out[-1]["ts_ms"]):
                        continue
                    out.append(r)
                    if len(out) >= hard_guard:
                        break

                last_ts = int(out[-1]["ts_ms"])
                next_start = last_ts + interval_minutes * 60_000
                if next_start <= cur_start:
                    break
                cur_start = next_start

                if last_ts >= end_ms:
                    break

            return out

        # Try perp first (Bybit) -> spot -> fallback without category
        kl = _iter_fetch(self._cat_perp)
        if kl:
            return kl

        if self._price_tracking_rest_fallback:
            kl2 = _iter_fetch(self._cat_spot)
            if kl2:
                return kl2

        # Non-Bybit APIs: attempt without category
        kl3 = _iter_fetch(None)
        if kl3:
            return kl3

        return []

    @staticmethod
    def _parse_kline_rows(rs: Any) -> List[Dict[str, float]]:
        if rs is None:
            return []

        if isinstance(rs, dict):
            for key in ("result", "data", "list", "rows"):
                v = rs.get(key)
                if v is not None:
                    rs = v
                    break

        if isinstance(rs, dict):
            v = rs.get("list") or rs.get("data") or rs.get("rows")
            if v is not None:
                rs = v

        if not isinstance(rs, list):
            return []

        out: List[Dict[str, float]] = []
        for r in rs:
            if isinstance(r, (list, tuple)) and len(r) >= 5:
                ts_ms = _si(r[0], 0)
                high = _sf(r[2], 0.0)
                low = _sf(r[3], 0.0)
                close = _sf(r[4], 0.0)
                if ts_ms > 0 and high > 0 and low > 0:
                    out.append({"ts_ms": float(ts_ms), "high": high, "low": low, "close": close})
                continue

            if isinstance(r, dict):
                ts_ms = _si(r.get("start") or r.get("openTime") or r.get("timestamp") or r.get("t"), 0)
                high = _sf(r.get("high") or r.get("h"), 0.0)
                low = _sf(r.get("low") or r.get("l"), 0.0)
                close = _sf(r.get("close") or r.get("c"), 0.0)
                if ts_ms > 0 and high > 0 and low > 0:
                    out.append({"ts_ms": float(ts_ms), "high": high, "low": low, "close": close})
                continue

        for x in out:
            x["ts_ms"] = float(_si(x.get("ts_ms"), 0))
        return out

    # ============================================================
    # episode insert
    # ============================================================

    def _extract_payload(self, signal: Signal) -> Optional[Dict[str, Any]]:
        details = getattr(signal, "details", None)
        if not isinstance(details, dict) or not details:
            return None
        p = details.get("episode_payload")
        if isinstance(p, dict) and p:
            return p
        return details

    def add_signal(self, signal: Signal) -> Optional[str]:
        if not self.enabled:
            return None

        self._stats.seen_signals += 1
        payload = self._extract_payload(signal)

        if not isinstance(payload, dict) or not payload:
            self._stats.payload_missing += 1
            if self._log_payload_missing:
                try:
                    keys = list((getattr(signal, "details", None) or {}).keys())
                except Exception:
                    keys = []
                logger.warning(
                    "GradientStore SKIP payload_missing symbol=%s scenario=%s details_keys=%s",
                    getattr(signal, "symbol", None),
                    _as_enum_value(getattr(signal, "scenario", None), default="unknown"),
                    keys,
                )
            return None

        row = self.extract_episode_row(signal, payload)
        if row is None:
            self._stats.payload_missing += 1
            if self._log_payload_missing:
                logger.warning("GradientStore SKIP extract_failed symbol=%s", getattr(signal, "symbol", None))
            return None

        symbol = str(row.get("gb_01_symbol") or "").strip()
        scenario = str(row.get("gb_02_scenario") or "").strip()
        ts_ms = _si(row.get("timestamp_ms"), 0)

        if not symbol or not scenario or ts_ms <= 0:
            self._stats.payload_missing += 1
            if self._log_payload_missing:
                logger.warning("GradientStore SKIP invalid_key symbol=%s scenario=%s ts_ms=%s", symbol, scenario, ts_ms)
            return None

        with self._lock:
            if self._conn is None:
                return None

            last = self._get_last_episode_row_locked(symbol=symbol, scenario=scenario)
            is_dup, reason = self._dedup_decision(row, last)

            if is_dup:
                self._stats.duplicates += 1
                if self._log_insert_attempts:
                    if self._log_duplicate_reasons:
                        logger.info(
                            "GradientStore SKIP duplicate symbol=%s scenario=%s ts_ms=%s reason=%s",
                            symbol,
                            scenario,
                            ts_ms,
                            reason,
                        )
                    else:
                        logger.info("GradientStore SKIP duplicate symbol=%s scenario=%s ts_ms=%s", symbol, scenario, ts_ms)
                return None

            try:
                cols = self._episodes_columns_order()
                sql = self._episodes_insert_sql("episodes")
                self._conn.execute(sql, [row.get(c) for c in cols])

                changed = int(self._conn.execute("SELECT changes()").fetchone()[0])
                self._conn.commit()

                if changed == 1:
                    self._stats.inserted += 1
                    if self._log_insert_attempts:
                        logger.info("GradientStore INSERT symbol=%s scenario=%s ts_ms=%s", symbol, scenario, ts_ms)

                    if self._price_tracking_enabled:
                        self._enqueue_future_price_tasks_locked(
                            symbol=symbol,
                            scenario=scenario,
                            timestamp_ms=ts_ms,
                            entry_price=row.get("entry_price"),
                        )

                    return f"{symbol}|{scenario}|{ts_ms}"

                return None

            except Exception as e:
                self._stats.errors += 1
                logger.exception("GradientStore insert failed: %s", e)
                return None

    def _episodes_columns_order(self) -> List[str]:
        base = ["timestamp_ms", "entry_price", "oi_usdt", "oi_over_vol24h"]
        extra = [name for name, _ in _EP_EXTRA_COLS]
        gb = [name for name, _ in _GB_COLS]
        return base + extra + gb

    def _episodes_insert_sql(self, table: str) -> str:
        cols = self._episodes_columns_order()
        placeholders = ",".join(["?"] * len(cols))
        return f"INSERT OR IGNORE INTO {table} ({','.join(cols)}) VALUES ({placeholders})"

    # ============================================================
    # row extraction (payload -> episodes columns)
    # ============================================================

    def extract_episode_row(self, signal: Signal, payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        ts: datetime = getattr(signal, "ts", None)  # type: ignore[assignment]
        if not isinstance(ts, datetime):
            ts = datetime.utcfromtimestamp(time.time()).replace(tzinfo=timezone.utc)
        ts_ms = int(ts.timestamp() * 1000)

        fallback_symbol = str(getattr(signal, "symbol", "") or "").strip()
        fallback_scenario = _as_enum_value(getattr(signal, "scenario", None), default="unknown")

        return self._extract_episode_row_from_payload(
            payload=payload,
            ts_ms=ts_ms,
            fallback_symbol=fallback_symbol,
            fallback_scenario=fallback_scenario,
        )

    def _extract_episode_row_from_payload(
        self,
        *,
        payload: Dict[str, Any],
        ts_ms: int,
        fallback_symbol: str,
        fallback_scenario: str,
    ) -> Optional[Dict[str, Any]]:
        symbol = str(_get(payload, "gb.01_symbol", None) or _get(payload, "symbol", None) or fallback_symbol).strip()
        scenario = str(_get(payload, "gb.02_scenario", None) or _get(payload, "scenario", None) or fallback_scenario).strip()
        ts_iso = str(_get(payload, "gb.03_ts_iso", None) or _get(payload, "ts", None) or "").strip()

        if not symbol or not scenario or ts_ms <= 0:
            return None

        entry_price = _get(payload, "entry_price", None)
        if entry_price is None:
            entry_price = _get(payload, "pv.last_price", None)

        oi_usdt = _get(payload, "oi_usdt", None)
        if oi_usdt is None:
            oi_usdt = _get(payload, "fut.oi_usdt", None)
        if oi_usdt is None:
            oi_contracts = (
                _get(payload, "fut.oi", None)
                or _get(payload, "oi_contracts", None)
                or _get(payload, "gb.34_oi_contracts", None)
            )
            oi_usdt = _sf(oi_contracts, 0.0) * _sf(entry_price, 0.0)

        vol24_bybit = _get(payload, "gb.21_vol24h_bybit_usdt", None)
        if vol24_bybit is None:
            vol24_bybit = _get(payload, "pv.volume_24h", None)

        oi_over_vol24h = _get(payload, "oi_over_vol24h", None)
        if oi_over_vol24h is None:
            oi_over_vol24h = _get(payload, "fut.oi_over_vol24h", None)
        if oi_over_vol24h is None:
            oi_over_vol24h = _safe_ratio(_sf(oi_usdt, 0.0), _sf(vol24_bybit, 0.0), eps=_EPS) or 0.0

        # Block D
        ls_buy = _get(payload, "ls_buy_ratio", None)
        if ls_buy is None:
            ls_buy = _get(payload, "fut.buy_ratio", None)
        if ls_buy is None:
            ls_buy = _get(payload, "fut.buyRatio", None)

        ls_sell = _get(payload, "ls_sell_ratio", None)
        if ls_sell is None:
            ls_sell = _get(payload, "fut.sell_ratio", None)
        if ls_sell is None:
            ls_sell = _get(payload, "fut.sellRatio", None)

        ls_buy_f = float(_sf(ls_buy, 0.0))
        ls_sell_f = float(_sf(ls_sell, 0.0))

        # explicit liq_15m
        liqL = _get(payload, "fut.liq_long_15m_usdt", None)
        liqS = _get(payload, "fut.liq_short_15m_usdt", None)

        if liqL is None or liqS is None:
            liqL = liqL if liqL is not None else _get(payload, "liq_15m_long_usdt", None)
            liqS = liqS if liqS is not None else _get(payload, "liq_15m_short_usdt", None)

        if liqL is None or liqS is None:
            gb44 = _get(payload, "gb.44_liq_15m_L_S_usdt", None)
            if gb44 is None:
                gb44 = _get(payload, "gb.44_liq_1m_L_S_usdt", None)
            pair = _parse_json_list2(gb44)
            if pair is not None:
                liqL, liqS = pair[0], pair[1]

        if liqL is None or liqS is None:
            liqL = liqL if liqL is not None else _get(payload, "fut.liq_long_1m_usdt", None)
            liqS = liqS if liqS is not None else _get(payload, "fut.liq_short_1m_usdt", None)

        liqL_f = float(_sf(liqL, 0.0)) if liqL is not None else 0.0
        liqS_f = float(_sf(liqS, 0.0)) if liqS is not None else 0.0
        liqT_f = liqL_f + liqS_f

        row: Dict[str, Any] = {
            "timestamp_ms": int(ts_ms),
            "entry_price": float(_sf(entry_price, 0.0)) if entry_price is not None else None,
            "oi_usdt": float(_sf(oi_usdt, 0.0)) if oi_usdt is not None else None,
            "oi_over_vol24h": float(_sf(oi_over_vol24h, 0.0)) if oi_over_vol24h is not None else None,
            "ls_buy_ratio": ls_buy_f,
            "ls_sell_ratio": ls_sell_f,
            "liq_15m_long_usdt": liqL_f,
            "liq_15m_short_usdt": liqS_f,
            "liq_15m_total_usdt": liqT_f,
        }

        row["gb_01_symbol"] = symbol
        row["gb_02_scenario"] = scenario
        row["gb_03_ts_iso"] = ts_iso or ""

        for col_name, col_type in _GB_COLS[3:]:
            payload_key = "gb." + col_name[3:5] + col_name[5:]
            v = _get(payload, payload_key, None)

            # compat fallbacks
            if v is None:
                if col_name == "gb_06_vol_spike_5m":
                    v = _get(payload, "pv.volume_spike_5m", None)
                elif col_name == "gb_08_oi_change_60m_pct":
                    v = _get(payload, "fut.oi_change_60m", None)
                elif col_name == "gb_36_oi_z":
                    v = _get(payload, "fut.oi_zscore", None)
                elif col_name == "gb_21_vol24h_bybit_usdt":
                    v = _get(payload, "pv.volume_24h", None)
                elif col_name == "gb_44_liq_15m_L_S_usdt":
                    v = _get(payload, "gb.44_liq_1m_L_S_usdt", None)

            v = _jsonify_scalar_or_text(v)

            if v is None:
                row[col_name] = None
            elif col_type == "REAL":
                row[col_name] = float(_sf(v, 0.0))
            else:
                row[col_name] = str(v)

        return row

    # ============================================================
    # dedup
    # ============================================================

    def _get_last_episode_row_locked(self, *, symbol: str, scenario: str) -> Optional[Dict[str, Any]]:
        if self._conn is None:
            return None
        sql = """
        SELECT
          timestamp_ms,
          entry_price,
          gb_06_vol_spike_5m,
          gb_08_oi_change_60m_pct,
          gb_36_oi_z,
          liq_15m_total_usdt,
          gb_44_liq_15m_L_S_usdt,
          gb_53_refill_rate
        FROM episodes
        WHERE gb_01_symbol = ? AND gb_02_scenario = ?
        ORDER BY timestamp_ms DESC
        LIMIT 1
        """
        r = self._conn.execute(sql, (symbol, scenario)).fetchone()
        return dict(r) if r is not None else None

    def _dedup_decision(self, new_row: Dict[str, Any], last_row: Optional[Dict[str, Any]]) -> Tuple[bool, str]:
        if last_row is None:
            return False, "first_for_pair"

        new_ms = _si(new_row.get("timestamp_ms"), 0)
        last_ms = _si(last_row.get("timestamp_ms"), 0)
        dt_s = (new_ms - last_ms) / 1000.0

        if dt_s >= float(self._dedup_window_seconds):
            return False, f"dt>={self._dedup_window_seconds}"

        if dt_s < float(self._esc_min_time_seconds):
            return True, f"antispam_dt<{self._esc_min_time_seconds}"

        if _abs_diff_ge(
            _sf(new_row.get("gb_08_oi_change_60m_pct"), None),
            _sf(last_row.get("gb_08_oi_change_60m_pct"), None),
            float(self._esc_oi_change_abs_percent),
        ):
            return False, "esc_oi_change_60m"

        if _abs_diff_ge(
            _sf(new_row.get("gb_36_oi_z"), None),
            _sf(last_row.get("gb_36_oi_z"), None),
            float(self._esc_oi_zscore_abs),
        ):
            return False, "esc_oi_z"

        r5 = _safe_ratio(
            _sf(new_row.get("gb_06_vol_spike_5m"), None),
            _sf(last_row.get("gb_06_vol_spike_5m"), None),
            eps=_EPS,
        )
        if r5 is not None and r5 >= float(self._esc_vol_spike_ratio):
            return False, "esc_vol_spike_5m"

        new_px = new_row.get("entry_price")
        last_px = last_row.get("entry_price")
        if new_px is not None and last_px is not None:
            try:
                lp = float(last_px)
                if lp > 0:
                    rel = abs(float(new_px) - lp) / lp * 100.0
                    if rel >= float(self._esc_price_move_abs_percent):
                        return False, "esc_entry_price_rel"
            except Exception:
                pass

        liq_sum = _sf(new_row.get("liq_15m_total_usdt"), 0.0)
        if liq_sum <= 0:
            try:
                v = new_row.get("gb_44_liq_15m_L_S_usdt")
                pair = _parse_json_list2(v)
                if pair is not None:
                    liq_sum = float(pair[0] + pair[1])
            except Exception:
                liq_sum = 0.0

        if liq_sum >= float(self._esc_liq_burst_usdt):
            return False, "esc_liq_burst_15m"

        if _rel_diff_ge(
            _sf(new_row.get("gb_53_refill_rate"), None),
            _sf(last_row.get("gb_53_refill_rate"), None),
            float(self._esc_depth_refill_rate_rel),
            eps=_EPS,
        ):
            return False, "esc_refill_rate"

        return True, "no_escalation"

    # ============================================================
    # future-price queue (v2: key = symbol,scenario,timestamp_ms)
    # ============================================================

    def _enqueue_future_price_tasks_locked(
        self,
        *,
        symbol: str,
        scenario: str,
        timestamp_ms: int,
        entry_price: Any,
    ) -> None:
        if self._conn is None:
            return
        if not self._price_tracking_horizons_minutes:
            return

        created_at = _utc_s()
        rows = []
        for h in self._price_tracking_horizons_minutes:
            due_ms = int(timestamp_ms + int(h) * 60_000)
            rows.append(
                (
                    symbol,
                    scenario,
                    int(timestamp_ms),
                    int(h),
                    int(due_ms),
                    float(_sf(entry_price, 0.0)) if entry_price is not None else None,
                    created_at,
                )
            )

        try:
            self._conn.executemany(
                """
                INSERT OR IGNORE INTO price_points
                  (symbol, scenario, timestamp_ms, horizon_minutes, due_ts_ms, entry_price, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            enq = int(self._conn.execute("SELECT changes()").fetchone()[0])
            self._conn.commit()
            self._stats.price_tasks_enqueued += max(0, enq)
        except Exception as e:
            self._stats.errors += 1
            logger.debug("GradientStore enqueue price_points failed: %s", e)

    # ============================================================
    # price getters (WS perp -> WS spot -> REST perp -> REST spot)
    # ============================================================

    def _get_live_price_ordered(
        self,
        *,
        symbol: str,
        state: Optional[Any],
        api: Optional[Any],
    ) -> Tuple[Optional[float], str]:
        px = self._price_from_state_ws(state=state, symbol=symbol, market="perp")
        if px is not None:
            return px, "ws_perp"

        px = self._price_from_state_ws(state=state, symbol=symbol, market="spot")
        if px is not None:
            return px, "ws_spot"

        px = self._price_from_state_rest(state=state, symbol=symbol, market="perp")
        if px is not None:
            return px, "rest_perp_state"

        px = self._price_from_state_rest(state=state, symbol=symbol, market="spot")
        if px is not None:
            return px, "rest_spot_state"

        if not self._price_tracking_rest_fallback:
            return None, "none"

        px = self._price_from_api_rest(api=api, symbol=symbol, market="perp")
        if px is not None:
            return px, "rest_perp_api"

        px = self._price_from_api_rest(api=api, symbol=symbol, market="spot")
        if px is not None:
            return px, "rest_spot_api"

        return None, "none"

    def _price_from_state_ws(self, *, state: Optional[Any], symbol: str, market: str) -> Optional[float]:
        if state is None:
            return None

        if market == "perp":
            attr_candidates = ["ws_perp_tickers", "perp_ws_tickers", "tickers_ws_perp", "ws_tickers_perp"]
        else:
            attr_candidates = ["ws_spot_tickers", "spot_ws_tickers", "tickers_ws_spot", "ws_tickers_spot"]

        for a in attr_candidates:
            try:
                m = getattr(state, a, None)
                if not isinstance(m, dict):
                    continue
                t = m.get(symbol)
                if t is None:
                    continue
                for k in ("last_price", "price", "mark_price", "mid_price"):
                    v = getattr(t, k, None) if not isinstance(t, dict) else t.get(k)
                    if v is not None:
                        return float(_sf(v, 0.0))
            except Exception:
                continue

        return None

    def _price_from_state_rest(self, *, state: Optional[Any], symbol: str, market: str) -> Optional[float]:
        if state is None:
            return None

        try:
            fn = getattr(state, "get_perp_ticker", None) if market == "perp" else getattr(state, "get_spot_ticker", None)
            if callable(fn):
                t = fn(symbol)
                if t is None:
                    return None
                v = getattr(t, "last_price", None) if not isinstance(t, dict) else t.get("last_price")
                if v is None:
                    for k in ("price", "mark_price", "mid_price"):
                        vv = getattr(t, k, None) if not isinstance(t, dict) else t.get(k)
                        if vv is not None:
                            v = vv
                            break
                if v is not None:
                    return float(_sf(v, 0.0))
        except Exception:
            return None

        return None

    def _price_from_api_rest(self, *, api: Optional[Any], symbol: str, market: str) -> Optional[float]:
        if api is None:
            return None

        category = self._cat_perp if market == "perp" else self._cat_spot

        # Bybit-style
        try:
            fn = getattr(api, "get_tickers", None)
            if callable(fn):
                try:
                    rs = fn(category=category, symbol=symbol)
                except TypeError:
                    rs = fn(symbol=symbol)
                if isinstance(rs, list) and rs:
                    t0 = rs[0]
                    if isinstance(t0, dict):
                        v = t0.get("lastPrice") or t0.get("last_price") or t0.get("markPrice") or t0.get("price")
                        if v is not None:
                            return float(_sf(v, 0.0))
                    else:
                        v = (
                            getattr(t0, "lastPrice", None)
                            or getattr(t0, "last_price", None)
                            or getattr(t0, "markPrice", None)
                            or getattr(t0, "price", None)
                        )
                        if v is not None:
                            return float(_sf(v, 0.0))
        except Exception:
            pass

        # Generic alternatives
        for name in ("ticker", "get_ticker", "get_last_price", "last_price"):
            try:
                fn2 = getattr(api, name, None)
                if callable(fn2):
                    rs2 = fn2(symbol)  # type: ignore[misc]
                    if isinstance(rs2, dict):
                        v = rs2.get("last") or rs2.get("last_price") or rs2.get("price")
                        if v is not None:
                            return float(_sf(v, 0.0))
                    if rs2 is not None and not isinstance(rs2, (dict, list)):
                        v = getattr(rs2, "last", None) or getattr(rs2, "last_price", None) or getattr(rs2, "price", None)
                        if v is not None:
                            return float(_sf(v, 0.0))
            except Exception:
                continue

        return None


__all__ = ["GradientStore", "GradientStoreStats"]