# src/bot/gb/labeler.py
from __future__ import annotations

import json
import logging
import sqlite3
import time
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

_EPS = 1e-12


def _sf(x: Any, default: float = 0.0) -> float:
    try:
        if x is None or isinstance(x, bool):
            return float(default)
        v = float(x)
        if v != v or v in (float("inf"), float("-inf")):
            return float(default)
        return float(v)
    except Exception:
        return float(default)


def _si(x: Any, default: int = 0) -> int:
    try:
        if x is None or isinstance(x, bool):
            return int(default)
        return int(float(x))
    except Exception:
        return int(default)


def _utc_ms() -> int:
    return int(time.time() * 1000)


def _ensure_dir(p: Path) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)


def _json_dumps(v: Any) -> str:
    try:
        if is_dataclass(v):
            v = asdict(v)
        return json.dumps(v, ensure_ascii=False, separators=(",", ":"))
    except Exception:
        return str(v)


def _get_attr(obj: Any, name: str, default: Any = None) -> Any:
    """Safe attribute getter for pydantic/dataclasses/objects/dicts."""
    if obj is None:
        return default
    if isinstance(obj, dict):
        v = obj.get(name, default)
        return v if v is not None else default
    return getattr(obj, name, default)


def _get_nested(obj: Any, path: str, default: Any = None) -> Any:
    """Get nested value by dot path: 'gb.grid.tp_grid_pct' (dicts and objects)."""
    cur = obj
    for part in path.split("."):
        cur = _get_attr(cur, part, None)
        if cur is None:
            return default
    return cur


def _pct_to_bps(pct: float) -> int:
    # 1.00% => 100 bps
    try:
        return int(round(float(pct) * 100.0))
    except Exception:
        return 0


def _project_root() -> Path:
    # labeler.py is: <root>/src/bot/gb/labeler.py -> parents[3] == <root>
    return Path(__file__).resolve().parents[3]


def _resolve_rel_to_root(p: Path) -> Path:
    if p.is_absolute():
        return p
    return (_project_root() / p).resolve()


def _is_name_only_path(p: Path) -> bool:
    # If the user configured just "train_status.json" (no dirs), treat it as name-only.
    try:
        return len(p.parts) == 1 and p.name == str(p)
    except Exception:
        return False


@dataclass
class LabelerStats:
    episodes_scanned: int = 0
    episodes_labeled: int = 0
    outcomes_written: int = 0
    barrier_rows_written: int = 0

    skipped_no_entry: int = 0
    skipped_no_candles: int = 0
    skipped_disabled: int = 0
    skipped_training_running: int = 0

    outcomes_write_fail: int = 0
    barrier_write_fail: int = 0
    last_exception: Optional[str] = None
    last_exception_at_ms: Optional[int] = None

    errors: int = 0


class GBLabeler:
    """
    GB labeler service.

    Contract (optional but recommended; enabled by default here):
      - We WRITE outcomes into table "outcomes" (creating it if missing).
      - If that is impossible (schema/permissions), we fallback to "episode_outcomes".
      - One-time init log prints: GBLabeler: outcomes_table=...

    Key guarantees:
      - If outcomes.computed_at exists and is NOT NULL (even without DEFAULT), we always provide a non-null value.
      - barrier_labels: we write mirrors (label/win/result), and add tp_bps/sl_bps when columns exist.
      - Schema drift-safe: inserts reference only columns that exist in the live DB.

    New (TTL learning support):
      - outcomes.close_price_at_horizon: close price at the horizon end (last candle close <= horizon end).
      - outcomes.ret_end_pct: signed return at horizon end (price change), % = (close - entry) / entry * 100.

    Reads:
      - episodes table (symbol/scenario/timestamp_ms/entry_price mapping detected)
      - candles from api.get_klines_window / api.get_klines_window_1m

    Writes:
      - outcomes (preferred) OR episode_outcomes (fallback)
      - barrier_labels (TP-first vs SL-first over TP/SL grid, long/short)
    """

    def __init__(self, settings: Any) -> None:
        self._settings = settings

        gb = _get_attr(settings, "gb", None)

        enabled_global = bool(_get_attr(gb, "enabled", False))
        enabled_labeler = _get_attr(gb, "labeler_enabled", None)
        if enabled_labeler is None:
            self._enabled = bool(enabled_global)
        else:
            self._enabled = bool(enabled_global and bool(enabled_labeler))

        # Trainer guard
        trainer_cfg = _get_attr(gb, "trainer", None)
        self._skip_while_training = _get_attr(trainer_cfg, "skip_labeling_while_training", None)
        if self._skip_while_training is None:
            self._skip_while_training = _get_nested(settings, "gb.trainer.skip_labeling_while_training", None)
        self._skip_while_training = bool(self._skip_while_training) if self._skip_while_training is not None else False

        # status_file can be:
        #   - name-only: "train_status.json"  -> resolve relative to artifacts_dir
        #   - path: "models/gb/train_status.json" -> resolve relative to project root
        #   - absolute path -> use as is
        labeler_cfg = _get_attr(gb, "labeler", None)
        raw_status_file = (
            _get_attr(labeler_cfg, "status_file", None)
            or _get_nested(settings, "gb.labeler.status_file", None)
            or _get_attr(trainer_cfg, "status_file", None)
            or _get_nested(settings, "gb.trainer.status_file", None)
            or "train_status.json"
        )
        self._status_file_raw = str(raw_status_file or "train_status.json").strip() or "train_status.json"

        # DB path (same as GradientStore)
        gs = _get_attr(settings, "gradient_store", None)
        self._db_path = str(_get_attr(gs, "db_path", "data/gradient_store.sqlite"))

        # Horizons for outcomes (minutes)
        self._horizons: List[int] = self._parse_int_list(
            _get_attr(gb, "horizons_minutes", None),
            default=[5, 15, 60, 240, 1440],
        )

        # Grid version (kept for forward-compat; legacy schema may ignore it)
        self._grid_version: str = str(_get_attr(gb, "grid_version", "v1") or "v1").strip() or "v1"

        # Explicit outcomes table contract (default: outcomes)
        raw_outcomes_table = (
            _get_nested(settings, "gb.outcomes_table", None)
            or _get_attr(gb, "outcomes_table", None)
            or _get_attr(gb, "labeler_outcomes_table", None)
        )
        rot = str(raw_outcomes_table or "outcomes").strip().lower()
        if rot not in ("outcomes", "episode_outcomes"):
            rot = "outcomes"
        self._outcomes_table_requested: str = rot

        # TP/SL grids (default + per-horizon overrides)
        tp_grid_cfg = _get_nested(settings, "gb.grid.tp_grid_pct", None)
        if tp_grid_cfg is None:
            tp_grid_cfg = _get_attr(gb, "tp_grid_pct", None)

        sl_grid_cfg = _get_nested(settings, "gb.grid.sl_grid_pct", None)
        if sl_grid_cfg is None:
            sl_grid_cfg = _get_attr(gb, "sl_grid_pct", None)

        self._tp_grid_default: List[float] = self._parse_float_list(
            tp_grid_cfg,
            default=[0.5, 1.0, 1.5, 2.0, 3.0, 5.0],
        )
        self._sl_grid_default: List[float] = self._parse_float_list(
            sl_grid_cfg,
            default=[0.3, 0.5, 0.8, 1.0, 1.5, 2.0],
        )

        self._grid_by_h: Dict[int, Tuple[List[float], List[float]]] = {}
        raw_gbh = _get_attr(gb, "grid_by_horizon", None) or {}
        if isinstance(raw_gbh, dict):
            for k, v in raw_gbh.items():
                try:
                    h = int(float(k))
                except Exception:
                    continue
                tp = _get_attr(v, "tp_grid_pct", None)
                sl = _get_attr(v, "sl_grid_pct", None)
                tp_list = self._parse_float_list(tp, default=[])
                sl_list = self._parse_float_list(sl, default=[])
                if tp_list and sl_list:
                    self._grid_by_h[h] = (tp_list, sl_list)

        # Conservative rule: same candle TP&SL => lose; also mark ambiguous=1
        self._conservative_same_candle_lose = bool(_get_nested(settings, "gb.grid.conservative_same_candle_lose", True))

        # Runtime limits
        self._label_per_tick = int(_get_attr(gb, "label_per_tick", 50) or 50)
        self._min_age_minutes = int(_get_attr(gb, "label_min_age_minutes", 6) or 6)
        self._max_candles = int(_get_attr(gb, "label_max_candles", 6000) or 6000)
        self._prefer_perp = bool(_get_attr(gb, "label_prefer_perp", True))

        # metadata fields
        self._decided_by = str(_get_attr(gb, "barrier_decided_by", None) or "labeler")

        # observability
        self._log_every_s = float(_sf(_get_attr(gb, "label_log_interval_seconds", None), 300.0))
        self._log_every_s = max(10.0, self._log_every_s)

        self._slow_episode_s = float(_sf(_get_attr(gb, "label_slow_episode_seconds", None), 8.0))
        self._slow_episode_s = max(1.0, self._slow_episode_s)

        self._slow_candles_fetch_s = float(_sf(_get_attr(gb, "label_slow_candles_fetch_seconds", None), 4.0))
        self._slow_candles_fetch_s = max(0.5, self._slow_candles_fetch_s)

        self._tick_id = 0
        self._last_summary_ts = 0.0

        self._conn: Optional[sqlite3.Connection] = None
        self._stats = LabelerStats()

        # episodes mapping (detected)
        self._ep_col_symbol: str = "gb_01_symbol"
        self._ep_col_scenario: str = "gb_02_scenario"
        self._ep_col_entry_price: str = "entry_price"

        # table names (resolved)
        self._outcomes_table: str = "outcomes"          # preferred
        self._barrier_table: str = "barrier_labels"     # expected

        # schema maps
        self._outcomes_cols: set[str] = set()
        self._barrier_cols: set[str] = set()
        self._outcomes_info: Dict[str, Dict[str, Any]] = {}
        self._barrier_info: Dict[str, Dict[str, Any]] = {}

        self._init_db()

        # One-time init log (contract clarity)
        try:
            logger.info(
                "GBLabeler init: enabled=%s db_path=%s outcomes_table=%s requested=%s grid_version=%s horizons=%s "
                "skip_while_training=%s status_file=%s",
                bool(self._enabled),
                str(self._resolve_db_path()),
                str(self._outcomes_table),
                str(self._outcomes_table_requested),
                str(self._grid_version),
                list(self._horizons),
                bool(self._skip_while_training),
                str(self._train_status_path()),
            )
        except Exception:
            pass

    @property
    def stats(self) -> LabelerStats:
        return self._stats

    # ============================================================
    # Async-training guard
    # ============================================================

    def _resolve_artifacts_dir(self) -> Path:
        """
        Must match trainer's resolution for status_file discovery:
          - settings.gb.models_dir
          - else settings.gb.trainer.artifacts_dir
          - else "models/gb"
        Relative paths resolved to project root.
        """
        gb = _get_attr(self._settings, "gb", None)
        trainer_cfg = _get_attr(gb, "trainer", None) if gb is not None else None

        raw = (
            _get_attr(gb, "models_dir", None)
            or _get_attr(trainer_cfg, "artifacts_dir", None)
            or _get_nested(self._settings, "gb.models_dir", None)
            or _get_nested(self._settings, "gb.trainer.artifacts_dir", None)
            or "models/gb"
        )

        p = Path(str(raw))
        return _resolve_rel_to_root(p)

    def _train_status_path(self) -> Path:
        raw = str(self._status_file_raw or "train_status.json").strip() or "train_status.json"
        p = Path(raw)

        if p.is_absolute():
            return p.resolve()

        # If user provided just "train_status.json" -> keep under artifacts_dir.
        if _is_name_only_path(p):
            return (self._resolve_artifacts_dir() / p.name).resolve()

        # If user provided "models/gb/train_status.json" -> resolve from project root (NOT artifacts_dir).
        return _resolve_rel_to_root(p)

    def _read_train_status(self) -> Dict[str, Any]:
        p = self._train_status_path()
        try:
            if not p.exists():
                return {}
            txt = p.read_text(encoding="utf-8")
            if not txt.strip():
                return {}
            v = json.loads(txt)
            return v if isinstance(v, dict) else {}
        except Exception:
            return {}

    def _is_training_running(self, trainer_obj: Any = None) -> bool:
        # Prefer live trainer if injected
        try:
            if trainer_obj is not None and hasattr(trainer_obj, "is_running") and callable(getattr(trainer_obj, "is_running")):
                return bool(trainer_obj.is_running())
        except Exception:
            pass

        # Fallback: parse status file
        st = self._read_train_status()
        if not st:
            return False

        running_flag = st.get("running")
        if isinstance(running_flag, bool):
            return running_flag

        state = str(st.get("state") or st.get("status") or "").strip().lower()

        running_states = {"running", "queued", "started", "in_progress", "training", "already_running"}
        finished_states = {"finished", "finished_ok", "finished_fail", "idle", "not_due", "disabled", "done", "success", "fail", "error"}

        if state in running_states:
            return True
        if state in finished_states:
            return False

        started_at = st.get("started_at") or st.get("started_at_ms") or st.get("started_ms") or 0
        finished_at = st.get("finished_at") or st.get("finished_at_ms") or st.get("finished_ms") or 0
        ok = st.get("ok")

        def _has_value(x: Any) -> bool:
            if x is None:
                return False
            if isinstance(x, (int, float)):
                return float(x) > 0
            if isinstance(x, str):
                return bool(x.strip())
            return True

        if _has_value(started_at) and not _has_value(finished_at) and not isinstance(ok, bool):
            return True

        return False

    # ============================================================
    # DB init / detection / migrations
    # ============================================================

    def _resolve_db_path(self) -> Path:
        """
        IMPORTANT: resolve relative DB paths from PROJECT ROOT (not from src/).
        This must align with GradientStore/Trainer/Monitor.
        """
        return _resolve_rel_to_root(Path(self._db_path))

    def _connect(self) -> sqlite3.Connection:
        if self._conn is not None:
            return self._conn
        path = self._resolve_db_path()
        _ensure_dir(path)
        conn = sqlite3.connect(str(path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA temp_store=MEMORY;")
            conn.execute("PRAGMA busy_timeout=5000;")
        except Exception:
            pass
        self._conn = conn
        return conn

    @staticmethod
    def _table_exists(conn: sqlite3.Connection, table: str) -> bool:
        r = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name=? LIMIT 1",
            (table,),
        ).fetchone()
        return r is not None

    @staticmethod
    def _table_columns(conn: sqlite3.Connection, table: str) -> List[str]:
        try:
            rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
            return [str(r["name"]) for r in rows] if rows else []
        except Exception:
            return []

    @staticmethod
    def _table_info_map(conn: sqlite3.Connection, table: str) -> Dict[str, Dict[str, Any]]:
        """
        Returns a mapping: col -> {type, notnull, dflt_value, pk}
        """
        out: Dict[str, Dict[str, Any]] = {}
        try:
            rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
            for r in rows or []:
                name = str(r["name"])
                out[name] = {
                    "type": r["type"],
                    "notnull": int(r["notnull"] or 0),
                    "dflt_value": r["dflt_value"],
                    "pk": int(r["pk"] or 0),
                }
        except Exception:
            return {}
        return out

    @staticmethod
    def _add_column_if_missing(conn: sqlite3.Connection, table: str, col: str, col_type_sql: str) -> bool:
        cols = set(GBLabeler._table_columns(conn, table))
        if col in cols:
            return False
        try:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {col_type_sql}")
            logger.info("GBLabeler: migrated %s -> added column %s (%s)", table, col, col_type_sql)
            return True
        except Exception as e:  # noqa: BLE001
            logger.warning("GBLabeler: failed migration ALTER TABLE %s ADD COLUMN %s: %s", table, col, e)
            return False

    def _detect_episode_columns(self, conn: sqlite3.Connection) -> None:
        if not self._table_exists(conn, "episodes"):
            return

        cols = set(self._table_columns(conn, "episodes"))

        if "gb_01_symbol" in cols and "gb_02_scenario" in cols:
            self._ep_col_symbol = "gb_01_symbol"
            self._ep_col_scenario = "gb_02_scenario"
        elif "symbol" in cols and "scenario" in cols:
            self._ep_col_symbol = "symbol"
            self._ep_col_scenario = "scenario"
        else:
            self._ep_col_symbol = "gb_01_symbol"
            self._ep_col_scenario = "gb_02_scenario"

        if "entry_price" in cols:
            self._ep_col_entry_price = "entry_price"
        elif "gb_03_entry_price" in cols:
            self._ep_col_entry_price = "gb_03_entry_price"
        else:
            self._ep_col_entry_price = "entry_price"

    def _detect_table_names(self, conn: sqlite3.Connection) -> None:
        """
        Contract-first selection:
          - If requested outcomes -> set outcomes (create if missing)
          - If requested episode_outcomes -> use it
        """
        req = str(self._outcomes_table_requested or "outcomes").strip().lower()
        if req == "episode_outcomes":
            self._outcomes_table = "episode_outcomes"
        else:
            self._outcomes_table = "outcomes"

        self._barrier_table = "barrier_labels"

    def _create_tables_if_missing(self, conn: sqlite3.Connection) -> None:
        # episode_outcomes: create only if it is the chosen table and missing
        if self._outcomes_table == "episode_outcomes" and not self._table_exists(conn, "episode_outcomes"):
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS episode_outcomes (
                  symbol TEXT NOT NULL,
                  scenario TEXT NOT NULL,
                  timestamp_ms INTEGER NOT NULL,
                  entry_price REAL,
                  horizon_minutes INTEGER NOT NULL,
                  grid_version TEXT NOT NULL DEFAULT 'v1',

                  mfe_pct REAL,
                  mae_pct REAL,
                  high_max REAL,
                  low_min REAL,

                  close_price_at_horizon REAL,
                  ret_end_pct REAL,

                  candles_count INTEGER,
                  computed_at INTEGER,
                  labeled_at_ms INTEGER NOT NULL,

                  PRIMARY KEY (symbol, scenario, timestamp_ms, horizon_minutes, grid_version)
                );
                CREATE INDEX IF NOT EXISTS idx_episode_outcomes_lookup
                  ON episode_outcomes(symbol, scenario, timestamp_ms, horizon_minutes);
                """
            )

        # barrier_labels: create only if missing
        if not self._table_exists(conn, "barrier_labels"):
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS barrier_labels (
                  symbol TEXT NOT NULL,
                  scenario TEXT NOT NULL,
                  timestamp_ms INTEGER NOT NULL,
                  horizon_minutes INTEGER NOT NULL,
                  side TEXT NOT NULL,

                  decided_by TEXT NOT NULL DEFAULT 'labeler',
                  computed_at INTEGER NOT NULL DEFAULT 0,

                  tp_pct REAL NOT NULL,
                  sl_pct REAL NOT NULL,

                  label INTEGER NOT NULL,
                  win INTEGER,
                  result INTEGER,
                  tp_bps INTEGER,
                  sl_bps INTEGER,

                  touch_ts_ms INTEGER,
                  hit_ts_ms INTEGER,
                  hit_kind TEXT,
                  ambiguous INTEGER,
                  candles_count INTEGER,
                  labeled_at_ms INTEGER,
                  grid_version TEXT,

                  PRIMARY KEY (symbol, scenario, timestamp_ms, horizon_minutes, side, tp_pct, sl_pct)
                );
                CREATE INDEX IF NOT EXISTS idx_barrier_lookup
                  ON barrier_labels(symbol, scenario, timestamp_ms, horizon_minutes, side);
                """
            )

        # outcomes: create minimal compatible schema only if missing
        if self._outcomes_table == "outcomes" and not self._table_exists(conn, "outcomes"):
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS outcomes (
                  symbol TEXT NOT NULL,
                  scenario TEXT NOT NULL,
                  timestamp_ms INTEGER NOT NULL,
                  entry_price REAL,
                  horizon_minutes INTEGER NOT NULL,

                  max_up_pct REAL,
                  max_down_pct REAL,

                  mfe_pct REAL,
                  mae_pct REAL,

                  high_max REAL,
                  low_min REAL,

                  close_price_at_horizon REAL,
                  ret_end_pct REAL,

                  candles_count INTEGER,

                  computed_at INTEGER NOT NULL DEFAULT 0,
                  labeled_at_ms INTEGER NOT NULL,
                  grid_version TEXT,

                  PRIMARY KEY (symbol, scenario, timestamp_ms, horizon_minutes)
                );
                CREATE INDEX IF NOT EXISTS idx_outcomes_lookup
                  ON outcomes(symbol, scenario, timestamp_ms, horizon_minutes);
                """
            )

    def _apply_migrations(self, conn: sqlite3.Connection) -> None:
        # Outcomes table drift-safe columns
        if self._table_exists(conn, self._outcomes_table):
            t = self._outcomes_table
            self._add_column_if_missing(conn, t, "entry_price", "REAL")
            self._add_column_if_missing(conn, t, "max_up_pct", "REAL")
            self._add_column_if_missing(conn, t, "max_down_pct", "REAL")
            self._add_column_if_missing(conn, t, "mfe_pct", "REAL")
            self._add_column_if_missing(conn, t, "mae_pct", "REAL")
            self._add_column_if_missing(conn, t, "high_max", "REAL")
            self._add_column_if_missing(conn, t, "low_min", "REAL")

            # TTL learning support
            self._add_column_if_missing(conn, t, "close_price_at_horizon", "REAL")
            self._add_column_if_missing(conn, t, "ret_end_pct", "REAL")

            self._add_column_if_missing(conn, t, "candles_count", "INTEGER")
            self._add_column_if_missing(conn, t, "labeled_at_ms", "INTEGER")
            self._add_column_if_missing(conn, t, "computed_at", "INTEGER")
            self._add_column_if_missing(conn, t, "grid_version", "TEXT")

        # Barrier labels drift-safe columns for joins/monitor
        if self._table_exists(conn, self._barrier_table):
            t2 = self._barrier_table
            self._add_column_if_missing(conn, t2, "label", "INTEGER")
            self._add_column_if_missing(conn, t2, "win", "INTEGER")
            self._add_column_if_missing(conn, t2, "result", "INTEGER")
            self._add_column_if_missing(conn, t2, "tp_bps", "INTEGER")
            self._add_column_if_missing(conn, t2, "sl_bps", "INTEGER")
            self._add_column_if_missing(conn, t2, "tp_pct", "REAL")
            self._add_column_if_missing(conn, t2, "sl_pct", "REAL")
            self._add_column_if_missing(conn, t2, "decided_by", "TEXT")
            self._add_column_if_missing(conn, t2, "computed_at", "INTEGER")
            self._add_column_if_missing(conn, t2, "touch_ts_ms", "INTEGER")
            self._add_column_if_missing(conn, t2, "hit_ts_ms", "INTEGER")
            self._add_column_if_missing(conn, t2, "hit_kind", "TEXT")
            self._add_column_if_missing(conn, t2, "ambiguous", "INTEGER")
            self._add_column_if_missing(conn, t2, "candles_count", "INTEGER")
            self._add_column_if_missing(conn, t2, "labeled_at_ms", "INTEGER")
            self._add_column_if_missing(conn, t2, "grid_version", "TEXT")

    def _refresh_schema(self, conn: sqlite3.Connection) -> None:
        if self._table_exists(conn, self._outcomes_table):
            self._outcomes_cols = set(self._table_columns(conn, self._outcomes_table))
            self._outcomes_info = self._table_info_map(conn, self._outcomes_table)
        else:
            self._outcomes_cols = set()
            self._outcomes_info = {}

        if self._table_exists(conn, self._barrier_table):
            self._barrier_cols = set(self._table_columns(conn, self._barrier_table))
            self._barrier_info = self._table_info_map(conn, self._barrier_table)
        else:
            self._barrier_cols = set()
            self._barrier_info = {}

    def _init_db(self) -> None:
        conn = self._connect()

        self._detect_table_names(conn)
        self._detect_episode_columns(conn)

        # Create / migrate preferred outcomes table first (contract)
        try:
            self._create_tables_if_missing(conn)
            self._apply_migrations(conn)
            self._refresh_schema(conn)
            conn.commit()
        except Exception as e:  # noqa: BLE001
            logger.warning("GBLabeler: init DB failed for outcomes_table=%s: %s", self._outcomes_table, e)

        # If requested outcomes but table still missing/unusable -> fallback to episode_outcomes
        if self._outcomes_table == "outcomes" and not self._table_exists(conn, "outcomes"):
            logger.warning("GBLabeler: outcomes table missing after init -> fallback to episode_outcomes")
            self._outcomes_table = "episode_outcomes"
            try:
                self._create_tables_if_missing(conn)
                self._apply_migrations(conn)
                self._refresh_schema(conn)
                conn.commit()
            except Exception as e:  # noqa: BLE001
                logger.error("GBLabeler: fallback init DB failed for episode_outcomes: %s", e)

    # ============================================================
    # Grid selection (per horizon)
    # ============================================================

    def _grid_for_horizon(self, horizon_minutes: int) -> Tuple[List[float], List[float]]:
        h = int(horizon_minutes)
        if h in self._grid_by_h:
            tp, sl = self._grid_by_h[h]
            if tp and sl:
                return list(tp), list(sl)
        return list(self._tp_grid_default), list(self._sl_grid_default)

    # ============================================================
    # Tick
    # ============================================================

    def tick(self, *, api: Any, now: Any = None, state: Any = None, **kwargs: Any) -> None:
        _ = now
        _ = state

        self._tick_id += 1
        tick_id = self._tick_id
        t0 = time.time()

        trainer_obj = (
            kwargs.get("trainer")
            or kwargs.get("gb_trainer")
            or kwargs.get("trainer_obj")
            or kwargs.get("gb_trainer_obj")
        )

        monitor = (
            kwargs.get("monitor")
            or kwargs.get("gb_monitor")
            or kwargs.get("monitor_obj")
            or kwargs.get("gb_monitor_obj")
        )

        try:
            if not self._enabled:
                self._stats.skipped_disabled += 1
                self._maybe_log_summary(
                    tick_id=tick_id,
                    dt_s=time.time() - t0,
                    batch_limit=self._label_per_tick,
                    fetched=0,
                    reason="disabled",
                    force=False,
                )
                return

            if self._skip_while_training and self._is_training_running(trainer_obj):
                self._stats.skipped_training_running += 1
                self._maybe_log_summary(
                    tick_id=tick_id,
                    dt_s=time.time() - t0,
                    batch_limit=self._label_per_tick,
                    fetched=0,
                    reason="training_running",
                    force=False,
                )
                return

            if api is None:
                raise RuntimeError("GBLabeler: api is required")

            conn = self._connect()
            # Keep schema fresh in case DB was swapped/migrated during runtime
            try:
                self._detect_table_names(conn)
                self._apply_migrations(conn)
                self._refresh_schema(conn)
            except Exception as e:  # noqa: BLE001
                logger.warning("GBLabeler: schema refresh failed: %s", e)

            if not self._table_exists(conn, "episodes"):
                self._maybe_log_summary(
                    tick_id=tick_id,
                    dt_s=time.time() - t0,
                    batch_limit=self._label_per_tick,
                    fetched=0,
                    reason="no_episodes_table",
                    force=False,
                )
                return

            t_fetch0 = time.time()
            todo = self._fetch_unlabeled_episodes(conn, limit=self._label_per_tick)
            fetch_dt = time.time() - t_fetch0

            if not todo:
                self._maybe_log_summary(
                    tick_id=tick_id,
                    dt_s=time.time() - t0,
                    batch_limit=self._label_per_tick,
                    fetched=0,
                    reason="empty",
                    force=False,
                    extra=f"fetch_dt={fetch_dt:.3f}s outcomes_table={self._outcomes_table}",
                )
                return

            logger.debug(
                "GBLabeler tick start: tick_id=%s fetched=%s limit=%s grid_version=%s fetch_dt=%.3fs outcomes_table=%s",
                tick_id,
                len(todo),
                self._label_per_tick,
                self._grid_version,
                fetch_dt,
                self._outcomes_table,
            )

            for ep in todo:
                self._stats.episodes_scanned += 1
                ep_t0 = time.time()
                try:
                    self._label_one_episode(conn, api=api, ep=ep, monitor=monitor)
                except Exception as e:  # noqa: BLE001
                    self._stats.errors += 1
                    self._stats.last_exception = f"{type(e).__name__}: {e}"
                    self._stats.last_exception_at_ms = _utc_ms()
                    logger.exception("GBLabeler: episode labeling failed: %s (ep=%s)", e, _json_dumps(ep))
                finally:
                    ep_dt = time.time() - ep_t0
                    if ep_dt >= self._slow_episode_s:
                        logger.warning(
                            "GBLabeler: slow episode labeling: %.3fs (symbol=%s scenario=%s ts_ms=%s)",
                            ep_dt,
                            str(ep.get("symbol")),
                            str(ep.get("scenario")),
                            str(ep.get("timestamp_ms")),
                        )

            try:
                conn.commit()
            except Exception as e:  # noqa: BLE001
                logger.warning("GBLabeler: commit failed: %s", e)

            self._maybe_log_summary(
                tick_id=tick_id,
                dt_s=time.time() - t0,
                batch_limit=self._label_per_tick,
                fetched=len(todo),
                reason="ok",
                force=True,
            )

        except Exception as e:  # noqa: BLE001
            self._stats.errors += 1
            self._stats.last_exception = f"{type(e).__name__}: {e}"
            self._stats.last_exception_at_ms = _utc_ms()
            logger.exception("GBLabeler: tick crashed: %s", e)
            self._maybe_log_summary(
                tick_id=tick_id,
                dt_s=time.time() - t0,
                batch_limit=self._label_per_tick,
                fetched=0,
                reason="tick_exception",
                force=True,
            )

    def _maybe_log_summary(
        self,
        *,
        tick_id: int,
        dt_s: float,
        batch_limit: int,
        fetched: int,
        reason: str,
        force: bool,
        extra: str = "",
    ) -> None:
        now_ts = time.time()
        if not force and (now_ts - self._last_summary_ts) < self._log_every_s:
            return
        self._last_summary_ts = now_ts

        s = self._stats
        msg = (
            "GBLabeler tick finish: "
            f"tick_id={tick_id} reason={reason} dt={dt_s:.3f}s fetched={fetched}/{batch_limit} "
            f"scanned={s.episodes_scanned} labeled={s.episodes_labeled} "
            f"outcomes={s.outcomes_written} barrier_rows={s.barrier_rows_written} "
            f"skip_no_entry={s.skipped_no_entry} skip_no_candles={s.skipped_no_candles} "
            f"skip_training_running={s.skipped_training_running} "
            f"outcomes_fail={s.outcomes_write_fail} barrier_fail={s.barrier_write_fail} "
            f"errors={s.errors} outcomes_table={self._outcomes_table}"
        )
        if extra:
            msg += f" {extra}"
        logger.info("%s", msg)

    # ============================================================
    # Fetch candidates
    # ============================================================

    def _fetch_unlabeled_episodes(self, conn: sqlite3.Connection, *, limit: int) -> List[Dict[str, Any]]:
        if not self._horizons:
            return []

        max_h = max(self._horizons)
        min_age_ms = int(self._min_age_minutes) * 60_000
        now_ms = _utc_ms()

        sym_col = self._ep_col_symbol
        scen_col = self._ep_col_scenario
        ep_entry_col = self._ep_col_entry_price

        if not self._table_exists(conn, self._outcomes_table):
            return []

        out_cols = set(self._table_columns(conn, self._outcomes_table))
        has_grid_version = "grid_version" in out_cols

        # Compatibility rule:
        #   - if outcomes has grid_version but old rows may have NULL/empty -> treat as matching current version.
        gv_match_sql = "o.grid_version = ?"
        if self._outcomes_table == "outcomes":
            gv_match_sql = "(o.grid_version = ? OR o.grid_version IS NULL OR o.grid_version = '')"

        if has_grid_version:
            sql = f"""
            SELECT
              e.{sym_col} AS symbol,
              e.{scen_col} AS scenario,
              e.timestamp_ms AS timestamp_ms,
              e.{ep_entry_col} AS entry_price
            FROM episodes e
            LEFT JOIN {self._outcomes_table} o
              ON o.symbol = e.{sym_col}
             AND o.scenario = e.{scen_col}
             AND o.timestamp_ms = e.timestamp_ms
             AND o.horizon_minutes = ?
             AND {gv_match_sql}
            WHERE o.symbol IS NULL
              AND e.timestamp_ms <= ?
            ORDER BY e.timestamp_ms ASC
            LIMIT ?
            """
            rows = conn.execute(
                sql,
                (int(max_h), str(self._grid_version), int(now_ms - min_age_ms), int(limit)),
            ).fetchall()
            return [dict(r) for r in rows] if rows else []

        sql = f"""
        SELECT
          e.{sym_col} AS symbol,
          e.{scen_col} AS scenario,
          e.timestamp_ms AS timestamp_ms,
          e.{ep_entry_col} AS entry_price
        FROM episodes e
        LEFT JOIN {self._outcomes_table} o
          ON o.symbol = e.{sym_col}
         AND o.scenario = e.{scen_col}
         AND o.timestamp_ms = e.timestamp_ms
         AND o.horizon_minutes = ?
        WHERE o.symbol IS NULL
          AND e.timestamp_ms <= ?
        ORDER BY e.timestamp_ms ASC
        LIMIT ?
        """
        rows = conn.execute(sql, (int(max_h), int(now_ms - min_age_ms), int(limit))).fetchall()
        return [dict(r) for r in rows] if rows else []

    # ============================================================
    # Label one episode
    # ============================================================

    def _label_one_episode(self, conn: sqlite3.Connection, *, api: Any, ep: Dict[str, Any], monitor: Any = None) -> None:
        symbol = str(ep.get("symbol") or "").strip()
        scenario = str(ep.get("scenario") or "").strip()
        ts_ms = _si(ep.get("timestamp_ms"), 0)

        entry = ep.get("entry_price")
        entry_price = float(_sf(entry, 0.0)) if entry is not None else 0.0

        if not symbol or not scenario or ts_ms <= 0 or entry_price <= 0:
            self._stats.skipped_no_entry += 1
            return

        labeled_at = _utc_ms()
        computed_at = labeled_at  # used when schema has computed_at NOT NULL

        max_h = max(self._horizons) if self._horizons else 1440
        end_ms = ts_ms + int(max_h) * 60_000

        t_fetch0 = time.time()

        klines = None
        if hasattr(api, "get_klines_window") and callable(getattr(api, "get_klines_window")):
            klines = api.get_klines_window(
                symbol=symbol,
                start_ms=ts_ms,
                end_ms=end_ms,
                prefer_perp=self._prefer_perp,
                max_candles=self._max_candles,
            )
        elif hasattr(api, "get_klines_window_1m") and callable(getattr(api, "get_klines_window_1m")):
            cat_perp = _get_attr(_get_attr(self._settings, "bybit", None), "category_perp", "linear")
            klines = api.get_klines_window_1m(
                category=cat_perp,
                symbol=symbol,
                start_ms=ts_ms,
                end_ms=end_ms,
                max_candles=self._max_candles,
            )
        else:
            raise RuntimeError("API must provide get_klines_window or get_klines_window_1m for GB labeling")

        fetch_dt = time.time() - t_fetch0
        if fetch_dt >= self._slow_candles_fetch_s:
            logger.warning("GBLabeler: slow candles fetch: %.3fs (symbol=%s ts_ms=%s max_h=%s)", fetch_dt, symbol, ts_ms, max_h)

        if not klines:
            self._stats.skipped_no_candles += 1
            return

        # Build outcomes rows
        outcomes_rows: List[Dict[str, Any]] = []
        for h in self._horizons:
            sub = self._slice_klines(klines, end_ts_ms=ts_ms + int(h) * 60_000)
            if not sub:
                continue

            max_up_pct, max_down_pct, high_max, low_min = self._compute_mfe_mae(entry_price, sub)
            close_px, ret_end_pct = self._compute_close_return(entry_price, sub)

            outcomes_rows.append(
                {
                    "symbol": symbol,
                    "scenario": scenario,
                    "timestamp_ms": int(ts_ms),
                    "entry_price": float(entry_price),
                    "horizon_minutes": int(h),

                    # legacy names
                    "max_up_pct": float(max_up_pct),
                    "max_down_pct": float(max_down_pct),

                    # newer names
                    "mfe_pct": float(max_up_pct),
                    "mae_pct": float(max_down_pct),

                    "high_max": float(high_max),
                    "low_min": float(low_min),

                    # TTL learning support
                    "close_price_at_horizon": float(close_px),
                    "ret_end_pct": float(ret_end_pct),

                    "candles_count": int(len(sub)),

                    # critical: provide computed_at if exists
                    "computed_at": int(computed_at),
                    "labeled_at_ms": int(labeled_at),
                    "grid_version": str(self._grid_version),
                }
            )

        if outcomes_rows:
            try:
                self._insert_outcomes_rows(conn, outcomes_rows)
                self._stats.outcomes_written += len(outcomes_rows)
                if monitor is not None and hasattr(monitor, "report_outcomes_insert"):
                    try:
                        monitor.report_outcomes_insert(ok=True)
                    except Exception:
                        pass
            except Exception as e:  # noqa: BLE001
                self._stats.outcomes_write_fail += 1
                self._stats.errors += 1
                self._stats.last_exception = f"{type(e).__name__}: {e}"
                self._stats.last_exception_at_ms = _utc_ms()
                if monitor is not None and hasattr(monitor, "report_outcomes_insert"):
                    try:
                        monitor.report_outcomes_insert(ok=False, exc=e)
                    except Exception:
                        pass
                logger.exception("GBLabeler: outcomes insert failed: %s", e)

        # Build barrier grid rows
        barrier_rows: List[Dict[str, Any]] = []
        for h in self._horizons:
            sub = self._slice_klines(klines, end_ts_ms=ts_ms + int(h) * 60_000)
            if not sub:
                continue

            tp_grid, sl_grid = self._grid_for_horizon(h)

            barrier_rows.extend(
                self._compute_barrier_grid(
                    symbol=symbol,
                    scenario=scenario,
                    ts_ms=ts_ms,
                    entry_price=entry_price,
                    horizon_minutes=h,
                    side="long",
                    decided_by=self._decided_by,
                    computed_at=computed_at,
                    grid_version=self._grid_version,
                    candles=sub,
                    tp_grid=tp_grid,
                    sl_grid=sl_grid,
                    labeled_at=labeled_at,
                )
            )
            barrier_rows.extend(
                self._compute_barrier_grid(
                    symbol=symbol,
                    scenario=scenario,
                    ts_ms=ts_ms,
                    entry_price=entry_price,
                    horizon_minutes=h,
                    side="short",
                    decided_by=self._decided_by,
                    computed_at=computed_at,
                    grid_version=self._grid_version,
                    candles=sub,
                    tp_grid=tp_grid,
                    sl_grid=sl_grid,
                    labeled_at=labeled_at,
                )
            )

        if barrier_rows:
            try:
                self._insert_barrier_rows(conn, barrier_rows)
                self._stats.barrier_rows_written += len(barrier_rows)
                if monitor is not None and hasattr(monitor, "report_barrier_insert"):
                    try:
                        monitor.report_barrier_insert(ok=True)
                    except Exception:
                        pass
            except Exception as e:  # noqa: BLE001
                self._stats.barrier_write_fail += 1
                self._stats.errors += 1
                self._stats.last_exception = f"{type(e).__name__}: {e}"
                self._stats.last_exception_at_ms = _utc_ms()
                if monitor is not None and hasattr(monitor, "report_barrier_insert"):
                    try:
                        monitor.report_barrier_insert(ok=False, exc=e)
                    except Exception:
                        pass
                logger.exception("GBLabeler: barrier_labels insert failed: %s", e)

        self._stats.episodes_labeled += 1

    # ============================================================
    # Inserts (schema-drift safe)
    # ============================================================

    def _insert_outcomes_rows(self, conn: sqlite3.Connection, rows: List[Dict[str, Any]]) -> None:
        """
        Critical drift fix:
          - If outcomes/episode_outcomes has computed_at and it is NOT NULL (even without default),
            we MUST supply a non-null value.
          - This insert references only existing columns.
        """
        table = self._outcomes_table
        cols = set(self._table_columns(conn, table))
        info = self._table_info_map(conn, table)

        base = ["symbol", "scenario", "timestamp_ms", "horizon_minutes"]
        optional: List[str] = []
        for c in (
            "entry_price",
            "max_up_pct",
            "max_down_pct",
            "mfe_pct",
            "mae_pct",
            "high_max",
            "low_min",
            "close_price_at_horizon",
            "ret_end_pct",
            "candles_count",
            "computed_at",
            "labeled_at_ms",
            "grid_version",
        ):
            if c in cols:
                optional.append(c)

        use_cols = base + optional
        placeholders = ", ".join(["?"] * len(use_cols))
        col_sql = ", ".join(use_cols)
        sql = f"INSERT OR REPLACE INTO {table} ({col_sql}) VALUES ({placeholders})"

        def _value_for(col: str, r: Dict[str, Any]) -> Any:
            v = r.get(col)

            if col == "computed_at":
                if v is None or int(_si(v, 0)) == 0:
                    v = r.get("labeled_at_ms") or _utc_ms()
                return int(_si(v, _utc_ms()))

            if col == "labeled_at_ms":
                if v is None or int(_si(v, 0)) == 0:
                    v = r.get("computed_at") or _utc_ms()
                return int(_si(v, _utc_ms()))

            if col == "grid_version":
                return str(v or self._grid_version or "v1")

            if col == "close_price_at_horizon":
                px = _sf(v, 0.0)
                if px <= 0:
                    # fallback to entry_price if provided
                    px = _sf(r.get("entry_price"), 0.0)
                return float(px) if px > 0 else None

            if col == "ret_end_pct":
                # keep as float; if missing, fallback to 0
                return float(_sf(v, 0.0))

            return v

        computed_notnull = bool(info.get("computed_at", {}).get("notnull", 0) == 1) if "computed_at" in cols else False

        payload: List[Tuple[Any, ...]] = []
        for r in rows:
            if "computed_at" in cols and computed_notnull and r.get("computed_at") is None:
                r["computed_at"] = int(_si(r.get("labeled_at_ms"), _utc_ms()))
            payload.append(tuple(_value_for(c, r) for c in use_cols))

        conn.executemany(sql, payload)

    def _insert_barrier_rows(self, conn: sqlite3.Connection, rows: List[Dict[str, Any]]) -> None:
        table = self._barrier_table
        cols = set(self._table_columns(conn, table))
        info = self._table_info_map(conn, table)

        # choose correct touch timestamp column
        ts_col = "touch_ts_ms" if "touch_ts_ms" in cols else ("hit_ts_ms" if "hit_ts_ms" in cols else None)

        has_label = "label" in cols
        has_win = "win" in cols
        has_result = "result" in cols

        use_cols: List[str] = ["symbol", "scenario", "timestamp_ms", "horizon_minutes", "side"]

        for c in ("decided_by", "computed_at", "grid_version"):
            if c in cols:
                use_cols.append(c)

        # thresholds
        for c in ("tp_pct", "sl_pct", "tp_bps", "sl_bps"):
            if c in cols:
                use_cols.append(c)

        # label mirrors
        if has_label:
            use_cols.append("label")
        if has_win:
            use_cols.append("win")
        if has_result:
            use_cols.append("result")

        # extras
        if ts_col:
            use_cols.append(ts_col)
        for c in ("hit_kind", "ambiguous", "candles_count", "labeled_at_ms"):
            if c in cols:
                use_cols.append(c)

        placeholders = ", ".join(["?"] * len(use_cols))
        col_sql = ", ".join(use_cols)
        sql = f"INSERT OR REPLACE INTO {table} ({col_sql}) VALUES ({placeholders})"

        computed_notnull = bool(info.get("computed_at", {}).get("notnull", 0) == 1) if "computed_at" in cols else False

        payload: List[Tuple[Any, ...]] = []
        for r in rows:
            r2 = dict(r)

            win_val = int(_si(r2.get("win", r2.get("label", 0)), 0))
            if has_label:
                r2["label"] = int(_si(r2.get("label", win_val), win_val))
            if has_win:
                r2["win"] = win_val
            if has_result:
                r2["result"] = win_val

            if "computed_at" in cols:
                ca = r2.get("computed_at")
                if ca is None or int(_si(ca, 0)) == 0:
                    r2["computed_at"] = int(_si(r2.get("labeled_at_ms"), _utc_ms()))
                if computed_notnull and r2.get("computed_at") is None:
                    r2["computed_at"] = _utc_ms()

            payload.append(tuple(r2.get(c) for c in use_cols))

        conn.executemany(sql, payload)

    # ============================================================
    # Core computations
    # ============================================================

    @staticmethod
    def _slice_klines(klines: Sequence[Dict[str, Any]], *, end_ts_ms: int) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for c in klines:
            ts = _si(c.get("ts_ms"), 0)
            if ts <= 0:
                continue
            if ts > end_ts_ms:
                break
            out.append(c)
        return out

    @staticmethod
    def _compute_mfe_mae(entry_price: float, candles: Sequence[Dict[str, Any]]) -> Tuple[float, float, float, float]:
        high_max = entry_price
        low_min = entry_price

        for c in candles:
            h = _sf(c.get("high"), entry_price)
            l = _sf(c.get("low"), entry_price)
            if h > high_max:
                high_max = h
            if l < low_min:
                low_min = l

        max_up_pct = (high_max - entry_price) / max(_EPS, entry_price) * 100.0
        max_down_pct = (low_min - entry_price) / max(_EPS, entry_price) * 100.0

        if max_up_pct < 0:
            max_up_pct = 0.0
        if max_down_pct > 0:
            max_down_pct = 0.0

        return float(max_up_pct), float(max_down_pct), float(high_max), float(low_min)

    @staticmethod
    def _compute_close_return(entry_price: float, candles: Sequence[Dict[str, Any]]) -> Tuple[float, float]:
        """
        close_price_at_horizon: last available close at/before horizon end.
        ret_end_pct: (close - entry) / entry * 100, signed price return (direction-agnostic).
        """
        if entry_price <= 0:
            return 0.0, 0.0
        if not candles:
            return float(entry_price), 0.0

        last = candles[-1] if candles else {}
        close_px = _sf(last.get("close"), 0.0)
        if close_px <= 0:
            close_px = _sf(last.get("open"), 0.0)
        if close_px <= 0:
            # fallbacks: high/low, then entry
            close_px = _sf(last.get("high"), 0.0)
        if close_px <= 0:
            close_px = _sf(last.get("low"), 0.0)
        if close_px <= 0:
            close_px = float(entry_price)

        ret_end_pct = (close_px - entry_price) / max(_EPS, entry_price) * 100.0
        return float(close_px), float(ret_end_pct)

    def _compute_barrier_grid(
        self,
        *,
        symbol: str,
        scenario: str,
        ts_ms: int,
        entry_price: float,
        horizon_minutes: int,
        side: str,
        decided_by: str,
        computed_at: int,
        grid_version: str,
        candles: Sequence[Dict[str, Any]],
        tp_grid: Sequence[float],
        sl_grid: Sequence[float],
        labeled_at: int,
    ) -> List[Dict[str, Any]]:
        side = side.lower().strip()
        if side not in ("long", "short"):
            raise ValueError("side must be 'long' or 'short'")

        n_candles = int(len(candles))
        decided_by = str(decided_by or "labeler")
        computed_at = int(computed_at or labeled_at or _utc_ms())
        gv = str(grid_version or "v1").strip() or "v1"

        out: List[Dict[str, Any]] = []
        for tp in tp_grid:
            tp = float(tp)
            if tp <= 0:
                continue
            for sl in sl_grid:
                sl = float(sl)
                if sl <= 0:
                    continue

                win, touch_ts, hit_kind, ambiguous = self._barrier_first_touch(
                    entry_price=entry_price,
                    side=side,
                    tp_pct=tp,
                    sl_pct=sl,
                    candles=candles,
                    conservative_same_candle_lose=self._conservative_same_candle_lose,
                )

                out.append(
                    {
                        "symbol": symbol,
                        "scenario": scenario,
                        "timestamp_ms": int(ts_ms),
                        "horizon_minutes": int(horizon_minutes),
                        "side": side,
                        "decided_by": decided_by,
                        "computed_at": computed_at,
                        "grid_version": gv,
                        "tp_pct": float(tp),
                        "sl_pct": float(sl),
                        "tp_bps": int(_pct_to_bps(tp)),
                        "sl_bps": int(_pct_to_bps(sl)),
                        "label": int(win),
                        "win": int(win),
                        "result": int(win),
                        "touch_ts_ms": int(touch_ts) if touch_ts is not None else None,
                        "hit_ts_ms": int(touch_ts) if touch_ts is not None else None,
                        "hit_kind": str(hit_kind),
                        "ambiguous": int(ambiguous),
                        "candles_count": n_candles,
                        "labeled_at_ms": int(labeled_at),
                    }
                )
        return out

    @staticmethod
    def _barrier_first_touch(
        *,
        entry_price: float,
        side: str,
        tp_pct: float,
        sl_pct: float,
        candles: Sequence[Dict[str, Any]],
        conservative_same_candle_lose: bool,
    ) -> Tuple[int, Optional[int], str, int]:
        """
        Returns (win, touch_ts_ms, hit_kind, ambiguous)
          - win: 1 if TP hit first; else 0
          - hit_kind: "tp" | "sl" | "both" | "none"
          - ambiguous=1 if both touched in same candle
        """
        if entry_price <= 0:
            return 0, None, "none", 0

        if side == "long":
            tp_level = entry_price * (1.0 + tp_pct / 100.0)
            sl_level = entry_price * (1.0 - sl_pct / 100.0)
        else:
            tp_level = entry_price * (1.0 - tp_pct / 100.0)
            sl_level = entry_price * (1.0 + sl_pct / 100.0)

        for c in candles:
            ts = _si(c.get("ts_ms"), 0)
            h = _sf(c.get("high"), entry_price)
            l = _sf(c.get("low"), entry_price)

            if side == "long":
                hit_tp = h >= tp_level
                hit_sl = l <= sl_level
            else:
                hit_tp = l <= tp_level
                hit_sl = h >= sl_level

            if hit_tp and hit_sl:
                # Same candle ambiguity: we mark ambiguous=1.
                # Conservative mode treats it as lose (win=0).
                if conservative_same_candle_lose:
                    return 0, (ts if ts > 0 else None), "both", 1
                return 0, (ts if ts > 0 else None), "both", 1

            if hit_tp:
                return 1, (ts if ts > 0 else None), "tp", 0
            if hit_sl:
                return 0, (ts if ts > 0 else None), "sl", 0

        return 0, None, "none", 0

    # ============================================================
    # Parsing helpers
    # ============================================================

    @staticmethod
    def _parse_int_list(v: Any, *, default: List[int]) -> List[int]:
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

    @staticmethod
    def _parse_float_list(v: Any, *, default: List[float]) -> List[float]:
        if v is None:
            return list(default)
        if isinstance(v, (list, tuple)):
            out: List[float] = []
            for x in v:
                try:
                    f = float(x)
                except Exception:
                    continue
                if f > 0:
                    out.append(float(f))
            return out or list(default)
        if isinstance(v, str):
            parts = [p.strip() for p in v.split(",") if p.strip()]
            out2: List[float] = []
            for p in parts:
                try:
                    f = float(p)
                    if f > 0:
                        out2.append(float(f))
                except Exception:
                    continue
            return out2 or list(default)
        return list(default)

    # ============================================================
    # Lifecycle
    # ============================================================

    def close(self) -> None:
        try:
            if self._conn is not None:
                self._conn.close()
        except Exception as e:  # noqa: BLE001
            logger.warning("GBLabeler: error closing DB: %s", e)
        finally:
            self._conn = None


# Backward compatibility for older imports
GradientLabeler = GBLabeler

__all__ = ["GBLabeler", "GradientLabeler", "LabelerStats"]
