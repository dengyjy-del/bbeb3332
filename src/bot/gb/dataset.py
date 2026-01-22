# src/bot/gb/dataset.py
from __future__ import annotations

import json
import logging
import os
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

_EPS = 1e-12


def _sf(x: Any, default: float = 0.0) -> float:
    try:
        if x is None:
            return float(default)
        if isinstance(x, bool):
            return float(default)
        v = float(x)
        if v != v or v in (float("inf"), float("-inf")):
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


def _ensure_dir(p: Path) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)


def _try_parse_json_list(s: Any) -> Optional[List[float]]:
    """
    Parse JSON TEXT that is a list: "[1,2,3]".
    Returns list[float] or None.
    """
    if not isinstance(s, str):
        return None
    t = s.strip()
    if not t or not t.startswith("["):
        return None
    try:
        v = json.loads(t)
    except Exception:
        return None
    if isinstance(v, list):
        return [float(_sf(x, 0.0)) for x in v]
    return None


def _bool_to_int(v: Any) -> int:
    if v is True:
        return 1
    if v is False:
        return 0
    try:
        return 1 if int(v) != 0 else 0
    except Exception:
        return 0


def _get_attr(obj: Any, name: str, default: Any = None) -> Any:
    """
    Safe attribute getter for pydantic models / dataclasses / plain objects / dicts.
    """
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _fnv1a_32(s: str) -> int:
    """
    Deterministic 32-bit FNV-1a hash for strings (stable across runs).
    """
    h = 2166136261
    for ch in s:
        h ^= ord(ch) & 0xFF
        h = (h * 16777619) & 0xFFFFFFFF
    return int(h)


def _project_root_from_here(here: Path) -> Path:
    """
    Resolve *project root* (recommended base) from a file path.

    Strategy:
      1) Walk parents to find directory named 'src'; project root is its parent.
      2) Fallback: <here>.parents[3] for the typical layout: <root>/src/bot/gb/dataset.py
      3) Fallback: current working directory.
    """
    try:
        for p in [here] + list(here.parents):
            if p.name == "src" and p.parent is not None:
                return p.parent.resolve()
    except Exception:
        pass

    try:
        return here.parents[3].resolve()
    except Exception:
        return Path.cwd().resolve()


@dataclass
class DatasetConfig:
    """
    How to build X:
      - include_service_fields: adds timestamp_ms, entry_price, oi_usdt, oi_over_vol24h
      - encode_text_as: 'json_expand' or 'drop' or 'hash'
         * json_expand: expands known list-like TEXT columns into multiple numeric columns
         * drop: removes any remaining TEXT columns from X
         * hash: deterministic hashing of strings to numeric (kept for completeness)
    """
    include_service_fields: bool = True
    encode_text_as: str = "json_expand"  # json_expand|drop|hash


@dataclass
class Dataset:
    """
    Minimal in-memory dataset container for trainer.
    Trainer can convert to pandas / CatBoost Pool later.
    """
    X: List[List[float]]
    feature_names: List[str]

    # Optional targets (barrier + regression)
    y_mfe: Optional[List[float]] = None
    y_mae: Optional[List[float]] = None
    y_barrier: Optional[List[int]] = None

    # Optional TTL-aware targets (added for policy-layer training)
    # - close_price_at_horizon: price at the end of horizon (TTL close)
    # - ret_end_pct: return (%) at the end of horizon, direction-aware may be handled downstream
    y_close_price_at_horizon: Optional[List[float]] = None
    y_ret_end_pct: Optional[List[float]] = None

    # Keys for tracing / joins
    keys: Optional[List[Tuple[str, str, int]]] = None  # (symbol, scenario, timestamp_ms)


class GBDatasetBuilder:
    """
    Unified dataset builder from gradient_store.sqlite.

    Key change (pathing):
      - db_path is resolved from PROJECT ROOT (not from src/), so dataset/trainer/monitor
        all read the same SQLite file as GradientStore.

    Sources:
      - episodes (features)
      - outcomes (preferred) or episode_outcomes (fallback) for per-horizon metrics:
          * MFE/MAE (max_up/max_down or mfe/mae)
          * (optional) close_price_at_horizon
          * (optional) ret_end_pct
      - barrier_labels (win/lose per horizon, side, tp/sl)

    Notes on TEXT columns in episodes:
      Some gb_* columns are TEXT containing JSON arrays (e.g., gb_18_ret_1m_3m_5m_pct).
      For training, we either:
        - expand them into numeric features (recommended)
        - drop them (cleanest numeric-only)
        - hash them (deterministic; typically not needed if you keep numeric-only)
    """

    # List-like JSON TEXT columns we know from episodes schema mapping
    _JSON_LIST_COLS: Dict[str, int] = {
        "gb_18_ret_1m_3m_5m_pct": 3,
        "gb_19_ret_15m_60m_pct": 2,
        "gb_20_ret_4h_24h_pct": 2,
        "gb_22_vol_spike_1m_5m_15m": 3,
        "gb_32_cvd_slope_30m_60m": 2,
        "gb_35_d_oi_5m_15m_60m_pct": 3,
        "gb_37_oi_to_price_15m_60m": 2,
        # current key (15m); keep legacy key for backward DBs
        "gb_44_liq_15m_L_S_usdt": 2,
        "gb_44_liq_1m_L_S_usdt": 2,
        "gb_45_wall_persist_bid_ask_s": 2,
        "gb_47_dist_to_high_low": 2,
        "gb_55_htf_ret_4h_24h_pct": 2,
    }

    # Scalar TEXT columns we always exclude from X
    _TEXT_SCALAR_COLS: List[str] = [
        "gb_01_symbol",
        "gb_02_scenario",
        "gb_03_ts_iso",
        "gb_16_vol_regime",
        "gb_17_reserved",
        "gb_41_turn",
        "gb_54_htf_trend",
    ]

    # Preferred metric column names (best-effort; supports multiple schemas)
    _MFE_COL_CANDIDATES: Tuple[str, ...] = ("mfe_pct", "max_up_pct", "mfe", "max_up")
    _MAE_COL_CANDIDATES: Tuple[str, ...] = ("mae_pct", "max_down_pct", "mae", "max_down")

    # TTL-aware targets (optional, best-effort)
    _RET_END_COL_CANDIDATES: Tuple[str, ...] = (
        "ret_end_pct",
        "return_end_pct",
        "ret_at_horizon_pct",
        "return_at_horizon_pct",
        "horizon_ret_pct",
        "pnl_end_pct",
    )
    _CLOSE_PRICE_COL_CANDIDATES: Tuple[str, ...] = (
        "close_price_at_horizon",
        "close_price",
        "close_px",
        "price_at_horizon",
        "price_end",
        "close_price_end",
    )

    def __init__(
        self,
        settings: Any,
        *,
        cfg: Optional[DatasetConfig] = None,
        grid_version: Optional[str] = None,
        outcomes_table: Optional[str] = None,
    ) -> None:
        self._settings = settings
        self._cfg = cfg or DatasetConfig()

        gs = _get_attr(settings, "gradient_store", None)
        self._db_path = str(_get_attr(gs, "db_path", "data/gradient_store.sqlite"))

        gb = _get_attr(settings, "gb", None)
        gv = grid_version if grid_version is not None else _get_attr(gb, "grid_version", None)
        self._grid_version: str = str(gv or "v1").strip() or "v1"

        # Prefer explicit arg; then optional config if it exists; else None (auto-detect)
        ds_cfg = _get_attr(gb, "dataset", None) if gb is not None else None
        cfg_tbl = (
            _get_attr(ds_cfg, "outcomes_table", None)
            or _get_attr(ds_cfg, "outcomes_table_prefer", None)
            or _get_attr(ds_cfg, "outcomes_table_name", None)
        )
        self._outcomes_table_prefer: Optional[str] = str(outcomes_table or cfg_tbl or "").strip() or None

        self._conn: Optional[sqlite3.Connection] = None

        # schema flags / caches
        self._barrier_has_grid_version: Optional[bool] = None

        self._outcomes_table_name: Optional[str] = None
        self._outcomes_has_grid_version: Optional[bool] = None
        self._outcomes_has_status: Optional[bool] = None
        self._outcomes_mfe_col: Optional[str] = None
        self._outcomes_mae_col: Optional[str] = None

        # optional TTL targets (cached if present)
        self._outcomes_ret_end_col: Optional[str] = None
        self._outcomes_close_price_col: Optional[str] = None

        # to keep cache stable but still allow explicit prefer_table override
        self._outcomes_cache_for_prefer: Optional[str] = None

    # ============================================================
    # Public: build datasets
    # ============================================================

    def build_mfe_mae_dataset(
        self,
        *,
        horizon_minutes: int,
        min_ts_ms: Optional[int] = None,
        max_ts_ms: Optional[int] = None,
        limit: Optional[int] = None,
        outcomes_table: Optional[str] = None,
        include_ttl_targets: bool = True,
    ) -> Dataset:
        """
        Returns X + y_mfe + y_mae for a given horizon.

        Additionally (best-effort), can attach TTL-aware targets (if present in outcomes table):
          - y_close_price_at_horizon
          - y_ret_end_pct

        Sources:
          - outcomes (preferred) supports:
              * max_up_pct / max_down_pct (current GradientStore)
              * mfe_pct / mae_pct (alternate implementations)
              * (optional) close_price_at_horizon
              * (optional) ret_end_pct
          - episode_outcomes (legacy) supports:
              * mfe_pct / mae_pct

        Selection logic:
          - If outcomes_table is explicitly provided: try it first (if it has required columns), else fallback.
          - Else: prefer outcomes if it exists and has required columns, else episode_outcomes.

        Applies grid_version filter if the selected outcomes table has grid_version column.
        If the selected outcomes table has a 'status' column, filters to status='done'/'ok' to avoid polluted targets.
        """
        conn = self._connect()

        prefer_tbl = str(outcomes_table).strip() if outcomes_table else self._outcomes_table_prefer
        out_tbl, mfe_col, mae_col, has_gv, has_status = self._detect_outcomes_schema(conn, prefer_table=prefer_tbl)

        if out_tbl is None or mfe_col is None or mae_col is None:
            return Dataset(X=[], feature_names=[], y_mfe=[], y_mae=[], keys=[])

        where_ep, params_ep = self._episodes_time_filter(min_ts_ms=min_ts_ms, max_ts_ms=max_ts_ms)
        lim = f"LIMIT {int(limit)}" if limit is not None else ""

        gv_join = ""
        gv_param: List[Any] = []
        if has_gv:
            gv_join = " AND o.grid_version = ?"
            gv_param = [self._grid_version]

        status_join = ""
        if has_status:
            status_join = " AND (o.status = 'done' OR o.status = 'ok')"

        # optional TTL targets (best-effort)
        ret_end_col = self._outcomes_ret_end_col if include_ttl_targets else None
        close_px_col = self._outcomes_close_price_col if include_ttl_targets else None

        extra_select_parts: List[str] = []
        if ret_end_col:
            extra_select_parts.append(f"o.{ret_end_col} AS y_ret_end_pct")
        if close_px_col:
            extra_select_parts.append(f"o.{close_px_col} AS y_close_price_at_horizon")

        extra_select_sql = ""
        if extra_select_parts:
            extra_select_sql = ",\n          " + ",\n          ".join(extra_select_parts)

        sql = f"""
        SELECT
          e.*,
          o.{mfe_col} AS y_mfe,
          o.{mae_col} AS y_mae
          {extra_select_sql}
        FROM episodes e
        JOIN {out_tbl} o
          ON o.symbol = e.gb_01_symbol
         AND o.scenario = e.gb_02_scenario
         AND o.timestamp_ms = e.timestamp_ms
         AND o.horizon_minutes = ?
         {gv_join}
         {status_join}
        {where_ep}
        ORDER BY e.timestamp_ms ASC
        {lim}
        """
        rows = conn.execute(sql, (int(horizon_minutes), *gv_param, *params_ep)).fetchall()
        if not rows:
            return Dataset(X=[], feature_names=[], y_mfe=[], y_mae=[], keys=[])

        X, names, keys = self._rows_to_X(rows)
        y_mfe = [float(_sf(r["y_mfe"], 0.0)) for r in rows]
        y_mae = [float(_sf(r["y_mae"], 0.0)) for r in rows]

        y_ret_end: Optional[List[float]] = None
        y_close_px: Optional[List[float]] = None

        if include_ttl_targets:
            if "y_ret_end_pct" in rows[0].keys():
                y_ret_end = [float(_sf(r["y_ret_end_pct"], 0.0)) for r in rows]
            if "y_close_price_at_horizon" in rows[0].keys():
                y_close_px = [float(_sf(r["y_close_price_at_horizon"], 0.0)) for r in rows]

        return Dataset(
            X=X,
            feature_names=names,
            y_mfe=y_mfe,
            y_mae=y_mae,
            y_ret_end_pct=y_ret_end,
            y_close_price_at_horizon=y_close_px,
            keys=keys,
        )

    def build_barrier_dataset(
        self,
        *,
        horizon_minutes: int,
        side: str,
        tp_pct: float,
        sl_pct: float,
        min_ts_ms: Optional[int] = None,
        max_ts_ms: Optional[int] = None,
        limit: Optional[int] = None,
        include_tp_sl_as_features: bool = True,
        include_side_as_feature: bool = True,
        grid_version: Optional[str] = None,
    ) -> Dataset:
        """
        Returns X + y_barrier for a concrete barrier setup.

        Filters barrier_labels by grid_version if such column exists.
        (Current GradientStore barrier_labels may not have it; this remains backward/forward compatible.)

        Optionally includes tp/sl/side into X so classifier learns dependence on TP/SL/side.
        """
        conn = self._connect()

        side_norm = str(side).strip().lower()
        if side_norm not in ("long", "short"):
            raise ValueError("side must be 'long' or 'short'")

        where_ep, params_ep = self._episodes_time_filter(min_ts_ms=min_ts_ms, max_ts_ms=max_ts_ms)
        lim = f"LIMIT {int(limit)}" if limit is not None else ""

        gv = str(grid_version or self._grid_version).strip() or "v1"
        has_gv = self._barrier_labels_has_grid_version(conn)

        gv_join = ""
        gv_param: List[Any] = []
        if has_gv:
            gv_join = " AND b.grid_version = ?"
            gv_param = [gv]

        sql = f"""
        SELECT
          e.*,
          b.label AS y_barrier
        FROM episodes e
        JOIN barrier_labels b
          ON b.symbol = e.gb_01_symbol
         AND b.scenario = e.gb_02_scenario
         AND b.timestamp_ms = e.timestamp_ms
         AND b.horizon_minutes = ?
         AND b.side = ?
         AND b.tp_pct = ?
         AND b.sl_pct = ?
         {gv_join}
        {where_ep}
        ORDER BY e.timestamp_ms ASC
        {lim}
        """
        rows = conn.execute(
            sql,
            (int(horizon_minutes), side_norm, float(tp_pct), float(sl_pct), *gv_param, *params_ep),
        ).fetchall()
        if not rows:
            return Dataset(X=[], feature_names=[], y_barrier=[], keys=[])

        X, names, keys = self._rows_to_X(rows)

        extra_names: List[str] = []
        if include_tp_sl_as_features:
            extra_names += ["gb_tp_pct", "gb_sl_pct"]
        if include_side_as_feature:
            extra_names += ["gb_side_is_long"]  # 1=long,0=short

        if extra_names:
            names = names + extra_names
            for i in range(len(X)):
                if include_tp_sl_as_features:
                    X[i].append(float(tp_pct))
                    X[i].append(float(sl_pct))
                if include_side_as_feature:
                    X[i].append(1.0 if side_norm == "long" else 0.0)

        y = [_bool_to_int(r["y_barrier"]) for r in rows]

        return Dataset(X=X, feature_names=names, y_barrier=y, keys=keys)

    def close(self) -> None:
        try:
            if self._conn is not None:
                self._conn.close()
        except Exception:
            pass
        self._conn = None

    # ============================================================
    # Connection / schema helpers
    # ============================================================

    def _resolve_db_path(self) -> Path:
        """
        Resolve db_path from PROJECT ROOT (not from src/).
        This must match GradientStore / trainer / monitor resolvers.
        """
        raw = str(self._db_path or "").strip() or "data/gradient_store.sqlite"
        expanded = os.path.expandvars(raw)
        p = Path(expanded).expanduser()

        if p.is_absolute():
            return p.resolve()

        project_root = _project_root_from_here(Path(__file__).resolve())
        return (project_root / p).resolve()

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
        logger.info("GBDatasetBuilder DB: %s (db_path=%s)", str(path), str(self._db_path))
        return conn

    @staticmethod
    def _table_exists(conn: sqlite3.Connection, table: str) -> bool:
        try:
            r = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name=? LIMIT 1", (table,)
            ).fetchone()
            return r is not None
        except Exception:
            return False

    @staticmethod
    def _table_columns(conn: sqlite3.Connection, table: str) -> List[str]:
        try:
            rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
            if not rows:
                return []
            out: List[str] = []
            for r in rows:
                try:
                    out.append(str(r["name"]))
                except Exception:
                    out.append(str(r[1]))
            return out
        except Exception:
            return []

    def _barrier_labels_has_grid_version(self, conn: sqlite3.Connection) -> bool:
        if self._barrier_has_grid_version is None:
            cols = set(self._table_columns(conn, "barrier_labels"))
            self._barrier_has_grid_version = "grid_version" in cols
        return bool(self._barrier_has_grid_version)

    def _pick_metric_cols(self, cols: Sequence[str]) -> Tuple[Optional[str], Optional[str]]:
        cset = set(cols)
        mfe = next((c for c in self._MFE_COL_CANDIDATES if c in cset), None)
        mae = next((c for c in self._MAE_COL_CANDIDATES if c in cset), None)
        return mfe, mae

    def _pick_optional_outcome_cols(self, cols: Sequence[str]) -> Tuple[Optional[str], Optional[str]]:
        cset = set(cols)
        ret = next((c for c in self._RET_END_COL_CANDIDATES if c in cset), None)
        close_px = next((c for c in self._CLOSE_PRICE_COL_CANDIDATES if c in cset), None)
        return ret, close_px

    def _is_outcomes_table_usable(
        self, conn: sqlite3.Connection, table: str
    ) -> Tuple[bool, Optional[str], Optional[str], bool, bool, Optional[str], Optional[str]]:
        """
        Returns:
          (ok, mfe_col, mae_col, has_grid_version, has_status, ret_end_col, close_px_col)

        Conditions:
          - table exists
          - has core join keys: symbol, scenario, timestamp_ms, horizon_minutes
          - has MFE/MAE metric columns (one of supported candidate names)

        Optional TTL targets (ret_end/close_px) are detected but not required for usability.
        """
        if not self._table_exists(conn, table):
            return False, None, None, False, False, None, None

        cols = self._table_columns(conn, table)
        cset = set(cols)

        core_ok = all(k in cset for k in ("symbol", "scenario", "timestamp_ms", "horizon_minutes"))
        if not core_ok:
            return False, None, None, False, False, None, None

        mfe_col, mae_col = self._pick_metric_cols(cols)
        if not mfe_col or not mae_col:
            return False, None, None, False, False, None, None

        has_gv = "grid_version" in cset
        has_status = "status" in cset

        ret_end_col, close_px_col = self._pick_optional_outcome_cols(cols)
        return True, mfe_col, mae_col, has_gv, has_status, ret_end_col, close_px_col

    def _detect_outcomes_schema(
        self,
        conn: sqlite3.Connection,
        *,
        prefer_table: Optional[str] = None,
    ) -> Tuple[Optional[str], Optional[str], Optional[str], bool, bool]:
        """
        Returns (table_name, mfe_col, mae_col, has_grid_version, has_status).

        Priority:
          0) prefer_table (explicit) if usable, else continue
          1) outcomes (preferred) if usable
          2) episode_outcomes (fallback) if usable

        Caches the first successful detection to keep behavior stable within the process.
        If prefer_table is provided and differs from cached table, re-detects (best-effort).
        """
        prefer_norm = str(prefer_table).strip() if prefer_table else None

        if (
            self._outcomes_table_name is not None
            and self._outcomes_mfe_col is not None
            and self._outcomes_mae_col is not None
            and self._outcomes_has_grid_version is not None
            and self._outcomes_has_status is not None
        ):
            # If caller explicitly prefers a different table, try re-detect.
            if prefer_norm and self._outcomes_table_name != prefer_norm:
                pass
            else:
                return (
                    self._outcomes_table_name,
                    self._outcomes_mfe_col,
                    self._outcomes_mae_col,
                    bool(self._outcomes_has_grid_version),
                    bool(self._outcomes_has_status),
                )

        tried: List[str] = []

        if prefer_norm:
            t = prefer_norm
            ok, mfe, mae, has_gv, has_status, ret_end, close_px = self._is_outcomes_table_usable(conn, t)
            tried.append(t)
            if ok and mfe and mae:
                self._cache_outcomes_detection(
                    table=t,
                    mfe=mfe,
                    mae=mae,
                    has_gv=has_gv,
                    has_status=has_status,
                    ret_end=ret_end,
                    close_px=close_px,
                    prefer=prefer_norm,
                )
                return t, mfe, mae, has_gv, has_status

        for t in ("outcomes", "episode_outcomes"):
            if t in tried:
                continue
            ok, mfe, mae, has_gv, has_status, ret_end, close_px = self._is_outcomes_table_usable(conn, t)
            tried.append(t)
            if ok and mfe and mae:
                self._cache_outcomes_detection(
                    table=t,
                    mfe=mfe,
                    mae=mae,
                    has_gv=has_gv,
                    has_status=has_status,
                    ret_end=ret_end,
                    close_px=close_px,
                    prefer=prefer_norm,
                )
                return t, mfe, mae, has_gv, has_status

        self._outcomes_table_name = None
        self._outcomes_mfe_col = None
        self._outcomes_mae_col = None
        self._outcomes_has_grid_version = False
        self._outcomes_has_status = False
        self._outcomes_ret_end_col = None
        self._outcomes_close_price_col = None
        self._outcomes_cache_for_prefer = prefer_norm

        logger.warning(
            "GBDatasetBuilder: no usable outcomes table found. tried=%s (need core keys + MFE/MAE metric cols)",
            tried,
        )
        return None, None, None, False, False

    def _cache_outcomes_detection(
        self,
        *,
        table: str,
        mfe: str,
        mae: str,
        has_gv: bool,
        has_status: bool,
        ret_end: Optional[str],
        close_px: Optional[str],
        prefer: Optional[str],
    ) -> None:
        self._outcomes_table_name = str(table)
        self._outcomes_mfe_col = str(mfe)
        self._outcomes_mae_col = str(mae)
        self._outcomes_has_grid_version = bool(has_gv)
        self._outcomes_has_status = bool(has_status)

        self._outcomes_ret_end_col = str(ret_end).strip() if ret_end else None
        self._outcomes_close_price_col = str(close_px).strip() if close_px else None

        self._outcomes_cache_for_prefer = prefer

        logger.info(
            "GBDatasetBuilder: outcomes_source=%s mfe_col=%s mae_col=%s has_grid_version=%s has_status=%s ttl_targets: ret_end=%s close_px=%s",
            self._outcomes_table_name,
            self._outcomes_mfe_col,
            self._outcomes_mae_col,
            bool(self._outcomes_has_grid_version),
            bool(self._outcomes_has_status),
            self._outcomes_ret_end_col or "na",
            self._outcomes_close_price_col or "na",
        )

    @staticmethod
    def _episodes_time_filter(*, min_ts_ms: Optional[int], max_ts_ms: Optional[int]) -> Tuple[str, List[Any]]:
        params: List[Any] = []
        clauses: List[str] = []
        if min_ts_ms is not None:
            clauses.append("e.timestamp_ms >= ?")
            params.append(int(min_ts_ms))
        if max_ts_ms is not None:
            clauses.append("e.timestamp_ms <= ?")
            params.append(int(max_ts_ms))
        if not clauses:
            return "", []
        return "WHERE " + " AND ".join(clauses), params

    # ============================================================
    # Row -> X
    # ============================================================

    def _rows_to_X(self, rows: Sequence[sqlite3.Row]) -> Tuple[List[List[float]], List[str], List[Tuple[str, str, int]]]:
        """
        Converts sqlite rows from SELECT e.* into numeric matrix.

        Rules:
          - Always exclude scalar TEXT columns (symbol/scenario/time ISO + some regimes).
          - Expand known JSON-list TEXT columns into multiple numeric columns when encode_text_as=json_expand.
          - If encode_text_as=drop, exclude any remaining TEXT columns (based on first row type).
          - New columns like ls_buy_ratio / ls_sell_ratio are REAL -> included automatically as floats.
          - Excludes label columns (y_* from joined tables).
        """
        if not rows:
            return [], [], []

        keys_all = list(rows[0].keys())

        label_cols = {
            "y_mfe",
            "y_mae",
            "y_barrier",
            "y_ret_end_pct",
            "y_close_price_at_horizon",
        }
        ep_cols = [c for c in keys_all if c not in label_cols]

        exclude_cols = set(self._TEXT_SCALAR_COLS)

        service_cols = ["timestamp_ms", "entry_price", "oi_usdt", "oi_over_vol24h"]
        if not self._cfg.include_service_fields:
            exclude_cols.update(service_cols)

        if self._cfg.encode_text_as == "drop":
            for c in ep_cols:
                if c in exclude_cols:
                    continue
                if c in self._JSON_LIST_COLS:
                    continue
                v0 = rows[0][c]
                if isinstance(v0, str):
                    exclude_cols.add(c)

        feat_names: List[str] = []
        for c in ep_cols:
            if c in exclude_cols:
                continue
            if c in self._JSON_LIST_COLS and self._cfg.encode_text_as == "json_expand":
                n = self._JSON_LIST_COLS[c]
                for i in range(n):
                    feat_names.append(f"{c}__{i}")
            else:
                feat_names.append(c)

        X: List[List[float]] = []
        keys: List[Tuple[str, str, int]] = []

        has_sym = "gb_01_symbol" in rows[0].keys()
        has_scn = "gb_02_scenario" in rows[0].keys()

        for r in rows:
            sym = str(r["gb_01_symbol"] or "").strip() if has_sym else ""
            scn = str(r["gb_02_scenario"] or "").strip() if has_scn else ""
            ts = _si(r["timestamp_ms"], 0)
            keys.append((sym, scn, ts))

            row_vec: List[float] = []
            for c in ep_cols:
                if c in exclude_cols:
                    continue

                if c in self._JSON_LIST_COLS and self._cfg.encode_text_as == "json_expand":
                    n = self._JSON_LIST_COLS[c]
                    arr = _try_parse_json_list(r[c])
                    if not arr:
                        arr = [0.0] * n
                    if len(arr) < n:
                        arr = arr + [0.0] * (n - len(arr))
                    if len(arr) > n:
                        arr = arr[:n]
                    row_vec.extend([float(_sf(x, 0.0)) for x in arr])
                    continue

                v = r[c]

                if isinstance(v, str):
                    if self._cfg.encode_text_as == "hash":
                        hv = _fnv1a_32(v.strip()) / float(0xFFFFFFFF)
                        row_vec.append(float(hv))
                    else:
                        row_vec.append(0.0)
                    continue

                row_vec.append(float(_sf(v, 0.0)))

            X.append(row_vec)

        return X, feat_names, keys


__all__ = ["DatasetConfig", "Dataset", "GBDatasetBuilder"]
