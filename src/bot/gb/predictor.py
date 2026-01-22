# src/bot/gb/predictor.py
from __future__ import annotations

import json
import logging
import re
import threading
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

_EPS = 1e-12

# Hot-reload safety defaults (can be overridden via settings.gb.predictor.* if present)
_DEFAULT_HOT_RELOAD_ENABLED = True
_DEFAULT_HOT_RELOAD_REQUIRE_FINISHED_STATUS = True
_DEFAULT_HOT_RELOAD_MIN_FILE_SIZE_BYTES = 256
_DEFAULT_HOT_RELOAD_STABLE_MTIME_GRACE_SECONDS = 0.75  # avoid swapping while files are still being written


# ============================================================
# Small utils
# ============================================================
def _utc_now_ms() -> int:
    return int(time.time() * 1000)


def _sf(x: Any, default: float = 0.0) -> float:
    try:
        if x is None or isinstance(x, bool):
            return float(default)
        v = float(x)
        if v != v or v in (float("inf"), float("-inf")):
            return float(default)
        return v
    except Exception:
        return float(default)


def _si(x: Any, default: int = 0) -> int:
    try:
        if x is None or isinstance(x, bool):
            return int(default)
        return int(float(x))
    except Exception:
        return int(default)


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(float(lo), min(float(v), float(hi)))


def _safe_div(a: float, b: float) -> float:
    bb = float(b)
    if abs(bb) <= _EPS:
        return 0.0
    return float(a) / bb


def _as_text(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, str):
        return v
    try:
        return str(v)
    except Exception:
        return ""


def _get_attr(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _get_nested(obj: Any, path: str, default: Any = None) -> Any:
    cur = obj
    for part in path.split("."):
        cur = _get_attr(cur, part, None)
        if cur is None:
            return default
    return cur


def _get(payload: Any, key: str, default: Any = None) -> Any:
    """Get by exact key OR dotted-path (payload['a']['b'])."""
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


def _infer_symbol(payload: Dict[str, Any]) -> str:
    return str(
        _get(payload, "gb.01_symbol", "")
        or _get(payload, "gb_01_symbol", "")
        or _get(payload, "symbol", "")
    ).strip()


def _infer_scenario(payload: Dict[str, Any]) -> str:
    return str(
        _get(payload, "gb.02_scenario", "")
        or _get(payload, "gb_02_scenario", "")
        or _get(payload, "scenario", "")
    ).strip()


def _infer_ts_ms(payload: Dict[str, Any]) -> int:
    return _si(_get(payload, "timestamp_ms", None), 0)


def _nearest(x: float, grid: Sequence[float]) -> float:
    if not grid:
        return float(x)
    best = float(grid[0])
    bd = abs(float(x) - best)
    for g in grid[1:]:
        d = abs(float(x) - float(g))
        if d < bd:
            bd = d
            best = float(g)
    return float(best)


def _read_json_with_reason(path: Path) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """
    Returns: (dict_or_none, reason_or_none)
    reasons:
      - "missing"
      - "json_parse_error"
      - "not_dict"
      - "read_error"
    """
    try:
        if not path.exists():
            return None, "missing"
        raw = path.read_text(encoding="utf-8")
        try:
            data = json.loads(raw)
        except Exception:
            return None, "json_parse_error"
        if not isinstance(data, dict):
            return None, "not_dict"
        return data, None
    except Exception:
        return None, "read_error"


def _safe_read_json_retry(
    path: Path, *, tries: int = 6, sleep_seconds: float = 0.20
) -> Optional[Dict[str, Any]]:
    """Best-effort защитный read для случаев, когда файл ещё пишется/заменяется."""
    tries = max(1, int(tries))
    for i in range(tries):
        d, _reason = _read_json_with_reason(path)
        if d is not None:
            return d
        if i < tries - 1:
            time.sleep(float(max(0.01, sleep_seconds)))
    return None


def _nan() -> float:
    return float("nan")


def _try_parse_json_list_any(v: Any) -> Optional[List[float]]:
    """
    Predictor-side equivalent of dataset._try_parse_json_list, but also accepts list/tuple directly.
    Accepts:
      - Python list/tuple: [1,2,3]
      - JSON TEXT: "[1,2,3]"
    Returns list[float] or None.
    """
    if isinstance(v, (list, tuple)):
        return [float(_sf(x, 0.0)) for x in v]
    if not isinstance(v, str):
        return None
    t = v.strip()
    if not t or not t.startswith("["):
        return None
    try:
        parsed = json.loads(t)
    except Exception:
        return None
    if isinstance(parsed, list):
        return [float(_sf(x, 0.0)) for x in parsed]
    return None


# ============================================================
# Output dataclass
# ============================================================
@dataclass
class GBRecommendation:
    ok: bool
    reason: str
    symbol: str
    scenario: str
    timestamp_ms: int

    side: Optional[str] = None  # "long" / "short"
    horizon_minutes: Optional[int] = None
    entry_price: Optional[float] = None

    tp_pct: Optional[float] = None
    sl_pct: Optional[float] = None
    tp_price: Optional[float] = None
    sl_price: Optional[float] = None

    # Two-stage probabilities:
    p_touch: Optional[float] = None
    p_win_cond: Optional[float] = None
    p_win: Optional[float] = None

    expected_edge_pct: Optional[float] = None
    pred_up_mfe_pct: Optional[float] = None
    pred_down_mae_pct: Optional[float] = None

    model_version: Optional[str] = None
    top_factors: Optional[List[Tuple[str, float]]] = None
    grid_version: Optional[str] = None

    # Feature transparency (optional)
    feature_total: Optional[int] = None
    feature_used: Optional[int] = None
    ignored_constant_features: Optional[List[str]] = None
    ignored_empty_features: Optional[List[str]] = None

    # Optional compact reason summary (for main.py/routerlogs)
    why: Optional[str] = None


@dataclass
class _MissingFeatLogState:
    count_logged: int = 0
    last_log_ms: int = 0
    last_signature: str = ""


@dataclass
class _HotReloadSkipLogState:
    last_log_ms: int = 0
    count: int = 0


# ============================================================
# Predictor
# ============================================================
class GBPredictor:
    """
    Produces a global GB recommendation from a fresh episode payload.

    This revision implements "proper" hot-reload:
      - predictor checks latest.json periodically (throttled)
      - if latest model_version differs from the currently loaded one, predictor reloads
        WITHOUT requiring process restart
      - reload is guarded:
           * if train_status indicates state=running for that model_version -> DO NOT reload
           * if train_status indicates finished+ok -> reload is allowed
           * if train_status is missing/ambiguous -> reload allowed only if required artifacts exist
             and are not obviously mid-write (size>min, mtime is older than grace window)
      - reload is atomic from the perspective of readers:
           load into a temp snapshot, then swap references under lock
    """

    _RE_BRACKET_INDEX = re.compile(r"^(?P<base>.+)\[(?P<idx>\d+)\]$")

    def __init__(self, settings: Any) -> None:
        self._settings = settings
        self._lock = threading.RLock()

        gb = getattr(settings, "gb", None)
        pred = getattr(gb, "predictor", None) if gb is not None else None
        grid_legacy = getattr(gb, "grid", None) if gb is not None else None
        trainer = getattr(gb, "trainer", None) if gb is not None else None

        # enabled flags
        gb_enabled = True
        try:
            if gb is not None and getattr(gb, "enabled", None) is False:
                gb_enabled = False
        except Exception:
            gb_enabled = True

        pred_enabled = True
        try:
            if pred is not None and getattr(pred, "enabled", None) is False:
                pred_enabled = False
        except Exception:
            pred_enabled = True

        self._enabled = bool(gb_enabled and pred_enabled)

        # Two-stage inference controls
        self._use_touch_inference = bool(
            _get_attr(pred, "use_touch_inference", True) if pred is not None else True
        )
        self._touch_gate_min_prob = float(
            _get_attr(pred, "touch_gate_min_prob", 0.0) if pred is not None else 0.0
        )
        self._touch_gate_min_prob = _clamp(self._touch_gate_min_prob, 0.0, 1.0)

        # diagnostics config (no candidates)
        diag_every_s = float(
            _get_attr(pred, "no_candidates_log_every_seconds", 30.0) if pred is not None else 30.0
        )
        self._no_candidates_log_every_ms = max(1_000, int(diag_every_s * 1000))
        self._last_no_candidates_log_ms = 0

        # diagnostics config (missing features)
        mf_every_s = float(
            _get_attr(pred, "missing_features_log_every_seconds", 60.0)
            if pred is not None
            else 60.0
        )
        self._missing_feat_log_every_ms = max(1_000, int(mf_every_s * 1000))
        self._missing_feat_log_limit_per_key = int(
            _get_attr(pred, "missing_features_log_limit_per_key", 3) if pred is not None else 3
        )
        self._missing_feat_log_max_names = int(
            _get_attr(pred, "missing_features_log_max_names", 40) if pred is not None else 40
        )
        self._missing_feat_state: Dict[Tuple[str, str, int, str], _MissingFeatLogState] = {}

        # Throttling for hot reload checks (also used as "auto_reload" cadence)
        ar_every_s = float(
            _get_attr(pred, "auto_reload_every_seconds", 30.0) if pred is not None else 30.0
        )
        self._auto_reload_every_ms = max(2_000, int(ar_every_s * 1000))
        self._last_auto_reload_ms: int = 0
        self._reload_in_progress: bool = False

        # Hot reload policy
        self._hot_reload_enabled = bool(
            _get_attr(pred, "hot_reload_enabled", _DEFAULT_HOT_RELOAD_ENABLED) if pred is not None else _DEFAULT_HOT_RELOAD_ENABLED
        )
        self._hot_reload_require_finished_status = bool(
            _get_attr(
                pred,
                "hot_reload_require_finished_status",
                _DEFAULT_HOT_RELOAD_REQUIRE_FINISHED_STATUS,
            )
            if pred is not None
            else _DEFAULT_HOT_RELOAD_REQUIRE_FINISHED_STATUS
        )
        self._hot_reload_min_file_size_bytes = int(
            _get_attr(pred, "hot_reload_min_file_size_bytes", _DEFAULT_HOT_RELOAD_MIN_FILE_SIZE_BYTES)
            if pred is not None
            else _DEFAULT_HOT_RELOAD_MIN_FILE_SIZE_BYTES
        )
        self._hot_reload_stable_mtime_grace_s = float(
            _get_attr(pred, "hot_reload_stable_mtime_grace_seconds", _DEFAULT_HOT_RELOAD_STABLE_MTIME_GRACE_SECONDS)
            if pred is not None
            else _DEFAULT_HOT_RELOAD_STABLE_MTIME_GRACE_SECONDS
        )
        self._hot_reload_skip_log_every_ms = max(
            2_000,
            int(
                float(_get_attr(pred, "hot_reload_skip_log_every_seconds", 30.0) if pred is not None else 30.0)
                * 1000
            ),
        )
        self._hot_reload_skip_state: Dict[str, _HotReloadSkipLogState] = {}

        # horizons candidates (config); may be overridden by latest/meta
        self._horizons_cfg: List[int] = self._parse_int_list(
            getattr(gb, "horizons_minutes", None) if gb is not None else None,
            default=[5, 15, 60, 240, 1440],
        )

        # TP/SL from move potentials
        self._tp_coef = float(getattr(pred, "tp_from_mfe_coef", 0.70) if pred is not None else 0.70)
        self._sl_coef = float(getattr(pred, "sl_from_mae_coef", 1.00) if pred is not None else 1.00)
        self._min_tp = float(getattr(pred, "min_tp_pct", 0.2) if pred is not None else 0.2)
        self._max_tp = float(getattr(pred, "max_tp_pct", 8.0) if pred is not None else 8.0)
        self._min_sl = float(getattr(pred, "min_sl_pct", 0.2) if pred is not None else 0.2)
        self._max_sl = float(getattr(pred, "max_sl_pct", 8.0) if pred is not None else 8.0)

        self._allow_pick_best_horizon = bool(
            getattr(pred, "allow_pick_best_horizon", True) if pred is not None else True
        )

        # optional RR safety
        self._min_rr = float(getattr(gb, "min_rr", 0.8) if gb is not None else 0.8)
        self._max_rr = float(getattr(gb, "max_rr", 6.0) if gb is not None else 6.0)

        # selection mode
        self._score_mode = str(
            getattr(gb, "score_mode", "expected_edge") if gb is not None else "expected_edge"
        ).strip()

        # fallback (legacy) global grids
        tp_legacy = getattr(grid_legacy, "tp_grid_pct", None) if grid_legacy is not None else None
        sl_legacy = getattr(grid_legacy, "sl_grid_pct", None) if grid_legacy is not None else None
        if tp_legacy is None:
            tp_legacy = _get_nested(settings, "gb.grid.tp_grid_pct", None)
        if sl_legacy is None:
            sl_legacy = _get_nested(settings, "gb.grid.sl_grid_pct", None)
        if tp_legacy is None:
            tp_legacy = getattr(gb, "tp_grid_pct", None) if gb is not None else None
        if sl_legacy is None:
            sl_legacy = getattr(gb, "sl_grid_pct", None) if gb is not None else None

        self._tp_grid_fallback: List[float] = self._parse_float_list(
            tp_legacy, default=[0.5, 1.0, 1.5, 2.0, 3.0, 5.0]
        )
        self._sl_grid_fallback: List[float] = self._parse_float_list(
            sl_legacy, default=[0.3, 0.5, 0.8, 1.0, 1.5, 2.0]
        )

        # grid versioning
        self._grid_version: str = str(getattr(gb, "grid_version", None) or "v1").strip() or "v1"
        self._grid_by_h: Dict[int, Tuple[List[float], List[float]]] = {}
        self._trained_horizons_meta: Optional[List[int]] = None

        # ---- models_dir + file names (basename-only inside models_dir) ----
        raw_models_dir = (
            _get_attr(pred, "models_dir", None) if pred is not None else None
        ) or (
            getattr(gb, "models_dir", None) if gb is not None else None
        ) or (
            _get_attr(trainer, "artifacts_dir", None) if trainer is not None else None
        ) or "models/gb"
        self._models_dir = str(raw_models_dir)

        raw_status_file = (
            str(_get_attr(trainer, "status_file", None) or "train_status.json")
            if trainer is not None
            else "train_status.json"
        )
        raw_metadata_file = (
            str(_get_attr(trainer, "metadata_file", None) or "metadata.json")
            if trainer is not None
            else "metadata.json"
        )
        self._status_file = raw_status_file
        self._metadata_file = raw_metadata_file

        self._status_file_name = Path(str(self._status_file)).name or "train_status.json"
        self._metadata_file_name = Path(str(self._metadata_file)).name or "metadata.json"

        # cache resolved dir (to avoid flip-flopping)
        self._models_dir_resolved: Optional[Path] = None

        # CatBoost availability
        self._cb_available = False
        try:
            import catboost  # noqa: F401

            self._cb_available = True
        except Exception as e:  # noqa: BLE001
            logger.warning("GBPpredictor: CatBoost is not available: %s", e)
            self._cb_available = False

        # Loaded models per horizon
        self._reg_mfe_by_h: Dict[int, Any] = {}
        self._reg_mae_by_h: Dict[int, Any] = {}
        self._clf_by_h: Dict[int, Any] = {}
        self._touch_clf_by_h: Dict[int, Any] = {}

        # metadata
        self._model_version: Optional[str] = None
        self._metadata: Dict[str, Any] = {}
        self._uses_touch_model_meta: bool = False

        # feature transparency (optional)
        self._feature_total: Optional[int] = None
        self._feature_used: Optional[int] = None
        self._ignored_constant_features: Optional[List[str]] = None
        self._ignored_empty_features: Optional[List[str]] = None

        # explainability
        self._top_factors_enabled = bool(
            getattr(gb, "top_factors_enabled", False) if gb is not None else False
        )
        self._top_factors_k = int(getattr(gb, "top_factors_k", 6) if gb is not None else 6)

        # last loaded latest.json fingerprint (to avoid redundant reloads)
        self._latest_loaded_mtime_ns: int = 0
        self._latest_loaded_version: str = ""

        # Initial load
        try:
            self.reload_models(prefer_finished_status_version=False, force=True)
        except Exception:
            pass

    # ============================================================
    # Scalar/proba unwrapping (CRITICAL FIX for numpy arrays)
    # ============================================================
    @staticmethod
    def _unwrap_scalar(x: Any) -> Optional[float]:
        """
        CatBoost can return:
          - float
          - [float]
          - numpy.ndarray shape (1,) or (1,1)
          - nested lists/arrays
        This function unwraps to a Python float or returns None.
        """
        y = x
        for _ in range(4):
            if y is None:
                return None
            if isinstance(y, bool):
                return 1.0 if y else 0.0
            if isinstance(y, (int, float)):
                f = float(y)
                if (f != f) or (f in (float("inf"), float("-inf"))):
                    return None
                return f

            # list/tuple
            if isinstance(y, (list, tuple)):
                if not y:
                    return None
                y = y[0]
                continue

            # numpy-like
            try:
                if hasattr(y, "item") and hasattr(y, "ndim"):
                    try:
                        if int(getattr(y, "ndim", 1)) == 0:
                            y = y.item()
                            continue
                    except Exception:
                        pass

                if hasattr(y, "__len__") and not isinstance(y, (str, bytes)):
                    try:
                        if len(y) == 0:  # type: ignore[arg-type]
                            return None
                        y = y[0]  # type: ignore[index]
                        continue
                    except Exception:
                        pass
            except Exception:
                pass

            # fallback: string -> float
            try:
                s = str(y).strip()
                if not s:
                    return None
                f2 = float(s)
                if (f2 != f2) or (f2 in (float("inf"), float("-inf"))):
                    return None
                return f2
            except Exception:
                return None

        return None

    @classmethod
    def _unwrap_proba_pos(cls, proba: Any) -> Optional[float]:
        """
        Extracts proba of positive class (index 1) from:
          - [[p0,p1]]
          - numpy array shape (1,2)
          - nested variants
        """
        if proba is None:
            return None

        row = proba
        # take first row
        if isinstance(row, (list, tuple)):
            if not row:
                return None
            row = row[0]
        else:
            # numpy-like first row
            try:
                if hasattr(row, "__len__") and not isinstance(row, (str, bytes)):
                    if len(row) == 0:  # type: ignore[arg-type]
                        return None
                    row = row[0]  # type: ignore[index]
            except Exception:
                pass

        # take class1
        try:
            if isinstance(row, (list, tuple)):
                if len(row) < 2:
                    return None
                return cls._unwrap_scalar(row[1])
            if hasattr(row, "__len__") and not isinstance(row, (str, bytes)):
                try:
                    return cls._unwrap_scalar(row[1])  # type: ignore[index]
                except Exception:
                    pass
        except Exception:
            pass

        # last resort
        try:
            return cls._unwrap_scalar(proba[0][1])  # type: ignore[index]
        except Exception:
            return None

    # ============================================================
    # Quick status for main.py
    # ============================================================
    @property
    def current_model_version(self) -> Optional[str]:
        with self._lock:
            return self._model_version

    @property
    def current_grid_version(self) -> Optional[str]:
        with self._lock:
            return self._grid_version

    # ============================================================
    # Diagnostics: filesystem snapshots
    # ============================================================
    @staticmethod
    def _safe_mtime(p: Path) -> int:
        try:
            return int(p.stat().st_mtime)
        except Exception:
            return 0

    @staticmethod
    def _safe_mtime_ns(p: Path) -> int:
        try:
            return int(p.stat().st_mtime_ns)
        except Exception:
            return 0

    @staticmethod
    def _safe_size(p: Path) -> int:
        try:
            return int(p.stat().st_size)
        except Exception:
            return 0

    def _models_dir_state_str(self, d: Path) -> str:
        """Compact state snapshot for logs."""
        try:
            latest_p = (d / "latest.json").resolve()
            meta_p = (d / str(self._metadata_file_name)).resolve()
            st_p = (d / str(self._status_file_name)).resolve()
            cbm = 0
            try:
                cbm = len(list(d.glob("*.cbm")))
            except Exception:
                cbm = 0
            return (
                f"dir_exists={d.exists()} "
                f"latest={latest_p.exists()}(mtime={self._safe_mtime(latest_p)}) "
                f"meta={meta_p.exists()}(mtime={self._safe_mtime(meta_p)}) "
                f"status={st_p.exists()}(mtime={self._safe_mtime(st_p)}) "
                f"cbm_top={cbm}"
            )
        except Exception:
            return "state_unavailable"

    def _dir_listing_compact(self, d: Path, *, max_items: int = 40) -> str:
        """Strict diagnostics: show what is actually present in models_dir (top N)."""
        try:
            if not d.exists() or not d.is_dir():
                return "dir_missing"
            try:
                items = sorted(d.iterdir(), key=lambda p: p.name)
            except Exception:
                items = []
            shown: List[str] = []
            for p in items[: max(1, int(max_items))]:
                if p.is_dir():
                    shown.append(f"{p.name}/")
                else:
                    shown.append(f"{p.name}(sz={self._safe_size(p)},mt={self._safe_mtime(p)})")
            more = max(0, len(items) - len(shown))
            return ", ".join(shown) + (f" (+{more} more)" if more > 0 else "")
        except Exception:
            return "listing_unavailable"

    def _log_reload_diagnostics(
        self,
        *,
        models_dir: Path,
        prefer_mv: Optional[str],
        fail_reason: str,
        latest_reason: Optional[str] = None,
        meta_reason: Optional[str] = None,
        expected_files: Optional[List[str]] = None,
        missing_files: Optional[List[str]] = None,
    ) -> None:
        """Strict diagnostics for "what exactly is missing / not loadable"."""
        exp = expected_files or []
        miss = missing_files or []
        exp_str = ", ".join(exp[:60]) + (" ..." if len(exp) > 60 else "") if exp else "na"
        miss_str = ", ".join(miss[:60]) + (" ..." if len(miss) > 60 else "") if miss else "na"

        logger.warning(
            "GBPpredictor: reload_diagnostics fail_reason=%s prefer_mv=%s models_dir=%s state=[%s] "
            "latest_reason=%s meta_reason=%s expected=[%s] missing=[%s] listing=[%s]",
            str(fail_reason),
            str(prefer_mv or "na"),
            str(models_dir),
            self._models_dir_state_str(models_dir),
            str(latest_reason or "na"),
            str(meta_reason or "na"),
            exp_str,
            miss_str,
            self._dir_listing_compact(models_dir),
        )

    # ============================================================
    # Hot reload: latest.json fingerprint + gating
    # ============================================================
    def _peek_latest(self, models_dir: Path) -> Tuple[Optional[Dict[str, Any]], Optional[str], int]:
        """
        Returns (latest_dict_or_none, reason_or_none, mtime_ns).
        mtime_ns is 0 if unavailable/missing.
        """
        p = (models_dir / "latest.json").resolve()
        mtime_ns = self._safe_mtime_ns(p)
        d, reason = _read_json_with_reason(p)
        return d, reason, int(mtime_ns)

    @staticmethod
    def _extract_model_version(d: Any) -> str:
        if not isinstance(d, dict):
            return ""
        mv = d.get("model_version") or d.get("version") or ""
        return str(mv).strip()

    def _should_log_hot_reload_skip(self, mv: str) -> bool:
        now_ms = _utc_now_ms()
        mv = str(mv or "na")
        with self._lock:
            st = self._hot_reload_skip_state.get(mv)
            if st is None:
                st = _HotReloadSkipLogState()
                self._hot_reload_skip_state[mv] = st
            if (now_ms - int(st.last_log_ms)) < int(self._hot_reload_skip_log_every_ms):
                return False
            st.last_log_ms = now_ms
            st.count += 1
            return True

    def _status_gate_for_version(self, target_mv: str) -> Optional[bool]:
        """
        Returns:
          - True  => safe/ready according to train_status
          - False => explicitly not ready (running/failed) for that version
          - None  => status absent or not decisive (different version / unreadable)
        """
        st = self._read_status()
        if not isinstance(st, dict):
            return None

        st_mv = str(st.get("model_version") or "").strip()
        state = str(st.get("state") or "").strip().lower()
        ok = st.get("ok", None)

        if not st_mv or st_mv != str(target_mv):
            return None

        if state in ("running", "training", "started", "in_progress"):
            return False

        if state in ("finished", "finished_ok", "done", "completed") and ok is True:
            return True

        # Explicit failure states
        if state in ("failed", "error", "crashed", "finished_fail", "finished_error"):
            return False

        # Unknown state for same version: be conservative
        return False

    def _required_artifacts_ready(
        self, *, models_dir: Path, source: Dict[str, Any]
    ) -> Tuple[bool, List[str]]:
        """
        Checks that required (hard) artifacts for loading exist and look stable.
        Returns (ready, missing_or_unready_list).
        """
        # Determine expected hard files (regression + barrier clf). Touch is optional.
        expected = self._expected_from_artifacts_map(source)
        if not expected:
            hm = source.get("horizons_minutes")
            horizons = [int(_si(x, 0)) for x in hm] if isinstance(hm, list) else []
            horizons = [h for h in horizons if h > 0] or list(self._horizons_cfg)
            for HH in horizons:
                expected.append(f"mfe_reg_h{int(HH)}.cbm")
                expected.append(f"mae_reg_h{int(HH)}.cbm")
                expected.append(f"barrier_clf_h{int(HH)}.cbm")

        expected = self._unique_keep_order([str(x) for x in expected if str(x).strip()])

        missing_or_unready: List[str] = []
        now = time.time()
        min_size = max(1, int(self._hot_reload_min_file_size_bytes))
        grace = max(0.0, float(self._hot_reload_stable_mtime_grace_s))

        for rel in expected:
            # only enforce required hard files
            name = str(rel)
            low = name.lower()
            is_hard = ("mfe" in low) or ("mae" in low) or ("barrier" in low)
            if not is_hard:
                continue

            p = (models_dir / name).resolve()
            if not p.exists():
                missing_or_unready.append(name)
                continue
            sz = self._safe_size(p)
            if sz < min_size:
                missing_or_unready.append(f"{name}(sz<{min_size})")
                continue
            # mtime grace: if file was modified very recently, avoid swapping
            try:
                mt = float(p.stat().st_mtime)
                if grace > 0.0 and (now - mt) < grace:
                    missing_or_unready.append(f"{name}(mtime<{grace:.2f}s)")
            except Exception:
                pass

        return (len(missing_or_unready) == 0), missing_or_unready

    def _maybe_hot_reload(self, *, trigger: str, force_if_no_models: bool = False) -> None:
        """
        Proper hot reload:
          - throttled by auto_reload_every_ms
          - checks latest.json fingerprint
          - reloads only when version changed (or forced due to no models)
        """
        if not self._hot_reload_enabled:
            return

        now_ms = _utc_now_ms()
        with self._lock:
            if self._reload_in_progress:
                return
            if (now_ms - int(self._last_auto_reload_ms)) < int(self._auto_reload_every_ms):
                return
            self._last_auto_reload_ms = now_ms

            have_models = bool(self._available_horizons())
            cur_ver = str(self._model_version or "")
            loaded_latest_mtime_ns = int(self._latest_loaded_mtime_ns)
            loaded_latest_ver = str(self._latest_loaded_version or "")

        # If no models are loaded, we may force a reload attempt (startup / first minutes).
        if force_if_no_models and not have_models:
            with self._lock:
                self._reload_in_progress = True
            try:
                logger.info("GBPpredictor: hot_reload(force) trigger=%s", str(trigger))
                self.reload_models(prefer_finished_status_version=True, force=True)
            finally:
                with self._lock:
                    self._reload_in_progress = False
            return

        models_dir = self._resolve_models_dir()
        latest, latest_reason, latest_mtime_ns = self._peek_latest(models_dir)
        latest_ver = self._extract_model_version(latest)

        # No latest.json => nothing to hot-reload
        if latest is None or not latest_ver:
            return

        # If we already loaded this exact latest.json (same mtime + same version), skip.
        if (
            latest_mtime_ns > 0
            and latest_mtime_ns == loaded_latest_mtime_ns
            and latest_ver == loaded_latest_ver
            and latest_ver == cur_ver
        ):
            return

        # If version didn't change, skip heavy reload (unless latest.json changed but version same)
        # This avoids repeated CatBoost load_model calls on every check.
        if latest_ver == cur_ver:
            with self._lock:
                self._latest_loaded_mtime_ns = int(latest_mtime_ns)
                self._latest_loaded_version = str(latest_ver)
            return

        # Gate by status if possible
        status_gate = self._status_gate_for_version(latest_ver)
        if status_gate is False:
            if self._should_log_hot_reload_skip(latest_ver):
                logger.info(
                    "GBPpredictor: hot_reload skip (training not finished) trigger=%s target_ver=%s models_dir=%s",
                    str(trigger),
                    str(latest_ver),
                    str(models_dir),
                )
            return

        # If status is missing/ambiguous, enforce artifact readiness checks
        if status_gate is None or (self._hot_reload_require_finished_status and status_gate is not True):
            ready, unready = self._required_artifacts_ready(models_dir=models_dir, source=latest)
            if not ready:
                if self._should_log_hot_reload_skip(latest_ver):
                    unready_str = ", ".join(unready[:25]) + (" ..." if len(unready) > 25 else "")
                    logger.info(
                        "GBPpredictor: hot_reload skip (artifacts not ready) trigger=%s target_ver=%s models_dir=%s unready=[%s]",
                        str(trigger),
                        str(latest_ver),
                        str(models_dir),
                        unready_str or "na",
                    )
                return

        # Proceed to reload
        with self._lock:
            if self._reload_in_progress:
                return
            self._reload_in_progress = True

        try:
            logger.info(
                "GBPpredictor: hot_reload start trigger=%s current_ver=%s target_ver=%s models_dir=%s",
                str(trigger),
                str(cur_ver or "na"),
                str(latest_ver),
                str(models_dir),
            )
            # When status_gate is True, prefer_finished_status_version=True is safe and fast.
            # When status is ambiguous but artifacts look ready, prefer_finished_status_version=False avoids waiting.
            prefer_finished = bool(status_gate is True)
            self.reload_models(prefer_finished_status_version=prefer_finished, force=True)
        except Exception as e:  # noqa: BLE001
            logger.warning(
                "GBPpredictor: hot_reload failed trigger=%s target_ver=%s err=%s",
                str(trigger),
                str(latest_ver),
                type(e).__name__,
            )
        finally:
            with self._lock:
                self._reload_in_progress = False

    # ============================================================
    # Feature-meta extraction (latest.json / metadata.json)
    # ============================================================
    @staticmethod
    def _to_str_list(v: Any) -> List[str]:
        if v is None:
            return []
        if isinstance(v, dict):
            return [str(k).strip() for k in v.keys() if str(k).strip()]
        if isinstance(v, (list, tuple, set)):
            out: List[str] = []
            for x in v:
                s = str(x).strip()
                if s:
                    out.append(s)
            return out
        if isinstance(v, str):
            t = v.strip()
            if not t:
                return []
            if t.startswith("[") and t.endswith("]"):
                try:
                    parsed = json.loads(t)
                    if isinstance(parsed, list):
                        out2 = [str(x).strip() for x in parsed if str(x).strip()]
                        return out2
                except Exception:
                    pass
            if "," in t:
                parts = [p.strip() for p in t.split(",") if p.strip()]
                return parts
            return [t]
        s2 = str(v).strip()
        return [s2] if s2 else []

    @staticmethod
    def _unique_keep_order_str(xs: List[str]) -> List[str]:
        seen = set()
        out: List[str] = []
        for x in xs:
            if x in seen:
                continue
            seen.add(x)
            out.append(x)
        return out

    def _extract_feature_meta(
        self, source: Any
    ) -> Tuple[Optional[int], Optional[int], Optional[List[str]], Optional[List[str]]]:
        if not isinstance(source, dict):
            return None, None, None, None

        ft_raw = (
            source.get("feature_total")
            or _get(source, "features.feature_total", None)
            or _get(source, "features.total", None)
            or _get(source, "train.feature_total", None)
        )
        fu_raw = (
            source.get("feature_used")
            or _get(source, "features.feature_used", None)
            or _get(source, "features.used", None)
            or _get(source, "train.feature_used", None)
        )

        ft = None
        fu = None
        if ft_raw is not None:
            n = _si(ft_raw, 0)
            ft = int(n) if n > 0 else None
        if fu_raw is not None:
            n2 = _si(fu_raw, 0)
            fu = int(n2) if n2 > 0 else None

        ic_raw = (
            source.get("ignored_constant_features")
            or source.get("ignored_constant_cols")
            or source.get("constant_cols")
            or _get(source, "features.ignored_constant_features", None)
            or _get(source, "features.constant_cols", None)
        )
        ie_raw = (
            source.get("ignored_empty_features")
            or source.get("ignored_empty_cols")
            or source.get("empty_cols")
            or _get(source, "features.ignored_empty_features", None)
            or _get(source, "features.empty_cols", None)
        )

        ic = self._to_str_list(ic_raw)
        ie = self._to_str_list(ie_raw)

        ic = self._unique_keep_order_str([s for s in ic if s])
        ie = self._unique_keep_order_str([s for s in ie if s])

        ic_out: Optional[List[str]] = ic if ic else None
        ie_out: Optional[List[str]] = ie if ie else None

        return ft, fu, ic_out, ie_out

    # ============================================================
    # Public API
    # ============================================================
    def reload_models(self, *, prefer_finished_status_version: bool = True, force: bool = False) -> bool:
        """
        Loads models from disk into memory and atomically swaps them.
        If force=False, will skip redundant reload when latest.json indicates no change.
        """
        models_dir = self._resolve_models_dir()
        latest_path = (models_dir / "latest.json").resolve()

        # Light fast-path to avoid redundant CatBoost reloads
        if not force:
            latest, _reason, latest_mtime_ns = self._peek_latest(models_dir)
            latest_ver = self._extract_model_version(latest)
            with self._lock:
                if (
                    latest_ver
                    and latest_ver == str(self._model_version or "")
                    and int(latest_mtime_ns) > 0
                    and int(latest_mtime_ns) == int(self._latest_loaded_mtime_ns)
                ):
                    return bool(self._available_horizons())

        prefer_mv: Optional[str] = None
        if prefer_finished_status_version:
            st = self._read_status()
            if (
                st
                and str(st.get("state") or "").lower() in ("finished", "finished_ok", "done", "completed")
                and st.get("ok") is True
                and st.get("model_version")
            ):
                prefer_mv = str(st.get("model_version"))

        logger.info(
            "GBPpredictor: reload start models_dir=%s state=[%s] latest=%s prefer_mv=%s force=%s",
            str(models_dir),
            self._models_dir_state_str(models_dir),
            str(latest_path),
            prefer_mv or "na",
            bool(force),
        )

        if not self._cb_available:
            logger.warning("GBPpredictor: reload failed (catboost_not_available)")
            return False

        tmp, fail_reason, diag = self._load_snapshot(prefer_model_version=prefer_mv)
        if tmp is None:
            self._log_reload_diagnostics(
                models_dir=models_dir,
                prefer_mv=prefer_mv,
                fail_reason=fail_reason or "unknown_reason",
                latest_reason=diag.get("latest_reason"),
                meta_reason=diag.get("meta_reason"),
                expected_files=diag.get("expected_files"),
                missing_files=diag.get("missing_files"),
            )
            return bool(self._available_horizons())

        horizons = sorted(set(tmp["reg_mfe_by_h"]) & set(tmp["reg_mae_by_h"]) & set(tmp["clf_by_h"]))
        touch_loaded = bool(tmp["touch_clf_by_h"])

        # Update latest.json fingerprint (best effort)
        latest2, _r2, latest_mtime_ns2 = self._peek_latest(models_dir)
        latest_ver2 = self._extract_model_version(latest2)

        with self._lock:
            self._reg_mfe_by_h = tmp["reg_mfe_by_h"]
            self._reg_mae_by_h = tmp["reg_mae_by_h"]
            self._clf_by_h = tmp["clf_by_h"]
            self._touch_clf_by_h = tmp["touch_clf_by_h"]
            self._metadata = tmp["metadata"]
            self._model_version = tmp["model_version"] or self._model_version
            self._grid_version = tmp["grid_version"]
            self._grid_by_h = tmp["grid_by_h"]
            self._trained_horizons_meta = tmp["trained_horizons_meta"]
            self._uses_touch_model_meta = bool(tmp.get("uses_touch_model_meta", False))

            self._feature_total = tmp.get("feature_total")
            self._feature_used = tmp.get("feature_used")
            self._ignored_constant_features = tmp.get("ignored_constant_features")
            self._ignored_empty_features = tmp.get("ignored_empty_features")

            if int(latest_mtime_ns2) > 0:
                self._latest_loaded_mtime_ns = int(latest_mtime_ns2)
                self._latest_loaded_version = str(latest_ver2 or self._model_version or "")

        logger.info(
            "GBPpredictor: loaded model_version=%s horizons=%s touch_loaded=%s grid_version=%s feature_used=%s/%s",
            str(self._model_version or "na"),
            horizons,
            bool(touch_loaded),
            str(self._grid_version or "na"),
            str(self._feature_used if self._feature_used is not None else "na"),
            str(self._feature_total if self._feature_total is not None else "na"),
        )
        return bool(horizons)

    def predict(
        self, *, episode_payload: Dict[str, Any], timestamp_ms: Optional[int] = None, **_: Any
    ) -> GBRecommendation:
        symbol = _infer_symbol(episode_payload)
        scenario = _infer_scenario(episode_payload)
        ts_ms = int(timestamp_ms or _infer_ts_ms(episode_payload) or 0)
        entry_price = self._infer_entry_price(episode_payload)

        with self._lock:
            enabled = self._enabled
            cb_ok = self._cb_available

            ft = self._feature_total
            fu = self._feature_used
            ic = list(self._ignored_constant_features) if self._ignored_constant_features else None
            ie = list(self._ignored_empty_features) if self._ignored_empty_features else None

        def _base_meta_kwargs() -> Dict[str, Any]:
            with self._lock:
                return {
                    "model_version": self._model_version,
                    "grid_version": self._grid_version,
                    "feature_total": ft,
                    "feature_used": fu,
                    "ignored_constant_features": ic,
                    "ignored_empty_features": ie,
                }

        if not enabled:
            return GBRecommendation(
                ok=False,
                reason="predictor_disabled",
                symbol=symbol,
                scenario=scenario,
                timestamp_ms=ts_ms,
                entry_price=entry_price,
                **_base_meta_kwargs(),
            )
        if not cb_ok:
            return GBRecommendation(
                ok=False,
                reason="catboost_not_available",
                symbol=symbol,
                scenario=scenario,
                timestamp_ms=ts_ms,
                entry_price=entry_price,
                **_base_meta_kwargs(),
            )
        if not symbol or not scenario:
            return GBRecommendation(
                ok=False,
                reason="bad_payload",
                symbol=symbol,
                scenario=scenario,
                timestamp_ms=ts_ms,
                entry_price=entry_price,
                why="missing_symbol_or_scenario",
                **_base_meta_kwargs(),
            )
        if entry_price is None or entry_price <= 0:
            return GBRecommendation(
                ok=False,
                reason="bad_payload",
                symbol=symbol,
                scenario=scenario,
                timestamp_ms=ts_ms,
                entry_price=entry_price,
                why="missing_entry_price",
                **_base_meta_kwargs(),
            )

        # Proper hot-reload (periodic) — this is the key fix: new models are picked up without restart.
        self._maybe_hot_reload(trigger="predict:periodic", force_if_no_models=False)

        with self._lock:
            model_version = self._model_version
            grid_version = self._grid_version
            avail_h = self._available_horizons()

            ft = self._feature_total
            fu = self._feature_used
            ic = list(self._ignored_constant_features) if self._ignored_constant_features else None
            ie = list(self._ignored_empty_features) if self._ignored_empty_features else None

        # If models are not available yet, force a reload attempt (startup / just-trained).
        if not avail_h:
            self._maybe_hot_reload(trigger="predict:no_models_loaded", force_if_no_models=True)
            with self._lock:
                model_version = self._model_version
                grid_version = self._grid_version
                avail_h = self._available_horizons()

                ft = self._feature_total
                fu = self._feature_used
                ic = list(self._ignored_constant_features) if self._ignored_constant_features else None
                ie = list(self._ignored_empty_features) if self._ignored_empty_features else None

        def _meta_kwargs_now() -> Dict[str, Any]:
            return {
                "model_version": model_version,
                "grid_version": grid_version,
                "feature_total": ft,
                "feature_used": fu,
                "ignored_constant_features": ic,
                "ignored_empty_features": ie,
            }

        if not avail_h:
            return GBRecommendation(
                ok=False,
                reason="no_model_for_horizon",
                symbol=symbol,
                scenario=scenario,
                timestamp_ms=ts_ms,
                entry_price=entry_price,
                why="models_not_loaded",
                **_meta_kwargs_now(),
            )

        base_row = self._build_feature_row(payload=episode_payload, entry_price=float(entry_price))
        if base_row is None:
            return GBRecommendation(
                ok=False,
                reason="bad_payload",
                symbol=symbol,
                scenario=scenario,
                timestamp_ms=ts_ms,
                entry_price=entry_price,
                why="feature_row_failed",
                **_meta_kwargs_now(),
            )

        # diagnostics: reason counters per (side, H)
        reason_counts: Dict[Tuple[str, int], Counter] = defaultdict(Counter)
        overall = Counter()
        candidates: List[GBRecommendation] = []

        horizons_to_try = avail_h if self._allow_pick_best_horizon else [avail_h[0]]
        for H in horizons_to_try:
            for side in ("long", "short"):
                rec = self._predict_for_side_h(
                    base_row=base_row,
                    symbol=symbol,
                    scenario=scenario,
                    ts_ms=ts_ms,
                    entry_price=float(entry_price),
                    side=side,
                    H=int(H),
                )
                if rec.ok:
                    if rec.p_touch is None:
                        rec.p_touch = 1.0
                    if rec.p_win_cond is None:
                        rec.p_win_cond = float(rec.p_win or 0.0)
                    if rec.p_win is None:
                        rec.p_win = float(rec.p_touch) * float(rec.p_win_cond)
                    candidates.append(rec)
                else:
                    r = (rec.reason or "unknown_reason").strip() or "unknown_reason"
                    reason_counts[(side, int(H))][r] += 1
                    overall[r] += 1

        if not candidates:
            self._log_no_candidates_if_due(
                symbol=symbol,
                scenario=scenario,
                ts_ms=ts_ms,
                entry_price=float(entry_price),
                model_version=str(model_version or "na"),
                horizons=horizons_to_try,
                overall=overall,
                per_pair=reason_counts,
            )
            why = self._format_reason_summary(
                overall=overall, per_pair=reason_counts, topk=5, per_pair_topk=2
            )
            return GBRecommendation(
                ok=False,
                reason="no_valid_candidates",
                symbol=symbol,
                scenario=scenario,
                timestamp_ms=ts_ms,
                entry_price=entry_price,
                why=why,
                **_meta_kwargs_now(),
            )

        best = self._select_best(candidates)
        if best is None:
            return GBRecommendation(
                ok=False,
                reason="exception:best_selection_failed",
                symbol=symbol,
                scenario=scenario,
                timestamp_ms=ts_ms,
                entry_price=entry_price,
                **_meta_kwargs_now(),
            )
        return best

    # ============================================================
    # DIAGNOSTIC helpers
    # ============================================================
    def _log_no_candidates_if_due(
        self,
        *,
        symbol: str,
        scenario: str,
        ts_ms: int,
        entry_price: float,
        model_version: str,
        horizons: Sequence[int],
        overall: Counter,
        per_pair: Dict[Tuple[str, int], Counter],
    ) -> None:
        now_ms = _utc_now_ms()
        with self._lock:
            if (now_ms - int(self._last_no_candidates_log_ms)) < int(self._no_candidates_log_every_ms):
                return
            self._last_no_candidates_log_ms = now_ms

        top = overall.most_common(8)
        top_str = ",".join([f"{k}:{v}" for k, v in top]) if top else "na"

        pp_items: List[str] = []
        for (side, H), cnt in sorted(per_pair.items(), key=lambda x: (x[0][1], x[0][0])):
            if not cnt:
                continue
            rr = cnt.most_common(2)
            rr_str = ",".join([f"{k}({v})" for k, v in rr])
            pp_items.append(f"{side}@{H}:{rr_str}")
        pp_str = " | ".join(pp_items[:12]) if pp_items else "na"

        logger.warning(
            "GBPpredictor: no_valid_candidates symbol=%s scenario=%s ts_ms=%s entry=%.8f model_ver=%s horizons=%s reasons_top=%s per_pair=%s",
            symbol,
            scenario,
            int(ts_ms),
            float(entry_price),
            model_version or "na",
            list(int(x) for x in horizons),
            top_str,
            pp_str,
        )

    @staticmethod
    def _format_reason_summary(
        *,
        overall: Counter,
        per_pair: Dict[Tuple[str, int], Counter],
        topk: int = 5,
        per_pair_topk: int = 2,
    ) -> str:
        top = overall.most_common(max(1, int(topk)))
        top_str = ",".join([f"{k}:{v}" for k, v in top]) if top else "na"

        pp_items: List[str] = []
        for (side, H), cnt in sorted(per_pair.items(), key=lambda x: (x[0][1], x[0][0])):
            if not cnt:
                continue
            rr = cnt.most_common(max(1, int(per_pair_topk)))
            rr_str = ",".join([f"{k}({v})" for k, v in rr])
            pp_items.append(f"{side}@{H}:{rr_str}")
        pp_str = " | ".join(pp_items[:10]) if pp_items else "na"

        return f"top={top_str}; per_pair={pp_str}"

    def _log_missing_features_if_due(
        self,
        *,
        symbol: str,
        scenario: str,
        H: int,
        side: str,
        model_tag: str,
        missing_names: List[str],
        total: int,
    ) -> None:
        if not missing_names:
            return
        key = (str(symbol), str(scenario), int(H), str(side))
        now_ms = _utc_now_ms()
        signature = ",".join(missing_names[:200])

        with self._lock:
            st = self._missing_feat_state.get(key)
            if st is None:
                st = _MissingFeatLogState()
                self._missing_feat_state[key] = st

            if int(st.count_logged) >= int(self._missing_feat_log_limit_per_key):
                return
            if (now_ms - int(st.last_log_ms)) < int(self._missing_feat_log_every_ms):
                return

            st.last_log_ms = now_ms
            st.count_logged += 1
            st.last_signature = signature

        max_names = max(5, int(self._missing_feat_log_max_names))
        shown = missing_names[:max_names]
        more = max(0, len(missing_names) - len(shown))
        shown_str = ", ".join(shown) + (f" (+{more} more)" if more > 0 else "")

        logger.warning(
            "GBPpredictor: missing_features symbol=%s scenario=%s side=%s H=%s model=%s missing=%s/%s names=[%s]",
            str(symbol),
            str(scenario),
            str(side),
            int(H),
            str(model_tag),
            int(len(missing_names)),
            int(total),
            shown_str,
        )

    # ============================================================
    # Feature Contract Adapter
    # ============================================================
    @staticmethod
    def _split_list_feature_name(fn: str) -> Optional[Tuple[str, int, str]]:
        if not isinstance(fn, str) or not fn:
            return None
        # base__idx
        if "__" in fn:
            base, tail = fn.rsplit("__", 1)
            if base and tail.isdigit():
                return base, int(tail), "__"
        # base[idx]
        m = GBPredictor._RE_BRACKET_INDEX.match(fn)
        if m:
            base = str(m.group("base") or "")
            idx = int(m.group("idx"))
            if base:
                return base, idx, "[]"
        return None

    @staticmethod
    def _try_alias_key(fn: str, row: Dict[str, Any]) -> Optional[str]:
        if fn in row:
            return fn
        # dot <-> underscore
        if "." in fn:
            alt = fn.replace(".", "_")
            if alt in row:
                return alt
        if "_" in fn and "." not in fn:
            alt2 = fn.replace("_", ".")
            if alt2 in row:
                return alt2
        # gb. -> gb_ normalization
        if fn.startswith("gb.") and fn.replace(".", "_") in row:
            return fn.replace(".", "_")
        if fn.startswith("gb_") and fn.replace("_", ".", 1) in row:
            return fn.replace("_", ".", 1)
        return None

    def _adapt_row_for_model(
        self, *, row_in: Dict[str, Any], feature_names: List[str]
    ) -> Tuple[Dict[str, Any], List[str]]:
        row = dict(row_in or {})
        if not feature_names:
            return row, []

        missing_before = [fn for fn in feature_names if fn not in row]
        list_cache: Dict[str, Optional[List[float]]] = {}

        def _get_list(base_key: str) -> Optional[List[float]]:
            if base_key in list_cache:
                return list_cache[base_key]
            v = row.get(base_key)
            arr = _try_parse_json_list_any(v)
            list_cache[base_key] = arr
            return arr

        for fn in missing_before:
            ak = self._try_alias_key(fn, row)
            if ak and ak in row and fn not in row:
                row[fn] = row.get(ak)
                continue

            sp = self._split_list_feature_name(fn)
            if not sp:
                continue

            base, idx, _style = sp
            base_key = base
            if base_key not in row:
                base_alias = self._try_alias_key(base_key, row)
                if base_alias:
                    base_key = base_alias

            arr = _get_list(base_key)
            if arr is None:
                row[fn] = 0.0
                continue
            if idx < 0 or idx >= len(arr):
                row[fn] = 0.0
                continue
            row[fn] = float(_sf(arr[idx], 0.0))

        return row, missing_before

    # ============================================================
    # Core per (side, H)
    # ============================================================
    def _predict_for_side_h(
        self,
        *,
        base_row: Dict[str, Any],
        symbol: str,
        scenario: str,
        ts_ms: int,
        entry_price: float,
        side: str,
        H: int,
    ) -> GBRecommendation:
        with self._lock:
            reg_mfe = self._reg_mfe_by_h.get(H)
            reg_mae = self._reg_mae_by_h.get(H)
            barrier_clf = self._clf_by_h.get(H)
            touch_clf = self._touch_clf_by_h.get(H)
            model_version = self._model_version
            grid_version = self._grid_version
            use_touch = bool(self._use_touch_inference)

            ft = self._feature_total
            fu = self._feature_used
            ic = list(self._ignored_constant_features) if self._ignored_constant_features else None
            ie = list(self._ignored_empty_features) if self._ignored_empty_features else None

        def _meta_kwargs() -> Dict[str, Any]:
            return {
                "model_version": model_version,
                "grid_version": grid_version,
                "feature_total": ft,
                "feature_used": fu,
                "ignored_constant_features": ic,
                "ignored_empty_features": ie,
            }

        if reg_mfe is None:
            return GBRecommendation(
                ok=False,
                reason="no_model_for_horizon",
                symbol=symbol,
                scenario=scenario,
                timestamp_ms=ts_ms,
                side=side,
                horizon_minutes=H,
                entry_price=entry_price,
                why="reg_mfe_missing",
                **_meta_kwargs(),
            )
        if reg_mae is None:
            return GBRecommendation(
                ok=False,
                reason="no_model_for_horizon",
                symbol=symbol,
                scenario=scenario,
                timestamp_ms=ts_ms,
                side=side,
                horizon_minutes=H,
                entry_price=entry_price,
                why="reg_mae_missing",
                **_meta_kwargs(),
            )
        if barrier_clf is None:
            return GBRecommendation(
                ok=False,
                reason="no_model_for_horizon",
                symbol=symbol,
                scenario=scenario,
                timestamp_ms=ts_ms,
                side=side,
                horizon_minutes=H,
                entry_price=entry_price,
                why="clf_barrier_missing",
                **_meta_kwargs(),
            )

        pred_mfe, mfe_reason = self._predict_reg_with_reason(
            reg_mfe,
            base_row,
            diag_symbol=symbol,
            diag_scenario=scenario,
            diag_side=side,
            diag_H=H,
            model_tag="reg_mfe",
        )
        if pred_mfe is None:
            return GBRecommendation(
                ok=False,
                reason=mfe_reason or "reg_mfe_failed",
                symbol=symbol,
                scenario=scenario,
                timestamp_ms=ts_ms,
                entry_price=entry_price,
                side=side,
                horizon_minutes=H,
                **_meta_kwargs(),
            )

        pred_mae, mae_reason = self._predict_reg_with_reason(
            reg_mae,
            base_row,
            diag_symbol=symbol,
            diag_scenario=scenario,
            diag_side=side,
            diag_H=H,
            model_tag="reg_mae",
        )
        if pred_mae is None:
            return GBRecommendation(
                ok=False,
                reason=mae_reason or "reg_mae_failed",
                symbol=symbol,
                scenario=scenario,
                timestamp_ms=ts_ms,
                entry_price=entry_price,
                side=side,
                horizon_minutes=H,
                **_meta_kwargs(),
            )

        up = max(0.0, float(pred_mfe))
        mae_val = float(pred_mae)
        down = max(0.0, -mae_val) if mae_val < 0 else max(0.0, mae_val)

        if side == "long":
            fav = up
            adv = down
        else:
            fav = down
            adv = up

        tp_pct = _clamp(fav * float(self._tp_coef), float(self._min_tp), float(self._max_tp))
        sl_pct = _clamp(adv * float(self._sl_coef), float(self._min_sl), float(self._max_sl))

        tp_grid, sl_grid = self._grid_for_horizon(H)
        tp_pct = _nearest(tp_pct, tp_grid)
        sl_pct = _nearest(sl_pct, sl_grid)

        rr = _safe_div(tp_pct, sl_pct)
        if rr < float(self._min_rr):
            tp_need = float(self._min_rr) * sl_pct
            tp_pct = _nearest(_clamp(tp_need, float(self._min_tp), float(self._max_tp)), tp_grid)
            rr = _safe_div(tp_pct, sl_pct)
        if rr > float(self._max_rr):
            sl_need = _safe_div(tp_pct, float(self._max_rr))
            sl_pct = _nearest(_clamp(sl_need, float(self._min_sl), float(self._max_sl)), sl_grid)
            rr = _safe_div(tp_pct, sl_pct)

        p_touch: float = 1.0
        if use_touch and touch_clf is not None:
            pt, pt_reason = self._predict_ptouch_with_reason(
                touch_clf,
                base_row,
                side=side,
                H=H,
                diag_symbol=symbol,
                diag_scenario=scenario,
            )
            if pt is None:
                return GBRecommendation(
                    ok=False,
                    reason=pt_reason or "clf_touch_failed",
                    symbol=symbol,
                    scenario=scenario,
                    timestamp_ms=ts_ms,
                    entry_price=entry_price,
                    side=side,
                    horizon_minutes=H,
                    tp_pct=float(tp_pct),
                    sl_pct=float(sl_pct),
                    pred_up_mfe_pct=float(up),
                    pred_down_mae_pct=float(down),
                    p_touch=None,
                    **_meta_kwargs(),
                )
            p_touch = float(_clamp(float(pt), 0.0, 1.0))
            gate = float(self._touch_gate_min_prob or 0.0)
            if gate > 0.0 and p_touch < gate:
                return GBRecommendation(
                    ok=False,
                    reason="touch_gate_blocked",
                    symbol=symbol,
                    scenario=scenario,
                    timestamp_ms=ts_ms,
                    entry_price=entry_price,
                    side=side,
                    horizon_minutes=H,
                    tp_pct=float(tp_pct),
                    sl_pct=float(sl_pct),
                    p_touch=float(p_touch),
                    pred_up_mfe_pct=float(up),
                    pred_down_mae_pct=float(down),
                    why=f"p_touch<{gate:.3f}",
                    **_meta_kwargs(),
                )

        p_win_cond, pwin_reason = self._predict_pwin_cond_with_reason(
            barrier_clf,
            base_row,
            side=side,
            tp_pct=tp_pct,
            sl_pct=sl_pct,
            H=H,
            diag_symbol=symbol,
            diag_scenario=scenario,
        )
        if p_win_cond is None:
            return GBRecommendation(
                ok=False,
                reason=pwin_reason or "clf_barrier_failed",
                symbol=symbol,
                scenario=scenario,
                timestamp_ms=ts_ms,
                entry_price=entry_price,
                side=side,
                horizon_minutes=H,
                tp_pct=float(tp_pct),
                sl_pct=float(sl_pct),
                p_touch=float(p_touch),
                pred_up_mfe_pct=float(up),
                pred_down_mae_pct=float(down),
                **_meta_kwargs(),
            )

        p_win_cond_f = self._unwrap_scalar(p_win_cond)
        if p_win_cond_f is None:
            return GBRecommendation(
                ok=False,
                reason="pwin_invalid",
                symbol=symbol,
                scenario=scenario,
                timestamp_ms=ts_ms,
                entry_price=entry_price,
                side=side,
                horizon_minutes=H,
                tp_pct=float(tp_pct),
                sl_pct=float(sl_pct),
                p_touch=float(p_touch),
                pred_up_mfe_pct=float(up),
                pred_down_mae_pct=float(down),
                why="proba_not_scalar",
                **_meta_kwargs(),
            )

        p_win_cond_f = float(_clamp(float(p_win_cond_f), 0.0, 1.0))
        p_win = float(_clamp(float(p_touch) * float(p_win_cond_f), 0.0, 1.0))

        if side == "long":
            tp_price = entry_price * (1.0 + tp_pct / 100.0)
            sl_price = entry_price * (1.0 - sl_pct / 100.0)
        else:
            tp_price = entry_price * (1.0 - tp_pct / 100.0)
            sl_price = entry_price * (1.0 + sl_pct / 100.0)

        expected_edge = p_win * tp_pct - (1.0 - p_win) * sl_pct

        top_factors = None
        if self._top_factors_enabled:
            try:
                top_factors = self._compute_top_factors(
                    barrier_clf,
                    base_row,
                    side=side,
                    tp_pct=tp_pct,
                    sl_pct=sl_pct,
                    H=H,
                    k=self._top_factors_k,
                )
            except Exception:
                top_factors = None

        return GBRecommendation(
            ok=True,
            reason="ok",
            symbol=symbol,
            scenario=scenario,
            timestamp_ms=ts_ms,
            side=side,
            horizon_minutes=H,
            entry_price=float(entry_price),
            tp_pct=float(tp_pct),
            sl_pct=float(sl_pct),
            tp_price=float(tp_price),
            sl_price=float(sl_price),
            p_touch=float(p_touch),
            p_win_cond=float(p_win_cond_f),
            p_win=float(p_win),
            expected_edge_pct=float(expected_edge),
            pred_up_mfe_pct=float(up),
            pred_down_mae_pct=float(down),
            top_factors=top_factors,
            **_meta_kwargs(),
        )

    # ============================================================
    # Candidate selection
    # ============================================================
    def _select_best(self, candidates: List[GBRecommendation]) -> Optional[GBRecommendation]:
        if not candidates:
            return None
        if self._score_mode == "p_win_only":
            candidates_sorted = sorted(
                candidates,
                key=lambda r: (
                    float(r.p_win or 0.0),
                    float(r.expected_edge_pct or -1e9),
                    float(r.tp_pct or 0.0),
                ),
                reverse=True,
            )
            return candidates_sorted[0]

        candidates_sorted = sorted(
            candidates,
            key=lambda r: (
                float(r.expected_edge_pct or -1e9),
                float(r.p_win or 0.0),
                float(r.tp_pct or 0.0),
            ),
            reverse=True,
        )
        return candidates_sorted[0]

    # ============================================================
    # Entry/feature row
    # ============================================================
    def _infer_entry_price(self, payload: Dict[str, Any]) -> Optional[float]:
        v = _get(payload, "pv.last_price", None)
        if v is None:
            v = _get(payload, "entry_price", None)
        if v is None:
            v = _get(payload, "price", None) or _get(payload, "last_price", None)
        px = _sf(v, 0.0)
        return float(px) if px > 0 else None

    def _build_feature_row(self, *, payload: Dict[str, Any], entry_price: float) -> Optional[Dict[str, Any]]:
        if not isinstance(payload, dict) or not payload:
            return None
        row: Dict[str, Any] = {"entry_price": float(entry_price)}

        for k, v in payload.items():
            if not isinstance(k, str):
                continue
            if k.startswith("gb."):
                row[k.replace(".", "_")] = v
            else:
                row[k] = v

        gb_block = payload.get("gb")
        if isinstance(gb_block, dict):
            for kk, vv in gb_block.items():
                if not isinstance(kk, str):
                    continue
                if kk.startswith("gb."):
                    row[kk.replace(".", "_")] = vv
                else:
                    row[kk] = vv

        row.setdefault("gb_01_symbol", _infer_symbol(payload))
        row.setdefault("gb_02_scenario", _infer_scenario(payload))
        return row

    # ============================================================
    # Grid handling
    # ============================================================
    def _grid_for_horizon(self, horizon_minutes: int) -> Tuple[List[float], List[float]]:
        with self._lock:
            cell = self._grid_by_h.get(int(horizon_minutes))
            tp_fallback = list(self._tp_grid_fallback)
            sl_fallback = list(self._sl_grid_fallback)
        if isinstance(cell, tuple) and len(cell) == 2:
            tp, sl = cell
            if tp and sl:
                return list(tp), list(sl)
        return tp_fallback, sl_fallback

    @staticmethod
    def _parse_grid_by_horizon_any(src: Any) -> Dict[int, Tuple[List[float], List[float]]]:
        out: Dict[int, Tuple[List[float], List[float]]] = {}
        if not isinstance(src, dict):
            return out
        for k, v in src.items():
            try:
                H = int(float(str(k).strip()))
            except Exception:
                continue
            if H <= 0:
                continue

            tp_v = _get_attr(v, "tp_grid_pct", None)
            sl_v = _get_attr(v, "sl_grid_pct", None)
            if tp_v is None and sl_v is None and isinstance(v, dict):
                tp_v = v.get("tp_grid_pct", None)
                sl_v = v.get("sl_grid_pct", None)
            if tp_v is None and isinstance(v, dict):
                tp_v = v.get("tp", None)
            if sl_v is None and isinstance(v, dict):
                sl_v = v.get("sl", None)

            tp_list: List[float] = []
            sl_list: List[float] = []
            if isinstance(tp_v, (list, tuple)):
                tp_list = [float(_sf(x, 0.0)) for x in tp_v if _sf(x, 0.0) > 0.0]
            if isinstance(sl_v, (list, tuple)):
                sl_list = [float(_sf(x, 0.0)) for x in sl_v if _sf(x, 0.0) > 0.0]

            if tp_list and sl_list:
                out[H] = (tp_list, sl_list)
        return out

    # ============================================================
    # Atomic/hot reload helpers (PROJECT-ROOT ONLY, PRIORITY FIX)
    # ============================================================
    @staticmethod
    def _project_root() -> Path:
        try:
            return Path(__file__).resolve().parents[3]
        except Exception:
            return Path.cwd()

    @staticmethod
    def _normalize_rel_path(raw: str) -> Tuple[str, str]:
        s = str(raw or "").strip().strip('"').strip("'")
        s = s.replace("\\", "/")
        while s.startswith("./"):
            s = s[2:]
        while s.startswith("/"):
            s = s[1:]
        s2 = s
        if s2.lower().startswith("src/"):
            s2 = s2[4:]
        return s, s2

    @staticmethod
    def _path_has_src_segment(p: Path) -> bool:
        try:
            parts = [str(x).lower() for x in p.parts]
            return "src" in parts
        except Exception:
            return False

    def _resolve_models_dir(self) -> Path:
        with self._lock:
            if self._models_dir_resolved is not None:
                return self._models_dir_resolved

        raw = str(self._models_dir or "models/gb")
        p = Path(raw)

        if p.is_absolute():
            try:
                p.mkdir(parents=True, exist_ok=True)
            except Exception:
                pass
            resolved = p.resolve()
            with self._lock:
                self._models_dir_resolved = resolved
            logger.info("GBPpredictor: models_dir_resolve raw=%s chosen=%s (absolute)", str(raw), str(resolved))
            return resolved

        project_root = self._project_root()
        norm, norm_no_src = self._normalize_rel_path(raw)

        candidates: List[Path] = []
        candidates.append((project_root / "models" / "gb"))

        if norm_no_src and norm_no_src != "models/gb":
            candidates.append(project_root / norm_no_src)

        if norm and norm != norm_no_src:
            candidates.append(project_root / norm)

        candidates.append(project_root / "src" / "models" / "gb")
        if norm_no_src and norm_no_src != "models/gb":
            candidates.append(project_root / "src" / norm_no_src)

        uniq: List[Path] = []
        seen = set()
        for c in candidates:
            key = str(c)
            if key in seen:
                continue
            seen.add(key)
            uniq.append(c)
        candidates = uniq

        status_name = str(self._status_file_name or "train_status.json")
        meta_name = str(self._metadata_file_name or "metadata.json")

        def score(d: Path, idx: int) -> tuple:
            if not (d.exists() and d.is_dir()):
                return (-1, -1, -1, -1, -1, -1, -idx)

            try:
                cbm_count = len(list(d.glob("*.cbm")))
            except Exception:
                cbm_count = 0

            has_any_model = cbm_count > 0
            has_status = (d / status_name).exists() or (d / "train_status.json").exists()
            has_latest = (d / "latest.json").exists()
            has_meta = (d / meta_name).exists() or (d / "metadata.json").exists()

            prefer_non_src = 1 if not self._path_has_src_segment(d) else 0

            return (
                int(has_any_model),
                int(cbm_count),
                int(has_status),
                int(has_latest),
                int(has_meta),
                int(prefer_non_src),
                -idx,
            )

        best: Optional[Path] = None
        best_s: Optional[tuple] = None
        scored: List[Tuple[Path, tuple]] = []
        for i, c in enumerate(candidates):
            s = score(c, i)
            scored.append((c, s))
            if best_s is None or s > best_s:
                best, best_s = c, s

        assert best is not None

        try:
            best.mkdir(parents=True, exist_ok=True)
        except Exception:
            pass
        resolved = best.resolve()

        with self._lock:
            self._models_dir_resolved = resolved

        try:
            scored_str = [f"{str(p)}=>{s}" for p, s in scored]
        except Exception:
            scored_str = [str(x) for x in candidates]

        logger.info(
            "GBPpredictor: models_dir_resolve raw=%s chosen=%s status=%s meta=%s candidates=%s",
            str(raw),
            str(resolved),
            str(status_name),
            str(meta_name),
            scored_str,
        )
        return resolved

    def _available_horizons(self) -> List[int]:
        full = sorted(set(self._reg_mfe_by_h) & set(self._reg_mae_by_h) & set(self._clf_by_h))
        if self._trained_horizons_meta:
            allowed = set(int(x) for x in self._trained_horizons_meta if int(x) > 0)
            full = [h for h in full if h in allowed]
        return [int(h) for h in full]

    def _read_status(self) -> Optional[Dict[str, Any]]:
        d = self._resolve_models_dir()
        sp = (d / str(self._status_file_name or "train_status.json")).resolve()
        return _safe_read_json_retry(sp, tries=4, sleep_seconds=0.15)

    # ============================================================
    # Strict diagnostics: expected/missing artifact lists
    # ============================================================
    def _expected_fallback_files(self, horizons: Sequence[int]) -> List[str]:
        exp: List[str] = []
        for HH in horizons:
            exp.append(f"mfe_reg_h{int(HH)}.cbm")
            exp.append(f"mae_reg_h{int(HH)}.cbm")
            exp.append(f"barrier_clf_h{int(HH)}.cbm")
            exp.append(f"touch_clf_h{int(HH)}.cbm")  # optional
        exp.append("latest.json")
        exp.append(str(self._metadata_file_name or "metadata.json"))
        exp.append(str(self._status_file_name or "train_status.json"))
        return exp

    @staticmethod
    def _unique_keep_order(xs: List[str]) -> List[str]:
        seen = set()
        out: List[str] = []
        for x in xs:
            if x in seen:
                continue
            seen.add(x)
            out.append(x)
        return out

    def _expected_from_artifacts_map(self, source: Dict[str, Any]) -> List[str]:
        exp: List[str] = []
        artifacts = source.get("artifacts") if isinstance(source, dict) else None
        if not isinstance(artifacts, dict):
            return exp

        reg_map = artifacts.get("regression")
        clf_map = artifacts.get("classifier")
        touch_map = artifacts.get("classifier_touch") or artifacts.get("touch_classifier")

        if isinstance(reg_map, dict):
            for _h, reg_obj in reg_map.items():
                if not isinstance(reg_obj, dict):
                    continue
                mfe_rel = reg_obj.get("mfe")
                mae_rel = reg_obj.get("mae")
                if mfe_rel:
                    exp.append(str(mfe_rel))
                if mae_rel:
                    exp.append(str(mae_rel))

        if isinstance(clf_map, dict):
            for _h, obj in clf_map.items():
                if not isinstance(obj, dict):
                    continue
                b = obj.get("barrier")
                if b:
                    exp.append(str(b))

        if isinstance(touch_map, dict):
            for _h, obj in touch_map.items():
                if not isinstance(obj, dict):
                    continue
                rel = obj.get("touch") or obj.get("model")
                if rel:
                    exp.append(str(rel))

        return exp

    def _missing_relative_files(self, d: Path, expected_rel: List[str]) -> List[str]:
        miss: List[str] = []
        for rel in expected_rel:
            try:
                p = (d / rel).resolve()
                if not p.exists():
                    miss.append(rel)
            except Exception:
                miss.append(rel)
        return miss

    # ============================================================
    # Snapshot loading (with strict diagnostics)
    # ============================================================
    def _load_snapshot(
        self, *, prefer_model_version: Optional[str]
    ) -> Tuple[Optional[Dict[str, Any]], Optional[str], Dict[str, Any]]:
        diag: Dict[str, Any] = {
            "latest_reason": None,
            "meta_reason": None,
            "expected_files": [],
            "missing_files": [],
        }
        try:
            snap, diag2 = self._load_models_and_config(prefer_model_version=prefer_model_version, return_snapshot=True)
            if diag2:
                diag.update(diag2)
            if snap is None:
                return None, "no_loadable_horizons", diag
            return snap, None, diag
        except RuntimeError as e:
            return None, str(e), diag
        except FileNotFoundError as e:
            return None, f"missing_file:{e}", diag
        except Exception as e:
            return None, f"unexpected_error:{type(e).__name__}", diag

    def _load_models_and_config(
        self, *, prefer_model_version: Optional[str], return_snapshot: bool = False
    ) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
        if not self._cb_available:
            raise RuntimeError("catboost import failed")
        try:
            from catboost import CatBoostClassifier, CatBoostRegressor  # type: ignore
        except Exception:
            raise RuntimeError("catboost import failed")

        d = self._resolve_models_dir()
        try:
            d.mkdir(parents=True, exist_ok=True)
        except Exception:
            pass

        diag: Dict[str, Any] = {}

        latest_path = (d / "latest.json").resolve()
        latest, latest_reason = _read_json_with_reason(latest_path)
        diag["latest_reason"] = latest_reason

        meta_path = (d / str(self._metadata_file_name or "metadata.json")).resolve()
        meta = _safe_read_json_retry(meta_path, tries=6, sleep_seconds=0.15)
        diag["meta_reason"] = None if isinstance(meta, dict) else ("missing" if not meta_path.exists() else "read_error")

        if latest is None:
            if latest_reason == "missing":
                logger.warning("GBPpredictor: no latest.json (%s)", str(latest_path))
            elif latest_reason == "json_parse_error":
                logger.warning("GBPpredictor: json parse error in latest.json (%s)", str(latest_path))
            else:
                logger.warning(
                    "GBPpredictor: failed reading latest.json reason=%s (%s)",
                    latest_reason,
                    str(latest_path),
                )

        source: Dict[str, Any] = latest if isinstance(latest, dict) else (meta if isinstance(meta, dict) else {})

        # If we were asked to prefer a finished status version, do NOT block for long.
        # We only retry briefly to avoid racing with atomic file replaces.
        if prefer_model_version:
            tries = 6
            for _ in range(tries):
                cur_ver = str(source.get("model_version") or source.get("version") or "").strip()
                if cur_ver and cur_ver == str(prefer_model_version):
                    break
                time.sleep(0.10)
                latest2 = _safe_read_json_retry(latest_path, tries=2, sleep_seconds=0.08)
                if isinstance(latest2, dict):
                    source = latest2
                    continue
                meta2 = _safe_read_json_retry(meta_path, tries=2, sleep_seconds=0.08)
                if isinstance(meta2, dict):
                    source = meta2

        model_version: Optional[str] = None
        mv = source.get("model_version") or source.get("version")
        if mv:
            model_version = str(mv)

        grid_version = self._grid_version
        if source.get("grid_version"):
            grid_version = str(source.get("grid_version")).strip() or grid_version

        grid_by_h: Dict[int, Tuple[List[float], List[float]]] = {}
        if isinstance(source.get("grid_by_horizon"), dict):
            parsed = self._parse_grid_by_horizon_any(source.get("grid_by_horizon"))
            if parsed:
                grid_by_h = parsed
        if not grid_by_h:
            gb = getattr(self._settings, "gb", None)
            gbh = getattr(gb, "grid_by_horizon", None) if gb is not None else None
            parsed = self._parse_grid_by_horizon_any(gbh)
            if parsed:
                grid_by_h = parsed

        trained_horizons_meta: Optional[List[int]] = None
        hm = source.get("horizons_minutes")
        if isinstance(hm, list) and hm:
            trained_horizons_meta = [int(_si(x, 0)) for x in hm if _si(x, 0) > 0]

        feature_total, feature_used, ignored_constant, ignored_empty = self._extract_feature_meta(source)

        expected_files: List[str] = []
        expected_files.extend(self._expected_from_artifacts_map(source))
        if not expected_files:
            expected_files.extend(self._expected_fallback_files(trained_horizons_meta or self._horizons_cfg))
        expected_files = self._unique_keep_order([str(x) for x in expected_files if str(x).strip()])
        missing_files = self._missing_relative_files(d, expected_files)
        diag["expected_files"] = expected_files
        diag["missing_files"] = missing_files

        reg_mfe_by_h: Dict[int, Any] = {}
        reg_mae_by_h: Dict[int, Any] = {}
        clf_by_h: Dict[int, Any] = {}
        touch_clf_by_h: Dict[int, Any] = {}

        artifacts = source.get("artifacts") if isinstance(source, dict) else None
        loaded_any = False
        missing_hard: List[str] = []
        load_errors: List[str] = []

        def _load_reg(path: Path, tag: str) -> Optional[Any]:
            try:
                m = CatBoostRegressor()
                m.load_model(str(path))
                return m
            except Exception as e:  # noqa: BLE001
                load_errors.append(f"{tag}:{path.name}:{type(e).__name__}")
                return None

        def _load_clf(path: Path, tag: str) -> Optional[Any]:
            try:
                m = CatBoostClassifier()
                m.load_model(str(path))
                return m
            except Exception as e:  # noqa: BLE001
                load_errors.append(f"{tag}:{path.name}:{type(e).__name__}")
                return None

        if isinstance(artifacts, dict):
            reg_map = artifacts.get("regression")
            clf_map = artifacts.get("classifier")
            touch_map = artifacts.get("classifier_touch") or artifacts.get("touch_classifier")

            if isinstance(reg_map, dict) and isinstance(clf_map, dict):
                for h_key, reg_obj in reg_map.items():
                    try:
                        HH = int(float(h_key))
                    except Exception:
                        continue
                    if HH <= 0 or not isinstance(reg_obj, dict):
                        continue

                    mfe_rel = reg_obj.get("mfe")
                    mae_rel = reg_obj.get("mae")
                    clf_obj = clf_map.get(str(HH)) or clf_map.get(HH) or clf_map.get(h_key)
                    barrier_rel = clf_obj.get("barrier") if isinstance(clf_obj, dict) else None

                    if not (mfe_rel and mae_rel and barrier_rel):
                        continue

                    mfe_path = (d / str(mfe_rel)).resolve()
                    mae_path = (d / str(mae_rel)).resolve()
                    clf_path = (d / str(barrier_rel)).resolve()

                    if not mfe_path.exists():
                        missing_hard.append(f"H{HH}:mfe:{mfe_rel}")
                        continue
                    if not mae_path.exists():
                        missing_hard.append(f"H{HH}:mae:{mae_rel}")
                        continue
                    if not clf_path.exists():
                        missing_hard.append(f"H{HH}:barrier:{barrier_rel}")
                        continue

                    rm = _load_reg(mfe_path, tag=f"reg_mfe@H{HH}")
                    ra = _load_reg(mae_path, tag=f"reg_mae@H{HH}")
                    c = _load_clf(clf_path, tag=f"barrier_clf@H{HH}")
                    if rm is None or ra is None or c is None:
                        continue

                    reg_mfe_by_h[HH] = rm
                    reg_mae_by_h[HH] = ra
                    clf_by_h[HH] = c
                    loaded_any = True

            if isinstance(touch_map, dict):
                for h_key, obj in touch_map.items():
                    try:
                        HH = int(float(str(h_key).strip()))
                    except Exception:
                        continue
                    if HH <= 0:
                        continue
                    rel = obj.get("touch") or obj.get("model") if isinstance(obj, dict) else None
                    if not rel:
                        continue
                    pth = (d / str(rel)).resolve()
                    if not pth.exists():
                        continue
                    tc = _load_clf(pth, tag=f"touch_clf@H{HH}")
                    if tc is not None:
                        touch_clf_by_h[HH] = tc

        if not loaded_any:
            for HH in self._horizons_cfg:
                mfe_path = (d / f"mfe_reg_h{int(HH)}.cbm").resolve()
                mae_path = (d / f"mae_reg_h{int(HH)}.cbm").resolve()
                clf_path = (d / f"barrier_clf_h{int(HH)}.cbm").resolve()

                if not mfe_path.exists() or not mae_path.exists() or not clf_path.exists():
                    continue

                rm = _load_reg(mfe_path, tag=f"reg_mfe@H{HH}")
                ra = _load_reg(mae_path, tag=f"reg_mae@H{HH}")
                c = _load_clf(clf_path, tag=f"barrier_clf@H{HH}")
                if rm is None or ra is None or c is None:
                    continue

                reg_mfe_by_h[int(HH)] = rm
                reg_mae_by_h[int(HH)] = ra
                clf_by_h[int(HH)] = c
                loaded_any = True

            candidate_touch_h = list(trained_horizons_meta) if trained_horizons_meta else list(self._horizons_cfg)
            for HH in candidate_touch_h:
                HHH = int(HH)
                if HHH <= 0:
                    continue
                pth = (d / f"touch_clf_h{HHH}.cbm").resolve()
                if not pth.exists():
                    continue
                tc = _load_clf(pth, tag=f"touch_clf@H{HHH}")
                if tc is not None:
                    touch_clf_by_h[HHH] = tc

        if trained_horizons_meta:
            allowed = set(int(x) for x in trained_horizons_meta if int(x) > 0)
            reg_mfe_by_h = {h: m for h, m in reg_mfe_by_h.items() if h in allowed}
            reg_mae_by_h = {h: m for h, m in reg_mae_by_h.items() if h in allowed}
            clf_by_h = {h: m for h, m in clf_by_h.items() if h in allowed}
            touch_clf_by_h = {h: m for h, m in touch_clf_by_h.items() if h in allowed}

        available = sorted(set(reg_mfe_by_h) & set(reg_mae_by_h) & set(clf_by_h))
        if not available:
            if load_errors:
                raise RuntimeError("catboost_load_failed:" + ";".join(load_errors[:20]))
            if missing_hard:
                raise RuntimeError("missing_artifacts:" + ";".join(missing_hard[:30]))
            return None, diag

        uses_touch_model_meta = bool(source.get("uses_touch_model")) if isinstance(source, dict) else False
        if not uses_touch_model_meta:
            uses_touch_model_meta = bool(touch_clf_by_h)

        snapshot = {
            "reg_mfe_by_h": reg_mfe_by_h,
            "reg_mae_by_h": reg_mae_by_h,
            "clf_by_h": clf_by_h,
            "touch_clf_by_h": touch_clf_by_h,
            "metadata": source if isinstance(source, dict) else {},
            "model_version": model_version or ("gb_local" if available else None),
            "grid_version": grid_version,
            "grid_by_h": grid_by_h,
            "trained_horizons_meta": trained_horizons_meta,
            "uses_touch_model_meta": uses_touch_model_meta,
            "feature_total": feature_total,
            "feature_used": feature_used,
            "ignored_constant_features": ignored_constant,
            "ignored_empty_features": ignored_empty,
        }
        return snapshot, diag

    # ============================================================
    # CatBoost inference helpers (tolerant inference + adapter used before Pool)
    # ============================================================
    @staticmethod
    def _model_feature_names(model: Any) -> List[str]:
        try:
            names = list(getattr(model, "feature_names_", []) or [])
            names2 = [str(x) for x in names if str(x)]
            if names2:
                return names2
        except Exception:
            pass
        try:
            names3 = list(model.get_feature_names() or [])
            return [str(x) for x in names3 if str(x)]
        except Exception:
            return []

    @staticmethod
    def _model_cat_indices(model: Any) -> Optional[List[int]]:
        try:
            idx = list(model.get_cat_feature_indices() or [])
            return [int(i) for i in idx] if idx else None
        except Exception:
            return None

    def _pool_from_row(self, *, model: Any, feature_names: List[str], row: Dict[str, Any]):
        from catboost import Pool  # type: ignore

        cat_idx = self._model_cat_indices(model) or []
        cat_set = set(int(i) for i in cat_idx) if cat_idx else set()

        vals: List[Any] = []
        for i, fn in enumerate(feature_names):
            is_cat = i in cat_set
            v = row.get(fn, None)

            if is_cat:
                if v is None:
                    vals.append("NA")
                    continue
                if isinstance(v, str):
                    t = v.strip()
                    vals.append(t if t else "NA")
                    continue
                if isinstance(v, bool):
                    vals.append("1" if v else "0")
                    continue
                s = _as_text(v).strip()
                vals.append(s if s else "NA")
                continue

            if v is None:
                vals.append(_nan())
                continue
            if isinstance(v, bool):
                vals.append(float(1.0 if v else 0.0))
                continue
            if isinstance(v, (int, float)):
                f = float(v)
                if (f != f) or (f in (float("inf"), float("-inf"))):
                    vals.append(_nan())
                else:
                    vals.append(f)
                continue

            try:
                s2 = str(v).strip()
                if not s2:
                    vals.append(_nan())
                    continue
                f2 = float(s2)
                if (f2 != f2) or (f2 in (float("inf"), float("-inf"))):
                    vals.append(_nan())
                else:
                    vals.append(f2)
            except Exception:
                vals.append(0.0)

        return Pool(data=[vals], feature_names=feature_names, cat_features=cat_idx if cat_idx else None)

    def _predict_reg_with_reason(
        self,
        model: Any,
        base_row: Dict[str, Any],
        *,
        diag_symbol: str,
        diag_scenario: str,
        diag_side: str,
        diag_H: int,
        model_tag: str,
    ) -> Tuple[Optional[float], Optional[str]]:
        try:
            feature_names = self._model_feature_names(model)
            if not feature_names:
                return None, "missing_feature_names"

            row_adapted, missing_before = self._adapt_row_for_model(row_in=base_row, feature_names=feature_names)
            if missing_before:
                self._log_missing_features_if_due(
                    symbol=diag_symbol,
                    scenario=diag_scenario,
                    H=int(diag_H),
                    side=str(diag_side),
                    model_tag=str(model_tag),
                    missing_names=missing_before,
                    total=len(feature_names),
                )

            pool = self._pool_from_row(model=model, feature_names=feature_names, row=row_adapted)
            pred = model.predict(pool)

            val = self._unwrap_scalar(pred)
            if val is None:
                return None, "pred_not_scalar"
            return float(val), None
        except Exception as e:
            return None, f"exception:{type(e).__name__}"

    def _predict_ptouch_with_reason(
        self,
        model: Any,
        base_row: Dict[str, Any],
        *,
        side: str,
        H: int,
        diag_symbol: str,
        diag_scenario: str,
    ) -> Tuple[Optional[float], Optional[str]]:
        try:
            feature_names = self._model_feature_names(model)
            if not feature_names:
                return None, "missing_feature_names"

            row = dict(base_row)
            side_l = str(side).lower()
            row["gb_side_is_long"] = 1.0 if side_l == "long" else 0.0
            row["side"] = side_l
            row["side_is_long"] = 1.0 if side_l == "long" else 0.0
            row["horizon_minutes"] = int(H)
            row["H"] = int(H)

            row_adapted, missing_before = self._adapt_row_for_model(row_in=row, feature_names=feature_names)
            if missing_before:
                self._log_missing_features_if_due(
                    symbol=diag_symbol,
                    scenario=diag_scenario,
                    H=int(H),
                    side=str(side_l),
                    model_tag="touch_clf",
                    missing_names=missing_before,
                    total=len(feature_names),
                )

            pool = self._pool_from_row(model=model, feature_names=feature_names, row=row_adapted)
            proba = model.predict_proba(pool)
            p1 = self._unwrap_proba_pos(proba)
            if p1 is None:
                return None, "pwin_invalid"
            return float(_clamp(float(p1), 0.0, 1.0)), None
        except Exception as e:
            return None, f"exception:{type(e).__name__}"

    def _predict_pwin_cond_with_reason(
        self,
        model: Any,
        base_row: Dict[str, Any],
        *,
        side: str,
        tp_pct: float,
        sl_pct: float,
        H: int,
        diag_symbol: str,
        diag_scenario: str,
    ) -> Tuple[Optional[float], Optional[str]]:
        try:
            feature_names = self._model_feature_names(model)
            if not feature_names:
                return None, "missing_feature_names"

            row = dict(base_row)
            side_l = str(side).lower()
            row["gb_side_is_long"] = 1.0 if side_l == "long" else 0.0
            row["gb_tp_pct"] = float(tp_pct)
            row["gb_sl_pct"] = float(sl_pct)
            row["side"] = side_l
            row["side_is_long"] = 1.0 if side_l == "long" else 0.0
            row["tp_pct"] = float(tp_pct)
            row["sl_pct"] = float(sl_pct)
            row["horizon_minutes"] = int(H)
            row["H"] = int(H)

            row_adapted, missing_before = self._adapt_row_for_model(row_in=row, feature_names=feature_names)
            if missing_before:
                self._log_missing_features_if_due(
                    symbol=diag_symbol,
                    scenario=diag_scenario,
                    H=int(H),
                    side=str(side_l),
                    model_tag="barrier_clf",
                    missing_names=missing_before,
                    total=len(feature_names),
                )

            pool = self._pool_from_row(model=model, feature_names=feature_names, row=row_adapted)
            proba = model.predict_proba(pool)
            p1 = self._unwrap_proba_pos(proba)
            if p1 is None:
                return None, "pwin_invalid"
            return float(_clamp(float(p1), 0.0, 1.0)), None
        except Exception as e:
            return None, f"exception:{type(e).__name__}"

    # ============================================================
    # Optional: top factors (SHAP)
    # ============================================================
    def _compute_top_factors(
        self,
        model: Any,
        base_row: Dict[str, Any],
        *,
        side: str,
        tp_pct: float,
        sl_pct: float,
        H: int,
        k: int,
    ) -> Optional[List[Tuple[str, float]]]:
        try:
            feature_names = self._model_feature_names(model)
            if not feature_names:
                return None

            row = dict(base_row)
            side_l = str(side).lower()
            row["gb_side_is_long"] = 1.0 if side_l == "long" else 0.0
            row["gb_tp_pct"] = float(tp_pct)
            row["gb_sl_pct"] = float(sl_pct)
            row["horizon_minutes"] = int(H)
            row["H"] = int(H)
            row["side"] = side_l
            row["side_is_long"] = 1.0 if side_l == "long" else 0.0
            row["tp_pct"] = float(tp_pct)
            row["sl_pct"] = float(sl_pct)

            row_adapted, _ = self._adapt_row_for_model(row_in=row, feature_names=feature_names)
            pool = self._pool_from_row(model=model, feature_names=feature_names, row=row_adapted)

            shap = model.get_feature_importance(data=pool, type="ShapValues")
            if shap is None:
                return None

            try:
                vec0 = shap[0]  # type: ignore[index]
            except Exception:
                return None

            try:
                contrib = list(vec0)
            except Exception:
                return None

            if len(contrib) < 2:
                return None

            if len(contrib) == len(feature_names) + 1:
                contrib = contrib[:-1]

            n = min(len(feature_names), len(contrib))
            pairs: List[Tuple[str, float]] = []
            for i in range(n):
                v = self._unwrap_scalar(contrib[i])
                if v is None:
                    continue
                pairs.append((feature_names[i], float(v)))

            if not pairs:
                return None

            pairs.sort(key=lambda x: abs(float(x[1])), reverse=True)
            return pairs[: max(1, int(k))]
        except Exception:
            return None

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
                f = _sf(x, 0.0)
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


# Backward compatibility aliases
GBPredictor = GBPredictor
GradientBoostingPredictor = GBPredictor

__all__ = ["GBPredictor", "GBPredictor", "GradientBoostingPredictor", "GBRecommendation"]