
# src/bot/gb/trainer.py
from __future__ import annotations

import json
import logging
import math
import os
import re
import sqlite3
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .dataset import DatasetConfig, GBDatasetBuilder

logger = logging.getLogger(__name__)


# ============================================================
# Utils
# ============================================================


def _utc_now_ms() -> int:
    return int(time.time() * 1000)


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_iso_to_ms(v: Any) -> Optional[int]:
    """
    Best-effort parse of ISO datetime string to epoch ms.
    Accepts 'Z' suffix, naive datetimes assumed UTC.
    """
    try:
        if not v:
            return None
        s = str(v).strip()
        if not s:
            return None
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return int(dt.timestamp() * 1000)
    except Exception:
        return None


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


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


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


def _project_root_from_here(here: Path) -> Path:
    """
    Unified project-root resolution.

    File is at: <root>/src/bot/gb/trainer.py
      parents[0]=gb, [1]=bot, [2]=src, [3]=project root
    """
    try:
        return here.resolve().parents[3]
    except Exception:
        return Path.cwd().resolve()


def _normalize_rel_strip_src(raw: str) -> str:
    """
    If a RELATIVE path starts with 'src/' or '.\\src\\', strip that prefix.
    This is a defensive guard to prevent accidental usage of src/models/gb or src/data/...
    """
    s = str(raw or "").strip()
    if not s:
        return s
    try:
        p = Path(os.path.expandvars(s)).expanduser()
        if p.is_absolute():
            return s
    except Exception:
        pass

    ss = s.replace("\\", "/")
    if ss.startswith("./"):
        ss = ss[2:]
    if ss.startswith("src/"):
        ss = ss[len("src/") :]
    return ss


def _resolve_status_path_from_project(
    *,
    status_file: str,
    model_dir: Path,
    here_file: Path,
) -> Path:
    """
    Resolve trainer status file path consistently:

    - If status_file is absolute -> use it.
    - Else if status_file includes directories (e.g., 'models/gb/train_status.json') -> resolve from PROJECT ROOT.
    - Else (basename only, e.g., 'train_status.json') -> resolve relative to model_dir.

    Also strips leading 'src/' for relative inputs.
    """
    raw = str(status_file or "").strip() or "train_status.json"
    raw = _normalize_rel_strip_src(raw)
    expanded = os.path.expandvars(raw)
    p = Path(expanded).expanduser()

    if p.is_absolute():
        return p.resolve()

    # If includes directories -> resolve relative to project root
    parts = Path(str(expanded).replace("\\", "/")).parts
    if len(parts) > 1:
        root = _project_root_from_here(here_file)
        return (root / Path(*parts)).resolve()

    # Basename only -> relative to model_dir
    return (model_dir / p.name).resolve()


def _time_split_indices(keys: Sequence[Tuple[str, str, int]], val_fraction: float) -> Tuple[List[int], List[int]]:
    """
    Time-based split by timestamp_ms (last fraction -> val).
    keys: (symbol, scenario, timestamp_ms)
    """
    if not keys:
        return [], []
    n = len(keys)
    vf = float(max(0.01, min(0.49, val_fraction)))

    if n < 20:
        cut = max(1, int(n * (1.0 - vf)))
        return list(range(0, cut)), list(range(cut, n))

    cut = int(n * (1.0 - vf))
    cut = max(1, min(n - 1, cut))
    return list(range(0, cut)), list(range(cut, n))


def _safe_mean(xs: Sequence[float]) -> float:
    if not xs:
        return 0.0
    return float(sum(xs) / max(1, len(xs)))


def _mae(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    n = min(len(y_true), len(y_pred))
    if n <= 0:
        return 0.0
    return float(sum(abs(float(y_true[i]) - float(y_pred[i])) for i in range(n)) / n)


def _rmse(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    n = min(len(y_true), len(y_pred))
    if n <= 0:
        return 0.0
    s = 0.0
    for i in range(n):
        d = float(y_true[i]) - float(y_pred[i])
        s += d * d
    return float((s / n) ** 0.5)


def _accuracy(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    n = min(len(y_true), len(y_pred))
    if n <= 0:
        return 0.0
    ok = 0
    for i in range(n):
        ok += 1 if int(y_true[i]) == int(y_pred[i]) else 0
    return float(ok / n)


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _safe_read_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        if not path.exists():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
        return None
    except Exception:
        return None


def _db_list_tables(db_path: Path) -> set[str]:
    if not db_path.exists():
        return set()
    try:
        conn = sqlite3.connect(str(db_path))
        rows = conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        conn.close()
        return {str(r[0]) for r in rows or [] if r and r[0]}
    except Exception:
        return set()


def _pick_existing_table(tables: set[str], candidates: Sequence[str]) -> Optional[str]:
    for t in candidates:
        if t in tables:
            return t
    return None


# ============================================================
# Step 4: feature pre-checks before fit()
# ============================================================


def _is_missing(v: Any) -> bool:
    if v is None:
        return True
    if isinstance(v, float):
        return (not math.isfinite(v)) or (v != v)
    return False


def _coerce_scalar(v: Any) -> Any:
    """
    For const/empty checks we only need stable equality.
    """
    if v is None:
        return None
    if isinstance(v, (int, float, str, bool)):
        return v
    try:
        vv = getattr(v, "value", None)
        if isinstance(vv, (int, float, str, bool)) and vv is not None:
            return vv
    except Exception:
        pass
    try:
        return str(v)
    except Exception:
        return v


def _matrix_health(
    X: Sequence[Sequence[Any]],
    *,
    feature_names: Optional[Sequence[str]] = None,
    sample_rows: int = 5000,
) -> Dict[str, Any]:
    """
    Detect dataset issues that can break or degrade training:

      - empty columns (all values missing)
      - constant columns (only one unique non-missing value)

    IMPORTANT (2026-01): constant/empty columns are NOT a fatal error anymore.
    We detect them to *drop for the current training slice*, and we record the dropped
    feature names in metadata/latest/status for transparency.
    """
    rows = list(X or [])
    n_rows = len(rows)
    if n_rows <= 0:
        return {"n_rows": 0, "n_features": 0, "empty_cols": [], "constant_cols": []}

    n_features = 0
    for r in rows[: min(n_rows, 200)]:
        try:
            n_features = max(n_features, len(r))
        except Exception:
            continue

    if n_features <= 0:
        return {"n_rows": n_rows, "n_features": 0, "empty_cols": [], "constant_cols": []}

    sample = rows if n_rows <= sample_rows else rows[:sample_rows]

    first_val: List[Any] = [None] * n_features
    has_first: List[bool] = [False] * n_features
    varying: List[bool] = [False] * n_features
    non_missing: List[int] = [0] * n_features

    for r in sample:
        if not isinstance(r, (list, tuple)):
            continue
        for j in range(n_features):
            v = r[j] if j < len(r) else None
            if _is_missing(v):
                continue
            vv = _coerce_scalar(v)
            if _is_missing(vv):
                continue
            non_missing[j] += 1
            if not has_first[j]:
                has_first[j] = True
                first_val[j] = vv
            else:
                if not varying[j] and vv != first_val[j]:
                    varying[j] = True

    empty_cols: List[Dict[str, Any]] = []
    constant_cols: List[Dict[str, Any]] = []

    for j in range(n_features):
        name = None
        if feature_names and j < len(feature_names):
            try:
                name = str(feature_names[j])
            except Exception:
                name = None

        if non_missing[j] <= 0:
            empty_cols.append({"idx": j, "name": name})
            continue

        if not varying[j]:
            constant_cols.append({"idx": j, "name": name, "value": first_val[j]})

    return {
        "n_rows": n_rows,
        "n_features": n_features,
        "empty_cols": empty_cols,
        "constant_cols": constant_cols,
        "sample_rows": len(sample),
    }


def _feature_name(feature_names: Sequence[str], idx: int) -> str:
    try:
        if idx < 0:
            return ""
        if idx < len(feature_names):
            return str(feature_names[idx])
    except Exception:
        pass
    return f"f{int(idx)}"


def _apply_keep_idx(X: Sequence[Sequence[Any]], keep_idx: Sequence[int]) -> List[List[Any]]:
    ki = list(int(i) for i in (keep_idx or []) if int(i) >= 0)
    if not ki:
        return []
    out: List[List[Any]] = []
    for r in (X or []):
        if not isinstance(r, (list, tuple)):
            continue
        rr: List[Any] = []
        for j in ki:
            rr.append(r[j] if j < len(r) else None)
        out.append(rr)
    return out


def _prepare_matrices_for_fit(
    X_train: Sequence[Sequence[Any]],
    X_val: Sequence[Sequence[Any]],
    *,
    feature_names_full: Optional[Sequence[str]] = None,
    max_passes: int = 2,
) -> Tuple[bool, Dict[str, Any]]:
    """
    Prepare X_train/X_val for CatBoost fit:

    - detect empty/constant columns on X_train
    - drop them from BOTH X_train and X_val for this training run
    - return X_train_used, X_val_used, and diagnostic metadata

    This keeps the overall feature contract stable (feature_names_full is not modified globally),
    but models are trained only on the currently-informative subset.
    """
    health0 = _matrix_health(X_train, feature_names=feature_names_full)
    n_rows = int(health0.get("n_rows", 0) or 0)
    n_features = int(health0.get("n_features", 0) or 0)
    if n_rows <= 0 or n_features <= 0:
        return False, {"reason": "empty_train", "health": health0, "feature_total": n_features, "feature_used": 0}

    # Build stable name list for indexing
    names0: List[str] = []
    if feature_names_full:
        try:
            names0 = [str(x) for x in list(feature_names_full)]
        except Exception:
            names0 = []
    if not names0:
        names0 = [f"f{i}" for i in range(n_features)]
    if len(names0) < n_features:
        names0.extend([f"f{i}" for i in range(len(names0), n_features)])

    ignored_empty: set[str] = set()
    ignored_const: set[str] = set()

    Xtr = list(X_train or [])
    Xva = list(X_val or [])
    names_used = list(names0)
    health_initial = health0
    health_final = health0

    passes = int(max(1, min(5, max_passes)))
    for _ in range(passes):
        health = _matrix_health(Xtr, feature_names=names_used)
        health_final = health
        empty_cols = health.get("empty_cols") or []
        const_cols = health.get("constant_cols") or []
        if not empty_cols and not const_cols:
            break

        empty_idx = sorted({int(c.get("idx")) for c in empty_cols if isinstance(c, dict) and c.get("idx") is not None})
        const_idx = sorted({int(c.get("idx")) for c in const_cols if isinstance(c, dict) and c.get("idx") is not None})
        drop_idx = sorted(set(empty_idx + const_idx))
        if not drop_idx:
            break

        for j in empty_idx:
            ignored_empty.add(_feature_name(names_used, j))
        for j in const_idx:
            ignored_const.add(_feature_name(names_used, j))

        drop_set = set(drop_idx)
        keep_idx = [j for j in range(len(names_used)) if j not in drop_set]
        if not keep_idx:
            return False, {
                "reason": "no_features_after_drop",
                "health": health,
                "feature_total": len(names0),
                "feature_used": 0,
                "ignored_empty_features": sorted(ignored_empty),
                "ignored_constant_features": sorted(ignored_const),
                "health_initial": health_initial,
                "health_final": health_final,
            }

        Xtr = _apply_keep_idx(Xtr, keep_idx)
        Xva = _apply_keep_idx(Xva, keep_idx)
        names_used = [names_used[j] for j in keep_idx]

    return True, {
        "reason": "ok",
        "X_train": Xtr,
        "X_val": Xva,
        "feature_total": len(names0),
        "feature_used": len(names_used),
        "feature_names_used": list(names_used),
        "ignored_empty_features": sorted(ignored_empty),
        "ignored_constant_features": sorted(ignored_const),
        "health_initial": health_initial,
        "health_final": health_final,
    }


# ============================================================
# Config dataclasses (internal; filled from settings.gb.*)
# ============================================================


@dataclass
class GBTrainConfig:
    # scheduling / gating
    enabled: bool = False
    retrain_every_hours: float = 6.0
    cooldown_hours: float = 0.0
    min_new_labeled: int = 200
    val_fraction: float = 0.2

    # Step 4: minimum rows per model (before fit)
    min_rows_regression: int = 200
    min_rows_classifier: int = 300
    min_rows_touch_classifier: int = 300
    min_val_rows: int = 30

    # horizons
    horizons_minutes: Tuple[int, ...] = (5, 15, 60, 240, 1440)

    # grid versioning
    grid_version: str = "v1"
    # per-horizon barrier grids: H -> {"tp": (...), "sl": (...)}
    grid_by_horizon: Dict[int, Dict[str, Tuple[float, ...]]] = None  # type: ignore[assignment]

    # fallback barrier grid for classifier (used when per-horizon not configured)
    barrier_tp_pcts: Tuple[float, ...] = (0.5, 1.0, 1.5, 2.0, 3.0, 5.0)
    barrier_sl_pcts: Tuple[float, ...] = (0.3, 0.5, 0.8, 1.0, 1.5, 2.0)

    # catboost params (shared)
    random_seed: int = 42
    iterations: int = 800
    depth: int = 8
    learning_rate: float = 0.05
    l2_leaf_reg: float = 3.0
    loss_reg: str = "RMSE"
    loss_cls: str = "Logloss"

    # optional: speed controls
    max_rows_regression: Optional[int] = None
    max_rows_classifier_per_cell: Optional[int] = 4000

    # ---------------------------
    # two-stage (touch + barrier_cond)
    # ---------------------------
    use_touch_model: bool = True
    touch_label_source: str = "hit_kind"  # reserved; currently only hit_kind is supported
    touch_positive_kinds: Tuple[str, ...] = ("tp", "sl", "both")
    touch_negative_kind: str = "none"
    barrier_train_only_touch: bool = True  # filter hit_kind != 'none' for barrier classifier

    # Dataset source selection
    outcomes_table_prefer: str = "outcomes"


@dataclass
class GBAsyncConfig:
    async_enabled: bool = False
    async_mode: str = "process"  # process|thread
    async_poll_seconds: float = 2.0
    max_train_minutes: int = 30
    block_main_while_training: bool = False
    skip_labeling_while_training: bool = False
    status_file: str = "train_status.json"


# ============================================================
# Blocking training implementation
# ============================================================


class _GBTrainerImpl:
    """
    Blocking CatBoost training implementation.

    Key guarantees (Step 5):
      - latest.json / metadata.json MUST reflect what's actually present in model_dir.
        We scan the folder and only publish artifacts that exist on disk.
      - horizons_minutes is always written (and derived from available artifacts).
      - No "half-erased" state: a failed/partial training run must not overwrite latest/meta
        with empty/missing artifact references if prior artifacts exist.
    """

    _RE_MFE = re.compile(r"^mfe_reg_h(\d+)\.cbm$")
    _RE_MAE = re.compile(r"^mae_reg_h(\d+)\.cbm$")
    _RE_BARRIER = re.compile(r"^barrier_clf_h(\d+)\.cbm$")
    _RE_TOUCH = re.compile(r"^touch_clf_h(\d+)\.cbm$")

    def __init__(
        self,
        settings: Any,
        *,
        dataset_builder: Optional[GBDatasetBuilder] = None,
        grid_version_override: Optional[str] = None,
        outcomes_table: Optional[str] = None,
    ) -> None:
        self._settings = settings

        gb = _get_attr(settings, "gb", None)
        trainer = _get_attr(gb, "trainer", None)

        self._cfg = self._load_cfg_from_settings(settings)
        if grid_version_override:
            self._cfg.grid_version = str(grid_version_override).strip() or self._cfg.grid_version

        self._outcomes_table_prefer = str(
            outcomes_table or getattr(self._cfg, "outcomes_table_prefer", "outcomes") or "outcomes"
        ).strip() or "outcomes"

        gb_enabled = True
        try:
            if gb is not None and getattr(gb, "enabled", None) is False:
                gb_enabled = False
        except Exception:
            gb_enabled = True

        self._enabled = bool(gb_enabled and self._cfg.enabled)

        models_dir = _get_attr(gb, "models_dir", None) or _get_attr(trainer, "artifacts_dir", None) or "models/gb"
        self._model_dir = self._resolve_models_dir(str(models_dir))
        _ensure_dir(self._model_dir)

        metadata_file = _get_attr(trainer, "metadata_file", None) or "metadata.json"
        self._meta_path = self._model_dir / str(metadata_file)

        self._latest_path = self._model_dir / "latest.json"
        self._feature_names_path = self._model_dir / "feature_names.json"

        gs = _get_attr(settings, "gradient_store", None)
        self._db_path = str(_get_attr(gs, "db_path", "data/gradient_store.sqlite"))

        self._builder = dataset_builder or GBDatasetBuilder(
            settings,
            cfg=DatasetConfig(include_service_fields=True, encode_text_as="json_expand"),
            grid_version=str(self._cfg.grid_version or "v1"),
            outcomes_table=str(self._outcomes_table_prefer or "outcomes"),
        )

        self._last_train_ms: int = 0
        self._last_outcomes_count: int = 0
        self._load_metadata_if_any()

        self._table_cols_cache: Dict[str, set] = {}
        self._hit_kind_cache: Dict[Tuple[int, str, float, float, str], Dict[Tuple[str, str, int], str]] = {}

        self._outcomes_table: Optional[str] = None

        self._catboost_ok = True
        try:
            import catboost  # noqa: F401
        except Exception as e:  # noqa: BLE001
            self._catboost_ok = False
            logger.warning("GBTrainer: CatBoost is not available: %s", e)

        try:
            logger.info(
                "GBTrainerImpl init: enabled=%s db=%s grid_version=%s outcomes_table_prefer=%s model_dir=%s",
                bool(self._enabled),
                str(self._resolve_db_path()),
                str(self._cfg.grid_version or "v1"),
                str(self._outcomes_table_prefer or "outcomes"),
                str(self._model_dir),
            )
        except Exception:
            pass

    # --------------------
    # DB/table helpers (diagnostic only)
    # --------------------

    def _resolve_db_path(self) -> Path:
        """
        IMPORTANT: unified path resolution from PROJECT ROOT (not from src/).

        File is at: <root>/src/bot/gb/trainer.py => parents[3] is project root.
        """
        raw = str(self._db_path or "").strip() or "data/gradient_store.sqlite"
        raw = _normalize_rel_strip_src(raw)
        expanded = os.path.expandvars(raw)
        p = Path(expanded).expanduser()
        if p.is_absolute():
            return p.resolve()
        project_root = Path(__file__).resolve().parents[3]
        return (project_root / p).resolve()

    def _resolve_outcomes_table(self) -> Optional[str]:
        if self._outcomes_table is not None:
            return self._outcomes_table
        path = self._resolve_db_path()
        tables = _db_list_tables(path)
        t = _pick_existing_table(tables, ("outcomes", "episode_outcomes"))
        self._outcomes_table = t
        return t

    # ============================================================
    # Model-dir scanning: publish only artifacts that exist on disk
    # ============================================================

    def _scan_model_dir_files(self) -> List[str]:
        out: List[str] = []
        try:
            if not self._model_dir.exists():
                return out
            for p in sorted(self._model_dir.iterdir()):
                if p.is_file():
                    out.append(p.name)
        except Exception:
            return out
        return out

    def _scan_artifacts_on_disk(self) -> Tuple[Dict[str, Any], List[int], Dict[str, List[str]], List[int]]:
        """
        Returns:
          artifacts: {"regression":{H:{mfe,mae}}, "classifier":{H:{barrier}}, "touch":{H:{touch}}, "classifier_touch": ...}
          final_horizons: horizons that have *both* regression (mfe+mae) and barrier classifier
          missing_by_h: {"H": ["mfe", "mae", "barrier", "touch"]}
          all_horizons_seen: union of configured horizons and horizons parsed from filenames
        """
        files = self._scan_model_dir_files()
        horizons_seen: set[int] = set(int(h) for h in (self._cfg.horizons_minutes or ()))

        def _add(match: Optional[re.Match[str]]) -> None:
            try:
                if match:
                    horizons_seen.add(int(match.group(1)))
            except Exception:
                pass

        for fn in files:
            _add(self._RE_MFE.match(fn))
            _add(self._RE_MAE.match(fn))
            _add(self._RE_BARRIER.match(fn))
            _add(self._RE_TOUCH.match(fn))

        artifacts: Dict[str, Any] = {"regression": {}, "classifier": {}, "touch": {}}
        missing_by_h: Dict[str, List[str]] = {}

        for H in sorted(horizons_seen):
            h = str(int(H))
            mfe = f"mfe_reg_h{H}.cbm"
            mae = f"mae_reg_h{H}.cbm"
            barr = f"barrier_clf_h{H}.cbm"
            touch = f"touch_clf_h{H}.cbm"

            have_mfe = (self._model_dir / mfe).exists()
            have_mae = (self._model_dir / mae).exists()
            have_barr = (self._model_dir / barr).exists()
            have_touch = (self._model_dir / touch).exists()

            miss: List[str] = []
            if not have_mfe:
                miss.append("mfe")
            if not have_mae:
                miss.append("mae")
            if not have_barr:
                miss.append("barrier")
            # touch is optional
            if bool(self._cfg.use_touch_model) and not have_touch:
                miss.append("touch")

            if miss:
                missing_by_h[h] = miss

            if have_mfe or have_mae:
                artifacts["regression"].setdefault(h, {})
                if have_mfe:
                    artifacts["regression"][h]["mfe"] = mfe
                if have_mae:
                    artifacts["regression"][h]["mae"] = mae

            if have_barr:
                artifacts["classifier"].setdefault(h, {})
                artifacts["classifier"][h]["barrier"] = barr

            if have_touch:
                artifacts["touch"].setdefault(h, {})
                artifacts["touch"][h]["touch"] = touch

        final_horizons: List[int] = []
        for H in sorted(horizons_seen):
            h = str(int(H))
            reg = artifacts["regression"].get(h) if isinstance(artifacts["regression"], dict) else None
            clf = artifacts["classifier"].get(h) if isinstance(artifacts["classifier"], dict) else None
            if isinstance(reg, dict) and reg.get("mfe") and reg.get("mae") and isinstance(clf, dict) and clf.get("barrier"):
                final_horizons.append(int(H))

        # Backward-compat alias expected by some older predictor builds
        artifacts["classifier_touch"] = artifacts.get("touch", {})

        return artifacts, final_horizons, missing_by_h, sorted(horizons_seen)

    # ============================================================
    # Training (blocking)
    # ============================================================

    def train_all(self, *, now_ms: Optional[int] = None, model_version: Optional[str] = None) -> Dict[str, Any]:
        if not self._enabled:
            return {"status": "disabled", "state": "disabled", "ok": False}

        if not self._catboost_ok:
            raise RuntimeError("GBTrainer: CatBoost is not available")

        now_ms = int(now_ms or _utc_now_ms())
        mv = str(model_version or f"gb_{now_ms}")

        logger.info(
            "GBTrainer state=running ok=na model_version=%s grid_version=%s horizons_cfg=%s outcomes_table_prefer=%s",
            mv,
            str(self._cfg.grid_version or "v1"),
            list(self._cfg.horizons_minutes),
            str(self._outcomes_table_prefer or "outcomes"),
        )

        outcomes_table_diag = self._resolve_outcomes_table()
        outcomes_cnt = self._count_rows(outcomes_table_diag) if outcomes_table_diag else 0
        barriers_cnt = self._count_rows("barrier_labels")

        if outcomes_table_diag is None:
            logger.warning(
                "GBTrainer: outcomes table not found in DB. Expected one of: outcomes / episode_outcomes. db=%s",
                str(self._resolve_db_path()),
            )

        # For run diagnostics we keep per-model results, but the published artifacts/horizons come from disk scan.
        reg_results: Dict[str, Any] = {}
        barrier_results: Dict[str, Any] = {}
        touch_results: Dict[str, Any] = {}

        feature_names_written: bool = False
        grids_used: Dict[str, Dict[str, List[float]]] = {}

        # 1) Regression models per horizon
        for h in self._cfg.horizons_minutes:
            H = int(h)
            try:
                r = self._train_regression_for_horizon(H)
                reg_results[f"h{H}"] = r

                if not feature_names_written and isinstance(r.get("feature_names"), list) and r["feature_names"]:
                    self._write_feature_names(list(r["feature_names"]))
                    feature_names_written = True

            except Exception as e:  # noqa: BLE001
                logger.exception("GBTrainer: regression training failed for H=%s: %s", H, e)
                reg_results[f"h{H}"] = {"status": "error", "error": str(e)}

        # 2) Touch classifier per horizon (optional)
        if bool(self._cfg.use_touch_model):
            for h in self._cfg.horizons_minutes:
                H = int(h)
                try:
                    r = self._train_touch_classifier_for_horizon(H)
                    touch_results[f"h{H}"] = r

                    if not feature_names_written and isinstance(r.get("feature_names"), list) and r["feature_names"]:
                        self._write_feature_names(list(r["feature_names"]))
                        feature_names_written = True

                except Exception as e:  # noqa: BLE001
                    logger.exception("GBTrainer: touch classifier training failed for H=%s: %s", H, e)
                    touch_results[f"h{H}"] = {"status": "error", "error": str(e)}

        # 3) Barrier classifier per horizon
        for h in self._cfg.horizons_minutes:
            H = int(h)
            try:
                tp_grid, sl_grid = self._grid_for_horizon(H)
                grids_used[str(H)] = {"tp_grid_pct": list(tp_grid), "sl_grid_pct": list(sl_grid)}

                r = self._train_barrier_classifier_for_horizon(
                    H,
                    tp_grid=tp_grid,
                    sl_grid=sl_grid,
                    train_only_touch=bool(self._cfg.barrier_train_only_touch),
                    negative_kind=str(self._cfg.touch_negative_kind or "none"),
                )
                barrier_results[f"h{H}"] = r

                if not feature_names_written and isinstance(r.get("feature_names"), list) and r["feature_names"]:
                    self._write_feature_names(list(r["feature_names"]))
                    feature_names_written = True

            except Exception as e:  # noqa: BLE001
                logger.exception("GBTrainer: barrier classifier training failed for H=%s: %s", H, e)
                barrier_results[f"h{H}"] = {"status": "error", "error": str(e)}

        # Update last-train bookkeeping regardless of how many models were produced
        self._last_train_ms = int(now_ms)
        outcomes_table_diag2 = self._resolve_outcomes_table()
        self._last_outcomes_count = int(self._count_rows(outcomes_table_diag2) if outcomes_table_diag2 else 0)

        # Aggregate feature diagnostics across all trained/skipped models for this run.
        feature_total_best = 0
        feature_used_best = 0
        ignored_constant_all: set[str] = set()
        ignored_empty_all: set[str] = set()

        for _bucket in (reg_results, touch_results, barrier_results):
            if not isinstance(_bucket, dict):
                continue
            for _r in _bucket.values():
                if not isinstance(_r, dict):
                    continue
                ft = _si(_r.get("feature_total"), 0)
                fu = _si(_r.get("feature_used"), 0)
                if ft > 0 and (ft > feature_total_best or (ft == feature_total_best and fu > feature_used_best)):
                    feature_total_best = ft
                    feature_used_best = fu
                for x in (_r.get("ignored_constant_features") or []):
                    if x:
                        ignored_constant_all.add(str(x))
                for x in (_r.get("ignored_empty_features") or []):
                    if x:
                        ignored_empty_all.add(str(x))

        # Prefer an OK barrier classifier (closest to what router/predictor care about)
        for _r in (barrier_results or {}).values():
            if isinstance(_r, dict) and _r.get("status") == "ok":
                ft = _si(_r.get("feature_total"), 0)
                fu = _si(_r.get("feature_used"), 0)
                if ft > 0:
                    feature_total_best = ft
                    feature_used_best = fu
                break

        # STEP 5: publish artifacts/horizons based on actual disk contents (prevents "half-erased" latest.json)
        artifacts_disk, horizons_disk, missing_by_h, horizons_seen = self._scan_artifacts_on_disk()
        files_disk = self._scan_model_dir_files()

        if missing_by_h:
            # do not spam: one line summary
            try:
                logger.info(
                    "GBTrainer: artifacts scan: horizons_ok=%s horizons_seen=%s missing_horizons=%s",
                    horizons_disk,
                    horizons_seen,
                    sorted(list(missing_by_h.keys()))[:15],
                )
            except Exception:
                pass

        meta: Dict[str, Any] = {
            "model_version": mv,
            "trained_at_ms": self._last_train_ms,
            "trained_at_iso": _utc_iso(),
            "db_path": self._db_path,
            "db_path_resolved": str(self._resolve_db_path()),
            "models_dir": str(self._model_dir),
            # IMPORTANT: horizons_minutes must reflect what is usable on disk
            "horizons_minutes": list(horizons_disk),
            "horizons_minutes_seen": list(horizons_seen),
            "feature_names_file": self._feature_names_path.name,
            # IMPORTANT: artifacts must reflect what exists on disk
            "artifacts": artifacts_disk,
            "artifacts_missing_by_horizon": missing_by_h,
            "config": asdict(self._cfg),
            "grid_version": str(self._cfg.grid_version or "v1"),
            "grid_by_horizon": grids_used,
            "label_counts": {
                "outcomes": outcomes_cnt,
                "episode_outcomes": outcomes_cnt,
                "barrier_labels": barriers_cnt,
                "outcomes_table": outcomes_table_diag or "na",
                "outcomes_table_prefer": str(self._outcomes_table_prefer or "outcomes"),
            },
            "uses_touch_model": bool(self._cfg.use_touch_model),
            "touch_label": {
                "pos": list(self._cfg.touch_positive_kinds),
                "neg": str(self._cfg.touch_negative_kind or "none"),
            },
            "barrier_train_only_touch": bool(self._cfg.barrier_train_only_touch),
            "results": {
                "regression": reg_results,
                "touch_classifier": touch_results,
                "barrier_classifier": barrier_results,
            },
            "files": files_disk,
        }

        # Feature transparency for predictor/router (backward-compatible: new fields only).
        meta["feature_total"] = int(feature_total_best)
        meta["feature_used"] = int(feature_used_best)
        meta["ignored_constant_features"] = sorted(ignored_constant_all)
        meta["ignored_empty_features"] = sorted(ignored_empty_all)

        latest = {
            "model_version": mv,
            "trained_at_ms": self._last_train_ms,
            "trained_at_iso": _utc_iso(),
            "models_dir": str(self._model_dir),
            # IMPORTANT: horizons_minutes must reflect what is usable on disk
            "horizons_minutes": list(horizons_disk),
            "horizons_minutes_seen": list(horizons_seen),
            "feature_names_file": self._feature_names_path.name,
            # IMPORTANT: artifacts must reflect what exists on disk
            "artifacts": artifacts_disk,
            "artifacts_missing_by_horizon": missing_by_h,
            "grid_version": str(self._cfg.grid_version or "v1"),
            "grid_by_horizon": grids_used,
            "uses_touch_model": bool(self._cfg.use_touch_model),
            "touch_label": {
                "pos": list(self._cfg.touch_positive_kinds),
                "neg": str(self._cfg.touch_negative_kind or "none"),
            },
            "barrier_train_only_touch": bool(self._cfg.barrier_train_only_touch),
            "files": files_disk,
        }

        # Feature transparency for predictor/router (backward-compatible: new fields only).
        latest["feature_total"] = int(feature_total_best)
        latest["feature_used"] = int(feature_used_best)
        latest["ignored_constant_features"] = sorted(ignored_constant_all)
        latest["ignored_empty_features"] = sorted(ignored_empty_all)

        # STEP 5 SAFETY:
        # If we have NO usable horizons on disk but we have a previous latest.json with usable horizons,
        # do NOT overwrite it with empty/erased state.
        prev_latest = _safe_read_json(self._latest_path) or {}
        prev_h = prev_latest.get("horizons_minutes")
        prev_ok = bool(isinstance(prev_h, list) and len(prev_h) > 0)

        ok_disk = bool(horizons_disk)

        if not ok_disk and prev_ok:
            logger.warning(
                "GBTrainer: no usable horizons produced/found on disk; keeping previous latest.json to avoid erasing state. prev_horizons=%s",
                prev_h,
            )
            # Still write metadata.json for run diagnostics (it is safe), but do not destroy latest.json.
            _atomic_write_json(self._meta_path, meta)
        else:
            _atomic_write_json(self._meta_path, meta)
            _atomic_write_json(self._latest_path, latest)

        logger.info(
            "GBTrainer state=finished ok=%s model_version=%s horizons=%s model_dir=%s files=%s",
            bool(ok_disk),
            mv,
            horizons_disk,
            str(self._model_dir),
            len(files_disk),
        )

        return {
            "status": "ok" if ok_disk else "ok_no_models",
            "state": "finished",
            "ok": bool(ok_disk),
            "model_version": mv,
            "grid_version": str(self._cfg.grid_version or "v1"),
            "horizons_minutes": list(horizons_disk),
            "horizons_minutes_seen": list(horizons_seen),
            "models_dir": str(self._model_dir),
            "metadata_file": self._meta_path.name,
            "uses_touch_model": bool(self._cfg.use_touch_model),
            "feature_total": int(feature_total_best),
            "feature_used": int(feature_used_best),
            "ignored_constant_features": sorted(ignored_constant_all),
            "ignored_empty_features": sorted(ignored_empty_all),
            "artifacts_missing_by_horizon": missing_by_h,
            "files": files_disk,
        }

    # ============================================================
    # Training helpers
    # ============================================================

    def _train_regression_for_horizon(self, horizon_minutes: int) -> Dict[str, Any]:
        from catboost import CatBoostRegressor  # type: ignore
        from catboost import Pool  # type: ignore

        ds = self._builder.build_mfe_mae_dataset(
            horizon_minutes=horizon_minutes,
            limit=self._cfg.max_rows_regression,
            outcomes_table=str(self._outcomes_table_prefer or "outcomes"),
        )

        n_rows = int(len(getattr(ds, "X", []) or []))
        n_mfe = int(len(getattr(ds, "y_mfe", []) or [])) if getattr(ds, "y_mfe", None) is not None else 0
        n_mae = int(len(getattr(ds, "y_mae", []) or [])) if getattr(ds, "y_mae", None) is not None else 0

        if n_rows <= 0 or n_mfe <= 0 or n_mae <= 0:
            logger.info(
                "GBTrainer: skip H=%s kind=reg reason=empty_dataset outcomes_table=%s rows=%s y_mfe=%s y_mae=%s",
                int(horizon_minutes),
                str(self._outcomes_table_prefer or "outcomes"),
                n_rows,
                n_mfe,
                n_mae,
            )
            return {
                "status": "skip",
                "reason": "empty_dataset",
                "horizon": int(horizon_minutes),
                "outcomes_table": str(self._outcomes_table_prefer or "outcomes"),
                "rows": n_rows,
                "y_mfe": n_mfe,
                "y_mae": n_mae,
                "feature_total": int(len(getattr(ds, "feature_names", []) or []) or 0),
                "feature_used": 0,
            }

        keys = ds.keys or []
        train_idx, val_idx = _time_split_indices(keys, self._cfg.val_fraction)

        X_train = [ds.X[i] for i in train_idx]
        X_val = [ds.X[i] for i in val_idx]
        y_mfe_train = [float(ds.y_mfe[i]) for i in train_idx]
        y_mfe_val = [float(ds.y_mfe[i]) for i in val_idx]
        y_mae_train = [float(ds.y_mae[i]) for i in train_idx]
        y_mae_val = [float(ds.y_mae[i]) for i in val_idx]

        if len(X_train) < int(self._cfg.min_rows_regression) or len(X_val) < int(self._cfg.min_val_rows):
            logger.info(
                "GBTrainer: skip H=%s kind=reg reason=too_few_rows rows=%s train=%s val=%s min_train=%s min_val=%s",
                int(horizon_minutes),
                n_rows,
                len(X_train),
                len(X_val),
                int(self._cfg.min_rows_regression),
                int(self._cfg.min_val_rows),
            )
            return {
                "status": "skip",
                "reason": "too_few_rows",
                "horizon": int(horizon_minutes),
                "rows": n_rows,
                "train_rows": len(X_train),
                "val_rows": len(X_val),
                "min_train_rows": int(self._cfg.min_rows_regression),
                "min_val_rows": int(self._cfg.min_val_rows),
                "feature_total": int(len(getattr(ds, "feature_names", []) or []) or 0),
                "feature_used": 0,
            }

        fn = list(getattr(ds, "feature_names", []) or [])
        prep_ok, prep = _prepare_matrices_for_fit(X_train, X_val, feature_names_full=fn)
        if not prep_ok:
            hrep = prep.get("health") or prep.get("health_final") or prep.get("health_initial")
            logger.info(
                "GBTrainer: skip H=%s kind=reg reason=%s empty_cols=%s const_cols=%s",
                int(horizon_minutes),
                str(prep.get("reason")),
                len((hrep or {}).get("empty_cols") or []),
                len((hrep or {}).get("constant_cols") or []),
            )
            return {
                "status": "skip",
                "reason": str(prep.get("reason")),
                "horizon": int(horizon_minutes),
                "rows": n_rows,
                "train_rows": len(X_train),
                "val_rows": len(X_val),
                "health": hrep,
                "health_initial": prep.get("health_initial"),
                "health_final": prep.get("health_final"),
                "feature_total": int(prep.get("feature_total") or len(fn) or 0),
                "feature_used": int(prep.get("feature_used") or 0),
                "ignored_empty_features": list(prep.get("ignored_empty_features") or []),
                "ignored_constant_features": list(prep.get("ignored_constant_features") or []),
                "feature_names": fn,
                "outcomes_table": str(self._outcomes_table_prefer or "outcomes"),
            }

        X_train_used = list(prep.get("X_train") or [])
        X_val_used = list(prep.get("X_val") or [])
        fn_used = list(prep.get("feature_names_used") or [])
        if prep.get("ignored_empty_features") or prep.get("ignored_constant_features"):
            logger.info(
                "GBTrainer: H=%s kind=reg drop_features used=%s/%s empty=%s const=%s",
                int(horizon_minutes),
                int(prep.get("feature_used") or 0),
                int(prep.get("feature_total") or len(fn) or 0),
                len(prep.get("ignored_empty_features") or []),
                len(prep.get("ignored_constant_features") or []),
            )

        mfe = CatBoostRegressor(
            loss_function=str(self._cfg.loss_reg),
            iterations=int(self._cfg.iterations),
            depth=int(self._cfg.depth),
            learning_rate=float(self._cfg.learning_rate),
            l2_leaf_reg=float(self._cfg.l2_leaf_reg),
            random_seed=int(self._cfg.random_seed),
            verbose=False,
        )
        mfe.fit(
            Pool(X_train_used, y_mfe_train, feature_names=fn_used),
            eval_set=Pool(X_val_used, y_mfe_val, feature_names=fn_used),
            use_best_model=True,
        )

        y_mfe_pred = list(map(float, mfe.predict(Pool(X_val_used, feature_names=fn_used)))) if X_val_used else []
        mfe_metrics = {
            "val_rmse": _rmse(y_mfe_val, y_mfe_pred),
            "val_mae": _mae(y_mfe_val, y_mfe_pred),
            "val_mean_y": _safe_mean(y_mfe_val),
        }

        mfe_path = self._model_dir / f"mfe_reg_h{horizon_minutes}.cbm"
        mfe.save_model(str(mfe_path))

        mae = CatBoostRegressor(
            loss_function=str(self._cfg.loss_reg),
            iterations=int(self._cfg.iterations),
            depth=int(self._cfg.depth),
            learning_rate=float(self._cfg.learning_rate),
            l2_leaf_reg=float(self._cfg.l2_leaf_reg),
            random_seed=int(self._cfg.random_seed + 7),
            verbose=False,
        )
        mae.fit(
            Pool(X_train_used, y_mae_train, feature_names=fn_used),
            eval_set=Pool(X_val_used, y_mae_val, feature_names=fn_used),
            use_best_model=True,
        )

        y_mae_pred = list(map(float, mae.predict(Pool(X_val_used, feature_names=fn_used)))) if X_val_used else []
        mae_metrics = {
            "val_rmse": _rmse(y_mae_val, y_mae_pred),
            "val_mae": _mae(y_mae_val, y_mae_pred),
            "val_mean_y": _safe_mean(y_mae_val),
        }

        mae_path = self._model_dir / f"mae_reg_h{horizon_minutes}.cbm"
        mae.save_model(str(mae_path))

        return {
            "status": "ok",
            "rows": len(ds.X),
            "train_rows": len(X_train),
            "val_rows": len(X_val),
            "feature_total": int(prep.get("feature_total") or len(fn) or 0),
            "feature_used": int(prep.get("feature_used") or 0),
            "ignored_empty_features": list(prep.get("ignored_empty_features") or []),
            "ignored_constant_features": list(prep.get("ignored_constant_features") or []),
            "feature_names_used": list(fn_used),
            "health_initial": prep.get("health_initial"),
            "health_final": prep.get("health_final"),
            "mfe_model": str(mfe_path),
            "mae_model": str(mae_path),
            "mfe_metrics": mfe_metrics,
            "mae_metrics": mae_metrics,
            "feature_names": fn,
            "outcomes_table": str(self._outcomes_table_prefer or "outcomes"),
        }

    # ---- touch + barrier classifier helpers are unchanged below ----

    def _train_touch_classifier_for_horizon(self, horizon_minutes: int) -> Dict[str, Any]:
        from catboost import CatBoostClassifier  # type: ignore
        from catboost import Pool  # type: ignore

        tp_grid, sl_grid = self._grid_for_horizon(horizon_minutes)
        if not tp_grid or not sl_grid:
            return {"status": "skip", "reason": "empty_grid", "rows": 0}

        tp0 = float(tp_grid[0])
        sl0 = float(sl_grid[0])

        X_all: List[List[Any]] = []
        y_all: List[int] = []
        keys_all: List[Tuple[str, str, int]] = []
        feature_names: Optional[List[str]] = None

        touch_labels = self._fetch_touch_labels_by_key(horizon_minutes=horizon_minutes)
        if not touch_labels:
            return {"status": "skip", "reason": "no_touch_labels", "rows": 0}

        for side in ("long", "short"):
            ds = self._builder.build_barrier_dataset(
                horizon_minutes=horizon_minutes,
                side=side,
                tp_pct=tp0,
                sl_pct=sl0,
                limit=self._cfg.max_rows_classifier_per_cell,
                include_tp_sl_as_features=False,
                include_side_as_feature=True,
                grid_version=str(self._cfg.grid_version or "v1"),
            )
            if not ds or not getattr(ds, "X", None) or not getattr(ds, "keys", None):
                continue

            if feature_names is None:
                feature_names = ds.feature_names
            else:
                if ds.feature_names != feature_names:
                    raise RuntimeError("Touch base dataset feature_names mismatch across sides.")

            for i, k in enumerate(ds.keys or []):
                try:
                    sym = str(k[0])
                    scn = str(k[1])
                    ts = int(k[2])
                except Exception:
                    continue

                lbl = touch_labels.get((sym, scn, ts, side))
                if lbl is None:
                    continue

                X_all.append(ds.X[i])
                y_all.append(int(lbl))
                keys_all.append((sym, scn, ts))

        if not X_all or feature_names is None:
            return {"status": "skip", "reason": "no_joined_rows", "rows": 0}

        if len(X_all) < int(self._cfg.min_rows_touch_classifier):
            logger.info(
                "GBTrainer: skip H=%s kind=touch reason=too_few_rows rows=%s min_train=%s",
                int(horizon_minutes),
                len(X_all),
                int(self._cfg.min_rows_touch_classifier),
            )
            return {
                "status": "skip",
                "reason": "too_few_rows",
                "rows": len(X_all),
                "min_rows": int(self._cfg.min_rows_touch_classifier),
                "feature_total": int(len(list(feature_names or [])) or 0),
                "feature_used": 0,
            }

        uniq_all = sorted(set(int(v) for v in y_all))
        if len(uniq_all) < 2:
            logger.info(
                "GBTrainer: skip touch clf H=%s reason=one_class rows=%s uniq=%s",
                horizon_minutes,
                len(y_all),
                uniq_all,
            )
            return {
                "status": "skip",
                "reason": "one_class",
                "rows": len(y_all),
                "uniq": uniq_all,
                "feature_total": int(len(list(feature_names or [])) or 0),
                "feature_used": 0,
            }

        order = list(range(len(keys_all)))
        order.sort(key=lambda i: int(keys_all[i][2] or 0))
        X_all = [X_all[i] for i in order]
        y_all = [y_all[i] for i in order]
        keys_all = [keys_all[i] for i in order]

        train_idx, val_idx = _time_split_indices(keys_all, self._cfg.val_fraction)
        X_train = [X_all[i] for i in train_idx]
        X_val = [X_all[i] for i in val_idx]
        y_train = [int(y_all[i]) for i in train_idx]
        y_val = [int(y_all[i]) for i in val_idx]

        if len(X_train) < int(self._cfg.min_rows_touch_classifier) or len(X_val) < int(self._cfg.min_val_rows):
            logger.info(
                "GBTrainer: skip H=%s kind=touch reason=too_few_rows_after_split rows=%s train=%s val=%s min_train=%s min_val=%s",
                int(horizon_minutes),
                len(X_all),
                len(X_train),
                len(X_val),
                int(self._cfg.min_rows_touch_classifier),
                int(self._cfg.min_val_rows),
            )
            return {
                "status": "skip",
                "reason": "too_few_rows_after_split",
                "rows": len(X_all),
                "train_rows": len(X_train),
                "val_rows": len(X_val),
                "min_train_rows": int(self._cfg.min_rows_touch_classifier),
                "min_val_rows": int(self._cfg.min_val_rows),
                "feature_total": int(len(list(feature_names or [])) or 0),
                "feature_used": 0,
            }

        prep_ok, prep = _prepare_matrices_for_fit(X_train, X_val, feature_names_full=list(feature_names or []))
        if not prep_ok:
            hrep = prep.get("health") or prep.get("health_final") or prep.get("health_initial")
            logger.info(
                "GBTrainer: skip H=%s kind=touch reason=%s empty_cols=%s const_cols=%s",
                int(horizon_minutes),
                str(prep.get("reason")),
                len((hrep or {}).get("empty_cols") or []),
                len((hrep or {}).get("constant_cols") or []),
            )
            return {
                "status": "skip",
                "reason": str(prep.get("reason")),
                "rows": len(X_all),
                "train_rows": len(X_train),
                "val_rows": len(X_val),
                "health": hrep,
                "health_initial": prep.get("health_initial"),
                "health_final": prep.get("health_final"),
                "feature_total": int(prep.get("feature_total") or len(list(feature_names or [])) or 0),
                "feature_used": int(prep.get("feature_used") or 0),
                "ignored_empty_features": list(prep.get("ignored_empty_features") or []),
                "ignored_constant_features": list(prep.get("ignored_constant_features") or []),
                "feature_names": list(feature_names or []),
            }

        X_train_used = list(prep.get("X_train") or [])
        X_val_used = list(prep.get("X_val") or [])
        fn_used = list(prep.get("feature_names_used") or [])
        if prep.get("ignored_empty_features") or prep.get("ignored_constant_features"):
            logger.info(
                "GBTrainer: H=%s kind=touch drop_features used=%s/%s empty=%s const=%s",
                int(horizon_minutes),
                int(prep.get("feature_used") or 0),
                int(prep.get("feature_total") or len(list(feature_names or [])) or 0),
                len(prep.get("ignored_empty_features") or []),
                len(prep.get("ignored_constant_features") or []),
            )

        uniq_train = sorted(set(int(v) for v in y_train))
        if len(uniq_train) < 2:
            logger.info(
                "GBTrainer: skip touch clf H=%s reason=one_class_train train_rows=%s uniq_train=%s",
                horizon_minutes,
                len(y_train),
                uniq_train,
            )
            return {
                "status": "skip",
                "reason": "one_class_train",
                "rows": len(X_all),
                "train_rows": len(y_train),
                "uniq_train": uniq_train,
                "feature_total": int(prep.get("feature_total") or 0),
                "feature_used": int(prep.get("feature_used") or 0),
            }

        pos = max(1, sum(1 for v in y_train if v == 1))
        neg = max(1, len(y_train) - pos)
        class_weights = [1.0, float(neg / pos)]

        clf = CatBoostClassifier(
            loss_function=str(self._cfg.loss_cls),
            iterations=int(self._cfg.iterations),
            depth=int(self._cfg.depth),
            learning_rate=float(self._cfg.learning_rate),
            l2_leaf_reg=float(self._cfg.l2_leaf_reg),
            random_seed=int(self._cfg.random_seed + 101),
            class_weights=class_weights,
            verbose=False,
        )
        clf.fit(
            Pool(X_train_used, y_train, feature_names=fn_used),
            eval_set=Pool(X_val_used, y_val, feature_names=fn_used),
            use_best_model=True,
        )

        y_pred = (
            [1 if p >= 0.5 else 0 for p in clf.predict_proba(Pool(X_val_used, feature_names=fn_used))[:, 1]]
            if X_val_used
            else []
        )
        acc = _accuracy(y_val, y_pred)

        clf_path = self._model_dir / f"touch_clf_h{horizon_minutes}.cbm"
        clf.save_model(str(clf_path))

        return {
            "status": "ok",
            "rows": len(X_all),
            "train_rows": len(X_train),
            "val_rows": len(X_val),
            "feature_total": int(prep.get("feature_total") or len(list(feature_names or [])) or 0),
            "feature_used": int(prep.get("feature_used") or 0),
            "ignored_empty_features": list(prep.get("ignored_empty_features") or []),
            "ignored_constant_features": list(prep.get("ignored_constant_features") or []),
            "feature_names_used": list(fn_used),
            "health_initial": prep.get("health_initial"),
            "health_final": prep.get("health_final"),
            "val_accuracy@0.5": acc,
            "class_weights": class_weights,
            "model": str(clf_path),
            "feature_names": list(feature_names or []),
            "uniq_all": uniq_all,
            "uniq_train": uniq_train,
            "touch_label": {"pos": list(self._cfg.touch_positive_kinds), "neg": str(self._cfg.touch_negative_kind or "none")},
        }

    def _train_barrier_classifier_for_horizon(
        self,
        horizon_minutes: int,
        *,
        tp_grid: Sequence[float],
        sl_grid: Sequence[float],
        train_only_touch: bool,
        negative_kind: str,
    ) -> Dict[str, Any]:
        from catboost import CatBoostClassifier  # type: ignore
        from catboost import Pool  # type: ignore

        X_all: List[List[Any]] = []
        y_all: List[int] = []
        keys_all: List[Tuple[str, str, int]] = []
        feature_names: Optional[List[str]] = None

        sides = ("long", "short")
        used_cells = 0
        dropped_none = 0

        for side in sides:
            for tp in tp_grid:
                for sl in sl_grid:
                    ds = self._builder.build_barrier_dataset(
                        horizon_minutes=horizon_minutes,
                        side=side,
                        tp_pct=float(tp),
                        sl_pct=float(sl),
                        limit=self._cfg.max_rows_classifier_per_cell,
                        include_tp_sl_as_features=True,
                        include_side_as_feature=True,
                        grid_version=str(self._cfg.grid_version or "v1"),
                    )
                    if not ds or not getattr(ds, "X", None) or not getattr(ds, "y_barrier", None) or not getattr(ds, "keys", None):
                        continue

                    if train_only_touch:
                        keep_idx, dropped = self._filter_indices_by_hit_kind(
                            horizon_minutes=horizon_minutes,
                            side=side,
                            tp_pct=float(tp),
                            sl_pct=float(sl),
                            keys=ds.keys or [],
                            negative_kind=negative_kind,
                        )
                        dropped_none += int(dropped)
                        if keep_idx:
                            ds_X = [ds.X[i] for i in keep_idx]
                            ds_y = [int(ds.y_barrier[i]) for i in keep_idx]
                            ds_keys = [ds.keys[i] for i in keep_idx]
                        else:
                            ds_X, ds_y, ds_keys = [], [], []
                    else:
                        ds_X = list(ds.X)
                        ds_y = [int(v) for v in ds.y_barrier]
                        ds_keys = list(ds.keys or [])

                    if not ds_X or not ds_y:
                        continue

                    if feature_names is None:
                        feature_names = ds.feature_names
                    else:
                        if ds.feature_names != feature_names:
                            raise RuntimeError("Barrier dataset feature_names mismatch across grid cells.")

                    X_all.extend(ds_X)
                    y_all.extend(ds_y)
                    keys_all.extend([(str(k[0]), str(k[1]), int(k[2])) for k in ds_keys])
                    used_cells += 1

        if not X_all or not y_all or feature_names is None:
            reason = "no_data_after_filter" if train_only_touch else "no_data"
            return {
                "status": "skip",
                "reason": reason,
                "rows": 0,
                "dropped_none": dropped_none,
                "used_cells": used_cells,
                "feature_total": int(len(list(feature_names or [])) or 0),
                "feature_used": 0,
            }

        if len(X_all) < int(self._cfg.min_rows_classifier):
            logger.info(
                "GBTrainer: skip H=%s kind=barrier reason=too_few_rows rows=%s min_rows=%s train_only_touch=%s dropped_none=%s",
                int(horizon_minutes),
                len(X_all),
                int(self._cfg.min_rows_classifier),
                bool(train_only_touch),
                int(dropped_none),
            )
            return {
                "status": "skip",
                "reason": "too_few_rows",
                "rows": len(X_all),
                "min_rows": int(self._cfg.min_rows_classifier),
                "train_only_touch": bool(train_only_touch),
                "dropped_none": int(dropped_none),
                "used_cells": int(used_cells),
                "feature_total": int(len(list(feature_names or [])) or 0),
                "feature_used": 0,
            }

        uniq_all = sorted(set(int(v) for v in y_all))
        if len(uniq_all) < 2:
            logger.info(
                "GBTrainer: skip barrier clf H=%s reason=one_class rows=%s uniq=%s train_only_touch=%s dropped_none=%s",
                horizon_minutes,
                len(y_all),
                uniq_all,
                train_only_touch,
                dropped_none,
            )
            return {
                "status": "skip",
                "reason": "one_class",
                "rows": len(y_all),
                "uniq": uniq_all,
                "train_only_touch": train_only_touch,
                "dropped_none": dropped_none,
                "feature_total": int(len(list(feature_names or [])) or 0),
                "feature_used": 0,
            }

        order = list(range(len(keys_all)))
        order.sort(key=lambda i: int(keys_all[i][2] or 0))
        X_all = [X_all[i] for i in order]
        y_all = [y_all[i] for i in order]
        keys_all = [keys_all[i] for i in order]

        train_idx, val_idx = _time_split_indices(keys_all, self._cfg.val_fraction)
        X_train = [X_all[i] for i in train_idx]
        X_val = [X_all[i] for i in val_idx]
        y_train = [int(y_all[i]) for i in train_idx]
        y_val = [int(y_all[i]) for i in val_idx]

        if len(X_train) < int(self._cfg.min_rows_classifier) or len(X_val) < int(self._cfg.min_val_rows):
            logger.info(
                "GBTrainer: skip H=%s kind=barrier reason=too_few_rows_after_split rows=%s train=%s val=%s min_train=%s min_val=%s",
                int(horizon_minutes),
                len(X_all),
                len(X_train),
                len(X_val),
                int(self._cfg.min_rows_classifier),
                int(self._cfg.min_val_rows),
            )
            return {
                "status": "skip",
                "reason": "too_few_rows_after_split",
                "rows": len(X_all),
                "train_rows": len(X_train),
                "val_rows": len(X_val),
                "min_train_rows": int(self._cfg.min_rows_classifier),
                "min_val_rows": int(self._cfg.min_val_rows),
                "train_only_touch": bool(train_only_touch),
                "dropped_none": int(dropped_none),
                "used_cells": int(used_cells),
                "feature_total": int(len(list(feature_names or [])) or 0),
                "feature_used": 0,
            }

        prep_ok, prep = _prepare_matrices_for_fit(X_train, X_val, feature_names_full=list(feature_names or []))
        if not prep_ok:
            hrep = prep.get("health") or prep.get("health_final") or prep.get("health_initial")
            logger.info(
                "GBTrainer: skip H=%s kind=barrier reason=%s empty_cols=%s const_cols=%s",
                int(horizon_minutes),
                str(prep.get("reason")),
                len((hrep or {}).get("empty_cols") or []),
                len((hrep or {}).get("constant_cols") or []),
            )
            return {
                "status": "skip",
                "reason": str(prep.get("reason")),
                "rows": len(X_all),
                "train_rows": len(X_train),
                "val_rows": len(X_val),
                "health": hrep,
                "health_initial": prep.get("health_initial"),
                "health_final": prep.get("health_final"),
                "feature_total": int(prep.get("feature_total") or len(list(feature_names or [])) or 0),
                "feature_used": int(prep.get("feature_used") or 0),
                "ignored_empty_features": list(prep.get("ignored_empty_features") or []),
                "ignored_constant_features": list(prep.get("ignored_constant_features") or []),
                "feature_names": list(feature_names or []),
                "train_only_touch": bool(train_only_touch),
                "dropped_none": int(dropped_none),
                "used_cells": int(used_cells),
            }

        X_train_used = list(prep.get("X_train") or [])
        X_val_used = list(prep.get("X_val") or [])
        fn_used = list(prep.get("feature_names_used") or [])
        if prep.get("ignored_empty_features") or prep.get("ignored_constant_features"):
            logger.info(
                "GBTrainer: H=%s kind=barrier drop_features used=%s/%s empty=%s const=%s",
                int(horizon_minutes),
                int(prep.get("feature_used") or 0),
                int(prep.get("feature_total") or len(list(feature_names or [])) or 0),
                len(prep.get("ignored_empty_features") or []),
                len(prep.get("ignored_constant_features") or []),
            )

        uniq_train = sorted(set(int(v) for v in y_train))
        if len(uniq_train) < 2:
            logger.info(
                "GBTrainer: skip barrier clf H=%s reason=one_class_train train_rows=%s uniq_train=%s train_only_touch=%s",
                horizon_minutes,
                len(y_train),
                uniq_train,
                train_only_touch,
            )
            return {
                "status": "skip",
                "reason": "one_class_train",
                "rows": len(X_all),
                "train_rows": len(y_train),
                "val_rows": len(y_val),
                "uniq_train": uniq_train,
                "train_only_touch": train_only_touch,
                "dropped_none": dropped_none,
                "feature_total": int(prep.get("feature_total") or 0),
                "feature_used": int(prep.get("feature_used") or 0),
                "ignored_empty_features": list(prep.get("ignored_empty_features") or []),
                "ignored_constant_features": list(prep.get("ignored_constant_features") or []),
            }

        pos = max(1, sum(1 for v in y_train if v == 1))
        neg = max(1, len(y_train) - pos)
        class_weights = [1.0, float(neg / pos)]

        clf = CatBoostClassifier(
            loss_function=str(self._cfg.loss_cls),
            iterations=int(self._cfg.iterations),
            depth=int(self._cfg.depth),
            learning_rate=float(self._cfg.learning_rate),
            l2_leaf_reg=float(self._cfg.l2_leaf_reg),
            random_seed=int(self._cfg.random_seed + 13),
            class_weights=class_weights,
            verbose=False,
        )
        clf.fit(
            Pool(X_train_used, y_train, feature_names=fn_used),
            eval_set=Pool(X_val_used, y_val, feature_names=fn_used),
            use_best_model=True,
        )

        y_pred = (
            [1 if p >= 0.5 else 0 for p in clf.predict_proba(Pool(X_val_used, feature_names=fn_used))[:, 1]]
            if X_val_used
            else []
        )
        acc = _accuracy(y_val, y_pred)

        clf_path = self._model_dir / f"barrier_clf_h{horizon_minutes}.cbm"
        clf.save_model(str(clf_path))

        return {
            "status": "ok",
            "rows": len(X_all),
            "train_rows": len(X_train),
            "val_rows": len(X_val),
            "feature_total": int(prep.get("feature_total") or len(list(feature_names or [])) or 0),
            "feature_used": int(prep.get("feature_used") or 0),
            "ignored_empty_features": list(prep.get("ignored_empty_features") or []),
            "ignored_constant_features": list(prep.get("ignored_constant_features") or []),
            "feature_names_used": list(fn_used),
            "health_initial": prep.get("health_initial"),
            "health_final": prep.get("health_final"),
            "val_accuracy@0.5": acc,
            "class_weights": class_weights,
            "model": str(clf_path),
            "feature_names": list(feature_names or []),
            "uniq_all": uniq_all,
            "uniq_train": uniq_train,
            "train_only_touch": train_only_touch,
            "dropped_none": dropped_none,
            "used_cells": used_cells,
        }

    # ============================================================
    # DB helpers for two-stage labeling
    # ============================================================

    def _table_columns(self, table: str) -> set:
        if table in self._table_cols_cache:
            return self._table_cols_cache[table]
        cols: set = set()
        path = self._resolve_db_path()
        if not path.exists():
            self._table_cols_cache[table] = cols
            return cols
        try:
            conn = sqlite3.connect(str(path))
            rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
            conn.close()
            for r in rows or []:
                if len(r) >= 2:
                    cols.add(str(r[1]))
        except Exception:
            cols = set()
        self._table_cols_cache[table] = cols
        return cols

    def _barrier_has_col(self, col: str) -> bool:
        return col in self._table_columns("barrier_labels")

    def _fetch_touch_labels_by_key(self, *, horizon_minutes: int) -> Dict[Tuple[str, str, int, str], int]:
        path = self._resolve_db_path()
        if not path.exists():
            return {}

        pos = [str(x).strip() for x in (self._cfg.touch_positive_kinds or ()) if str(x).strip()]
        neg = str(self._cfg.touch_negative_kind or "none").strip() or "none"
        if not pos:
            pos = ["tp", "sl", "both"]

        has_gv = self._barrier_has_col("grid_version")
        where = "WHERE horizon_minutes = ?"
        params: List[Any] = [int(horizon_minutes)]
        if has_gv:
            where += " AND grid_version = ?"
            params.append(str(self._cfg.grid_version or "v1"))

        in_placeholders = ",".join(["?"] * len(pos))
        sql = f"""
            SELECT
                symbol,
                scenario,
                timestamp_ms,
                side,
                SUM(CASE WHEN hit_kind IN ({in_placeholders}) THEN 1 ELSE 0 END) AS pos_cnt,
                SUM(CASE WHEN hit_kind != ? THEN 1 ELSE 0 END) AS nonneg_cnt
            FROM barrier_labels
            {where}
            GROUP BY symbol, scenario, timestamp_ms, side
            HAVING pos_cnt > 0 OR nonneg_cnt = 0
        """
        params2 = list(pos) + [neg] + params

        out: Dict[Tuple[str, str, int, str], int] = {}
        try:
            conn = sqlite3.connect(str(path))
            cur = conn.execute(sql, params2)
            rows = cur.fetchall()
            conn.close()
        except Exception:
            return {}

        for r in rows or []:
            try:
                sym = str(r[0])
                scn = str(r[1])
                ts = int(r[2])
                side = str(r[3])
                pos_cnt = int(r[4])
                nonneg_cnt = int(r[5])
                if pos_cnt > 0:
                    out[(sym, scn, ts, side)] = 1
                elif nonneg_cnt == 0:
                    out[(sym, scn, ts, side)] = 0
            except Exception:
                continue
        return out

    def _fetch_hit_kind_map_for_cell(
        self,
        *,
        horizon_minutes: int,
        side: str,
        tp_pct: float,
        sl_pct: float,
        grid_version: str,
    ) -> Dict[Tuple[str, str, int], str]:
        key = (int(horizon_minutes), str(side), float(tp_pct), float(sl_pct), str(grid_version))
        if key in self._hit_kind_cache:
            return self._hit_kind_cache[key]

        path = self._resolve_db_path()
        if not path.exists():
            self._hit_kind_cache[key] = {}
            return {}

        has_gv = self._barrier_has_col("grid_version")
        where = "WHERE horizon_minutes = ? AND side = ? AND tp_pct = ? AND sl_pct = ?"
        params: List[Any] = [int(horizon_minutes), str(side), float(tp_pct), float(sl_pct)]
        if has_gv:
            where += " AND grid_version = ?"
            params.append(str(grid_version))

        sql = f"SELECT symbol, scenario, timestamp_ms, hit_kind FROM barrier_labels {where}"
        out: Dict[Tuple[str, str, int], str] = {}
        try:
            conn = sqlite3.connect(str(path))
            cur = conn.execute(sql, params)
            rows = cur.fetchall()
            conn.close()
        except Exception:
            self._hit_kind_cache[key] = {}
            return {}

        for r in rows or []:
            try:
                sym = str(r[0])
                scn = str(r[1])
                ts = int(r[2])
                hk = str(r[3] or "")
                out[(sym, scn, ts)] = hk
            except Exception:
                continue

        self._hit_kind_cache[key] = out
        return out

    def _filter_indices_by_hit_kind(
        self,
        *,
        horizon_minutes: int,
        side: str,
        tp_pct: float,
        sl_pct: float,
        keys: Sequence[Tuple[str, str, int]],
        negative_kind: str,
    ) -> Tuple[List[int], int]:
        gv = str(self._cfg.grid_version or "v1")
        hk_map = self._fetch_hit_kind_map_for_cell(
            horizon_minutes=horizon_minutes,
            side=side,
            tp_pct=tp_pct,
            sl_pct=sl_pct,
            grid_version=gv,
        )
        neg = str(negative_kind or "none").strip() or "none"

        keep: List[int] = []
        dropped = 0
        for i, k in enumerate(keys or []):
            try:
                sym = str(k[0])
                scn = str(k[1])
                ts = int(k[2])
            except Exception:
                continue
            hk = hk_map.get((sym, scn, ts))
            if hk is None:
                dropped += 1
                continue
            if str(hk) == neg:
                dropped += 1
                continue
            keep.append(i)
        return keep, dropped

    # ============================================================
    # Grid helpers
    # ============================================================

    def _grid_for_horizon(self, horizon_minutes: int) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
        H = int(horizon_minutes)

        gbh = self._cfg.grid_by_horizon or {}
        cell = gbh.get(H)
        if isinstance(cell, dict):
            tp = tuple(float(_sf(x, 0.0)) for x in (cell.get("tp") or ()))
            sl = tuple(float(_sf(x, 0.0)) for x in (cell.get("sl") or ()))
            tp = tuple(x for x in tp if x > 0.0)
            sl = tuple(x for x in sl if x > 0.0)
            if tp and sl:
                return tp, sl

        return tuple(self._cfg.barrier_tp_pcts), tuple(self._cfg.barrier_sl_pcts)

    # ============================================================
    # IO: metadata / feature names / model index
    # ============================================================

    def _write_feature_names(self, names: List[str]) -> None:
        if not names:
            return
        try:
            _atomic_write_json(self._feature_names_path, names)
        except Exception:
            pass

    def _load_metadata_if_any(self) -> None:
        data = _safe_read_json(self._meta_path)
        if not data:
            return
        self._last_train_ms = _si(data.get("trained_at_ms"), 0)
        lc_dict = data.get("label_counts") or {}
        lc = lc_dict.get("outcomes")
        if lc is None:
            lc = lc_dict.get("episode_outcomes")
        self._last_outcomes_count = _si(lc, 0)

    # ============================================================
    # DB stats (gating/diagnostics)
    # ============================================================

    def _count_rows(self, table: Optional[str]) -> int:
        if not table:
            return 0
        path = self._resolve_db_path()
        if not path.exists():
            return 0
        try:
            conn = sqlite3.connect(str(path))
            r = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()
            conn.close()
            return int(r[0]) if r else 0
        except Exception:
            return 0

    # ============================================================
    # Settings -> internal config
    # ============================================================

    @staticmethod
    def _load_cfg_from_settings(settings: Any) -> GBTrainConfig:
        cfg = GBTrainConfig()
        cfg.grid_by_horizon = {}

        gb = _get_attr(settings, "gb", None)
        trainer = _get_attr(gb, "trainer", None)

        cfg.enabled = bool(_get_attr(trainer, "enabled", False))

        cfg.retrain_every_hours = float(_get_attr(trainer, "retrain_every_hours", cfg.retrain_every_hours))
        cfg.min_new_labeled = int(_get_attr(trainer, "min_new_labeled", cfg.min_new_labeled))
        cfg.cooldown_hours = float(_get_attr(trainer, "cooldown_hours", cfg.cooldown_hours))

        vf = _get_attr(trainer, "val_fraction", None)
        if vf is not None:
            cfg.val_fraction = float(vf)

        mrr = _get_attr(trainer, "min_rows_regression", None)
        mrc = _get_attr(trainer, "min_rows_classifier", None)
        mrt = _get_attr(trainer, "min_rows_touch_classifier", None)
        mvr = _get_attr(trainer, "min_val_rows", None)
        if mrr is not None:
            cfg.min_rows_regression = int(max(10, _si(mrr, cfg.min_rows_regression)))
        if mrc is not None:
            cfg.min_rows_classifier = int(max(10, _si(mrc, cfg.min_rows_classifier)))
        if mrt is not None:
            cfg.min_rows_touch_classifier = int(max(10, _si(mrt, cfg.min_rows_touch_classifier)))
        if mvr is not None:
            cfg.min_val_rows = int(max(5, _si(mvr, cfg.min_val_rows)))

        hz = _get_attr(gb, "horizons_minutes", None)
        if isinstance(hz, (list, tuple)) and hz:
            parsed = [int(_si(x, 0)) for x in hz if _si(x, 0) > 0]
            if parsed:
                cfg.horizons_minutes = tuple(parsed)

        gv = _get_attr(gb, "grid_version", None)
        cfg.grid_version = str(gv or "v1").strip() or "v1"

        ds_cfg = _get_attr(gb, "dataset", None)
        ot = _get_attr(ds_cfg, "outcomes_table", None) or _get_attr(ds_cfg, "outcomes_table_prefer", None)
        if ot:
            cfg.outcomes_table_prefer = str(ot).strip() or cfg.outcomes_table_prefer

        gbh = _get_attr(gb, "grid_by_horizon", None)
        if isinstance(gbh, dict) and gbh:
            for k, v in gbh.items():
                try:
                    H = int(float(str(k).strip()))
                except Exception:
                    continue
                if H <= 0:
                    continue

                tp_v = _get_attr(v, "tp_grid_pct", None)
                sl_v = _get_attr(v, "sl_grid_pct", None)

                tp_list: List[float] = []
                sl_list: List[float] = []
                if isinstance(tp_v, (list, tuple)):
                    tp_list = [float(_sf(x, 0.0)) for x in tp_v if _sf(x, 0.0) > 0.0]
                if isinstance(sl_v, (list, tuple)):
                    sl_list = [float(_sf(x, 0.0)) for x in sl_v if _sf(x, 0.0) > 0.0]

                if tp_list and sl_list:
                    cfg.grid_by_horizon[int(H)] = {"tp": tuple(tp_list), "sl": tuple(sl_list)}

        tp = _get_nested(settings, "gb.grid.tp_grid_pct", None)
        sl = _get_nested(settings, "gb.grid.sl_grid_pct", None)
        if tp is None:
            tp = _get_attr(gb, "tp_grid_pct", None)
        if sl is None:
            sl = _get_attr(gb, "sl_grid_pct", None)

        if isinstance(tp, (list, tuple)) and tp:
            pts = [float(_sf(x, 0.0)) for x in tp if _sf(x, 0.0) > 0.0]
            if pts:
                cfg.barrier_tp_pcts = tuple(pts)

        if isinstance(sl, (list, tuple)) and sl:
            pls = [float(_sf(x, 0.0)) for x in sl if _sf(x, 0.0) > 0.0]
            if pls:
                cfg.barrier_sl_pcts = tuple(pls)

        it = _get_attr(trainer, "catboost_iterations", None)
        dp = _get_attr(trainer, "catboost_depth", None)
        lr = _get_attr(trainer, "catboost_learning_rate", None)
        loss_r = _get_attr(trainer, "catboost_loss_reg", None)
        loss_c = _get_attr(trainer, "catboost_loss_cls", None)

        if it is not None:
            cfg.iterations = int(max(50, _si(it, cfg.iterations)))
        if dp is not None:
            cfg.depth = int(max(2, min(16, _si(dp, cfg.depth))))
        if lr is not None:
            cfg.learning_rate = float(max(1e-4, min(1.0, _sf(lr, cfg.learning_rate))))
        if loss_r:
            cfg.loss_reg = str(loss_r)
        if loss_c:
            cfg.loss_cls = str(loss_c)

        mr = _get_attr(trainer, "max_rows_regression", None)
        if mr not in (None, "null"):
            try:
                cfg.max_rows_regression = int(mr)
            except Exception:
                pass

        mc = _get_attr(trainer, "max_rows_classifier_per_cell", None)
        if mc not in (None, "null"):
            try:
                cfg.max_rows_classifier_per_cell = int(mc)
            except Exception:
                pass

        utm = _get_attr(trainer, "use_touch_model", None)
        if utm is not None:
            cfg.use_touch_model = bool(utm)

        tls = _get_attr(trainer, "touch_label_source", None)
        if tls:
            cfg.touch_label_source = str(tls).strip() or "hit_kind"

        tpk = _get_attr(trainer, "touch_positive_kinds", None)
        if isinstance(tpk, (list, tuple)) and tpk:
            xs = [str(x).strip() for x in tpk if str(x).strip()]
            if xs:
                cfg.touch_positive_kinds = tuple(xs)

        tnk = _get_attr(trainer, "touch_negative_kind", None)
        if tnk:
            cfg.touch_negative_kind = str(tnk).strip() or "none"

        bt = _get_attr(trainer, "barrier_train_only_touch", None)
        if bt is not None:
            cfg.barrier_train_only_touch = bool(bt)

        cfg.retrain_every_hours = float(max(0.1, cfg.retrain_every_hours))
        cfg.cooldown_hours = float(max(0.0, cfg.cooldown_hours))
        cfg.min_new_labeled = int(max(1, cfg.min_new_labeled))
        cfg.val_fraction = float(max(0.01, min(0.49, cfg.val_fraction)))

        cfg.touch_label_source = str(cfg.touch_label_source or "hit_kind").strip() or "hit_kind"
        cfg.touch_negative_kind = str(cfg.touch_negative_kind or "none").strip() or "none"
        cfg.touch_positive_kinds = (
            tuple(str(x).strip() for x in (cfg.touch_positive_kinds or ()) if str(x).strip()) or ("tp", "sl", "both")
        )
        cfg.outcomes_table_prefer = str(cfg.outcomes_table_prefer or "outcomes").strip() or "outcomes"

        return cfg

    @staticmethod
    def _resolve_models_dir(model_dir: str) -> Path:
        """
        IMPORTANT: unified models_dir resolution from PROJECT ROOT (not from src/).

        File is at: <root>/src/bot/gb/trainer.py => parents[3] is project root.
        Also strips leading 'src/' for relative inputs.
        """
        raw = str(model_dir or "").strip() or "models/gb"
        raw = _normalize_rel_strip_src(raw)
        expanded = os.path.expandvars(raw)
        p = Path(expanded).expanduser()
        if p.is_absolute():
            return p.resolve()
        project_root = Path(__file__).resolve().parents[3]
        return (project_root / p).resolve()


# ============================================================
# Public blocking entrypoint (preferred by train_worker.py)
# ============================================================


def train_blocking(
    *,
    settings: Any,
    model_version: Optional[str] = None,
    grid_version: Optional[str] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Blocking training entrypoint for worker process.
    """
    extra = extra or {}
    outcomes_table = extra.get("outcomes_table") or extra.get("outcomes_table_prefer") or "outcomes"

    impl = _GBTrainerImpl(
        settings=settings,
        grid_version_override=grid_version,
        outcomes_table=str(outcomes_table or "outcomes"),
    )

    now_ms: Optional[int] = None
    if model_version:
        try:
            s = str(model_version)
            if s.startswith("gb_"):
                now_ms = int(s.split("_", 1)[1])
        except Exception:
            now_ms = None

    return impl.train_all(now_ms=now_ms, model_version=model_version)


# ============================================================
# Async scheduler/controller
# ============================================================


class GBTrainer:
    """
    Scheduler/controller for GB training.

    Path fixes (this file):
      - model_dir resolved from PROJECT ROOT to <root>/models/gb
      - status_file resolved consistently (basename -> model_dir; path -> project root)
      - async worker receives ABSOLUTE status_file path to avoid cwd-dependent writes
    """

    def __init__(self, settings: Any) -> None:
        self._settings = settings

        gb = _get_attr(settings, "gb", None)
        trainer = _get_attr(gb, "trainer", None)

        self._cfg = _GBTrainerImpl._load_cfg_from_settings(settings)
        self._async_cfg = self._load_async_cfg_from_settings(settings)

        gb_enabled = True
        try:
            if gb is not None and getattr(gb, "enabled", None) is False:
                gb_enabled = False
        except Exception:
            gb_enabled = True

        self._enabled = bool(gb_enabled and self._cfg.enabled)

        models_dir = _get_attr(gb, "models_dir", None) or _get_attr(trainer, "artifacts_dir", None) or "models/gb"
        self._model_dir = _GBTrainerImpl._resolve_models_dir(str(models_dir))
        _ensure_dir(self._model_dir)

        metadata_file = _get_attr(trainer, "metadata_file", None) or "metadata.json"
        self._meta_path = self._model_dir / str(metadata_file)

        # Resolve status file path consistently (and defensively strip src/ if relative)
        raw_status = str(_get_attr(trainer, "status_file", None) or self._async_cfg.status_file or "train_status.json")
        self._status_path = _resolve_status_path_from_project(
            status_file=raw_status,
            model_dir=self._model_dir,
            here_file=Path(__file__),
        )

        gs = _get_attr(settings, "gradient_store", None)
        self._db_path = str(_get_attr(gs, "db_path", "data/gradient_store.sqlite"))

        self._last_train_ms: int = 0
        self._last_outcomes_count: int = 0
        self._load_metadata_if_any()

        self._proc: Any = None
        self._thread: Any = None
        self._running_model_version: Optional[str] = None
        self._running_started_monotonic: Optional[float] = None

        self._last_poll_monotonic: float = 0.0
        self._last_seen_finish_sig: Optional[str] = None

        self._catboost_ok = True
        try:
            import catboost  # noqa: F401
        except Exception:
            self._catboost_ok = False

        self._outcomes_table: Optional[str] = None
        self._last_maybe_log_mono: float = 0.0
        self._last_maybe_sig: Optional[str] = None

        try:
            logger.info(
                "GBTrainer init: enabled=%s db_path=%s model_dir=%s async_enabled=%s async_mode=%s poll_s=%.2f "
                "retrain_every_h=%.3f cooldown_h=%.3f min_new_labeled=%s max_train_minutes=%s status_file=%s outcomes_table_prefer=%s",
                self._enabled,
                str(self._resolve_db_path()),
                str(self._model_dir),
                bool(self._async_cfg.async_enabled),
                str(self._async_cfg.async_mode),
                float(self._async_cfg.async_poll_seconds),
                float(self._cfg.retrain_every_hours),
                float(self._cfg.cooldown_hours),
                int(self._cfg.min_new_labeled),
                int(self._async_cfg.max_train_minutes),
                str(self._status_path),
                str(getattr(self._cfg, "outcomes_table_prefer", "outcomes") or "outcomes"),
            )
        except Exception:
            pass

    @property
    def skip_labeling_while_training(self) -> bool:
        return bool(self._async_cfg.skip_labeling_while_training)

    # --------------------
    # Status handling
    # --------------------

    def _read_status(self) -> Dict[str, Any]:
        return _safe_read_json(self._status_path) or {}

    @staticmethod
    def _status_state(st: Dict[str, Any]) -> str:
        return str(st.get("state") or st.get("status") or "").strip().lower()

    @staticmethod
    def _status_started_at_ms(st: Dict[str, Any]) -> Optional[int]:
        for k in ("started_at_ms", "started_ms", "startedAtMs", "started_at_ts_ms"):
            try:
                v = st.get(k, None)
                if isinstance(v, (int, float)) and int(v) > 0:
                    return int(v)
                if isinstance(v, str) and v.strip().isdigit():
                    iv = int(v.strip())
                    if iv > 0:
                        return iv
            except Exception:
                continue

        for k in ("started_at", "startedAt", "started_at_iso"):
            try:
                ms = _parse_iso_to_ms(st.get(k, None))
                if ms and ms > 0:
                    return ms
            except Exception:
                continue

        return None

    def _status_age_seconds_by_mtime(self) -> Optional[float]:
        try:
            if not self._status_path.exists():
                return None
            mtime = float(self._status_path.stat().st_mtime)
            return float(time.time() - mtime)
        except Exception:
            return None

    def _status_age_seconds(self, st: Optional[Dict[str, Any]] = None) -> Optional[float]:
        try:
            now_ms = _utc_now_ms()
            if st:
                started_ms = self._status_started_at_ms(st)
                if started_ms is not None and started_ms > 0:
                    return max(0.0, float((now_ms - int(started_ms)) / 1000.0))
        except Exception:
            pass
        return self._status_age_seconds_by_mtime()

    def _mark_finished_fail_timeout(self, *, model_version: Optional[str], reason: str) -> None:
        try:
            _atomic_write_json(
                self._status_path,
                {
                    "state": "finished_fail",
                    "ok": False,
                    "pid": None,
                    "started_at": None,
                    "started_at_ms": None,
                    "finished_at": _utc_iso(),
                    "finished_at_ms": _utc_now_ms(),
                    "model_version": model_version,
                    "grid_version": str(self._cfg.grid_version or "v1"),
                    "error": reason,
                    "traceback": None,
                },
            )
        except Exception:
            pass

        self._proc = None
        self._thread = None
        self._running_started_monotonic = None
        self._running_model_version = None

    def is_running(self) -> bool:
        if self._proc is not None:
            try:
                if bool(self._proc.is_alive()):
                    return True
            except Exception:
                pass
            self._proc = None

        if self._thread is not None:
            try:
                if bool(self._thread.is_alive()):
                    return True
            except Exception:
                pass
            self._thread = None

        st = self._read_status()
        state = self._status_state(st)

        running_states = {"running", "queued", "started", "in_progress", "already_running"}
        if state not in running_states:
            return False

        age_s = self._status_age_seconds(st)
        max_m = int(max(1, self._async_cfg.max_train_minutes))
        if age_s is not None and age_s > float(max_m * 60) and self._proc is None and self._thread is None:
            mv = st.get("model_version") or self._running_model_version
            logger.info(
                "GBTrainer: stale running status detected -> marking finished_fail (timeout). age_s=%.0f max_train_minutes=%s model_version=%s",
                float(age_s),
                max_m,
                str(mv or "na"),
            )
            self._mark_finished_fail_timeout(
                model_version=str(mv) if mv else None,
                reason=f"timeout: stale running status (exceeded max_train_minutes={max_m})",
            )
            return False

        return True

    # --------------------
    # DB/table helpers
    # --------------------

    def _resolve_db_path(self) -> Path:
        """
        IMPORTANT: unified path resolution from PROJECT ROOT (not from src/).

        File is at: <root>/src/bot/gb/trainer.py => parents[3] is project root.
        """
        raw = str(self._db_path or "").strip() or "data/gradient_store.sqlite"
        raw = _normalize_rel_strip_src(raw)
        expanded = os.path.expandvars(raw)
        p = Path(expanded).expanduser()
        if p.is_absolute():
            return p.resolve()
        project_root = Path(__file__).resolve().parents[3]
        return (project_root / p).resolve()

    def _resolve_outcomes_table(self) -> Optional[str]:
        if self._outcomes_table is not None:
            return self._outcomes_table
        tables = _db_list_tables(self._resolve_db_path())
        t = _pick_existing_table(tables, ("outcomes", "episode_outcomes"))
        self._outcomes_table = t
        return t

    def _count_rows(self, table: Optional[str]) -> int:
        if not table:
            return 0
        path = self._resolve_db_path()
        if not path.exists():
            return 0
        try:
            conn = sqlite3.connect(str(path))
            r = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()
            conn.close()
            return int(r[0]) if r else 0
        except Exception:
            return 0

    # --------------------
    # Logging helper (no spam)
    # --------------------

    def _maybe_log_decision(self, sig: str, msg: str) -> None:
        now_m = time.monotonic()
        if sig != self._last_maybe_sig or (now_m - self._last_maybe_log_mono) >= 60.0:
            self._last_maybe_sig = sig
            self._last_maybe_log_mono = now_m
            logger.info("%s", msg)

    # ============================================================
    # Main scheduler
    # ============================================================

    def maybe_train(self, *, now_ms: Optional[int] = None, force: bool = False) -> Dict[str, Any]:
        if not self._enabled:
            self._maybe_log_decision("disabled", "GBTrainer maybe_train: disabled (gb.enabled/trainer.enabled=false)")
            return {"status": "disabled"}

        if self.is_running():
            st = self._read_status()
            self._maybe_log_decision(
                "already_running",
                f"GBTrainer maybe_train: already_running model_version={self._running_model_version or st.get('model_version') or 'na'} state={self._status_state(st) or 'na'}",
            )
            return {"status": "already_running", "model_version": self._running_model_version or st.get("model_version")}

        now_ms = int(now_ms or _utc_now_ms())

        outcomes_table = self._resolve_outcomes_table()
        if outcomes_table is None:
            self._maybe_log_decision(
                "no_outcomes_table",
                f"GBTrainer maybe_train: NOT DUE (no outcomes table). expected outcomes/episode_outcomes. db={self._resolve_db_path()}",
            )
            return {"status": "not_due", "reason": "no_outcomes_table"}

        if not force:
            if self._last_train_ms and (now_ms - self._last_train_ms) < int(self._cfg.cooldown_hours * 3600_000.0):
                left_ms = int(self._cfg.cooldown_hours * 3600_000.0) - int(now_ms - self._last_train_ms)
                self._maybe_log_decision(
                    "cooldown",
                    f"GBTrainer maybe_train: NOT DUE (cooldown). cooldown_h={self._cfg.cooldown_hours} left_s={max(0, left_ms)/1000.0:.0f}",
                )
                return {"status": "not_due", "reason": "cooldown"}

            if self._last_train_ms:
                dt_hours = (now_ms - self._last_train_ms) / 3600_000.0
                if dt_hours < float(self._cfg.retrain_every_hours):
                    self._maybe_log_decision(
                        "schedule",
                        f"GBTrainer maybe_train: NOT DUE (schedule). dt_h={dt_hours:.3f} < retrain_every_h={float(self._cfg.retrain_every_hours):.3f}",
                    )
                    return {"status": "not_due", "reason": "schedule"}

            labeled_now = self._count_rows(outcomes_table)
            delta = int(labeled_now - self._last_outcomes_count)

            if delta < int(self._cfg.min_new_labeled):
                self._maybe_log_decision(
                    f"min_new_labeled:{delta}",
                    f"GBTrainer maybe_train: NOT DUE (min_new_labeled). outcomes_table={outcomes_table} labeled_now={labeled_now} "
                    f"last_count={self._last_outcomes_count} new_labeled={delta} < min_new_labeled={int(self._cfg.min_new_labeled)}",
                )
                return {
                    "status": "not_due",
                    "reason": "min_new_labeled",
                    "outcomes_table": outcomes_table,
                    "labeled_now": labeled_now,
                    "last_outcomes_count": self._last_outcomes_count,
                    "new_labeled": delta,
                    "min_new_labeled": int(self._cfg.min_new_labeled),
                }

        mv = f"gb_{now_ms}"

        if (not self._async_cfg.async_enabled) or bool(self._async_cfg.block_main_while_training):
            if not self._catboost_ok:
                logger.error("GBTrainer maybe_train: failed_blocking (CatBoost not available in this process)")
                return {"status": "failed_blocking", "error": "CatBoost not available in this process"}

            logger.info(
                "GBTrainer state=running ok=na model_version=%s mode=blocking db=%s outcomes_table=%s model_dir=%s status_file=%s",
                mv,
                str(self._resolve_db_path()),
                outcomes_table,
                str(self._model_dir),
                str(self._status_path),
            )

            try:
                _atomic_write_json(
                    self._status_path,
                    {
                        "state": "running",
                        "ok": None,
                        "pid": os.getpid(),
                        "started_at": _utc_iso(),
                        "started_at_ms": now_ms,
                        "finished_at": None,
                        "finished_at_ms": None,
                        "model_version": mv,
                        "grid_version": str(self._cfg.grid_version or "v1"),
                        "error": None,
                        "traceback": None,
                    },
                )
            except Exception:
                pass

            try:
                res = train_blocking(
                    settings=self._settings,
                    model_version=mv,
                    grid_version=str(self._cfg.grid_version),
                    extra={"outcomes_table": str(getattr(self._cfg, "outcomes_table_prefer", "outcomes") or "outcomes")},
                )
                self._reload_metadata()
                ok = bool(res.get("ok") is True) if isinstance(res, dict) else False
                try:
                    _atomic_write_json(
                        self._status_path,
                        {
                            "state": "finished_ok" if ok else "finished_fail",
                            "ok": bool(ok),
                            "pid": os.getpid(),
                            "started_at": None,
                            "started_at_ms": None,
                            "finished_at": _utc_iso(),
                            "finished_at_ms": _utc_now_ms(),
                            "model_version": mv,
                            "grid_version": str(self._cfg.grid_version or "v1"),
                            "error": None if ok else "no_models_trained",
                            "traceback": None,
                            "result": res,
                        },
                    )
                except Exception:
                    pass

                logger.info("GBTrainer state=finished ok=%s model_version=%s mode=blocking", bool(ok), mv)
                return {"status": "finished_ok" if ok else "finished_fail", "mode": "blocking", "model_version": mv, "result": res}
            except Exception as e:  # noqa: BLE001
                logger.exception("GBTrainer state=finished ok=0 model_version=%s mode=blocking err=%s", mv, e)
                try:
                    _atomic_write_json(
                        self._status_path,
                        {
                            "state": "finished_fail",
                            "ok": False,
                            "pid": os.getpid(),
                            "started_at": None,
                            "started_at_ms": None,
                            "finished_at": _utc_iso(),
                            "finished_at_ms": _utc_now_ms(),
                            "model_version": mv,
                            "grid_version": str(self._cfg.grid_version or "v1"),
                            "error": f"{type(e).__name__}: {e}",
                            "traceback": None,
                        },
                    )
                except Exception:
                    pass
                return {"status": "finished_fail", "mode": "blocking", "model_version": mv, "error": str(e)}

        logger.info(
            "GBTrainer state=running ok=na model_version=%s mode=%s db=%s outcomes_table=%s model_dir=%s status_file=%s",
            mv,
            str(self._async_cfg.async_mode),
            str(self._resolve_db_path()),
            outcomes_table,
            str(self._model_dir),
            str(self._status_path),
        )
        started = self._start_async_job(
            model_version=mv,
            grid_version=str(self._cfg.grid_version or "v1"),
            extra={"outcomes_table": str(getattr(self._cfg, "outcomes_table_prefer", "outcomes") or "outcomes")},
        )
        return started

    def poll_status(self, *, now: Optional[datetime] = None, now_ms: Optional[int] = None) -> Dict[str, Any]:
        now_m = time.monotonic()
        if (now_m - self._last_poll_monotonic) < float(max(0.1, self._async_cfg.async_poll_seconds)):
            return {"status": "no_change", "reason": "throttled"}
        self._last_poll_monotonic = now_m

        self.terminate_if_timeout()

        if self._proc is not None:
            try:
                if not self._proc.is_alive():
                    try:
                        self._proc.join(timeout=0.2)
                    except Exception:
                        pass
                    self._proc = None
                    self._running_started_monotonic = None
            except Exception:
                self._proc = None
                self._running_started_monotonic = None

        st = _safe_read_json(self._status_path)
        if not st:
            return {"status": "no_change", "reason": "no_status_file"}

        state = self._status_state(st)
        ok = st.get("ok", None)
        mv = st.get("model_version", None)

        running_states = {"running", "queued", "started", "in_progress", "already_running"}
        if state in running_states:
            return {"status": "running", "model_version": mv, "state": state}

        ok_states = {"finished_ok", "ok", "done_ok", "trained", "success"}
        fail_states = {"finished_fail", "fail", "done_fail", "error", "failed"}

        if state in ok_states:
            sig = f"{st.get('finished_at')}|{mv}|{True}|{state}"
            if sig == self._last_seen_finish_sig:
                return {"status": "no_change", "reason": "already_reported"}
            self._last_seen_finish_sig = sig

            self._running_model_version = None
            self._running_started_monotonic = None
            self._thread = None
            self._proc = None

            self._reload_metadata()
            return {"status": "finished_ok", "model_version": mv, "grid_version": st.get("grid_version")}

        if state in fail_states:
            sig = f"{st.get('finished_at')}|{mv}|{False}|{state}"
            if sig == self._last_seen_finish_sig:
                return {"status": "no_change", "reason": "already_reported"}
            self._last_seen_finish_sig = sig

            self._running_model_version = None
            self._running_started_monotonic = None
            self._thread = None
            self._proc = None

            return {"status": "finished_fail", "model_version": mv, "grid_version": st.get("grid_version"), "error": st.get("error")}

        if state == "finished":
            sig = f"{st.get('finished_at')}|{mv}|{ok}|{state}"
            if sig == self._last_seen_finish_sig:
                return {"status": "no_change", "reason": "already_reported"}
            self._last_seen_finish_sig = sig

            self._running_model_version = None
            self._running_started_monotonic = None
            self._thread = None
            self._proc = None

            if ok is True:
                self._reload_metadata()
                return {"status": "finished_ok", "model_version": mv, "grid_version": st.get("grid_version")}
            if ok is False:
                return {"status": "finished_fail", "model_version": mv, "grid_version": st.get("grid_version"), "error": st.get("error")}
            return {"status": "finished_unknown", "model_version": mv, "raw": st}

        return {"status": "no_change", "reason": f"state={state}"}

    def terminate_if_timeout(self, *, now: Optional[datetime] = None, now_ms: Optional[int] = None) -> bool:
        max_m = int(max(1, self._async_cfg.max_train_minutes))
        max_s = float(max_m * 60)

        st = self._read_status()
        state = self._status_state(st)

        proc_alive = False
        if self._proc is not None:
            try:
                proc_alive = bool(self._proc.is_alive())
            except Exception:
                proc_alive = False

        thread_alive = False
        if self._thread is not None:
            try:
                thread_alive = bool(self._thread.is_alive())
            except Exception:
                thread_alive = False

        status_running = state in ("running", "queued", "started", "in_progress", "already_running")
        if not (proc_alive or thread_alive or status_running):
            return False

        elapsed_s: Optional[float] = None
        if self._running_started_monotonic is not None:
            try:
                elapsed_s = float(time.monotonic() - float(self._running_started_monotonic))
            except Exception:
                elapsed_s = None

        if elapsed_s is None:
            elapsed_s = self._status_age_seconds(st)

        if elapsed_s is None or elapsed_s <= max_s:
            return False

        mv = st.get("model_version") or self._running_model_version

        terminated = False
        if self._proc is not None:
            try:
                self._proc.terminate()
                terminated = True
            except Exception:
                terminated = False

        logger.error("GBTrainer: timeout -> marking finished_fail (max_train_minutes=%s elapsed_s=%.0f)", max_m, float(elapsed_s))
        self._mark_finished_fail_timeout(model_version=str(mv) if mv else None, reason=f"timeout: exceeded max_train_minutes={max_m}")
        return terminated or True

    def _start_async_job(self, *, model_version: str, grid_version: str, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        started_ms = _utc_now_ms()
        try:
            _atomic_write_json(
                self._status_path,
                {
                    "state": "queued",
                    "ok": None,
                    "pid": None,
                    "started_at": _utc_iso(),
                    "started_at_ms": started_ms,
                    "finished_at": None,
                    "finished_at_ms": None,
                    "model_version": model_version,
                    "grid_version": grid_version,
                    "error": None,
                    "traceback": None,
                    "extra": extra or {},
                },
            )
        except Exception:
            pass

        mode = str(self._async_cfg.async_mode or "process").strip().lower()
        if mode not in ("process", "thread"):
            mode = "process"

        settings_dict: Dict[str, Any]
        try:
            settings_dict = self._settings.model_dump()  # type: ignore[attr-defined]
        except Exception:
            try:
                settings_dict = json.loads(json.dumps(self._settings, default=str))
            except Exception:
                settings_dict = {}

        extra = extra or {}

        # IMPORTANT: pass ABSOLUTE status file to worker to avoid cwd-dependent writes.
        status_file_abs = str(self._status_path)

        if mode == "thread":
            import threading
            from .train_worker import run_train_job

            def _run() -> None:
                run_train_job(
                    settings_dict=settings_dict,
                    model_version=model_version,
                    grid_version=grid_version,
                    status_file=status_file_abs,
                    extra=extra,
                )

            t = threading.Thread(target=_run, name=f"gb-train-{model_version}", daemon=True)
            self._thread = t
            self._proc = None
            self._running_model_version = model_version
            self._running_started_monotonic = time.monotonic()
            t.start()
            logger.info("GBTrainer: async job started (thread) model_version=%s status_file=%s", model_version, status_file_abs)
            return {"status": "started", "mode": "thread", "model_version": model_version}

        import multiprocessing
        from .train_worker import run_train_job

        ctx = multiprocessing.get_context("spawn")
        p = ctx.Process(
            target=run_train_job,
            kwargs={
                "settings_dict": settings_dict,
                "model_version": model_version,
                "grid_version": grid_version,
                "status_file": status_file_abs,
                "extra": extra,
            },
            name=f"gb-train-{model_version}",
            daemon=True,
        )
        self._proc = p
        self._thread = None
        self._running_model_version = model_version
        self._running_started_monotonic = time.monotonic()
        p.start()
        logger.info(
            "GBTrainer: async job started (process) model_version=%s pid=%s status_file=%s",
            model_version,
            getattr(p, "pid", None),
            status_file_abs,
        )
        return {"status": "started", "mode": "process", "model_version": model_version, "pid": getattr(p, "pid", None)}

    def _load_metadata_if_any(self) -> None:
        data = _safe_read_json(self._meta_path)
        if not data:
            return
        self._last_train_ms = _si(data.get("trained_at_ms"), 0)
        lc_dict = data.get("label_counts") or {}
        lc = lc_dict.get("outcomes")
        if lc is None:
            lc = lc_dict.get("episode_outcomes")
        self._last_outcomes_count = _si(lc, 0)

    def _reload_metadata(self) -> None:
        self._load_metadata_if_any()
        if self._last_outcomes_count <= 0:
            t = self._resolve_outcomes_table()
            self._last_outcomes_count = int(self._count_rows(t) if t else 0)

    @staticmethod
    def _load_async_cfg_from_settings(settings: Any) -> GBAsyncConfig:
        gb = _get_attr(settings, "gb", None)
        trainer = _get_attr(gb, "trainer", None)

        cfg = GBAsyncConfig()
        cfg.async_enabled = bool(_get_attr(trainer, "async_enabled", cfg.async_enabled))
        cfg.async_mode = str(_get_attr(trainer, "async_mode", cfg.async_mode) or cfg.async_mode)
        cfg.async_poll_seconds = float(_get_attr(trainer, "async_poll_seconds", cfg.async_poll_seconds))
        cfg.max_train_minutes = int(max(1, _si(_get_attr(trainer, "max_train_minutes", cfg.max_train_minutes), cfg.max_train_minutes)))
        cfg.block_main_while_training = bool(_get_attr(trainer, "block_main_while_training", cfg.block_main_while_training))
        cfg.skip_labeling_while_training = bool(_get_attr(trainer, "skip_labeling_while_training", cfg.skip_labeling_while_training))
        cfg.status_file = str(_get_attr(trainer, "status_file", cfg.status_file) or cfg.status_file)

        cfg.async_poll_seconds = float(max(0.1, cfg.async_poll_seconds))
        if str(cfg.async_mode).strip().lower() not in ("process", "thread"):
            cfg.async_mode = "process"
        return cfg


# Backward-compat alias
CatBoostTrainer = GBTrainer
