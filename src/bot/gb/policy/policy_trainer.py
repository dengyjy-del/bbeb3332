# src/bot/gb/policy/policy_trainer.py
from __future__ import annotations

import json
import logging
import os
import random
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .store import GBPolicyStore
from .types import PolicyAction

logger = logging.getLogger(__name__)


# ============================================================
# Small utils (defensive)
# ============================================================

def _to_str(x: Any) -> str:
    try:
        return "" if x is None else str(x)
    except Exception:
        return ""


def _to_int(x: Any, default: int = 0) -> int:
    try:
        if x is None or isinstance(x, bool):
            return int(default)
        return int(float(x))
    except Exception:
        return int(default)


def _to_float(x: Any, default: float = 0.0) -> float:
    try:
        if x is None or isinstance(x, bool):
            return float(default)
        v = float(x)
        if v != v or v in (float("inf"), float("-inf")):
            return float(default)
        return v
    except Exception:
        return float(default)


def _get_attr(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        v = obj.get(name, default)
        return v if v is not None else default
    return getattr(obj, name, default)


def _get_nested(obj: Any, path: str, default: Any = None) -> Any:
    cur = obj
    for part in path.split("."):
        cur = _get_attr(cur, part, None)
        if cur is None:
            return default
    return cur


def _now_ts() -> int:
    return int(time.time())


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _atomic_write_text(path: Path, text: str) -> None:
    """
    Atomic write to avoid partial JSON on crashes.
    Works on Windows too via os.replace().
    """
    _ensure_dir(path.parent)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}.{int(time.time()*1000)}.{random.randint(0, 9999)}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(str(tmp), str(path))


def _safe_read_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _find_project_root(anchor_file: Path) -> Path:
    """
    Best-effort project root resolution.

    We avoid importing other modules (to prevent import cycles) and instead
    walk upwards looking for common project markers.
    """
    markers = ("config.yaml", "pyproject.toml", ".git", ".env")
    p = anchor_file.resolve()
    for parent in [p] + list(p.parents):
        try:
            for m in markers:
                if (parent / m).exists():
                    return parent
        except Exception:
            continue

    # Fallback: policy_trainer.py is <root>/src/bot/gb/policy/policy_trainer.py
    # so parents[4] should be <root>.
    try:
        return p.parents[4]
    except Exception:
        return Path.cwd()


def _resolve_dir(path_str: str, *, project_root: Path) -> Tuple[Path, Optional[Path]]:
    """
    Returns (primary_dir, alt_dir).

    Primary dir is resolved from PROJECT ROOT for relative paths (same standard as other GB components).
    Alt dir (optional) is resolved from current working dir, to be tolerant if some call sites still
    assume cwd-based resolution.
    """
    s = (path_str or "").strip()
    if not s:
        s = "models/gb_policy"

    p = Path(s).expanduser()
    if p.is_absolute():
        primary = p
        alt = None
    else:
        primary = (project_root / p).resolve()
        # cwd-based alternative (compat)
        try:
            alt = (Path.cwd() / p).resolve()
        except Exception:
            alt = None

        if alt is not None and alt == primary:
            alt = None

    return primary, alt


# ============================================================
# Dataset normalization
# ============================================================

def _normalize_label(x: Any) -> Optional[str]:
    s = _to_str(x).strip().upper()
    if not s:
        return None
    aliases = {
        "HOLD": "IGNORE",
        "SKIP": "IGNORE",
        "NOOP": "IGNORE",
        "OPEN_LONG": "OPEN",
        "OPEN_SHORT": "OPEN",
    }
    s = aliases.get(s, s)
    try:
        valid = {a.name for a in PolicyAction}  # type: ignore[attr-defined]
    except Exception:
        valid = set()
    return s if s in valid else None


def _extract_xyw_from_rows(rows: Sequence[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[str], List[float]]:
    X: List[Dict[str, Any]] = []
    y: List[str] = []
    w: List[float] = []

    for r in rows:
        if not isinstance(r, dict):
            continue

        lbl = _normalize_label(r.get("label") or r.get("action") or r.get("policy_action"))
        if not lbl:
            continue

        feats = r.get("features")
        if isinstance(feats, dict):
            features = dict(feats)
        else:
            featsj = r.get("features_json")
            if isinstance(featsj, dict):
                features = dict(featsj)
            elif isinstance(featsj, str) and featsj.strip():
                try:
                    features = json.loads(featsj)
                    if not isinstance(features, dict):
                        features = {}
                except Exception:
                    features = {}
            else:
                # fallback: take everything except known keys
                skip = {"label", "action", "policy_action", "features", "features_json", "meta_json", "utility", "weight"}
                features = {k: v for k, v in r.items() if k not in skip}

        X.append(features)
        y.append(lbl)
        w.append(max(0.0, _to_float(r.get("weight"), 1.0)))

    return X, y, w


def _normalize_dataset(ds: Any) -> Tuple[List[Dict[str, Any]], List[str], List[float], Dict[str, Any]]:
    """
    Accepts a variety of dataset shapes from store.build_policy_dataset().

    Supported:
      - (X, y) or (X, y, meta) or (X, y, w, meta)
      - {"rows":[...], "meta": {...}}
      - {"X":[...], "y":[...], ...}
      - list[dict] rows
    """
    meta: Dict[str, Any] = {}

    if ds is None:
        return [], [], [], meta

    if isinstance(ds, tuple):
        if len(ds) == 2:
            X_raw, y_raw = ds
            w_raw = None
            meta_raw = None
        elif len(ds) == 3:
            X_raw, y_raw, meta_raw = ds
            w_raw = None
        else:
            X_raw, y_raw, w_raw, meta_raw = ds[0], ds[1], ds[2], ds[3]

        if isinstance(meta_raw, dict):
            meta = dict(meta_raw)

        X: List[Dict[str, Any]] = [dict(r) if isinstance(r, dict) else {} for r in (X_raw or [])]
        y_norm = [_normalize_label(v) for v in (y_raw or [])]
        w_list = [max(0.0, _to_float(v, 1.0)) for v in (w_raw or [])] if w_raw is not None else [1.0] * len(y_norm)

        # drop rows where label invalid
        X2: List[Dict[str, Any]] = []
        y2: List[str] = []
        w2: List[float] = []
        for xi, yi, wi in zip(X, y_norm, w_list):
            if yi is None:
                continue
            X2.append(xi)
            y2.append(yi)
            w2.append(wi)

        return X2, y2, w2, meta

    if isinstance(ds, dict):
        meta_val = ds.get("meta")
        if isinstance(meta_val, dict):
            meta = dict(meta_val)

        if "rows" in ds and isinstance(ds.get("rows"), list):
            rows = ds.get("rows") or []
            X, y, w = _extract_xyw_from_rows(rows)
            return X, y, w, meta

        if "X" in ds and "y" in ds:
            return _normalize_dataset((ds.get("X") or [], ds.get("y") or [], ds.get("w"), meta))

    if isinstance(ds, list):
        X, y, w = _extract_xyw_from_rows(ds)  # type: ignore[arg-type]
        return X, y, w, meta

    return [], [], [], meta


def _build_feature_matrix(X: List[Dict[str, Any]]) -> Tuple[List[str], List[List[float]]]:
    keys = set()
    for r in X:
        if isinstance(r, dict):
            keys.update(r.keys())
    feature_names = sorted(keys)

    matrix: List[List[float]] = []
    for r in X:
        row: List[float] = []
        for k in feature_names:
            row.append(_to_float(r.get(k), 0.0))
        matrix.append(row)
    return feature_names, matrix


def _drop_constant_columns(
    feature_names: List[str],
    matrix: List[List[float]],
) -> Tuple[List[str], List[List[float]], List[str]]:
    if not feature_names or not matrix:
        return feature_names, matrix, []

    n_rows = len(matrix)
    n_cols = len(feature_names)

    keep_cols: List[int] = []
    dropped: List[str] = []

    for j in range(n_cols):
        v0 = matrix[0][j]
        same = True
        for i in range(1, n_rows):
            if matrix[i][j] != v0:
                same = False
                break
        if same:
            dropped.append(feature_names[j])
        else:
            keep_cols.append(j)

    new_names = [feature_names[j] for j in keep_cols]
    new_matrix = [[row[j] for j in keep_cols] for row in matrix]
    return new_names, new_matrix, dropped


def _train_test_split(n: int, test_ratio: float, seed: int) -> Tuple[List[int], List[int]]:
    idxs = list(range(n))
    rnd = random.Random(seed)
    rnd.shuffle(idxs)
    k = int(round(n * float(test_ratio)))
    k = max(0, min(n - 1, k)) if n > 1 else 0
    return idxs[k:], idxs[:k]


def _accuracy(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    if not y_true:
        return 0.0
    ok = 0
    for a, b in zip(y_true, y_pred):
        if a == b:
            ok += 1
    return ok / max(1, len(y_true))


def _macro_f1(y_true: Sequence[int], y_pred: Sequence[int], n_classes: int) -> float:
    if not y_true or n_classes <= 0:
        return 0.0
    f1s: List[float] = []
    for c in range(n_classes):
        tp = fp = fn = 0
        for yt, yp in zip(y_true, y_pred):
            if yp == c and yt == c:
                tp += 1
            elif yp == c and yt != c:
                fp += 1
            elif yp != c and yt == c:
                fn += 1
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1s.append(f1)
    return sum(f1s) / max(1, len(f1s))


# ============================================================
# PolicyTrainer
# ============================================================

class PolicyTrainer:
    """
    Trains a meta-policy classifier from gb_policy_training history.

    Goals:
      - Save artifacts deterministically and atomically (latest.json)
      - Work when inference is still bootstrap (train_enabled controls training)
      - Keep backward compatibility with older config knobs (gb_policy.*)
    """

    def __init__(self, store: GBPolicyStore, settings: Any = None) -> None:
        self.store = store
        self.settings = settings

        self._project_root = _find_project_root(Path(__file__))

        model_dir_str = (
            _to_str(_get_nested(settings, "gb_trading.policy.models_dir", None)).strip()
            or _to_str(_get_nested(settings, "gb_trading.policy_engine.models_dir", None)).strip()
            or _to_str(_get_nested(settings, "gb_policy.models_dir", None)).strip()
            or _to_str(_get_nested(settings, "gb_policy.model_dir", None)).strip()
            or os.environ.get("GB_POLICY_MODEL_DIR", "").strip()
            or "models/gb_policy"
        )
        self.model_dir, self._alt_model_dir = _resolve_dir(model_dir_str, project_root=self._project_root)

        self.latest_filename = (
            _to_str(_get_nested(settings, "gb_trading.policy.latest_filename", None)).strip()
            or _to_str(_get_nested(settings, "gb_policy.latest_filename", None)).strip()
            or "latest.json"
        )

        # ---------- enablement ----------
        gb_trading_present = _get_nested(settings, "gb_trading", None) is not None
        gb_trading_enabled = bool(_get_nested(settings, "gb_trading.enabled", False))

        tc_enabled = _get_nested(settings, "gb_trading.training_controller.enabled", None)
        tc_enabled = bool(tc_enabled) if tc_enabled is not None else True

        # NEW CONTRACT: training may run even when policy.mode == "bootstrap"
        # Controlled by gb_trading.policy.train_enabled (default True).
        policy_train_enabled = _get_nested(settings, "gb_trading.policy.train_enabled", None)
        if policy_train_enabled is None:
            # compatibility / fallbacks (optional)
            policy_train_enabled = _get_nested(settings, "gb_policy.train_enabled", None)
        policy_train_enabled = True if policy_train_enabled is None else bool(policy_train_enabled)

        # Backward-compatible knobs (older gb_policy.*)
        legacy_enabled = _get_nested(settings, "gb_policy.enabled", None)
        if legacy_enabled is None:
            legacy_enabled = _get_attr(settings, "enabled", None)

        # Primary contract:
        #   enabled = gb_trading.enabled AND training_controller.enabled AND policy.train_enabled
        # Importantly, NOT tied to policy.ml_enabled / policy.mode.
        if gb_trading_present:
            self.enabled = bool(gb_trading_enabled and tc_enabled and policy_train_enabled)
        else:
            self.enabled = bool(legacy_enabled) if legacy_enabled is not None else False

        # ---------- gating ----------
        # Min samples: allow both legacy and gb_trading override.
        self.min_samples = _to_int(
            _get_nested(settings, "gb_trading.training_controller.min_samples", None),
            _to_int(_get_nested(settings, "gb_policy.min_samples", None), 200),
        )

        # Min new samples since last training (we keep legacy key, but also support a clearer name)
        self.min_new_samples = _to_int(
            _get_nested(settings, "gb_trading.training_controller.min_new_samples", None),
            _to_int(_get_nested(settings, "gb_trading.training_controller.min_new_labeled", None), 50),
        )

        # Min interval between trainings
        min_interval_seconds = _get_nested(settings, "gb_trading.training_controller.min_train_interval_seconds", None)
        if min_interval_seconds is not None:
            self.min_interval_seconds = max(0, _to_int(min_interval_seconds, 0))
        else:
            self.min_interval_seconds = 60 * _to_int(
                _get_nested(settings, "gb_trading.training_controller.min_train_interval_minutes", None),
                60,
            )

        # Max training time (advisory)
        max_train_seconds = _get_nested(settings, "gb_trading.training_controller.max_train_seconds", None)
        if max_train_seconds is not None:
            self.max_train_seconds = max(1, _to_int(max_train_seconds, 1800))
        else:
            self.max_train_seconds = 60 * _to_int(
                _get_nested(settings, "gb_trading.training_controller.max_train_minutes", None),
                30,
            )

        # split/random
        self.test_ratio = float(_get_nested(settings, "gb_policy.test_ratio", None) or 0.2)
        self.random_seed = _to_int(_get_nested(settings, "gb_policy.random_seed", None), 42)

        # CatBoost knobs (optional)
        self.cb_iterations = _to_int(_get_nested(settings, "gb_policy.catboost.iterations", None), 400)
        self.cb_depth = _to_int(_get_nested(settings, "gb_policy.catboost.depth", None), 6)
        self.cb_lr = float(_get_nested(settings, "gb_policy.catboost.learning_rate", None) or 0.08)
        self.cb_l2 = float(_get_nested(settings, "gb_policy.catboost.l2_leaf_reg", None) or 3.0)
        self.cb_verbose = bool(_get_nested(settings, "gb_policy.catboost.verbose", None) or False)

        # Degradation/rollback knobs (best-effort; default does nothing)
        self.accept_min_improvement = float(
            _get_nested(settings, "gb_trading.training_controller.accept_min_utility_improvement", None) or 0.0
        )
        self.rollback_on_degradation = bool(
            _get_nested(settings, "gb_trading.training_controller.rollback_on_degradation", None) or False
        )

        self._ensure_artifacts()

        try:
            logger.info(
                "PolicyTrainer init: enabled=%s gb_trading_enabled=%s tc_enabled=%s policy_train_enabled=%s model_dir=%s",
                self.enabled,
                gb_trading_enabled,
                tc_enabled,
                policy_train_enabled,
                str(self.model_dir),
            )
        except Exception:
            pass

    # ----------------------------
    # Paths
    # ----------------------------

    def _ensure_artifacts(self) -> None:
        _ensure_dir(self.model_dir)
        if self._alt_model_dir is not None:
            try:
                _ensure_dir(self._alt_model_dir)
            except Exception:
                pass

    def _latest_path(self) -> Path:
        return self.model_dir / self.latest_filename

    def _alt_latest_path(self) -> Optional[Path]:
        if self._alt_model_dir is None:
            return None
        return self._alt_model_dir / self.latest_filename

    def _read_latest_meta(self) -> Dict[str, Any]:
        m = _safe_read_json(self._latest_path())
        if m is not None:
            return m
        alt = self._alt_latest_path()
        if alt is not None:
            return _safe_read_json(alt) or {}
        return {}

    def _write_latest_meta(self, latest: Dict[str, Any]) -> None:
        text = json.dumps(latest, ensure_ascii=False, indent=2)
        _atomic_write_text(self._latest_path(), text)
        alt = self._alt_latest_path()
        if alt is not None:
            try:
                _atomic_write_text(alt, text)
            except Exception:
                pass

    def _mirror_file(self, src: Path, dst_dir: Optional[Path]) -> None:
        if dst_dir is None:
            return
        try:
            _ensure_dir(dst_dir)
            shutil.copy2(str(src), str(dst_dir / src.name))
        except Exception:
            pass

    # ----------------------------
    # Gating
    # ----------------------------

    def _should_train(self, sample_count: int, latest_meta: Dict[str, Any], now_ts: int) -> Tuple[bool, str]:
        if not self.enabled:
            return False, "disabled"

        if sample_count < self.min_samples:
            return False, f"too_few_samples({sample_count}<{self.min_samples})"

        last_trained_ts = _to_int(latest_meta.get("trained_ts"), 0)
        if last_trained_ts > 0 and (now_ts - last_trained_ts) < self.min_interval_seconds:
            return False, f"min_interval_not_reached({now_ts - last_trained_ts}s<{self.min_interval_seconds}s)"

        prev_count = _to_int(latest_meta.get("sample_count"), 0)
        new_count = sample_count - prev_count
        if new_count < self.min_new_samples:
            return False, f"not_enough_new_samples(+{new_count}<{self.min_new_samples})"

        return True, "ok"

    # ----------------------------
    # Public entry point
    # ----------------------------

    def train_if_needed(self, force: bool = False) -> Dict[str, Any]:
        """
        Returns:
          - trained: bool
          - reason: str
          - sample_count, feature_count, metrics, paths (when trained)
        """
        t0 = time.time()
        now_ts = _now_ts()

        if not force and not self.enabled:
            return {"trained": False, "reason": "disabled"}

        # dataset
        try:
            ds = self.store.build_policy_dataset()
        except Exception as e:  # noqa: BLE001
            logger.exception("PolicyTrainer: build_policy_dataset failed: %s", e)
            return {"trained": False, "reason": f"dataset_build_error:{_to_str(e)}"}

        X, y_lbl, weights, meta = _normalize_dataset(ds)
        sample_count = len(y_lbl)

        latest_meta = self._read_latest_meta()
        if not force:
            ok, reason = self._should_train(sample_count, latest_meta, now_ts)
            if not ok:
                return {"trained": False, "reason": reason, "sample_count": sample_count}

        if sample_count <= 1:
            return {"trained": False, "reason": "not_enough_labeled_rows", "sample_count": sample_count}

        # encode labels
        actions = [a.name for a in PolicyAction]  # type: ignore[attr-defined]
        action_to_class = {name: i for i, name in enumerate(actions)}
        y = [action_to_class[lbl] for lbl in y_lbl if lbl in action_to_class]

        # align lengths (defensive)
        n = min(len(X), len(y), len(weights) if weights else len(y))
        X = X[:n]
        y = y[:n]
        weights = (weights[:n] if weights else [1.0] * n)
        sample_count = n

        feature_names, matrix = _build_feature_matrix(X)
        feature_names, matrix, dropped = _drop_constant_columns(feature_names, matrix)

        if not feature_names:
            return {
                "trained": False,
                "reason": "no_features_after_preprocess",
                "sample_count": sample_count,
                "dropped_constant_features": dropped,
            }

        train_idx, test_idx = _train_test_split(sample_count, self.test_ratio, self.random_seed)
        X_train = [matrix[i] for i in train_idx]
        y_train = [y[i] for i in train_idx]
        w_train = [weights[i] for i in train_idx]

        X_test = [matrix[i] for i in test_idx] if test_idx else []
        y_test = [y[i] for i in test_idx] if test_idx else []

        model, model_type, train_details = self._fit_model(
            X_train=X_train,
            y_train=y_train,
            sample_weight=w_train,
            X_test=X_test,
            y_test=y_test,
            max_seconds=int(self.max_train_seconds),
        )

        if model is None:
            latest = {
                "model_type": "none",
                "reason": train_details.get("reason") or "train_failed",
                "trained_ts": now_ts,
                "sample_count": sample_count,
                "feature_names": feature_names,
                "dropped_constant_features": dropped,
                "dataset_meta": meta,
                "train_details": train_details,
                "model_dir_resolved": str(self.model_dir),
                "project_root": str(self._project_root),
            }
            self._write_latest_meta(latest)
            return {"trained": False, "reason": latest["reason"], "sample_count": sample_count}

        # eval
        metrics: Dict[str, Any] = {}
        if X_test and y_test:
            try:
                y_pred = self._predict_labels(model, model_type, X_test)
                metrics["accuracy"] = _accuracy(y_test, y_pred)
                metrics["macro_f1"] = _macro_f1(y_test, y_pred, n_classes=len(actions))
            except Exception as e:  # noqa: BLE001
                metrics["eval_error"] = _to_str(e)

        # optional degradation guard (best-effort)
        if self.rollback_on_degradation and self.accept_min_improvement > 0.0:
            try:
                prev_mf1 = _to_float(_get_nested(latest_meta, "metrics.macro_f1", None), -1.0)
                new_mf1 = _to_float(metrics.get("macro_f1"), -1.0)
                if prev_mf1 >= 0.0 and new_mf1 >= 0.0:
                    if (new_mf1 - prev_mf1) < float(self.accept_min_improvement):
                        logger.warning(
                            "PolicyTrainer: degradation guard hit (macro_f1 %.4f -> %.4f, need +%.4f). Keeping previous latest.",
                            prev_mf1,
                            new_mf1,
                            float(self.accept_min_improvement),
                        )
                        return {
                            "trained": False,
                            "reason": "guard_no_improvement",
                            "sample_count": sample_count,
                            "metrics": metrics,
                        }
            except Exception:
                pass

        artifacts = self._save_artifacts(
            model=model,
            model_type=model_type,
            feature_names=feature_names,
            action_to_class=action_to_class,
            now_ts=now_ts,
            sample_count=sample_count,
            metrics=metrics,
            dropped_constant_features=dropped,
            meta=meta,
            train_details=train_details,
        )

        elapsed = time.time() - t0
        logger.info(
            "PolicyTrainer: trained policy model type=%s samples=%s feats=%s elapsed=%.2fs metrics=%s",
            model_type,
            sample_count,
            len(feature_names),
            elapsed,
            {k: metrics.get(k) for k in ("accuracy", "macro_f1") if k in metrics},
        )

        return {
            "trained": True,
            "reason": "ok",
            "sample_count": sample_count,
            "feature_count": len(feature_names),
            "metrics": metrics,
            "paths": artifacts,
            "dropped_constant_features": dropped,
        }

    # ----------------------------
    # Fit / predict
    # ----------------------------

    def _fit_model(
        self,
        *,
        X_train: List[List[float]],
        y_train: List[int],
        sample_weight: Optional[List[float]],
        X_test: List[List[float]],
        y_test: List[int],
        max_seconds: int,
    ) -> Tuple[Optional[Any], str, Dict[str, Any]]:
        details: Dict[str, Any] = {}
        _ = max_seconds  # advisory

        # 1) CatBoost (preferred)
        try:
            from catboost import CatBoostClassifier  # type: ignore

            params = {
                "loss_function": "MultiClass",
                "iterations": int(self.cb_iterations),
                "depth": int(self.cb_depth),
                "learning_rate": float(self.cb_lr),
                "l2_leaf_reg": float(self.cb_l2),
                "random_seed": int(self.random_seed),
                "verbose": bool(self.cb_verbose),
                "allow_writing_files": False,
            }

            m = CatBoostClassifier(**params)
            m.fit(
                X_train,
                y_train,
                sample_weight=sample_weight,
                eval_set=(X_test, y_test) if X_test and y_test else None,
            )
            details["catboost_params"] = params
            return m, "catboost", details
        except Exception as e:  # noqa: BLE001
            details["catboost_error"] = _to_str(e)

        # 2) sklearn fallback
        try:
            from sklearn.linear_model import LogisticRegression  # type: ignore

            m = LogisticRegression(max_iter=1000, multi_class="auto", n_jobs=1)
            m.fit(X_train, y_train, sample_weight=sample_weight)
            details["sklearn_model"] = "LogisticRegression"
            return m, "joblib", details
        except Exception as e:  # noqa: BLE001
            details["sklearn_error"] = _to_str(e)

        return None, "none", {"reason": "no_supported_ml_backend", **details}

    def _predict_labels(self, model: Any, model_type: str, X: List[List[float]]) -> List[int]:
        if model_type == "catboost":
            pred = model.predict(X)
            out: List[int] = []
            for v in pred:
                if isinstance(v, (list, tuple)) and v:
                    out.append(int(v[0]))
                else:
                    out.append(int(v))
            return out

        if hasattr(model, "predict"):
            pred = model.predict(X)
            return [int(v) for v in list(pred)]

        raise RuntimeError("Model does not support predict()")

    # ----------------------------
    # Save artifacts
    # ----------------------------

    def _save_artifacts(
        self,
        *,
        model: Any,
        model_type: str,
        feature_names: List[str],
        action_to_class: Dict[str, int],
        now_ts: int,
        sample_count: int,
        metrics: Dict[str, Any],
        dropped_constant_features: List[str],
        meta: Dict[str, Any],
        train_details: Dict[str, Any],
    ) -> Dict[str, str]:
        self._ensure_artifacts()

        stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime(now_ts))
        model_file = f"policy_model_{stamp}.cbm" if model_type == "catboost" else f"policy_model_{stamp}.joblib"
        model_path = self.model_dir / model_file

        # save model
        if model_type == "catboost":
            model.save_model(str(model_path))
        else:
            try:
                import joblib  # type: ignore

                joblib.dump(model, str(model_path))
            except Exception as e:  # noqa: BLE001
                latest_fail = {
                    "model_type": "none",
                    "reason": f"model_save_failed:{_to_str(e)}",
                    "trained_ts": now_ts,
                    "sample_count": sample_count,
                    "model_dir_resolved": str(self.model_dir),
                    "project_root": str(self._project_root),
                }
                self._write_latest_meta(latest_fail)
                raise

        # mirror model file if needed (compat)
        self._mirror_file(model_path, self._alt_model_dir)

        class_to_action = {str(v): k for k, v in action_to_class.items()}

        latest = {
            "model_type": "catboost" if model_type == "catboost" else "joblib",
            "model_path": model_file,  # relative to model_dir
            "trained_ts": now_ts,
            "sample_count": sample_count,
            "feature_names": feature_names,
            "class_to_action": class_to_action,
            "metrics": metrics,
            "dropped_constant_features": dropped_constant_features,
            "dataset_meta": meta,
            "train_details": train_details,
            "model_dir_resolved": str(self.model_dir),
            "alt_model_dir_resolved": str(self._alt_model_dir) if self._alt_model_dir is not None else None,
            "project_root": str(self._project_root),
        }
        self._write_latest_meta(latest)

        return {
            "model_dir": str(self.model_dir),
            "model_path": str(model_path),
            "latest_path": str(self._latest_path()),
            "alt_model_dir": str(self._alt_model_dir) if self._alt_model_dir is not None else "",
        }


def train_policy_if_needed(store: GBPolicyStore, settings: Any = None, *, force: bool = False) -> Dict[str, Any]:
    return PolicyTrainer(store=store, settings=settings).train_if_needed(force=force)


__all__ = ["PolicyTrainer", "train_policy_if_needed"]