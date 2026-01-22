# src/bot/gb/policy/policy_model.py
from __future__ import annotations

import json
import logging
import os
from dataclasses import is_dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from .types import PolicyAction, Ticket

logger = logging.getLogger("gb.policy.policy_model")


def _to_str(x: Any) -> str:
    try:
        return "" if x is None else str(x)
    except Exception:
        return ""


def _to_float(x: Any, default: float = 0.0) -> float:
    try:
        if x is None:
            return float(default)
        v = float(x)
        if v != v or v in (float("inf"), float("-inf")):
            return float(default)
        return v
    except Exception:
        return float(default)


def _to_int(x: Any, default: int = 0) -> int:
    try:
        if x is None:
            return int(default)
        return int(x)
    except Exception:
        return int(default)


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


def _as_dict(obj: Any) -> Dict[str, Any]:
    if obj is None:
        return {}
    if isinstance(obj, dict):
        return dict(obj)
    if is_dataclass(obj):
        try:
            return dict(obj.__dict__)
        except Exception:
            return {}
    try:
        return dict(obj.__dict__)
    except Exception:
        return {}


def _resolve_model_dir(settings: Any) -> Optional[Path]:
    """
    Best-effort: allow several common config styles:
      - settings.model_dir
      - settings.artifacts_dir
      - settings.gb_policy.model_dir
      - env GB_POLICY_MODEL_DIR
    """
    candidates = [
        _get_attr(settings, "model_dir", None),
        _get_attr(settings, "artifacts_dir", None),
        _get_nested(settings, "gb_policy.model_dir", None),
        _get_nested(settings, "gb_policy.artifacts_dir", None),
        os.environ.get("GB_POLICY_MODEL_DIR"),
    ]
    for c in candidates:
        s = _to_str(c).strip()
        if not s:
            continue
        p = Path(s).expanduser()
        return p
    return None


def _safe_read_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _softmax(xs: List[float]) -> List[float]:
    # stable softmax
    if not xs:
        return []
    m = max(xs)
    exps = []
    s = 0.0
    for v in xs:
        ev = (2.718281828459045 ** (v - m))
        exps.append(ev)
        s += ev
    if s <= 0:
        return [0.0 for _ in xs]
    return [v / s for v in exps]


class PolicyModel:
    """
    Wrapper for meta-policy model.

    Goals:
      - load_latest(): load a trained model artifact (optional)
      - predict_action_scores(): produce action->score mapping + explanations

    This module is intentionally defensive:
      - If no model is available, it falls back to a deterministic heuristic scorer.
      - It avoids hard dependency failures (CatBoost/joblib optional).
    """

    def __init__(self, model: Any = None, meta: Optional[Dict[str, Any]] = None, utility_regressor: Any = None) -> None:
        self._model = model
        self._utility_regressor = utility_regressor
        self._meta: Dict[str, Any] = meta or {}
        self._feature_names: Optional[List[str]] = None
        fn = self._meta.get("feature_names")
        if isinstance(fn, list) and all(isinstance(x, str) for x in fn):
            self._feature_names = list(fn)

        # mapping model-class -> PolicyAction name (e.g. {"0":"IGNORE","1":"OPEN",...})
        self._class_to_action: Dict[str, str] = {}
        c2a = self._meta.get("class_to_action")
        if isinstance(c2a, dict):
            self._class_to_action = {str(k): _to_str(v).upper() for k, v in c2a.items()}

    # ----------------------------
    # Loading
    # ----------------------------

    @classmethod
    def load_latest(cls, settings: Any = None) -> "PolicyModel":
        """
        Loads model metadata from {model_dir}/latest.json by default.

        Expected metadata example (flexible):
          {
            "model_type": "catboost" | "joblib" | "none",
            "model_path": "policy_model.cbm",
            "feature_names": ["f1","f2",...],
            "class_to_action": {"0":"IGNORE","1":"OPEN","2":"UPDATE","3":"FLIP","4":"CLOSE"},
            "trained_ts": 1730000000
          }
        """
        model_dir = _resolve_model_dir(settings)
        latest_name = _to_str(_get_attr(settings, "latest_filename", None)).strip() or "latest.json"
        latest_path = None

        if model_dir is not None:
            latest_path = model_dir / latest_name
        else:
            # allow direct latest path in settings
            lp = _get_attr(settings, "latest_path", None) or _get_nested(settings, "gb_policy.latest_path", None)
            if lp:
                latest_path = Path(_to_str(lp)).expanduser()

        if latest_path is None:
            logger.info("PolicyModel.load_latest: no model_dir/latest_path -> heuristic mode")
            return cls(model=None, meta={"model_type": "none", "reason": "no_model_dir"})

        meta = _safe_read_json(latest_path) or {}
        model_type = _to_str(meta.get("model_type")).lower() or "none"
        model_path_val = meta.get("model_path")
        model_path = None
        if model_path_val:
            # relative paths are resolved against model_dir or latest.json parent
            base = latest_path.parent
            mp = Path(_to_str(model_path_val)).expanduser()
            model_path = mp if mp.is_absolute() else (base / mp)

        if model_type == "none" or not model_path or not model_path.exists():
            reason = "missing_model_file" if model_path and not model_path.exists() else "model_type_none"
            logger.info("PolicyModel.load_latest: heuristic mode (%s), latest=%s", reason, str(latest_path))
            meta["model_type"] = "none"
            meta["reason"] = reason
            return cls(model=None, meta=meta)

        # Try CatBoost first (common for your project), then joblib, then raw JSON fallback.
        if model_type == "catboost":
            try:
                from catboost import CatBoostClassifier  # type: ignore

                m = CatBoostClassifier()
                m.load_model(str(model_path))
                logger.info("PolicyModel.load_latest: loaded CatBoost model %s", str(model_path))
                return cls(model=m, meta=meta)
            except Exception as e:  # noqa: BLE001
                logger.warning("PolicyModel.load_latest: CatBoost load failed path=%s err=%s", str(model_path), e)

        if model_type in ("joblib", "sklearn", "pickle"):
            try:
                import joblib  # type: ignore

                m = joblib.load(str(model_path))
                logger.info("PolicyModel.load_latest: loaded joblib model %s", str(model_path))
                return cls(model=m, meta=meta)
            except Exception as e:  # noqa: BLE001
                logger.warning("PolicyModel.load_latest: joblib load failed path=%s err=%s", str(model_path), e)

        # As a last resort, keep meta only
        logger.info("PolicyModel.load_latest: unsupported model_type=%s -> heuristic mode", model_type)
        meta["model_type"] = "none"
        meta["reason"] = f"unsupported_model_type:{model_type}"
        return cls(model=None, meta=meta)

    # ----------------------------
    # Prediction API
    # ----------------------------

    def predict_action_scores(
        self,
        features: Dict[str, Any],
        *,
        candidate: Optional[Union[Dict[str, Any], Any]] = None,
        ticket: Optional[Union[Ticket, Dict[str, Any], Any]] = None,
    ) -> Tuple[Dict[str, float], Dict[str, Any]]:
        """
        Returns:
          scores: dict { "OPEN": 0.12, "UPDATE": 0.05, ... } (higher is better)
          explain: dict with model info and key factors

        Notes:
          - Scores are not probabilities unless the underlying model returns proba.
          - Caller decides argmax / thresholds.
        """
        feats = dict(features or {})
        cand = _as_dict(candidate)
        tkt = _as_dict(ticket)

        if self._model is None:
            return self._heuristic_scores(feats, cand=cand, tkt=tkt)

        # vectorize
        x_vec, used_names = self._vectorize(feats)

        try:
            scores = self._model_scores(x_vec)
            # If we have a utility regressor, compute expected utility per action
            if getattr(self, '_utility_regressor', None) is not None:
                try:
                    scores = self._utility_scores(feats)
                except Exception as e:  # noqa: BLE001
                    logger.debug('utility_scores failed: %s', e)

            explain = {
                "mode": "model",
                "model_type": _to_str(self._meta.get("model_type") or "unknown"),
                "used_features": used_names[:50],  # cap
                "feature_count": len(used_names),
            }
            # add some context fields for debugging
            explain["ctx"] = {
                "symbol": _to_str(cand.get("symbol") or tkt.get("symbol")),
                "cand_side": _to_str(cand.get("side")),
                "ticket_side": _to_str(tkt.get("side")),
                "ticket_status": _to_str(tkt.get("status")),
            }
            return scores, explain
        except Exception as e:  # noqa: BLE001
            logger.warning("PolicyModel.predict_action_scores: model failed -> heuristic fallback err=%s", e)
            h_scores, h_explain = self._heuristic_scores(feats, cand=cand, tkt=tkt)
            h_explain["fallback_from_model_error"] = _to_str(e)
            return h_scores, h_explain

    # ----------------------------
    # Internal: model scoring
    # ----------------------------

    def _vectorize(self, feats: Dict[str, Any]) -> Tuple[List[float], List[str]]:
        names = self._feature_names or sorted(feats.keys())
        vec: List[float] = []
        used: List[str] = []
        for n in names:
            v = feats.get(n)
            vec.append(_to_float(v, 0.0))
            used.append(n)
        return vec, used

    def _model_scores(self, x_vec: List[float]) -> Dict[str, float]:
        """
        Attempts to produce action scores from the underlying model.

        Supports:
          - CatBoostClassifier.predict_proba
          - sklearn-like predict_proba
          - sklearn-like decision_function (converted via softmax)
        """
        # CatBoost/sklearn usually expect 2D
        X = [x_vec]

        # 1) predict_proba
        if hasattr(self._model, "predict_proba"):
            proba = self._model.predict_proba(X)  # type: ignore[misc]
            # proba can be list[list[float]] or numpy array
            row = list(proba[0])
            return self._map_class_scores(row)

        # 2) decision_function
        if hasattr(self._model, "decision_function"):
            df = self._model.decision_function(X)  # type: ignore[misc]
            row = list(df[0]) if isinstance(df[0], (list, tuple)) else [float(df[0])]
            probs = _softmax([float(v) for v in row])
            return self._map_class_scores(probs)

        # 3) predict (single label) -> one-hot
        if hasattr(self._model, "predict"):
            pred = self._model.predict(X)  # type: ignore[misc]
            label = pred[0]
            # best-effort index
            try:
                idx = int(label)
                # assume N classes known from mapping; one-hot
                n = max([int(k) for k in self._class_to_action.keys()] + [idx]) + 1 if self._class_to_action else (idx + 1)
                row = [0.0] * n
                if 0 <= idx < n:
                    row[idx] = 1.0
                return self._map_class_scores(row)
            except Exception:
                # map string label directly
                act = _to_str(label).upper()
                out = {a.name: 0.0 for a in PolicyAction}  # type: ignore[attr-defined]
                if act in out:
                    out[act] = 1.0
                return out

        # no known interface
        raise RuntimeError("Unsupported model interface (no predict_proba/decision_function/predict)")

    def _map_class_scores(self, class_scores: List[float]) -> Dict[str, float]:
        """
        Convert class-indexed scores into action-name scores using class_to_action mapping.
        If mapping missing, assume class order == PolicyAction order.
        """
        out = {a.name: 0.0 for a in PolicyAction}  # type: ignore[attr-defined]

        if self._class_to_action:
            for i, sc in enumerate(class_scores):
                act = self._class_to_action.get(str(i))
                if act and act in out:
                    out[act] = float(sc)
            return out

        # fallback: map by enum order
        actions = list(PolicyAction)  # type: ignore[arg-type]
        for i, sc in enumerate(class_scores):
            if i >= len(actions):
                break
            out[actions[i].name] = float(sc)
        return out

    # ----------------------------
    # Heuristic fallback
    # ----------------------------

    def _heuristic_scores(
        self,
        feats: Dict[str, Any],
        *,
        cand: Dict[str, Any],
        tkt: Dict[str, Any],
    ) -> Tuple[Dict[str, float], Dict[str, Any]]:
        """
        Conservative bootstrap logic.

        Intention:
          - When no ticket: OPEN competes with IGNORE based on edge/score/confidence.
          - When ticket exists: UPDATE only if improvement; FLIP only if strong opposite advantage.
          - CLOSE is never recommended here (closure handled by TicketEngine via TTL/TP/SL).
        """
        edge = _to_float(cand.get("edge"), _to_float(feats.get("edge"), 0.0))
        score = _to_float(cand.get("score"), _to_float(feats.get("score"), 0.0))
        conf = _to_float(cand.get("confidence"), _to_float(feats.get("confidence"), 0.0))

        base = 0.55 * edge + 0.35 * score + 0.10 * conf

        has_ticket = bool(_to_str(tkt.get("ticket_id"))) and (_to_str(tkt.get("status")).upper() in ("ACTIVE", "OPEN", ""))

        cand_side = _to_str(cand.get("side")).upper()
        t_side = _to_str(tkt.get("side")).upper()

        prev_edge = _to_float(_get_nested(tkt, "meta.edge", None), _to_float(tkt.get("edge"), 0.0))
        prev_score = _to_float(_get_nested(tkt, "meta.score", None), _to_float(tkt.get("score"), 0.0))

        scores = {a.name: 0.0 for a in PolicyAction}  # type: ignore[attr-defined]

        if not has_ticket:
            scores["OPEN"] = base
            scores["IGNORE"] = 0.0
            scores["UPDATE"] = -1.0
            scores["FLIP"] = -1.0
            scores["CLOSE"] = -2.0
            explain = {
                "mode": "heuristic",
                "reason": "no_model_no_ticket",
                "base": base,
                "edge": edge,
                "score": score,
                "confidence": conf,
            }
            return scores, explain

        # ticket exists
        # same side -> update if improvement
        if cand_side and t_side and cand_side == t_side:
            edge_delta = edge - prev_edge
            score_delta = score - prev_score
            upd = max(edge_delta, 0.0) * 1.0 + max(score_delta, 0.0) * 0.7
            scores["UPDATE"] = upd
            scores["IGNORE"] = 0.0
            scores["OPEN"] = -1.0
            scores["FLIP"] = -1.0
            scores["CLOSE"] = -2.0
            explain = {
                "mode": "heuristic",
                "reason": "ticket_same_side",
                "edge": edge,
                "score": score,
                "confidence": conf,
                "prev_edge": prev_edge,
                "prev_score": prev_score,
                "edge_delta": edge_delta,
                "score_delta": score_delta,
                "update_score": upd,
            }
            return scores, explain

        # opposite side -> flip only if strong advantage
        edge_adv = edge - prev_edge
        score_adv = score - prev_score
        flip = max(edge_adv, 0.0) * 1.2 + max(score_adv, 0.0) * 0.5
        scores["FLIP"] = flip
        scores["IGNORE"] = 0.0
        scores["UPDATE"] = -1.0
        scores["OPEN"] = -1.0
        scores["CLOSE"] = -2.0
        explain = {
            "mode": "heuristic",
            "reason": "ticket_opposite_side",
            "edge": edge,
            "score": score,
            "confidence": conf,
            "prev_edge": prev_edge,
            "prev_score": prev_score,
            "edge_adv": edge_adv,
            "score_adv": score_adv,
            "flip_score": flip,
        }
        return scores, explain
