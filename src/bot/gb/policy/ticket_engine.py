# src/bot/gb/policy/ticket_engine.py
from __future__ import annotations

import logging
import time
import uuid
import zlib
from dataclasses import fields, is_dataclass
from typing import Any, Dict, List, Optional, Tuple

from .store import GBPolicyStore
from .types import PolicyAction, PolicyDecision, Ticket


def _now_ts() -> float:
    return float(time.time())


def _uuid() -> str:
    return uuid.uuid4().hex


def _to_str(x: Any) -> str:
    try:
        return "" if x is None else str(x)
    except Exception:
        return ""


def _to_int(x: Any, default: int = 0) -> int:
    try:
        if x is None:
            return int(default)
        return int(x)
    except Exception:
        return int(default)


def _to_float(x: Any, default: Any = 0.0) -> Any:
    """
    Defensive float cast. Supports default=None when caller wants Optional[float].
    """
    try:
        if x is None:
            return default
        v = float(x)
        if v != v or v in (float("inf"), float("-inf")):
            return default
        return v
    except Exception:
        return default


def _get_attr(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        v = obj.get(name, default)
        return v if v is not None else default
    return getattr(obj, name, default)


def _get_nested(obj: Any, path: str, default: Any = None) -> Any:
    cur = obj
    for part in str(path).split("."):
        cur = _get_attr(cur, part, None)
        if cur is None:
            return default
    return cur


def _stable_hash32(s: Optional[str]) -> int:
    if not s:
        return 0
    try:
        return int(zlib.crc32(str(s).encode("utf-8")) & 0xFFFFFFFF)
    except Exception:
        return 0


def _side_code(side: Any) -> int:
    s = _to_str(side).strip().upper()
    if s == "LONG":
        return 1
    if s == "SHORT":
        return -1
    return 0


def _action_code(action: Any) -> int:
    a = _to_str(action).strip().upper()
    return {"OPEN": 1, "UPDATE": 2, "FLIP": 3, "CLOSE": 4}.get(a, 0)


def _enum_action(name: str) -> PolicyAction:
    s = _to_str(name).strip().upper()
    for a in PolicyAction:  # type: ignore[assignment]
        try:
            if _to_str(getattr(a, "name", "")) == s:
                return a
            if _to_str(getattr(a, "value", "")) == s:
                return a
        except Exception:
            continue
    try:
        return PolicyAction.IGNORE  # type: ignore[attr-defined]
    except Exception:
        return list(PolicyAction)[0]  # type: ignore[index]


def _make_decision(**kwargs: Any) -> PolicyDecision:
    """
    Instantiate PolicyDecision defensively + add router-compat attributes:
      - send / should_send
      - ticket_id / old_ticket_id / candidate_id / symbol
      - text / message_text / message
      - details
    """
    cls = PolicyDecision

    # 1) try dataclass ctor with filtered kwargs
    obj: Any = None
    try:
        if is_dataclass(cls):
            allowed = {f.name for f in fields(cls)}
            filtered = {k: v for k, v in kwargs.items() if k in allowed}
            obj = cls(**filtered)  # type: ignore[misc]
    except Exception:
        obj = None

    # 2) fallback: direct kwargs ctor
    if obj is None:
        try:
            obj = cls(**kwargs)  # type: ignore[misc]
        except Exception:
            obj = cls()  # type: ignore[call-arg]

    # 3) attach compat attrs for GBRouter
    send_flag = kwargs.get("send", None)
    if send_flag is None:
        send_flag = kwargs.get("should_send", None)
    if send_flag is None:
        send_flag = kwargs.get("publish", None)
    send_flag = bool(send_flag) if send_flag is not None else False

    ticket_id = kwargs.get("ticket_id", None)
    old_ticket_id = kwargs.get("old_ticket_id", None)
    candidate_id = kwargs.get("candidate_id", None)
    symbol = kwargs.get("symbol", None)
    details = kwargs.get("details", None)

    text = kwargs.get("text", None)
    if text is None:
        text = kwargs.get("message_text", None)
    if text is None:
        text = kwargs.get("message", None)
    if text is None:
        text = kwargs.get("msg", None)

    for k, v in (
        ("send", send_flag),
        ("should_send", send_flag),
        ("publish", send_flag),
        ("ticket_id", ticket_id),
        ("old_ticket_id", old_ticket_id),
        ("candidate_id", candidate_id),
        ("symbol", symbol),
        ("details", details),
        ("text", text),
        ("message_text", text),
        ("message", text),
        ("msg", text),
    ):
        if v is None:
            continue
        try:
            setattr(obj, k, v)
        except Exception:
            pass

    return obj


def _ticket_meta(ticket: Any) -> Dict[str, Any]:
    m = _get_attr(ticket, "meta_json", None)
    if isinstance(m, dict):
        return dict(m)
    m2 = _get_attr(ticket, "meta", None)
    if isinstance(m2, dict):
        return dict(m2)
    return {}


def _price_from_payload(payload: Any) -> Optional[float]:
    if payload is None:
        return None

    if isinstance(payload, (int, float)):
        v = _to_float(payload, None)
        return v if isinstance(v, float) and v > 0 else None

    keys = (
        "mark_price",
        "last_price",
        "price",
        "mid_price",
        "mid",
        "best_bid",
        "best_ask",
        "close",
    )
    for k in keys:
        v = _get_attr(payload, k, None)
        if v is None:
            continue
        f = _to_float(v, None)
        if isinstance(f, float) and f > 0:
            return f

    snap = _get_attr(payload, "snapshot", None)
    if snap is not None:
        return _price_from_payload(snap)

    return None


def _pnl_pct(entry: Optional[float], current: Optional[float], side: str) -> Optional[float]:
    if entry is None or current is None or entry <= 0:
        return None
    s = _to_str(side).upper()
    raw = (current - entry) / entry * 100.0
    return raw if s == "LONG" else -raw


def _fmt_pct(x: Optional[float], nd: int = 2) -> str:
    if x is None:
        return "na"
    try:
        return f"{float(x):.{int(max(0, nd))}f}%"
    except Exception:
        return "na"


def _fmt_price(x: Optional[float]) -> str:
    if x is None:
        return "na"
    try:
        if x >= 1:
            return f"{x:.6f}".rstrip("0").rstrip(".")
        return f"{x:.8f}".rstrip("0").rstrip(".")
    except Exception:
        return "na"


def _extract_numeric_features(d: Any) -> Dict[str, float]:
    """
    Strictly keep only scalar numeric values (int/float/str-number). Drop dict/list/str labels.
    This is important because PolicyTrainer builds a numeric matrix from features_json.
    """
    out: Dict[str, float] = {}
    if not isinstance(d, dict):
        return out
    for k, v in d.items():
        kk = _to_str(k)
        if not kk:
            continue
        if v is None:
            continue
        if isinstance(v, bool):
            continue
        if isinstance(v, (int, float)):
            out[kk] = float(_to_float(v, 0.0))
            continue
        # numeric strings are allowed
        if isinstance(v, str):
            fv = _to_float(v, None)
            if isinstance(fv, float):
                out[kk] = float(fv)
            continue
        # drop complex objects
    return out


class TicketEngine:
    """
    Bootstrap ticket state machine for "trading ideas" channel.

    IMPORTANT UNITS (after this patch):
      - score: 0..100  (by default score = p_win_cond * 100)
      - confidence: 0..100 (by default confidence = p_touch * 100)
      - edge: percent points (by default edge = expected_edge_pct)
    """

    def __init__(self, store: GBPolicyStore, *, policy_settings: Any = None) -> None:
        self._store = store
        self._cfg = policy_settings
        self._log = logging.getLogger("gb.policy.ticket_engine")

        # thresholds in same units as above
        self._min_edge_to_open = _to_float(_get_nested(self._cfg, "min_edge_to_open", None), 0.0)
        self._min_score_to_open = _to_float(_get_nested(self._cfg, "min_score_to_open", None), 0.0)
        self._min_conf_to_open = _to_float(_get_nested(self._cfg, "min_confidence_to_open", None), 0.0)

        self._update_min_edge_delta = _to_float(_get_nested(self._cfg, "update_min_edge_delta", None), 0.01)
        self._update_min_score_delta = _to_float(_get_nested(self._cfg, "update_min_score_delta", None), 0.01)
        self._update_min_interval_s = _to_float(_get_nested(self._cfg, "min_update_interval_seconds", None), 60.0)
        self._big_update_edge_delta = _to_float(_get_nested(self._cfg, "big_update_edge_delta", None), 0.05)

        self._flip_min_edge_adv = _to_float(_get_nested(self._cfg, "flip_min_edge_advantage", None), 0.03)
        self._flip_min_conf = _to_float(_get_nested(self._cfg, "min_confidence_to_flip", None), 0.0)

        self._close_on_ttl = bool(_get_nested(self._cfg, "close_on_ttl", True))
        self._close_on_tp_sl = bool(_get_nested(self._cfg, "close_on_tp_sl", True))

        # Utility modifiers (read from injected _parent_utility or defaults)
        utility_cfg = _get_nested(self._cfg, "_parent_utility", None)
        if utility_cfg is None:
            utility_cfg = {}

        self._ttl_close_penalty_multiplier = float(_to_float(_get_nested(utility_cfg, "ttl_close_penalty_multiplier", None), 0.3))
        self._tp_hit_bonus_multiplier = float(_to_float(_get_nested(utility_cfg, "tp_hit_bonus_multiplier", None), 1.5))
        self._sl_hit_penalty_multiplier = float(_to_float(_get_nested(utility_cfg, "sl_hit_penalty_multiplier", None), 0.7))

        # Minimum TP for opening (avoid noise)
        self._min_tp_pct = float(_to_float(_get_nested(self._cfg, "min_tp_pct", None), 5.0))

        self._log.info("TicketEngine utility modifiers: ttl_penalty=%.2f tp_bonus=%.2f sl_penalty=%.2f min_tp_pct=%.2f",
                       self._ttl_close_penalty_multiplier, self._tp_hit_bonus_multiplier, self._sl_hit_penalty_multiplier, self._min_tp_pct)

        # PolicyModel (optional ML scoring)
        self._ml_enabled = bool(_get_nested(self._cfg, "ml_enabled", True))
        self._ml_reload_sec = float(_to_float(_get_nested(self._cfg, "ml_reload_seconds", None), 60.0))
        self._last_ml_reload_mono = 0.0
        self._ml_model = None

    # ------------------------------------------------------------
    # Public API

    def _maybe_reload_ml_model(self) -> None:
        if not getattr(self, "_ml_enabled", True):
            return
        now_m = time.monotonic()
        if (now_m - float(getattr(self, "_last_ml_reload_mono", 0.0))) < float(getattr(self, "_ml_reload_sec", 60.0)):
            return
        self._last_ml_reload_mono = now_m
        try:
            from .policy_model import PolicyModel  # local import
            self._ml_model = PolicyModel.load_latest(self._cfg)
        except Exception as e:  # noqa: BLE001
            self._log.debug("PolicyModel reload failed: %s", e)
            self._ml_model = None

    def _policy_features(self, cand: Dict[str, Any], ticket: Any = None, episode_payload: Dict[str, Any] = None) -> Dict[str, Any]:
        feats: Dict[str, Any] = {}
        # Candidate
        feats["edge"] = _to_float(cand.get("edge"), 0.0)
        feats["score"] = _to_float(cand.get("score"), 0.0)
        feats["confidence"] = _to_float(cand.get("confidence"), 0.0)
        feats["tp_pct"] = _to_float(cand.get("tp_pct"), 0.0)
        feats["sl_pct"] = _to_float(cand.get("sl_pct"), 0.0)
        feats["horizon_minutes"] = _to_float(cand.get("horizon_minutes"), 0.0)
        feats["side_long"] = 1.0 if _to_str(cand.get("side")).upper() == "LONG" else 0.0
        # Ticket context
        if ticket is not None:
            t_side = _to_str(_get_attr(ticket, "side", "")).upper()
            feats["has_ticket"] = 1.0
            feats["ticket_side_long"] = 1.0 if t_side == "LONG" else 0.0
            feats["same_side"] = 1.0 if (t_side and t_side == _to_str(cand.get("side")).upper()) else 0.0
            feats["ticket_edge"] = _to_float(_get_attr(ticket, "edge", None), _to_float(_get_attr(ticket, "meta", {}).get("edge") if isinstance(_get_attr(ticket, "meta", {}), dict) else None, 0.0))
            feats["ticket_score"] = _to_float(_get_attr(ticket, "score", None), _to_float(_get_attr(ticket, "meta", {}).get("score") if isinstance(_get_attr(ticket, "meta", {}), dict) else None, 0.0))
        else:
            feats["has_ticket"] = 0.0
            feats["ticket_side_long"] = 0.0
            feats["same_side"] = 0.0
            feats["ticket_edge"] = 0.0
            feats["ticket_score"] = 0.0
        # Some live metrics if available
        if episode_payload:
            feats["price"] = _to_float(episode_payload.get("price"), 0.0)
            feats["spread_bps"] = _to_float(episode_payload.get("spread_bps"), 0.0)
        return feats
    # ------------------------------------------------------------

    def evaluate(
        self,
        recommendation: Any,
        *,
        episode_key: Optional[str] = None,
        episode_payload: Optional[Dict[str, Any]] = None,
    ) -> PolicyDecision:
        cand = self._candidate_from_reco(recommendation, episode_key=episode_key, episode_payload=episode_payload)
        if cand is None:
            return _make_decision(action=_enum_action("IGNORE"), send=False, reason="no_candidate", details="cand=None")

        symbol = _to_str(cand.get("symbol")).upper()
        if not symbol:
            return _make_decision(action=_enum_action("IGNORE"), send=False, reason="empty_symbol", details="symbol empty")

        # 1) Always persist shadow candidate (best-effort)
        candidate_id = _to_str(cand.get("candidate_id")) or _uuid()
        cand["candidate_id"] = candidate_id
        try:
            self._store.insert_candidate(cand)
        except Exception as e:  # noqa: BLE001
            self._log.warning("insert_candidate failed symbol=%s err=%s", symbol, e)

        # 2) Load active ticket (if any)
        ticket = self._store.get_active_ticket(symbol)
        now = _now_ts()

        # Optional ML policy scoring (falls back to heuristic inside PolicyModel)
        self._maybe_reload_ml_model()
        policy_scores = None
        policy_explain = None
        if getattr(self, "_ml_model", None) is not None:
            try:
                feats = self._policy_features(cand, ticket=ticket, episode_payload=episode_payload or {})
                policy_scores, policy_explain = self._ml_model.predict_action_scores(feats, candidate=cand, ticket=ticket)
            except Exception as e:  # noqa: BLE001
                self._log.debug("PolicyModel scoring failed: %s", e)
                policy_scores = None
                policy_explain = {"error": _to_str(e)}

        # 3) If ticket exists -> check close conditions first (TP/SL/TTL)
        if ticket is not None:
            close_dec = self._maybe_close_ticket(ticket, episode_payload=episode_payload, now_ts=now)
            if close_dec is not None:
                return close_dec

        # 4) No ticket -> maybe OPEN
        if ticket is None:
            if policy_scores is not None:
                best_act = max(policy_scores.items(), key=lambda kv: kv[1])[0]
                if best_act != 'OPEN':
                    return _make_decision(action=_enum_action('IGNORE'), send=False, reason='policy_model_veto_open', symbol=symbol, candidate_id=candidate_id, details=_to_str(policy_explain))
            if not self._should_open(cand):
                return _make_decision(
                    action=_enum_action("IGNORE"),
                    send=False,
                    reason="below_open_threshold",
                    symbol=symbol,
                    candidate_id=candidate_id,
                    details=f"edge={_to_float(cand.get('edge'),0.0):.2f} score={_to_float(cand.get('score'),0.0):.2f} conf={_to_float(cand.get('confidence'),0.0):.2f}",
                )

            new_ticket_id = self._open_ticket_from_candidate(cand, now_ts=now)
            msg = self._format_open_message(cand, ticket_id=new_ticket_id)
            return _make_decision(
                action=_enum_action("OPEN"),
                send=True,
                publish=True,
                reason="open",
                symbol=symbol,
                ticket_id=new_ticket_id,
                candidate_id=candidate_id,
                text=msg,
                message_text=msg,
                message=msg,
            )

        # 5) Ticket exists -> same side => UPDATE? opposite side => FLIP?
        if policy_scores is not None:
            best_act = max(policy_scores.items(), key=lambda kv: kv[1])[0]
            if best_act == 'IGNORE':
                return _make_decision(action=_enum_action('IGNORE'), send=False, reason='policy_model_ignore', symbol=symbol, candidate_id=candidate_id, ticket_id=_to_str(_get_attr(ticket,'ticket_id','')), details=_to_str(policy_explain))
        t_side = _to_str(_get_attr(ticket, "side", "")).upper() or "LONG"
        c_side = _to_str(cand.get("side")).upper() or "LONG"

        if c_side == t_side:
            upd = self._maybe_update_ticket(ticket, cand, now_ts=now)
            if upd is not None:
                return upd
            return _make_decision(
                action=_enum_action("IGNORE"),
                send=False,
                reason="no_material_improvement",
                symbol=symbol,
                ticket_id=_to_str(_get_attr(ticket, "ticket_id", None)) or None,
                candidate_id=candidate_id,
            )

        flip = self._maybe_flip_ticket(ticket, cand, now_ts=now)
        if flip is not None:
            return flip

        return _make_decision(
            action=_enum_action("IGNORE"),
            send=False,
            reason="flip_not_justified",
            symbol=symbol,
            ticket_id=_to_str(_get_attr(ticket, "ticket_id", None)) or None,
            candidate_id=candidate_id,
        )

    # ------------------------------------------------------------
    # Candidate mapping
    # ------------------------------------------------------------

    def _candidate_from_reco(
        self,
        reco: Any,
        *,
        episode_key: Optional[str],
        episode_payload: Optional[Dict[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        if reco is None:
            return None

        symbol = _to_str(_get_attr(reco, "symbol", None)).upper()
        side = _to_str(_get_attr(reco, "side", None) or _get_attr(reco, "direction", None)).upper() or "LONG"
        horizon_minutes = _to_int(_get_attr(reco, "horizon_minutes", None) or _get_attr(reco, "horizon", None), 0)

        tp_pct = _to_float(_get_attr(reco, "tp_pct", None) or _get_attr(reco, "take_profit_pct", None), 0.0)
        sl_pct = _to_float(_get_attr(reco, "sl_pct", None) or _get_attr(reco, "stop_loss_pct", None), 0.0)

        # scenario (best-effort)
        scenario = (
            _to_str(_get_attr(reco, "scenario", None))
            or _to_str(_get_attr(reco, "scenario_name", None))
            or _to_str(_get_attr(reco, "best_scenario", None))
        ).strip() or None
        if scenario is None and isinstance(episode_payload, dict):
            scenario = _to_str(episode_payload.get("scenario") or episode_payload.get("scenario_name") or "").strip() or None

        # edge: percent points
        edge = _to_float(_get_attr(reco, "edge", None), None)
        if edge is None:
            edge = _to_float(_get_attr(reco, "expected_edge_pct", None), None)
        if edge is None:
            edge = _to_float(_get_attr(reco, "expected_edge", None), None)
        if edge is None:
            edge = 0.0

        # score: 0..100
        score = _to_float(_get_attr(reco, "score", None), None)
        if score is None:
            p_win_cond = _to_float(_get_attr(reco, "p_win_cond", None), None)
            score = (float(p_win_cond) * 100.0) if isinstance(p_win_cond, float) else 0.0

        # confidence: 0..100
        confidence = _to_float(_get_attr(reco, "confidence", None), None)
        if confidence is None:
            p_touch = _to_float(_get_attr(reco, "p_touch", None), None)
            confidence = (float(p_touch) * 100.0) if isinstance(p_touch, float) else 0.0

        # price reference
        ref_price = _get_attr(reco, "ref_price", None)
        if ref_price is None:
            ref_price = _get_attr(reco, "entry_price", None) or _get_attr(reco, "price", None)
        if ref_price is None:
            ref_price = _price_from_payload(episode_payload)
        ref_price_f = _to_float(ref_price, None)

        model_name = _to_str(_get_attr(reco, "model_name", None)) or None
        model_version = _to_str(_get_attr(reco, "model_version", None)) or None
        features_version = _to_str(_get_attr(reco, "features_version", None)) or None

        # raw probabilities (best-effort)
        p_win = _to_float(_get_attr(reco, "p_win", None), None)
        p_win_cond = _to_float(_get_attr(reco, "p_win_cond", None), None)
        p_touch = _to_float(_get_attr(reco, "p_touch", None), None)

        meta = _get_attr(reco, "meta", None) or _get_attr(reco, "meta_json", None)
        if not isinstance(meta, dict):
            meta = {}

        meta.setdefault("mapped_score", score)
        meta.setdefault("mapped_edge", edge)
        meta.setdefault("mapped_confidence", confidence)
        meta.setdefault("p_win", p_win)
        meta.setdefault("p_win_cond", p_win_cond)
        meta.setdefault("p_touch", p_touch)
        meta.setdefault("expected_edge_pct", float(edge) if isinstance(edge, (int, float)) else 0.0)
        if scenario is not None:
            meta.setdefault("scenario", scenario)

        meta.setdefault(
            "map_sources",
            {
                "edge": "edge|expected_edge_pct|expected_edge",
                "score": "score|p_win_cond*100",
                "confidence": "confidence|p_touch*100",
            },
        )

        return {
            "candidate_id": _uuid(),
            "symbol": symbol,
            "side": side,
            "scenario": scenario,
            "horizon_minutes": horizon_minutes,
            "tp_pct": float(tp_pct) if isinstance(tp_pct, (int, float)) else 0.0,
            "sl_pct": float(sl_pct) if isinstance(sl_pct, (int, float)) else 0.0,
            "score": float(score) if isinstance(score, (int, float)) else 0.0,
            "edge": float(edge) if isinstance(edge, (int, float)) else 0.0,
            "confidence": float(confidence) if isinstance(confidence, (int, float)) else 0.0,
            "ref_price": float(ref_price_f) if isinstance(ref_price_f, float) else None,
            "episode_key": _to_str(episode_key) or None,
            "model_name": model_name,
            "model_version": model_version,
            "features_version": features_version,
            "created_ts": _now_ts(),
            "meta": meta,
        }

    # ------------------------------------------------------------
    # Policy checks
    # ------------------------------------------------------------

    def _should_open(self, cand: Dict[str, Any]) -> bool:
        edge = float(_to_float(cand.get("edge"), 0.0))
        score = float(_to_float(cand.get("score"), 0.0))
        conf = float(_to_float(cand.get("confidence"), 0.0))

        if conf < float(self._min_conf_to_open):
            return False
        if edge < float(self._min_edge_to_open) and score < float(self._min_score_to_open):
            return False

        h = _to_int(cand.get("horizon_minutes"), 0)
        tp = float(_to_float(cand.get("tp_pct"), 0.0))
        sl = float(_to_float(cand.get("sl_pct"), 0.0))
        if h <= 0 or tp <= 0 or sl <= 0:
            return False

        min_tp = float(getattr(self, "_min_tp_pct", 5.0))
        if tp < min_tp:
            self._log.debug("REJECT_OPEN: tp_pct=%.2f < min_tp_pct=%.2f - potential noise, not MM manipulation", tp, min_tp)
            return False

        return True

    def _ticket_prev_scores(self, ticket: Any) -> Tuple[float, float, float]:
        meta = _ticket_meta(ticket)
        prev_edge = float(_to_float(meta.get("edge"), 0.0))
        prev_score = float(_to_float(meta.get("score"), 0.0))
        prev_conf = float(_to_float(meta.get("confidence"), 0.0))
        return prev_edge, prev_score, prev_conf

    # ------------------------------------------------------------
    # Core transitions
    # ------------------------------------------------------------

    def _maybe_update_ticket(self, ticket: Ticket, cand: Dict[str, Any], *, now_ts: float) -> Optional[PolicyDecision]:
        ticket_id = _to_str(_get_attr(ticket, "ticket_id", None)) or ""
        symbol = _to_str(_get_attr(ticket, "symbol", None)).upper()

        prev_edge, prev_score, _prev_conf = self._ticket_prev_scores(ticket)

        c_edge = float(_to_float(cand.get("edge"), 0.0))
        c_score = float(_to_float(cand.get("score"), 0.0))
        c_conf = float(_to_float(cand.get("confidence"), 0.0))

        edge_delta = c_edge - prev_edge
        score_delta = c_score - prev_score

        last_upd = float(_to_float(_get_attr(ticket, "updated_ts", None), 0.0))
        too_soon = (now_ts - last_upd) < float(max(0.0, float(self._update_min_interval_s)))

        material = (edge_delta >= float(self._update_min_edge_delta)) or (score_delta >= float(self._update_min_score_delta))
        huge = edge_delta >= float(self._big_update_edge_delta)

        t_expires = float(_to_float(_get_attr(ticket, "expires_ts", None), 0.0))
        c_h = _to_int(cand.get("horizon_minutes"), 0)
        c_expires = now_ts + float(max(0, c_h)) * 60.0
        ttl_extend = c_expires > (t_expires + 60.0)

        if not material and not ttl_extend:
            return None
        if too_soon and not huge:
            return None

        # keep extended context in meta (no schema changes; JSON)
        scenario = _to_str(cand.get("scenario") or _get_nested(cand.get("meta"), "scenario", "")).strip() or None
        model_name = _to_str(cand.get("model_name")).strip() or None
        model_version = _to_str(cand.get("model_version")).strip() or None
        features_version = _to_str(cand.get("features_version")).strip() or None
        episode_key = _to_str(cand.get("episode_key")).strip() or None

        cm = cand.get("meta")
        if not isinstance(cm, dict):
            cm = {}
        p_win = _to_float(cm.get("p_win"), None)
        p_win_cond = _to_float(cm.get("p_win_cond"), None)
        p_touch = _to_float(cm.get("p_touch"), None)
        expected_edge_pct = _to_float(cm.get("expected_edge_pct"), None)
        if expected_edge_pct is None:
            expected_edge_pct = c_edge

        prev_meta = _ticket_meta(ticket)

        updated_ticket = {
            "ticket_id": ticket_id,
            "symbol": symbol,
            "side": _to_str(_get_attr(ticket, "side", "LONG")).upper() or "LONG",
            "status": "ACTIVE",
            "opened_ts": float(_to_float(_get_attr(ticket, "opened_ts", None), now_ts)),
            "updated_ts": now_ts,
            "horizon_minutes": c_h if c_h > 0 else _to_int(_get_attr(ticket, "horizon_minutes", None), 0),
            "expires_ts": c_expires if c_h > 0 else t_expires,
            "tp_pct": float(_to_float(cand.get("tp_pct"), _get_attr(ticket, "tp_pct", 0.0))),
            "sl_pct": float(_to_float(cand.get("sl_pct"), _get_attr(ticket, "sl_pct", 0.0))),
            "ref_price": _to_float(_get_attr(ticket, "ref_price", None), None) or _to_float(cand.get("ref_price"), None),
            "opened_by_candidate_id": _to_str(_get_attr(ticket, "opened_by_candidate_id", None)) or _to_str(cand.get("candidate_id")) or None,
            "last_candidate_id": _to_str(cand.get("candidate_id")) or None,
            "meta": {
                # core comparisons
                "edge": c_edge,
                "score": c_score,
                "confidence": c_conf,
                # extended context (quality)
                "scenario": scenario or prev_meta.get("scenario"),
                "scenario_hash": _stable_hash32(scenario or _to_str(prev_meta.get("scenario"))),
                "model_name": model_name or prev_meta.get("model_name"),
                "model_name_hash": _stable_hash32(model_name or _to_str(prev_meta.get("model_name"))),
                "model_version": model_version or prev_meta.get("model_version"),
                "model_version_hash": _stable_hash32(model_version or _to_str(prev_meta.get("model_version"))),
                "features_version": features_version or prev_meta.get("features_version"),
                "features_version_hash": _stable_hash32(features_version or _to_str(prev_meta.get("features_version"))),
                "episode_key": episode_key or prev_meta.get("episode_key"),
                "episode_key_hash": _stable_hash32(episode_key or _to_str(prev_meta.get("episode_key"))),
                "opened_candidate_id": _to_str(_get_attr(ticket, "opened_by_candidate_id", None)) or prev_meta.get("opened_candidate_id"),
                "last_candidate_id": _to_str(cand.get("candidate_id")) or prev_meta.get("last_candidate_id"),
                "p_win": p_win,
                "p_win_cond": p_win_cond,
                "p_touch": p_touch,
                "expected_edge_pct": expected_edge_pct,
            },
        }

        try:
            self._store.upsert_ticket(updated_ticket)
        except Exception as e:  # noqa: BLE001
            self._log.warning("update_ticket failed symbol=%s ticket_id=%s err=%s", symbol, ticket_id, e)
            return None

        reason = f"update edge_delta={edge_delta:.4f} score_delta={score_delta:.4f} ttl_extend={bool(ttl_extend)}"
        msg = self._format_update_message(cand, ticket_id=ticket_id, reason=reason)

        # event data must be numeric-flat for PolicyTrainer
        event_id = _uuid()
        event_data: Dict[str, Any] = {
            "a_code": _action_code("UPDATE"),
            "side_code": _side_code(updated_ticket["side"]),
            "edge": c_edge,
            "score": c_score,
            "confidence": c_conf,
            "edge_delta": float(edge_delta),
            "score_delta": float(score_delta),
            "ttl_extend": 1.0 if bool(ttl_extend) else 0.0,
            "horizon_m": float(updated_ticket["horizon_minutes"]),
            "tp_pct": float(updated_ticket["tp_pct"]),
            "sl_pct": float(updated_ticket["sl_pct"]),
            "opened_ts": float(updated_ticket["opened_ts"]),
            "expires_ts": float(updated_ticket["expires_ts"]),
            "scenario_hash": float(_stable_hash32(scenario)),
            "model_name_hash": float(_stable_hash32(model_name)),
            "model_version_hash": float(_stable_hash32(model_version)),
            "features_version_hash": float(_stable_hash32(features_version)),
            "episode_key_hash": float(_stable_hash32(episode_key)),
        }
        rp = _to_float(updated_ticket.get("ref_price"), None)
        if isinstance(rp, float):
            event_data["ref_price"] = float(rp)
        if isinstance(p_win, float):
            event_data["p_win"] = float(p_win)
        if isinstance(p_win_cond, float):
            event_data["p_win_cond"] = float(p_win_cond)
        if isinstance(p_touch, float):
            event_data["p_touch"] = float(p_touch)
        if isinstance(expected_edge_pct, float):
            event_data["expected_edge_pct"] = float(expected_edge_pct)

        try:
            self._store.append_event(
                {
                    "event_id": event_id,
                    "ticket_id": ticket_id,
                    "symbol": symbol,
                    "action": "UPDATE",
                    "ts": now_ts,
                    "reason": reason,
                    "text": msg,
                    "candidate_id": _to_str(cand.get("candidate_id")) or None,
                    "data": event_data,
                }
            )
        except Exception as e:  # noqa: BLE001
            self._log.warning("append_event(UPDATE) failed symbol=%s ticket_id=%s err=%s", symbol, ticket_id, e)

        return _make_decision(
            action=_enum_action("UPDATE"),
            send=True,
            publish=True,
            reason=reason,
            symbol=symbol,
            ticket_id=ticket_id,
            candidate_id=_to_str(cand.get("candidate_id")) or None,
            text=msg,
            message_text=msg,
            message=msg,
        )

    def _maybe_flip_ticket(self, ticket: Ticket, cand: Dict[str, Any], *, now_ts: float) -> Optional[PolicyDecision]:
        ticket_id = _to_str(_get_attr(ticket, "ticket_id", None)) or ""
        symbol = _to_str(_get_attr(ticket, "symbol", None)).upper()

        prev_edge, prev_score, prev_conf = self._ticket_prev_scores(ticket)
        c_edge = float(_to_float(cand.get("edge"), 0.0))
        c_score = float(_to_float(cand.get("score"), 0.0))
        c_conf = float(_to_float(cand.get("confidence"), 0.0))

        if c_conf < float(self._flip_min_conf):
            return None

        edge_ok = c_edge >= (prev_edge + float(self._flip_min_edge_adv))
        score_ok = (prev_edge == 0.0 and c_edge == 0.0) and (c_score >= (prev_score + float(self._update_min_score_delta)))
        if not (edge_ok or score_ok):
            return None

        old_side = _to_str(_get_attr(ticket, "side", "LONG")).upper() or "LONG"
        new_side = _to_str(cand.get("side")).upper() or "LONG"

        try:
            self._store.upsert_ticket(
                {
                    "ticket_id": ticket_id,
                    "symbol": symbol,
                    "side": old_side,
                    "status": "CLOSED",
                    "opened_ts": float(_to_float(_get_attr(ticket, "opened_ts", None), now_ts)),
                    "updated_ts": now_ts,
                    "expires_ts": float(_to_float(_get_attr(ticket, "expires_ts", None), now_ts)),
                    "horizon_minutes": _to_int(_get_attr(ticket, "horizon_minutes", None), 0),
                    "tp_pct": float(_to_float(_get_attr(ticket, "tp_pct", None), 0.0)),
                    "sl_pct": float(_to_float(_get_attr(ticket, "sl_pct", None), 0.0)),
                    "ref_price": _to_float(_get_attr(ticket, "ref_price", None), None),
                    "last_candidate_id": _to_str(cand.get("candidate_id")) or None,
                    "closed_ts": now_ts,
                    "close_reason": "FLIP",
                    "close_meta": {
                        "flip_to": new_side,
                        "prev_edge": prev_edge,
                        "new_edge": c_edge,
                        "prev_score": prev_score,
                        "new_score": c_score,
                    },
                }
            )
        except Exception as e:  # noqa: BLE001
            self._log.warning("flip close_ticket failed symbol=%s ticket_id=%s err=%s", symbol, ticket_id, e)
            return None

        new_ticket_id = self._open_ticket_from_candidate(cand, now_ts=now_ts)

        reason = f"flip {old_side}->{new_side} prev_edge={prev_edge:.4f} new_edge={c_edge:.4f}"
        msg = self._format_flip_message(
            cand,
            old_ticket_id=ticket_id,
            new_ticket_id=new_ticket_id,
            reason=reason,
        )

        # keep event data numeric-flat
        event_id = _uuid()
        scenario = _to_str(cand.get("scenario") or _get_nested(cand.get("meta"), "scenario", "")).strip() or None
        model_name = _to_str(cand.get("model_name")).strip() or None
        model_version = _to_str(cand.get("model_version")).strip() or None
        features_version = _to_str(cand.get("features_version")).strip() or None
        episode_key = _to_str(cand.get("episode_key")).strip() or None

        ev_data: Dict[str, Any] = {
            "a_code": _action_code("FLIP"),
            "old_side_code": float(_side_code(old_side)),
            "new_side_code": float(_side_code(new_side)),
            "prev_edge": float(prev_edge),
            "new_edge": float(c_edge),
            "prev_score": float(prev_score),
            "new_score": float(c_score),
            "prev_conf": float(prev_conf),
            "new_conf": float(c_conf),
            "scenario_hash": float(_stable_hash32(scenario)),
            "model_name_hash": float(_stable_hash32(model_name)),
            "model_version_hash": float(_stable_hash32(model_version)),
            "features_version_hash": float(_stable_hash32(features_version)),
            "episode_key_hash": float(_stable_hash32(episode_key)),
        }

        try:
            self._store.append_event(
                {
                    "event_id": event_id,
                    "ticket_id": ticket_id,
                    "symbol": symbol,
                    "action": "FLIP",
                    "ts": now_ts,
                    "reason": reason,
                    "text": msg,
                    "candidate_id": _to_str(cand.get("candidate_id")) or None,
                    "data": {
                        **ev_data,
                        # NOTE: keep IDs as strings in JSON if you want; PolicyTrainer ignores non-numerics anyway.
                        # We intentionally do not include them in ev_data to keep features numeric-flat.
                        "old_ticket_id": ticket_id,
                        "new_ticket_id": new_ticket_id,
                        "old_side": old_side,
                        "new_side": new_side,
                    },
                }
            )
        except Exception as e:  # noqa: BLE001
            self._log.warning("append_event(FLIP) failed symbol=%s old_ticket_id=%s err=%s", symbol, ticket_id, e)

        return _make_decision(
            action=_enum_action("FLIP"),
            send=True,
            publish=True,
            reason=reason,
            symbol=symbol,
            ticket_id=new_ticket_id,
            old_ticket_id=ticket_id,
            candidate_id=_to_str(cand.get("candidate_id")) or None,
            text=msg,
            message_text=msg,
            message=msg,
        )

    def _maybe_close_ticket(
        self,
        ticket: Ticket,
        *,
        episode_payload: Optional[Dict[str, Any]],
        now_ts: float,
    ) -> Optional[PolicyDecision]:
        ticket_id = _to_str(_get_attr(ticket, "ticket_id", None)) or ""
        symbol = _to_str(_get_attr(ticket, "symbol", None)).upper()
        side = _to_str(_get_attr(ticket, "side", "LONG")).upper() or "LONG"

        # Log what we received for debugging
        current = _price_from_payload(episode_payload)
        entry = _to_float(_get_attr(ticket, "ref_price", None), None)
        
        self._log.debug(
            "PRICE_CHECK symbol=%s ticket_id=%s entry_price=%s current_price=%s payload_source=%s",
            symbol,
            ticket_id,
            entry,
            current,
            episode_payload.get("_source", "unknown") if isinstance(episode_payload, dict) else "none",
        )

        # --- TTL close ---
        expires_ts = float(_to_float(_get_attr(ticket, "expires_ts", None), 0.0))
        if self._close_on_ttl and expires_ts > 0 and now_ts >= expires_ts:
            pnl = _pnl_pct(entry, current, side)

            self._log.info(
                "TTL_CLOSE symbol=%s ticket_id=%s entry=%s current=%s pnl=%s expires_ts=%s now_ts=%s",
                symbol,
                ticket_id,
                entry,
                current,
                pnl,
                expires_ts,
                now_ts,
            )

            reason = "ttl_expired"
            msg = self._format_close_message(
                symbol=symbol,
                side=side,
                ticket_id=ticket_id,
                close_reason="TTL",
                entry_price=entry,
                current_price=current,
                pnl_pct=pnl,
            )

            self._close_ticket(ticket, close_reason="TTL", now_ts=now_ts, close_meta={"pnl_pct": pnl, "price": current})
            close_event_id = self._append_close_event(
                ticket_id, symbol, now_ts, reason, msg, data={"pnl_pct": pnl, "price": current}
            )

            # Step 3.3: ticket closed -> write policy training samples (best-effort, never crash trading)
            try:
                self._write_policy_training_samples_after_close(
                    ticket=ticket,
                    close_event_id=close_event_id,
                    close_ts=now_ts,
                    close_reason="TTL",
                    exit_price=current,
                    pnl_pct=pnl,
                )
            except Exception as e:  # noqa: BLE001
                self._log.warning("write_policy_training_samples_after_close failed ticket_id=%s err=%s", ticket_id, e)

            return _make_decision(
                action=_enum_action("CLOSE"),
                send=True,
                publish=True,
                reason=reason,
                symbol=symbol,
                ticket_id=ticket_id,
                text=msg,
                message_text=msg,
                message=msg,
            )

        # --- TP/SL close ---
        if self._close_on_tp_sl:
            pnl = _pnl_pct(entry, current, side)
            
            # Log TP/SL check details
            tp = float(_to_float(_get_attr(ticket, "tp_pct", None), 0.0))
            sl = float(_to_float(_get_attr(ticket, "sl_pct", None), 0.0))
            self._log.debug(
                "TP_SL_CHECK symbol=%s ticket_id=%s entry=%s current=%s pnl=%s tp=%s sl=%s side=%s",
                symbol,
                ticket_id,
                entry,
                current,
                pnl,
                tp,
                sl,
                side,
            )
            
            if pnl is not None:

                if tp > 0 and pnl >= tp:
                    reason = "tp_touched"
                    msg = self._format_close_message(
                        symbol=symbol,
                        side=side,
                        ticket_id=ticket_id,
                        close_reason="TP",
                        entry_price=entry,
                        current_price=current,
                        pnl_pct=pnl,
                    )
                    self._close_ticket(ticket, close_reason="TP", now_ts=now_ts, close_meta={"pnl_pct": pnl, "price": current})
                    close_event_id = self._append_close_event(
                        ticket_id, symbol, now_ts, reason, msg, data={"pnl_pct": pnl, "price": current}
                    )
                    try:
                        self._write_policy_training_samples_after_close(
                            ticket=ticket,
                            close_event_id=close_event_id,
                            close_ts=now_ts,
                            close_reason="TP",
                            exit_price=current,
                            pnl_pct=pnl,
                        )
                    except Exception as e:  # noqa: BLE001
                        self._log.warning("write_policy_training_samples_after_close failed ticket_id=%s err=%s", ticket_id, e)

                    return _make_decision(
                        action=_enum_action("CLOSE"),
                        send=True,
                        publish=True,
                        reason=reason,
                        symbol=symbol,
                        ticket_id=ticket_id,
                        text=msg,
                        message_text=msg,
                        message=msg,
                    )

                if sl > 0 and pnl <= (-sl):
                    reason = "sl_touched"
                    msg = self._format_close_message(
                        symbol=symbol,
                        side=side,
                        ticket_id=ticket_id,
                        close_reason="SL",
                        entry_price=entry,
                        current_price=current,
                        pnl_pct=pnl,
                    )
                    self._close_ticket(ticket, close_reason="SL", now_ts=now_ts, close_meta={"pnl_pct": pnl, "price": current})
                    close_event_id = self._append_close_event(
                        ticket_id, symbol, now_ts, reason, msg, data={"pnl_pct": pnl, "price": current}
                    )
                    try:
                        self._write_policy_training_samples_after_close(
                            ticket=ticket,
                            close_event_id=close_event_id,
                            close_ts=now_ts,
                            close_reason="SL",
                            exit_price=current,
                            pnl_pct=pnl,
                        )
                    except Exception as e:  # noqa: BLE001
                        self._log.warning("write_policy_training_samples_after_close failed ticket_id=%s err=%s", ticket_id, e)

                    return _make_decision(
                        action=_enum_action("CLOSE"),
                        send=True,
                        publish=True,
                        reason=reason,
                        symbol=symbol,
                        ticket_id=ticket_id,
                        text=msg,
                        message_text=msg,
                        message=msg,
                    )

        return None

    # ------------------------------------------------------------
    # Policy training samples (Step 3.3)
    # ------------------------------------------------------------

    def _write_policy_training_samples_after_close(
        self,
        *,
        ticket: Ticket,
        close_event_id: Optional[str],
        close_ts: float,
        close_reason: str,
        exit_price: Optional[float],
        pnl_pct: Optional[float],
    ) -> None:
        """
        After ticket is CLOSED (TP/SL/TTL), create training rows:
          - one sample per OPEN/UPDATE/FLIP event (sample_id = event_id)
          - label = action
          - utility = pnl_pct (first stage credit assignment)

        Must be best-effort and never crash trading.
        """
        ticket_id = _to_str(_get_attr(ticket, "ticket_id", None)) or ""
        symbol = _to_str(_get_attr(ticket, "symbol", None)).upper()
        side = _to_str(_get_attr(ticket, "side", "LONG")).upper() or "LONG"

        opened_ts = float(_to_float(_get_attr(ticket, "opened_ts", None), 0.0))
        duration_s = float(max(0.0, float(close_ts) - float(opened_ts))) if opened_ts > 0 else 0.0

        raw_util = float(_to_float(pnl_pct, 0.0))

        close_reason_upper = _to_str(close_reason).upper()

        if close_reason_upper == "TTL":
            multiplier = float(getattr(self, "_ttl_close_penalty_multiplier", 0.3))
            util = raw_util * multiplier
            self._log.info("policy_training: TTL close - applying penalty multiplier=%.2f raw_util=%.4f adjusted_util=%.4f", multiplier, raw_util, util)
        elif close_reason_upper in ("TP", "TP_HIT", "TAKE_PROFIT"):
            multiplier = float(getattr(self, "_tp_hit_bonus_multiplier", 1.5))
            util = raw_util * multiplier
            self._log.info("policy_training: TP hit - applying bonus multiplier=%.2f raw_util=%.4f adjusted_util=%.4f", multiplier, raw_util, util)
        elif close_reason_upper in ("SL", "SL_HIT", "STOP_LOSS"):
            multiplier = float(getattr(self, "_sl_hit_penalty_multiplier", 0.7))
            util = raw_util * multiplier
            self._log.info("policy_training: SL hit - applying penalty multiplier=%.2f raw_util=%.4f adjusted_util=%.4f", multiplier, raw_util, util)
        else:
            util = raw_util
            self._log.info("policy_training: unknown close_reason=%s - using raw utility=%.4f", close_reason_upper, util)

        # 1) Fetch ticket events (ascending)
        self._log.info(
            "policy_training: fetching events for ticket_id=%s symbol=%s close_reason=%s pnl_pct=%s",
            ticket_id,
            symbol or "na",
            close_reason,
            pnl_pct,
        )
        events = self._store.list_ticket_events(ticket_id)
        
        if not events:
            self._log.warning(
                "policy_training: NO EVENTS found for ticket_id=%s symbol=%s - cannot create training samples!",
                ticket_id,
                symbol or "na",
            )
            return

        self._log.info(
            "policy_training: found %d events for ticket_id=%s symbol=%s",
            len(events),
            ticket_id,
            symbol or "na",
        )

        # 2) Write samples
        allow = {"OPEN", "UPDATE", "FLIP"}
        attempts = 0
        written = 0

        for ev in events:
            try:
                act = _to_str(ev.get("action")).upper()
                if act not in allow:
                    continue

                eid = _to_str(ev.get("event_id"))
                if not eid:
                    self._log.warning(
                        "policy_training: event has no event_id, skipping. ticket_id=%s action=%s",
                        ticket_id,
                        act,
                    )
                    continue

                ev_ts = float(_to_float(ev.get("ts"), 0.0))
                ev_data = ev.get("data") if isinstance(ev.get("data"), dict) else ev.get("data_json")
                feat = _extract_numeric_features(ev_data)

                # enrich features with minimal ticket context (numeric only)
                feat.setdefault("a_code", float(_action_code(act)))
                feat.setdefault("side_code", float(_side_code(side)))
                feat.setdefault("symbol_hash", float(_stable_hash32(symbol)))

                # time features (all numeric, allowed)
                if opened_ts > 0 and ev_ts > 0:
                    feat.setdefault("time_from_open_s", float(ev_ts - opened_ts))
                # expires_ts can be missing in old events; best-effort
                expires_ts = _to_float(_get_attr(ticket, "expires_ts", None), None)
                if isinstance(expires_ts, float) and expires_ts > 0 and ev_ts > 0:
                    feat.setdefault("time_to_expiry_s", float(expires_ts - ev_ts))

                attempts += 1

                meta = {
                    "ticket_id": ticket_id,
                    "symbol": symbol,
                    "side": side,
                    "close_reason": _to_str(close_reason).upper(),
                    "close_ts": float(close_ts),
                    "close_event_id": _to_str(close_event_id) or None,
                    "exit_price": exit_price,
                    "pnl_pct": pnl_pct,
                    "duration_s": duration_s,
                    "event_ts": ev_ts,
                    "event_action": act,
                    "event_reason": ev.get("reason"),
                }

                # sample_id must be unique -> use event_id (idempotent insert in store)
                self._store.insert_policy_training_sample(
                    sample_id=eid,
                    created_ts=float(close_ts),
                    symbol=symbol,
                    ticket_id=ticket_id,
                    event_id=eid,
                    action=act,
                    utility=util,
                    weight=1.0,
                    features=feat,
                    meta=meta,
                )
                written += 1
                self._log.info(
                    "policy_training: wrote sample sample_id=%s symbol=%s action=%s utility=%.4f",
                    eid,
                    symbol or "na",
                    act,
                    util,
                )
            except Exception as e:  # noqa: BLE001
                # do not crash trading for any single event/sample
                self._log.warning(
                    "policy_training_sample insert FAILED ticket_id=%s symbol=%s action=%s err=%s",
                    ticket_id,
                    symbol or "na",
                    act if 'act' in dir() else "na",
                    e,
                )

        self._log.info(
            "policy_training: DONE ticket_id=%s symbol=%s attempts=%d written=%d close_reason=%s pnl=%.4f",
            ticket_id,
            symbol or "na",
            attempts,
            written,
            _to_str(close_reason).upper(),
            float(util),
        )

    # ------------------------------------------------------------
    # DB writes
    # ------------------------------------------------------------

    def _open_ticket_from_candidate(self, cand: Dict[str, Any], *, now_ts: float) -> str:
        symbol = _to_str(cand.get("symbol")).upper()
        side = _to_str(cand.get("side")).upper() or "LONG"
        horizon_minutes = _to_int(cand.get("horizon_minutes"), 0)
        tp_pct = float(_to_float(cand.get("tp_pct"), 0.0))
        sl_pct = float(_to_float(cand.get("sl_pct"), 0.0))
        ref_price = _to_float(cand.get("ref_price"), None)

        ticket_id = _uuid()
        expires_ts = now_ts + float(max(0, horizon_minutes)) * 60.0

        # Step 3.1: extend meta snapshot for quality (still keep edge/score/confidence at top-level)
        scenario = _to_str(cand.get("scenario") or _get_nested(cand.get("meta"), "scenario", "")).strip() or None
        model_name = _to_str(cand.get("model_name")).strip() or None
        model_version = _to_str(cand.get("model_version")).strip() or None
        features_version = _to_str(cand.get("features_version")).strip() or None
        episode_key = _to_str(cand.get("episode_key")).strip() or None
        cid = _to_str(cand.get("candidate_id")) or None

        cm = cand.get("meta")
        if not isinstance(cm, dict):
            cm = {}
        p_win = _to_float(cm.get("p_win"), None)
        p_win_cond = _to_float(cm.get("p_win_cond"), None)
        p_touch = _to_float(cm.get("p_touch"), None)
        expected_edge_pct = _to_float(cm.get("expected_edge_pct"), None)
        if expected_edge_pct is None:
            expected_edge_pct = float(_to_float(cand.get("edge"), 0.0))

        edge = float(_to_float(cand.get("edge"), 0.0))
        score = float(_to_float(cand.get("score"), 0.0))
        conf = float(_to_float(cand.get("confidence"), 0.0))

        meta = {
            "edge": edge,
            "score": score,
            "confidence": conf,
            "scenario": scenario,
            "scenario_hash": _stable_hash32(scenario),
            "model_name": model_name,
            "model_name_hash": _stable_hash32(model_name),
            "model_version": model_version,
            "model_version_hash": _stable_hash32(model_version),
            "features_version": features_version,
            "features_version_hash": _stable_hash32(features_version),
            "episode_key": episode_key,
            "episode_key_hash": _stable_hash32(episode_key),
            "opened_candidate_id": cid,
            "last_candidate_id": cid,
            "p_win": p_win,
            "p_win_cond": p_win_cond,
            "p_touch": p_touch,
            "expected_edge_pct": expected_edge_pct,
        }

        try:
            ticket_id = self._store.upsert_ticket(
                {
                    "ticket_id": ticket_id,
                    "symbol": symbol,
                    "side": side,
                    "status": "ACTIVE",
                    "horizon_minutes": horizon_minutes,
                    "opened_ts": now_ts,
                    "updated_ts": now_ts,
                    "expires_ts": expires_ts,
                    "tp_pct": tp_pct,
                    "sl_pct": sl_pct,
                    "ref_price": ref_price,
                    "opened_by_candidate_id": cid,
                    "last_candidate_id": cid,
                    "meta": meta,
                }
            )
        except Exception as e:  # noqa: BLE001
            self._log.warning("open_ticket upsert_ticket failed symbol=%s err=%s", symbol, e)

        # event data must be numeric-flat for PolicyTrainer
        event_id = _uuid()
        event_data: Dict[str, Any] = {
            "a_code": _action_code("OPEN"),
            "side_code": float(_side_code(side)),
            "edge": float(edge),
            "score": float(score),
            "confidence": float(conf),
            "horizon_m": float(horizon_minutes),
            "tp_pct": float(tp_pct),
            "sl_pct": float(sl_pct),
            "opened_ts": float(now_ts),
            "expires_ts": float(expires_ts),
            "scenario_hash": float(_stable_hash32(scenario)),
            "model_name_hash": float(_stable_hash32(model_name)),
            "model_version_hash": float(_stable_hash32(model_version)),
            "features_version_hash": float(_stable_hash32(features_version)),
            "episode_key_hash": float(_stable_hash32(episode_key)),
            "expected_edge_pct": float(_to_float(expected_edge_pct, 0.0)),
        }
        if isinstance(ref_price, float):
            event_data["ref_price"] = float(ref_price)
        if isinstance(p_win, float):
            event_data["p_win"] = float(p_win)
        if isinstance(p_win_cond, float):
            event_data["p_win_cond"] = float(p_win_cond)
        if isinstance(p_touch, float):
            event_data["p_touch"] = float(p_touch)

        try:
            self._store.append_event(
                {
                    "event_id": event_id,
                    "ticket_id": ticket_id,
                    "symbol": symbol,
                    "action": "OPEN",
                    "ts": now_ts,
                    "reason": "open",
                    "text": self._format_open_message(cand, ticket_id=ticket_id),
                    "candidate_id": cid,
                    "data": event_data,
                }
            )
        except Exception as e:  # noqa: BLE001
            self._log.warning("append_event(OPEN) failed symbol=%s ticket_id=%s err=%s", symbol, ticket_id, e)

        return ticket_id

    def _close_ticket(self, ticket: Ticket, *, close_reason: str, now_ts: float, close_meta: Optional[Dict[str, Any]]) -> None:
        ticket_id = _to_str(_get_attr(ticket, "ticket_id", None)) or ""
        symbol = _to_str(_get_attr(ticket, "symbol", None)).upper()
        side = _to_str(_get_attr(ticket, "side", "LONG")).upper() or "LONG"

        try:
            self._store.upsert_ticket(
                {
                    "ticket_id": ticket_id,
                    "symbol": symbol,
                    "side": side,
                    "status": "CLOSED",
                    "opened_ts": float(_to_float(_get_attr(ticket, "opened_ts", None), now_ts)),
                    "updated_ts": now_ts,
                    "expires_ts": float(_to_float(_get_attr(ticket, "expires_ts", None), now_ts)),
                    "horizon_minutes": _to_int(_get_attr(ticket, "horizon_minutes", None), 0),
                    "tp_pct": float(_to_float(_get_attr(ticket, "tp_pct", None), 0.0)),
                    "sl_pct": float(_to_float(_get_attr(ticket, "sl_pct", None), 0.0)),
                    "ref_price": _to_float(_get_attr(ticket, "ref_price", None), None),
                    "last_candidate_id": _to_str(_get_attr(ticket, "last_candidate_id", None)) or None,
                    "closed_ts": now_ts,
                    "close_reason": _to_str(close_reason).upper(),
                    "close_meta": close_meta or {},
                    "meta": _ticket_meta(ticket),
                }
            )
        except Exception as e:  # noqa: BLE001
            self._log.warning("close_ticket failed symbol=%s ticket_id=%s err=%s", symbol, ticket_id, e)

    def _append_close_event(
        self,
        ticket_id: str,
        symbol: str,
        now_ts: float,
        reason: str,
        text: str,
        *,
        data: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Step 3.2: return event_id so caller can reference the close event in meta/debug.
        """
        event_id = _uuid()
        try:
            self._store.append_event(
                {
                    "event_id": event_id,
                    "ticket_id": ticket_id,
                    "symbol": symbol,
                    "action": "CLOSE",
                    "ts": now_ts,
                    "reason": reason,
                    "text": text,
                    "candidate_id": None,
                    "data": data or {},
                }
            )
        except Exception as e:  # noqa: BLE001
            self._log.warning("append_event(CLOSE) failed symbol=%s ticket_id=%s err=%s", symbol, ticket_id, e)
        return event_id

    # ------------------------------------------------------------
    # Message formatting (trading channel)
    # ------------------------------------------------------------

    def _format_open_message(self, cand: Dict[str, Any], *, ticket_id: str) -> str:
        symbol = _to_str(cand.get("symbol")).upper()
        side = _to_str(cand.get("side")).upper() or "LONG"
        h = _to_int(cand.get("horizon_minutes"), 0)
        tp = float(_to_float(cand.get("tp_pct"), 0.0))
        sl = float(_to_float(cand.get("sl_pct"), 0.0))
        ref = _to_float(cand.get("ref_price"), None)

        edge = float(_to_float(cand.get("edge"), 0.0))
        score = float(_to_float(cand.get("score"), 0.0))
        conf = float(_to_float(cand.get("confidence"), 0.0))

        lines = [
            f"OPEN IDEA: {symbol} {side}",
            f"ticket_id: {ticket_id}",
            f"horizon: {h}m",
            f"ref_price: {_fmt_price(ref)}",
            f"TP: {_fmt_pct(tp)} | SL: {_fmt_pct(sl)}",
            f"edge: {edge:+.2f}% | score: {score:.1f} | conf: {conf:.1f}",
        ]
        return "\n".join(lines)

    def _format_update_message(self, cand: Dict[str, Any], *, ticket_id: str, reason: str) -> str:
        symbol = _to_str(cand.get("symbol")).upper()
        side = _to_str(cand.get("side")).upper() or "LONG"
        h = _to_int(cand.get("horizon_minutes"), 0)
        tp = float(_to_float(cand.get("tp_pct"), 0.0))
        sl = float(_to_float(cand.get("sl_pct"), 0.0))

        edge = float(_to_float(cand.get("edge"), 0.0))
        score = float(_to_float(cand.get("score"), 0.0))
        conf = float(_to_float(cand.get("confidence"), 0.0))

        lines = [
            f"UPDATE IDEA: {symbol} {side}",
            f"ticket_id: {ticket_id}",
            f"horizon: {h}m | TP: {_fmt_pct(tp)} | SL: {_fmt_pct(sl)}",
            f"edge: {edge:+.2f}% | score: {score:.1f} | conf: {conf:.1f}",
            f"reason: {reason}",
        ]
        return "\n".join(lines)

    def _format_flip_message(
        self,
        cand: Dict[str, Any],
        *,
        old_ticket_id: str,
        new_ticket_id: str,
        reason: str,
    ) -> str:
        symbol = _to_str(cand.get("symbol")).upper()
        new_side = _to_str(cand.get("side")).upper() or "LONG"
        h = _to_int(cand.get("horizon_minutes"), 0)
        tp = float(_to_float(cand.get("tp_pct"), 0.0))
        sl = float(_to_float(cand.get("sl_pct"), 0.0))

        edge = float(_to_float(cand.get("edge"), 0.0))
        score = float(_to_float(cand.get("score"), 0.0))
        conf = float(_to_float(cand.get("confidence"), 0.0))

        lines = [
            f"FLIP IDEA: {symbol} -> {new_side}",
            f"old_ticket_id: {old_ticket_id}",
            f"new_ticket_id: {new_ticket_id}",
            f"horizon: {h}m | TP: {_fmt_pct(tp)} | SL: {_fmt_pct(sl)}",
            f"edge: {edge:+.2f}% | score: {score:.1f} | conf: {conf:.1f}",
            f"reason: {reason}",
        ]
        return "\n".join(lines)

    def _format_close_message(
        self,
        *,
        symbol: str,
        side: str,
        ticket_id: str,
        close_reason: str,
        entry_price: Optional[float],
        current_price: Optional[float],
        pnl_pct: Optional[float],
    ) -> str:
        lines = [
            f"CLOSE IDEA: {symbol} {side} ({_to_str(close_reason).upper()})",
            f"ticket_id: {ticket_id}",
            f"entry_ref: {_fmt_price(entry_price)}",
            f"current: {_fmt_price(current_price)}",
            f"pnl_est: {_fmt_pct(pnl_pct)}",
        ]
        return "\n".join(lines)
