# src/bot/gb/policy/types.py
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, Optional
from uuid import uuid4


def utc_now_ts() -> float:
    """Epoch seconds in UTC."""
    return datetime.now(timezone.utc).timestamp()


def utc_now_iso() -> str:
    """ISO timestamp in UTC (for logs/debug)."""
    return datetime.now(timezone.utc).isoformat()


def _uuid() -> str:
    return uuid4().hex


def _norm_symbol(symbol: Any) -> str:
    try:
        s = str(symbol or "").strip().upper()
        return s if s else "UNKNOWN"
    except Exception:
        return "UNKNOWN"


def _norm_side(side: Any) -> str:
    """
    Keep side as string to avoid tight coupling with other enums in the project.
    Normalized values: 'LONG' or 'SHORT' (fallback: 'LONG').
    """
    try:
        s = str(side or "").strip().upper()
    except Exception:
        s = ""
    if s in ("LONG", "BUY"):
        return "LONG"
    if s in ("SHORT", "SELL"):
        return "SHORT"
    return "LONG"


class PolicyAction(str, Enum):
    IGNORE = "IGNORE"
    OPEN = "OPEN"
    UPDATE = "UPDATE"
    FLIP = "FLIP"
    CLOSE = "CLOSE"


class TicketStatus(str, Enum):
    ACTIVE = "ACTIVE"
    CLOSED = "CLOSED"


@dataclass(frozen=True)
class Candidate:
    """
    Shadow candidate produced by GBPredictor (or any other recommender).

    This is intentionally schema-friendly (flat fields + free-form meta) to
    store into sqlite and to evolve without breaking older rows.
    """
    candidate_id: str = field(default_factory=_uuid)

    symbol: str = "UNKNOWN"
    side: str = "LONG"  # 'LONG'/'SHORT'

    # Horizon/TTL suggestion (minutes)
    horizon_minutes: int = 0

    # Risk/return suggestions (percent, not fractions)
    tp_pct: float = 0.0
    sl_pct: float = 0.0

    # Model scoring / edge metrics (semantics depend on your predictor)
    score: float = 0.0
    edge: float = 0.0
    confidence: float = 0.0  # optional, may stay 0.0

    # Optional price context at decision time
    ref_price: Optional[float] = None  # e.g., mid/last when candidate formed

    # Episode linkage (to gradient_store episodes)
    episode_key: Optional[str] = None
    episode_id: Optional[int] = None

    # Model lineage
    model_name: Optional[str] = None
    model_version: Optional[str] = None
    features_version: Optional[str] = None

    # Timing
    created_ts: float = field(default_factory=utc_now_ts)

    # Free-form payload for transparency/debugging (kept small)
    meta: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # frozen=True -> use object.__setattr__
        object.__setattr__(self, "symbol", _norm_symbol(self.symbol))
        object.__setattr__(self, "side", _norm_side(self.side))
        try:
            hm = int(self.horizon_minutes or 0)
        except Exception:
            hm = 0
        object.__setattr__(self, "horizon_minutes", max(0, hm))

    @property
    def direction(self) -> int:
        """+1 for LONG, -1 for SHORT."""
        return 1 if self.side == "LONG" else -1

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Ticket:
    """
    Active/closed "idea" (ticket) per symbol. At most 1 ACTIVE per symbol.

    Ticket is not a real position; it's a tracked recommendation lifecycle.
    """
    ticket_id: str = field(default_factory=_uuid)

    symbol: str = "UNKNOWN"
    side: str = "LONG"  # 'LONG'/'SHORT'
    status: TicketStatus = TicketStatus.ACTIVE

    # Suggested TTL derived from horizon_minutes
    horizon_minutes: int = 0
    opened_ts: float = field(default_factory=utc_now_ts)
    updated_ts: float = field(default_factory=utc_now_ts)
    expires_ts: float = 0.0  # computed; can be overridden

    # Parameters of the idea
    tp_pct: float = 0.0
    sl_pct: float = 0.0
    ref_price: Optional[float] = None  # entry reference price when opened

    # Link to origin candidate
    opened_by_candidate_id: Optional[str] = None
    last_candidate_id: Optional[str] = None

    # Closure info (if CLOSED)
    closed_ts: Optional[float] = None
    close_reason: Optional[str] = None
    close_meta: Dict[str, Any] = field(default_factory=dict)

    # Free-form meta (e.g., reasons, debug, policy info)
    meta: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.symbol = _norm_symbol(self.symbol)
        self.side = _norm_side(self.side)

        try:
            hm = int(self.horizon_minutes or 0)
        except Exception:
            hm = 0
        self.horizon_minutes = max(0, hm)

        if not self.expires_ts:
            self.expires_ts = float(self.opened_ts) + float(self.horizon_minutes) * 60.0

        # Ensure timestamps sane
        if not self.updated_ts:
            self.updated_ts = float(self.opened_ts)

    @property
    def is_active(self) -> bool:
        return self.status == TicketStatus.ACTIVE

    @property
    def is_closed(self) -> bool:
        return self.status == TicketStatus.CLOSED

    def mark_updated(self, *, ts: Optional[float] = None) -> None:
        self.updated_ts = float(ts if ts is not None else utc_now_ts())

    def mark_closed(self, *, reason: str, ts: Optional[float] = None, meta: Optional[Dict[str, Any]] = None) -> None:
        self.status = TicketStatus.CLOSED
        self.closed_ts = float(ts if ts is not None else utc_now_ts())
        self.close_reason = str(reason or "closed")
        if meta:
            # keep existing close_meta, merge
            try:
                self.close_meta.update(dict(meta))
            except Exception:
                self.close_meta = {"meta": meta}

    def is_expired(self, *, now_ts: Optional[float] = None) -> bool:
        now = float(now_ts if now_ts is not None else utc_now_ts())
        return now >= float(self.expires_ts or 0.0)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        # Enums to values for easier JSON/SQL
        d["status"] = self.status.value if isinstance(self.status, Enum) else str(self.status)
        return d


@dataclass(frozen=True)
class TicketEvent:
    """
    Immutable event log for ticket lifecycle: OPEN/UPDATE/FLIP/CLOSE/IGNORE.
    """
    event_id: str = field(default_factory=_uuid)
    ticket_id: Optional[str] = None
    symbol: str = "UNKNOWN"

    action: PolicyAction = PolicyAction.IGNORE
    ts: float = field(default_factory=utc_now_ts)

    reason: str = ""
    text: Optional[str] = None  # what was/will be published to trading channel (if any)

    # Link to the candidate (if decision driven by a candidate)
    candidate_id: Optional[str] = None

    # Free-form structured payload for audit/debug
    data: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "symbol", _norm_symbol(self.symbol))

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["action"] = self.action.value if isinstance(self.action, Enum) else str(self.action)
        return d


@dataclass
class PolicyDecision:
    """
    Output of TicketEngine / policy layer.

    - action: chosen action
    - candidate: the incoming candidate (if any)
    - ticket_before: active ticket before applying action (if any)
    - ticket_after: resulting ticket after applying action (if any)
    - publish: whether to send to trading channel
    - text: message to publish (if publish=True)
    - reason: short rationale for logs
    - meta: structured debug fields (scores, thresholds, comparisons, etc.)
    """
    action: PolicyAction
    reason: str = ""

    candidate: Optional[Candidate] = None
    ticket_before: Optional[Ticket] = None
    ticket_after: Optional[Ticket] = None

    publish: bool = False
    text: Optional[str] = None

    meta: Dict[str, Any] = field(default_factory=dict)

    def to_event(self) -> TicketEvent:
        """
        Convert decision into an append-only event row.
        Note: store layer can enrich with event_id, etc. if desired.
        """
        ticket_id = None
        symbol = "UNKNOWN"

        if self.ticket_after is not None:
            ticket_id = self.ticket_after.ticket_id
            symbol = self.ticket_after.symbol
        elif self.ticket_before is not None:
            ticket_id = self.ticket_before.ticket_id
            symbol = self.ticket_before.symbol
        elif self.candidate is not None:
            symbol = self.candidate.symbol

        return TicketEvent(
            ticket_id=ticket_id,
            symbol=symbol,
            action=self.action,
            reason=str(self.reason or ""),
            text=self.text if self.publish else None,
            candidate_id=(self.candidate.candidate_id if self.candidate is not None else None),
            data=dict(self.meta or {}),
        )
