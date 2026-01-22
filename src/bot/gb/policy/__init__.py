# src/bot/gb/policy/__init__.py
"""
GB Policy Layer package (ticket-based policy above raw GB predictions).

What it does:
- Logs "shadow candidates" produced by GB (per symbol / horizon / TP/SL).
- Maintains at most 1 ACTIVE ticket per symbol.
- Produces policy actions: OPEN / UPDATE / FLIP / CLOSE / IGNORE.
- Persists candidates/tickets/events into sqlite (gb_trading.db_path).
- Can optionally evolve into ML-meta-policy (PolicyModel/PolicyTrainer).

Public API (stable imports):
    from src.bot.gb.policy import (
        # store / engine
        GBPolicyStore, TicketEngine,

        # core types
        Candidate, Ticket, TicketEvent, TicketStatus,
        PolicyAction, PolicyDecision,

        # optional ML policy
        PolicyModel, PolicyTrainer,

        # schema metadata
        SCHEMA_NAME, SCHEMA_VERSION, DDL,
    )
"""

from __future__ import annotations

__all__ = [
    # store / engine
    "GBPolicyStore",
    "TicketEngine",
    # core types
    "PolicyAction",
    "PolicyDecision",
    "Candidate",
    "Ticket",
    "TicketEvent",
    "TicketStatus",
    # optional ML policy
    "PolicyModel",
    "PolicyTrainer",
    # schema metadata
    "SCHEMA_NAME",
    "SCHEMA_VERSION",
    "DDL",
]

# ----------------------------
# Re-exports (safe / non-breaking)
# ----------------------------

try:
    from .types import Candidate, PolicyAction, PolicyDecision, Ticket, TicketEvent, TicketStatus
except Exception:  # pragma: no cover
    Candidate = object  # type: ignore
    Ticket = object  # type: ignore
    TicketEvent = object  # type: ignore
    TicketStatus = object  # type: ignore
    PolicyAction = object  # type: ignore
    PolicyDecision = object  # type: ignore

try:
    from .store import GBPolicyStore
except Exception:  # pragma: no cover
    GBPolicyStore = object  # type: ignore

try:
    from .ticket_engine import TicketEngine
except Exception:  # pragma: no cover
    TicketEngine = object  # type: ignore

try:
    from .policy_model import PolicyModel
except Exception:  # pragma: no cover
    PolicyModel = object  # type: ignore

try:
    from .policy_trainer import PolicyTrainer
except Exception:  # pragma: no cover
    PolicyTrainer = object  # type: ignore

try:
    from .schema import DDL, SCHEMA_NAME, SCHEMA_VERSION
except Exception:  # pragma: no cover
    SCHEMA_NAME = "gb_policy"
    SCHEMA_VERSION = 0
    DDL = []  # type: ignore
