# src/bot/gb/policy/schema.py
from __future__ import annotations

"""
SQLite DDL for GB policy/tickets subsystem.

Tables (same sqlite as gradient_store, per design):
  - gb_candidates: shadow candidates produced by GBPredictor (or equivalent)
  - gb_tickets: one ACTIVE ticket per symbol + historical CLOSED tickets
  - gb_ticket_events: append-only event log (OPEN/UPDATE/FLIP/CLOSE/IGNORE)
  - gb_policy_training: optional samples table for meta-policy training

Notes:
  - We store flexible payloads as JSON TEXT (meta_json / data_json / features_json).
  - We use a PARTIAL UNIQUE INDEX to enforce "max 1 ACTIVE ticket per symbol".
  - No destructive migrations here (no DROP). store.py should apply ALTERs if needed later.
"""

SCHEMA_NAME = "gb_policy"
SCHEMA_VERSION = 1


DDL: list[str] = [
    # ---- schema metadata ----
    """
    CREATE TABLE IF NOT EXISTS gb_policy_meta (
        key         TEXT PRIMARY KEY,
        value       TEXT NOT NULL,
        updated_ts  REAL NOT NULL
    );
    """,
    """
    INSERT OR IGNORE INTO gb_policy_meta(key, value, updated_ts)
    VALUES ('schema_version', '1', strftime('%s','now'));
    """,

    # ---- candidates (shadow) ----
    """
    CREATE TABLE IF NOT EXISTS gb_candidates (
        candidate_id        TEXT PRIMARY KEY,
        symbol              TEXT NOT NULL,
        side                TEXT NOT NULL,

        horizon_minutes     INTEGER NOT NULL DEFAULT 0,
        tp_pct              REAL NOT NULL DEFAULT 0.0,
        sl_pct              REAL NOT NULL DEFAULT 0.0,

        score               REAL NOT NULL DEFAULT 0.0,
        edge                REAL NOT NULL DEFAULT 0.0,
        confidence          REAL NOT NULL DEFAULT 0.0,

        ref_price           REAL,

        episode_key         TEXT,
        episode_id          INTEGER,

        model_name          TEXT,
        model_version       TEXT,
        features_version    TEXT,

        created_ts          REAL NOT NULL,
        meta_json           TEXT
    );
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_gb_candidates_symbol_ts
    ON gb_candidates(symbol, created_ts);
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_gb_candidates_episode_key
    ON gb_candidates(episode_key);
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_gb_candidates_score
    ON gb_candidates(score);
    """,

    # ---- tickets (ideas) ----
    """
    CREATE TABLE IF NOT EXISTS gb_tickets (
        ticket_id                TEXT PRIMARY KEY,
        symbol                   TEXT NOT NULL,
        side                     TEXT NOT NULL,
        status                   TEXT NOT NULL,            -- 'ACTIVE'|'CLOSED'

        horizon_minutes          INTEGER NOT NULL DEFAULT 0,
        opened_ts                REAL NOT NULL,
        updated_ts               REAL NOT NULL,
        expires_ts               REAL NOT NULL,

        tp_pct                   REAL NOT NULL DEFAULT 0.0,
        sl_pct                   REAL NOT NULL DEFAULT 0.0,
        ref_price                REAL,

        opened_by_candidate_id   TEXT,
        last_candidate_id        TEXT,

        closed_ts                REAL,
        close_reason             TEXT,
        close_meta_json          TEXT,

        meta_json                TEXT
    );
    """,
    # Enforce: max 1 ACTIVE ticket per symbol (SQLite partial unique index)
    """
    CREATE UNIQUE INDEX IF NOT EXISTS uq_gb_tickets_active_symbol
    ON gb_tickets(symbol)
    WHERE status = 'ACTIVE';
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_gb_tickets_symbol_status_updated
    ON gb_tickets(symbol, status, updated_ts);
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_gb_tickets_expires_ts
    ON gb_tickets(expires_ts);
    """,

    # ---- ticket events (append-only) ----
    """
    CREATE TABLE IF NOT EXISTS gb_ticket_events (
        event_id        TEXT PRIMARY KEY,
        ticket_id       TEXT,
        symbol          TEXT NOT NULL,

        action          TEXT NOT NULL,          -- PolicyAction: IGNORE/OPEN/UPDATE/FLIP/CLOSE
        ts              REAL NOT NULL,

        reason          TEXT,
        text            TEXT,

        candidate_id    TEXT,
        data_json       TEXT
    );
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_gb_ticket_events_ticket_ts
    ON gb_ticket_events(ticket_id, ts);
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_gb_ticket_events_symbol_ts
    ON gb_ticket_events(symbol, ts);
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_gb_ticket_events_action
    ON gb_ticket_events(action);
    """,

    # ---- optional: meta-policy training samples ----
    """
    CREATE TABLE IF NOT EXISTS gb_policy_training (
        sample_id       TEXT PRIMARY KEY,

        created_ts      REAL NOT NULL,

        symbol          TEXT,
        ticket_id       TEXT,
        event_id        TEXT,

        action          TEXT,                  -- action taken / label class
        utility         REAL,                  -- realized utility/return label (optional)
        weight          REAL,                  -- sample weight (optional)

        features_json   TEXT,                  -- model features (json)
        meta_json       TEXT                   -- any extra debug/attribution (json)
    );
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_gb_policy_training_symbol_ts
    ON gb_policy_training(symbol, created_ts);
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_gb_policy_training_ticket
    ON gb_policy_training(ticket_id);
    """,
]


def schema_ddl() -> list[str]:
    """
    Returns the list of SQL statements to create schema objects.
    store.py should execute these in a transaction (best-effort).
    """
    out: list[str] = []
    for s in DDL:
        ss = (s or "").strip()
        if ss:
            out.append(ss)
    return out
