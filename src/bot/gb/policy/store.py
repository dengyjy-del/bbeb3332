# src/bot/gb/policy/store.py
from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
import time
import uuid
from dataclasses import asdict, fields, is_dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Union

from .schema import SCHEMA_VERSION, schema_ddl
from .types import Candidate, PolicyAction, Ticket, TicketEvent

logger = logging.getLogger(__name__)

JsonLike = Union[Dict[str, Any], List[Any], str, int, float, bool, None]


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


def _json_dumps(v: Any) -> str:
    try:
        return json.dumps(v, ensure_ascii=False, separators=(",", ":"))
    except Exception:
        try:
            return json.dumps(str(v), ensure_ascii=False, separators=(",", ":"))
        except Exception:
            return "{}"


def _json_loads(s: Any) -> Any:
    if s is None:
        return None
    if isinstance(s, (dict, list)):
        return s
    try:
        ss = str(s)
    except Exception:
        return None
    ss = ss.strip()
    if not ss:
        return None
    try:
        return json.loads(ss)
    except Exception:
        return ss


def _obj_to_dict(obj: Any) -> Dict[str, Any]:
    if obj is None:
        return {}
    if isinstance(obj, dict):
        return dict(obj)
    try:
        if is_dataclass(obj):
            return asdict(obj)
    except Exception:
        pass

    out: Dict[str, Any] = {}
    for k in dir(obj):
        if k.startswith("_"):
            continue
        try:
            v = getattr(obj, k)
        except Exception:
            continue
        if callable(v):
            continue
        out[k] = v
    return out


def _enum_to_str(v: Any) -> str:
    if v is None:
        return ""
    try:
        if hasattr(v, "value"):
            return str(getattr(v, "value"))
    except Exception:
        pass
    return _to_str(v)


def _project_root_from_here(here: Path) -> Path:
    """
    Resolve *project root* robustly (same contract as dataset/trainer/monitor):

    Strategy:
      1) Walk parents to find directory named 'src'; project root is its parent.
      2) Fallback to typical layout indexing.
      3) Fallback: current working directory.
    """
    try:
        hr = here.resolve()
    except Exception:
        hr = here

    try:
        for p in [hr] + list(hr.parents):
            if p.name == "src" and p.parent is not None:
                return p.parent.resolve()
    except Exception:
        pass

    # Typical layout:
    #   <root>/src/bot/gb/policy/store.py
    # parents: [0]=policy, [1]=gb, [2]=bot, [3]=src, [4]=root
    try:
        return hr.parents[4].resolve()
    except Exception:
        return Path.cwd().resolve()


def _normalize_rel_strip_src(raw: str) -> str:
    """
    If a RELATIVE path starts with 'src/' or '.\\src\\', strip that prefix.
    Defensive guard to prevent accidental usage of src/data/... instead of data/...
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


def _resolve_db_path_from_project_root(db_path: Union[str, Path]) -> Path:
    """
    IMPORTANT: resolve relative DB paths from PROJECT ROOT (not from src/ and not from CWD).
    This must align with GradientStore/Trainer/Monitor.
    """
    raw = str(db_path or "").strip()
    if not raw:
        raw = "data/gb_trading.sqlite"

    raw = _normalize_rel_strip_src(raw)
    expanded = os.path.expandvars(raw)
    p = Path(expanded).expanduser()

    if p.is_absolute():
        return p.resolve()

    root = _project_root_from_here(Path(__file__))
    return (root / p).resolve()


def _dataclass_from_row(dc_type: Any, row: sqlite3.Row) -> Any:
    """
    Create dataclass instance from sqlite row, ignoring unknown columns.
    Also parses *_json fields into python objects when destination field exists.
    """
    try:
        allowed = {f.name for f in fields(dc_type)}
    except Exception:
        allowed = set()

    data: Dict[str, Any] = {}
    for k in row.keys():
        if allowed and k not in allowed:
            continue
        v = row[k]
        if k.endswith("_json"):
            v = _json_loads(v)
        data[k] = v

    # Best-effort coercions for common fields
    if "created_ts" in data:
        data["created_ts"] = _to_float(data.get("created_ts"), 0.0)
    if "opened_ts" in data:
        data["opened_ts"] = _to_float(data.get("opened_ts"), 0.0)
    if "updated_ts" in data:
        data["updated_ts"] = _to_float(data.get("updated_ts"), 0.0)
    if "expires_ts" in data:
        data["expires_ts"] = _to_float(data.get("expires_ts"), 0.0)
    if "closed_ts" in data and data.get("closed_ts") is not None:
        data["closed_ts"] = _to_float(data.get("closed_ts"), 0.0)

    try:
        return dc_type(**data)
    except Exception:
        # Fallback: return raw dict
        return data


class GBPolicyStore:
    """
    SQLite store for:
      - candidates (shadow)
      - tickets (one active per symbol)
      - ticket events (append-only)
      - policy training samples (optional)

    Design goals:
      - unified DB path resolution from PROJECT ROOT (same as GradientStore)
      - safe, loud logging on DB issues
      - no destructive migrations (only create / add in future)
      - thread-safe (single connection protected by a lock)
    """

    def __init__(self, db_path: Union[str, Path], *, sqlite_timeout_s: float = 30.0) -> None:
        # Keep the raw input for diagnostics, but always operate on resolved canonical path.
        self._db_path_raw = str(db_path)
        self._db_path = _resolve_db_path_from_project_root(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)

        self._log = logging.getLogger("gb.policy.store")
        self._lock = threading.RLock()

        self._conn = sqlite3.connect(
            str(self._db_path),
            timeout=float(max(1.0, sqlite_timeout_s)),
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row

        self._apply_pragmas()
        self.ensure_schema()

        try:
            self._log.info(
                "GBPolicyStore init: db_path_raw=%s resolved_db=%s",
                self._db_path_raw,
                str(self._db_path),
            )
        except Exception:
            pass

    @property
    def db_path(self) -> Path:
        # Expose the resolved path (source of truth).
        return self._db_path

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except Exception:
                pass

    def _apply_pragmas(self) -> None:
        # Best-effort pragmas suitable for a single-writer-ish bot workload.
        # If any pragma fails (older SQLite), we don't crash.
        pragmas = [
            ("journal_mode", "WAL"),
            ("synchronous", "NORMAL"),
            ("foreign_keys", "ON"),
            ("temp_store", "MEMORY"),
            ("busy_timeout", "5000"),
        ]
        with self._lock:
            cur = self._conn.cursor()
            for k, v in pragmas:
                try:
                    cur.execute(f"PRAGMA {k}={v};")
                except Exception:
                    continue
            try:
                cur.close()
            except Exception:
                pass

    def _exec(self, sql: str, params: Sequence[Any] = ()) -> sqlite3.Cursor:
        cur = self._conn.cursor()
        cur.execute(sql, params)
        return cur

    def _execmany(self, sql: str, seq: Iterable[Sequence[Any]]) -> None:
        cur = self._conn.cursor()
        cur.executemany(sql, seq)
        cur.close()

    def _transaction(self) -> sqlite3.Cursor:
        cur = self._conn.cursor()
        cur.execute("BEGIN;")
        return cur

    def ensure_schema(self) -> None:
        stmts = schema_ddl()
        if not stmts:
            return

        with self._lock:
            cur = None
            try:
                cur = self._transaction()
                for s in stmts:
                    cur.execute(s)
                # Update schema_version marker loudly (idempotent)
                cur.execute(
                    """
                    INSERT INTO gb_policy_meta(key, value, updated_ts)
                    VALUES ('schema_version', ?, ?)
                    ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_ts=excluded.updated_ts;
                    """,
                    (str(int(SCHEMA_VERSION)), _now_ts()),
                )
                self._conn.commit()
                self._log.info("GBPolicyStore schema ensured (db=%s version=%s)", self._db_path, SCHEMA_VERSION)
            except Exception as e:  # noqa: BLE001
                try:
                    self._conn.rollback()
                except Exception:
                    pass
                self._log.exception("GBPolicyStore ensure_schema FAILED (db=%s): %s", self._db_path, e)
                raise
            finally:
                try:
                    if cur is not None:
                        cur.close()
                except Exception:
                    pass

    # ============================================================
    # Candidates
    # ============================================================

    def insert_candidate(self, candidate: Union[Candidate, Dict[str, Any]]) -> str:
        """
        Inserts a shadow candidate into gb_candidates.
        If candidate_id already exists, we keep existing row (idempotent).
        Returns candidate_id.
        """
        c = _obj_to_dict(candidate)

        candidate_id = _to_str(c.get("candidate_id")) or _uuid()
        symbol = _to_str(c.get("symbol")).upper()
        side = _to_str(c.get("side")).upper() or "LONG"

        horizon_minutes = _to_int(c.get("horizon_minutes"), 0)
        tp_pct = _to_float(c.get("tp_pct"), 0.0)
        sl_pct = _to_float(c.get("sl_pct"), 0.0)

        score = _to_float(c.get("score"), 0.0)
        edge = _to_float(c.get("edge"), 0.0)
        confidence = _to_float(c.get("confidence"), 0.0)

        ref_price = c.get("ref_price", None)
        if ref_price is not None:
            ref_price = _to_float(ref_price, 0.0)

        episode_key = _to_str(c.get("episode_key")) or None
        episode_id = c.get("episode_id", None)
        if episode_id is not None:
            episode_id = _to_int(episode_id, 0)

        model_name = _to_str(c.get("model_name")) or None
        model_version = _to_str(c.get("model_version")) or None
        features_version = _to_str(c.get("features_version")) or None

        created_ts = _to_float(c.get("created_ts"), _now_ts())

        meta = c.get("meta_json", None)
        if meta is None:
            meta = c.get("meta", None)
        meta_json = _json_dumps(meta) if meta is not None else None

        sql = """
        INSERT OR IGNORE INTO gb_candidates(
            candidate_id, symbol, side,
            horizon_minutes, tp_pct, sl_pct,
            score, edge, confidence,
            ref_price,
            episode_key, episode_id,
            model_name, model_version, features_version,
            created_ts, meta_json
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?);
        """

        with self._lock:
            try:
                cur = self._exec(
                    sql,
                    (
                        candidate_id,
                        symbol,
                        side,
                        horizon_minutes,
                        tp_pct,
                        sl_pct,
                        score,
                        edge,
                        confidence,
                        ref_price,
                        episode_key,
                        episode_id,
                        model_name,
                        model_version,
                        features_version,
                        created_ts,
                        meta_json,
                    ),
                )
                self._conn.commit()
                inserted = cur.rowcount > 0
                cur.close()
                if inserted:
                    self._log.debug("insert_candidate OK symbol=%s side=%s id=%s", symbol, side, candidate_id)
                else:
                    self._log.debug("insert_candidate IGNORE_DUP symbol=%s side=%s id=%s", symbol, side, candidate_id)
                return candidate_id
            except Exception as e:  # noqa: BLE001
                try:
                    self._conn.rollback()
                except Exception:
                    pass
                self._log.exception(
                    "insert_candidate FAILED symbol=%s side=%s candidate_id=%s err=%s",
                    symbol,
                    side,
                    candidate_id,
                    e,
                )
                raise

    # ============================================================
    # Tickets
    # ============================================================

    def get_active_ticket(self, symbol: str) -> Optional[Ticket]:
        sym = _to_str(symbol).upper()
        if not sym:
            return None

        sql = """
        SELECT *
        FROM gb_tickets
        WHERE symbol = ? AND status = 'ACTIVE'
        ORDER BY updated_ts DESC
        LIMIT 1;
        """

        with self._lock:
            try:
                cur = self._exec(sql, (sym,))
                row = cur.fetchone()
                cur.close()
                if row is None:
                    return None
                return _dataclass_from_row(Ticket, row)
            except Exception as e:  # noqa: BLE001
                self._log.exception("get_active_ticket FAILED symbol=%s err=%s", sym, e)
                return None

    def upsert_ticket(self, ticket: Union[Ticket, Dict[str, Any]]) -> str:
        """
        Upsert gb_tickets row by ticket_id.
        Enforces "one ACTIVE per symbol" via partial unique index:
          - if inserting ACTIVE and an ACTIVE already exists for symbol, we update the existing ACTIVE ticket instead
            (and return its ticket_id), with a loud warning.
        Returns resulting ticket_id.
        """
        t = _obj_to_dict(ticket)

        ticket_id = _to_str(t.get("ticket_id")) or _uuid()
        symbol = _to_str(t.get("symbol")).upper()
        side = _to_str(t.get("side")).upper() or "LONG"
        status = _to_str(t.get("status")).upper() or "ACTIVE"

        horizon_minutes = _to_int(t.get("horizon_minutes"), 0)

        opened_ts = _to_float(t.get("opened_ts"), _now_ts())
        updated_ts = _to_float(t.get("updated_ts"), _now_ts())
        expires_ts = _to_float(t.get("expires_ts"), opened_ts + float(max(0, horizon_minutes)) * 60.0)

        tp_pct = _to_float(t.get("tp_pct"), 0.0)
        sl_pct = _to_float(t.get("sl_pct"), 0.0)

        ref_price = t.get("ref_price", None)
        if ref_price is not None:
            ref_price = _to_float(ref_price, 0.0)

        opened_by_candidate_id = _to_str(t.get("opened_by_candidate_id")) or None
        last_candidate_id = _to_str(t.get("last_candidate_id")) or None

        closed_ts = t.get("closed_ts", None)
        if closed_ts is not None:
            closed_ts = _to_float(closed_ts, _now_ts())

        close_reason = _to_str(t.get("close_reason")) or None

        close_meta = t.get("close_meta_json", None)
        if close_meta is None:
            close_meta = t.get("close_meta", None)
        close_meta_json = _json_dumps(close_meta) if close_meta is not None else None

        meta = t.get("meta_json", None)
        if meta is None:
            meta = t.get("meta", None)
        meta_json = _json_dumps(meta) if meta is not None else None

        sql_exists = "SELECT 1 FROM gb_tickets WHERE ticket_id = ? LIMIT 1;"
        sql_insert = """
        INSERT INTO gb_tickets(
            ticket_id, symbol, side, status,
            horizon_minutes, opened_ts, updated_ts, expires_ts,
            tp_pct, sl_pct, ref_price,
            opened_by_candidate_id, last_candidate_id,
            closed_ts, close_reason, close_meta_json,
            meta_json
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?);
        """
        sql_update = """
        UPDATE gb_tickets SET
            symbol = ?,
            side = ?,
            status = ?,
            horizon_minutes = ?,
            opened_ts = ?,
            updated_ts = ?,
            expires_ts = ?,
            tp_pct = ?,
            sl_pct = ?,
            ref_price = ?,
            opened_by_candidate_id = ?,
            last_candidate_id = ?,
            closed_ts = ?,
            close_reason = ?,
            close_meta_json = ?,
            meta_json = ?
        WHERE ticket_id = ?;
        """
        sql_update_by_ticket_id = sql_update  # clarity alias

        with self._lock:
            try:
                cur = self._exec(sql_exists, (ticket_id,))
                exists = cur.fetchone() is not None
                cur.close()

                if exists:
                    cur2 = self._exec(
                        sql_update_by_ticket_id,
                        (
                            symbol,
                            side,
                            status,
                            horizon_minutes,
                            opened_ts,
                            updated_ts,
                            expires_ts,
                            tp_pct,
                            sl_pct,
                            ref_price,
                            opened_by_candidate_id,
                            last_candidate_id,
                            closed_ts,
                            close_reason,
                            close_meta_json,
                            meta_json,
                            ticket_id,
                        ),
                    )
                    self._conn.commit()
                    cur2.close()
                    self._log.debug(
                        "upsert_ticket UPDATE ticket_id=%s symbol=%s status=%s side=%s",
                        ticket_id,
                        symbol,
                        status,
                        side,
                    )
                    return ticket_id

                # try INSERT
                try:
                    cur3 = self._exec(
                        sql_insert,
                        (
                            ticket_id,
                            symbol,
                            side,
                            status,
                            horizon_minutes,
                            opened_ts,
                            updated_ts,
                            expires_ts,
                            tp_pct,
                            sl_pct,
                            ref_price,
                            opened_by_candidate_id,
                            last_candidate_id,
                            closed_ts,
                            close_reason,
                            close_meta_json,
                            meta_json,
                        ),
                    )
                    self._conn.commit()
                    cur3.close()
                    self._log.debug(
                        "upsert_ticket INSERT ticket_id=%s symbol=%s status=%s side=%s",
                        ticket_id,
                        symbol,
                        status,
                        side,
                    )
                    return ticket_id
                except sqlite3.IntegrityError as ie:
                    # Most important case: ACTIVE per symbol conflict
                    msg = str(ie)
                    if status == "ACTIVE":
                        existing = self.get_active_ticket(symbol)
                        if existing is not None and getattr(existing, "ticket_id", None):
                            existing_id = _to_str(getattr(existing, "ticket_id"))
                            self._log.warning(
                                "upsert_ticket ACTIVE_CONFLICT symbol=%s requested_ticket_id=%s -> updating existing_active_ticket_id=%s (err=%s)",
                                symbol,
                                ticket_id,
                                existing_id,
                                msg,
                            )
                            # Preserve opened_ts if caller gave nonsense/0
                            ex_opened_ts = _to_float(getattr(existing, "opened_ts", 0.0), 0.0) or opened_ts
                            # Update existing ACTIVE row in-place
                            cur4 = self._exec(
                                sql_update_by_ticket_id,
                                (
                                    symbol,
                                    side,
                                    "ACTIVE",
                                    horizon_minutes,
                                    ex_opened_ts,
                                    updated_ts,
                                    expires_ts,
                                    tp_pct,
                                    sl_pct,
                                    ref_price,
                                    opened_by_candidate_id
                                    or _to_str(getattr(existing, "opened_by_candidate_id", None))
                                    or None,
                                    last_candidate_id,
                                    None,  # closed_ts
                                    None,  # close_reason
                                    None,  # close_meta_json
                                    meta_json,
                                    existing_id,
                                ),
                            )
                            self._conn.commit()
                            cur4.close()
                            return existing_id

                    # other integrity errors are real problems
                    raise

            except Exception as e:  # noqa: BLE001
                try:
                    self._conn.rollback()
                except Exception:
                    pass
                self._log.exception(
                    "upsert_ticket FAILED symbol=%s ticket_id=%s status=%s side=%s err=%s",
                    symbol,
                    ticket_id,
                    status,
                    side,
                    e,
                )
                raise

    # ============================================================
    # Events
    # ============================================================

    def append_event(self, event: Union[TicketEvent, Dict[str, Any]]) -> str:
        """
        Append-only insert to gb_ticket_events.
        Returns event_id.
        """
        e = _obj_to_dict(event)

        event_id = _to_str(e.get("event_id")) or _uuid()
        ticket_id = _to_str(e.get("ticket_id")) or None
        symbol = _to_str(e.get("symbol")).upper()

        action = e.get("action")
        action_s = _enum_to_str(action).upper() or "IGNORE"

        ts = _to_float(e.get("ts"), _now_ts())

        reason = _to_str(e.get("reason")) or None
        text = _to_str(e.get("text")) or None

        candidate_id = _to_str(e.get("candidate_id")) or None

        data = e.get("data_json", None)
        if data is None:
            data = e.get("data", None)
        data_json = _json_dumps(data) if data is not None else None

        sql = """
        INSERT OR IGNORE INTO gb_ticket_events(
            event_id, ticket_id, symbol, action, ts,
            reason, text,
            candidate_id, data_json
        ) VALUES (?,?,?,?,?,?,?,?,?);
        """

        with self._lock:
            try:
                cur = self._exec(
                    sql,
                    (
                        event_id,
                        ticket_id,
                        symbol,
                        action_s,
                        ts,
                        reason,
                        text,
                        candidate_id,
                        data_json,
                    ),
                )
                self._conn.commit()
                inserted = cur.rowcount > 0
                cur.close()

                if inserted:
                    self._log.debug(
                        "append_event OK symbol=%s ticket_id=%s action=%s event_id=%s",
                        symbol,
                        ticket_id or "na",
                        action_s,
                        event_id,
                    )
                else:
                    self._log.debug(
                        "append_event IGNORE_DUP symbol=%s ticket_id=%s action=%s event_id=%s",
                        symbol,
                        ticket_id or "na",
                        action_s,
                        event_id,
                    )
                return event_id
            except Exception as ex:  # noqa: BLE001
                try:
                    self._conn.rollback()
                except Exception:
                    pass
                self._log.exception(
                    "append_event FAILED symbol=%s ticket_id=%s action=%s event_id=%s err=%s",
                    symbol,
                    ticket_id or "na",
                    action_s,
                    event_id,
                    ex,
                )
                raise

    def list_ticket_events(self, ticket_id: str) -> List[Dict[str, Any]]:
        """
        NEW (Step 2.2): read all events for a ticket in chronological order.

        Returns: List[dict] with parsed JSON payload:
          - data_json is parsed into python object and also mirrored into key "data"
            so TicketEngine can do event["data"] as planned.
        """
        tid = _to_str(ticket_id)
        if not tid:
            return []

        sql = """
        SELECT
            event_id, ticket_id, symbol, action, ts,
            reason, text,
            candidate_id, data_json
        FROM gb_ticket_events
        WHERE ticket_id = ?
        ORDER BY ts ASC;
        """

        with self._lock:
            try:
                cur = self._exec(sql, (tid,))
                rows = cur.fetchall()
                cur.close()

                out: List[Dict[str, Any]] = []
                for r in rows:
                    d = dict(r)
                    parsed = _json_loads(d.get("data_json"))
                    d["data_json"] = parsed
                    d["data"] = parsed  # convenience alias for TicketEngine
                    # best-effort coercions
                    d["ts"] = _to_float(d.get("ts"), 0.0)
                    d["action"] = _to_str(d.get("action")).upper()
                    d["symbol"] = _to_str(d.get("symbol")).upper()
                    d["ticket_id"] = _to_str(d.get("ticket_id"))
                    d["event_id"] = _to_str(d.get("event_id"))
                    out.append(d)

                self._log.debug("list_ticket_events OK ticket_id=%s rows=%s", tid, len(out))
                return out
            except Exception as e:  # noqa: BLE001
                self._log.exception("list_ticket_events FAILED ticket_id=%s err=%s", tid, e)
                return []

    # ============================================================
    # Policy dataset (optional training)
    # ============================================================

    def build_policy_dataset(
        self,
        *,
        limit: int = 5000,
        since_ts: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """
        Builds a dataset for meta-policy training.

        Current implementation is conservative and generic:
          - reads rows from gb_policy_training if present
          - parses JSON columns
        This stays stable even before Phase D (outcomes enrichment).

        Returns list[dict] rows.
        """
        lim = int(max(1, limit))
        params: List[Any] = []
        where = ""
        if since_ts is not None:
            where = "WHERE created_ts >= ?"
            params.append(float(since_ts))

        sql = f"""
        SELECT
            sample_id, created_ts,
            symbol, ticket_id, event_id,
            action, utility, weight,
            features_json, meta_json
        FROM gb_policy_training
        {where}
        ORDER BY created_ts DESC
        LIMIT ?;
        """
        params.append(lim)

        with self._lock:
            try:
                cur = self._exec(sql, tuple(params))
                rows = cur.fetchall()
                cur.close()

                out: List[Dict[str, Any]] = []
                for r in rows:
                    d = dict(r)
                    d["features_json"] = _json_loads(d.get("features_json"))
                    d["meta_json"] = _json_loads(d.get("meta_json"))
                    out.append(d)

                self._log.debug(
                    "build_policy_dataset OK rows=%s since_ts=%s",
                    len(out),
                    "na" if since_ts is None else float(since_ts),
                )
                return out
            except Exception as e:  # noqa: BLE001
                self._log.exception("build_policy_dataset FAILED err=%s", e)
                return []

    def insert_policy_training_sample(
        self,
        *,
        sample_id: Optional[str] = None,
        created_ts: Optional[float] = None,
        symbol: Optional[str] = None,
        ticket_id: Optional[str] = None,
        event_id: Optional[str] = None,
        action: Optional[Union[str, PolicyAction]] = None,
        utility: Optional[float] = None,
        weight: Optional[float] = None,
        features: Optional[JsonLike] = None,
        meta: Optional[JsonLike] = None,
    ) -> str:
        """
        Optional helper: write one row into gb_policy_training.

        Step 2.1: insertion is idempotent (INSERT OR IGNORE) and now logs on DEBUG:
          - OK (inserted)
          - IGNORE_DUP (sample_id already exists)
        """
        sid = _to_str(sample_id) or _uuid()
        cts = float(_now_ts() if created_ts is None else created_ts)
        sym = _to_str(symbol).upper() if symbol else None
        tid = _to_str(ticket_id) or None
        eid = _to_str(event_id) or None
        act = _enum_to_str(action).upper() if action is not None else None

        util = None if utility is None else _to_float(utility, 0.0)
        w = None if weight is None else _to_float(weight, 1.0)

        features_json = _json_dumps(features) if features is not None else None
        meta_json = _json_dumps(meta) if meta is not None else None

        sql = """
        INSERT OR IGNORE INTO gb_policy_training(
            sample_id, created_ts,
            symbol, ticket_id, event_id,
            action, utility, weight,
            features_json, meta_json
        ) VALUES (?,?,?,?,?,?,?,?,?,?);
        """

        with self._lock:
            try:
                cur = self._exec(
                    sql,
                    (
                        sid,
                        cts,
                        sym,
                        tid,
                        eid,
                        act,
                        util,
                        w,
                        features_json,
                        meta_json,
                    ),
                )
                self._conn.commit()
                inserted = cur.rowcount > 0
                cur.close()

                if inserted:
                    self._log.debug(
                        "insert_policy_training_sample OK sample_id=%s symbol=%s ticket_id=%s event_id=%s action=%s",
                        sid,
                        sym or "na",
                        tid or "na",
                        eid or "na",
                        act or "na",
                    )
                else:
                    self._log.debug(
                        "insert_policy_training_sample IGNORE_DUP sample_id=%s symbol=%s ticket_id=%s event_id=%s action=%s",
                        sid,
                        sym or "na",
                        tid or "na",
                        eid or "na",
                        act or "na",
                    )

                return sid
            except Exception as e:  # noqa: BLE001
                try:
                    self._conn.rollback()
                except Exception:
                    pass
                self._log.exception(
                    "insert_policy_training_sample FAILED sample_id=%s symbol=%s ticket_id=%s action=%s err=%s",
                    sid,
                    sym or "na",
                    tid or "na",
                    act or "na",
                    e,
                )
                raise
