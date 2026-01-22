# src/bot/gb/monitor.py
from __future__ import annotations

import logging
import sqlite3
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, Optional, Tuple

logger = logging.getLogger(__name__)

_EPS = 1e-12

# FIX (db is locked): increase connect timeout + busy_timeout + WAL
_SQLITE_CONNECT_TIMEOUT_S = 30.0
_SQLITE_BUSY_TIMEOUT_MS = 30000


def _utc_now_ms() -> int:
    return int(time.time() * 1000)


def _si(x: Any, default: int = 0) -> int:
    try:
        if x is None or isinstance(x, bool):
            return int(default)
        return int(float(x))
    except Exception:
        return int(default)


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


def _pct_to_bps(pct: float) -> int:
    # 1.00% => 100 bps; store int to avoid float joins
    return int(round(float(pct) * 100.0))


def _safe_div(a: float, b: float) -> float:
    bb = float(b)
    if abs(bb) <= _EPS:
        return 0.0
    return float(a) / bb


def _get_attr(obj: Any, name: str, default: Any = None) -> Any:
    """
    Safe attribute access for both dict-like and object-like results.
    """
    if obj is None:
        return default
    try:
        if isinstance(obj, dict):
            return obj.get(name, default)
    except Exception:
        pass
    try:
        return getattr(obj, name, default)
    except Exception:
        return default


# ============================================================
# Router import contract
# ============================================================

@dataclass
class GBTradeRecord:
    """
    Router -> Monitor contract.
    Router imports GBTradeRecord from bot.gb.monitor.

    This dataclass must remain stable and accept:
      - episode_key (str)
      - bot_level (str like "gb60"/"gb70"/"gb90" or int-like)
      - basic trade fields + optional two-stage fields (p_touch/p_win_cond)
    """
    episode_key: str
    bot_level: str  # "gb60"/"gb70"/"gb90" (or "60")

    symbol: str
    scenario: str
    timestamp_ms: int

    horizon_minutes: int
    side: str  # "long" / "short"
    tp_pct: float
    sl_pct: float

    p_win: Optional[float] = None
    # Two-stage (optional)
    p_touch: Optional[float] = None
    p_win_cond: Optional[float] = None

    entry_price: Optional[float] = None
    tp_price: Optional[float] = None
    sl_price: Optional[float] = None
    model_version: Optional[str] = None

    created_at_ms: int = field(default_factory=_utc_now_ms)

    # later resolution fields (optional / informational)
    resolved: int = 0
    realized_win: Optional[int] = None
    realized_reason: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict)


# ============================================================
# Existing monitor data structures
# ============================================================

@dataclass
class GBSignalKey:
    symbol: str
    scenario: str
    timestamp_ms: int


@dataclass
class GBSignalRecord:
    id: int
    bot_level: int  # 60/70/90
    symbol: str
    scenario: str
    timestamp_ms: int
    horizon_minutes: int
    side: str  # "long" / "short"
    tp_bps: int
    sl_bps: int

    p_win: Optional[float]
    p_touch: Optional[float]
    p_win_cond: Optional[float]

    entry_price: Optional[float]
    tp_price: Optional[float]
    sl_price: Optional[float]
    model_version: Optional[str]
    created_at_ms: int
    resolved: int
    realized_win: Optional[int]
    realized_reason: Optional[str]


@dataclass
class GBRollingStats:
    bot_level: int
    window_n: int
    resolved_n: int
    wins: int
    winrate: float
    last_resolved_at_ms: Optional[int]


@dataclass
class GBTriggerDecision:
    bot_level: int
    should_retrain: bool
    reason: str
    stats: Optional[GBRollingStats]


# ============================================================
# Diagnostics (labeler visibility)
# ============================================================

@dataclass
class GBLabelerDiag:
    """
    Diagnostic counters to make it obvious whether labeler writes are happening.

    Expected wiring:
      - labeler calls monitor.report_outcomes_insert(ok=..., exc=...)
      - labeler calls monitor.report_barrier_insert(ok=..., exc=...)
    """
    outcomes_insert_ok: int = 0
    outcomes_insert_fail: int = 0
    outcomes_last_exception: Optional[str] = None
    outcomes_last_exception_at_ms: Optional[int] = None

    barrier_insert_ok: int = 0
    barrier_insert_fail: int = 0
    barrier_last_exception: Optional[str] = None
    barrier_last_exception_at_ms: Optional[int] = None


# ============================================================
# Diagnostics (trading branch visibility)
# ============================================================

@dataclass
class GBTradingDiag:
    """
    Trade-branch diagnostics (gb_trading) to answer: "why aren't we sending?"

    This is intentionally decoupled from router internals: router can optionally call
    report_trading_route_result(...) with either a dict-like or object-like payload.

    What we track:
      - total decisions, sent, dropped, errors
      - drop reasons histogram
      - action histogram
      - last decision details (action/reason/symbol/episode_key)
      - latency (decision + send) as rolling windows + EMAs
    """
    enabled: Optional[bool] = None

    decisions_total: int = 0
    sent: int = 0
    dropped: int = 0
    errors: int = 0

    last_action: Optional[str] = None
    last_reason: Optional[str] = None
    last_symbol: Optional[str] = None
    last_episode_key: Optional[str] = None

    last_decision_at_ms: Optional[int] = None
    last_sent_at_ms: Optional[int] = None
    last_drop_at_ms: Optional[int] = None
    last_error_at_ms: Optional[int] = None
    last_error: Optional[str] = None

    # histograms
    drop_reasons: Dict[str, int] = field(default_factory=dict)
    actions: Dict[str, int] = field(default_factory=dict)

    # rolling latency windows (ms)
    decision_latency_ms: Deque[int] = field(default_factory=lambda: deque(maxlen=200))
    send_latency_ms: Deque[int] = field(default_factory=lambda: deque(maxlen=200))
    total_latency_ms: Deque[int] = field(default_factory=lambda: deque(maxlen=200))

    # EMAs (ms)
    decision_latency_ema_ms: Optional[float] = None
    send_latency_ema_ms: Optional[float] = None
    total_latency_ema_ms: Optional[float] = None

    # log throttling
    last_summary_log_at_ms: Optional[int] = None


def _ema(prev: Optional[float], value: float, alpha: float = 0.2) -> float:
    if prev is None:
        return float(value)
    return float(prev) * (1.0 - float(alpha)) + float(value) * float(alpha)


def _deque_stats_ms(xs: Deque[int]) -> Dict[str, Optional[float]]:
    if not xs:
        return {"n": 0, "avg_ms": None, "p50_ms": None, "p95_ms": None, "max_ms": None}
    arr = sorted(int(v) for v in xs if v is not None)
    n = len(arr)
    if n <= 0:
        return {"n": 0, "avg_ms": None, "p50_ms": None, "p95_ms": None, "max_ms": None}

    avg = sum(arr) / float(n)
    p50 = arr[int(0.50 * (n - 1))]
    p95 = arr[int(0.95 * (n - 1))]
    mx = arr[-1]
    return {"n": int(n), "avg_ms": float(avg), "p50_ms": float(p50), "p95_ms": float(p95), "max_ms": float(mx)}


# ============================================================
# GBMonitor
# ============================================================

class GBMonitor:
    """
    Rolling realized quality + retrain triggers.

    Persists sent GB "trades" into table gb_signals, then resolves them once corresponding
    barrier_labels exist.

    Two-stage support:
      - Store p_win (unconditional final), and p_touch + p_win_cond if provided.

    Diagnostics support:
      - labeler can report insert outcomes to make DB pipeline visibility explicit.
      - router can (optionally) report gb_trading routing results to make it obvious why
        trading ideas were not sent (drop reasons + latencies).
    """

    def __init__(self, settings: Any) -> None:
        self._settings = settings

        gs = getattr(settings, "gradient_store", None)
        self._db_path = str(getattr(gs, "db_path", "data/gradient_store.sqlite"))

        gb = getattr(settings, "gb", None)

        # Rolling quality window
        self._rolling_window = int(getattr(gb, "rolling_window_signals", 200) if gb else 200)
        self._min_signals_for_rolling = int(getattr(gb, "min_signals_for_rolling", 80) if gb else 80)

        # Cooldown between retrain triggers per level
        self._cooldown_hours = float(getattr(gb, "retrain_cooldown_hours", 6.0) if gb else 6.0)

        # Hysteresis floors (realized rolling)
        self._floors = {
            60: float(getattr(gb, "floor_60", 0.55) if gb else 0.55),
            70: float(getattr(gb, "floor_70", 0.60) if gb else 0.60),
            90: float(getattr(gb, "floor_90", 0.80) if gb else 0.80),
        }

        # Conservative rule: ambiguous counts as lose
        self._ambiguous_as_lose = bool(getattr(gb, "ambiguous_as_lose", True) if gb else True)

        # Batch sizes
        self._resolve_batch = int(getattr(gb, "monitor_resolve_batch", 200) if gb else 200)

        # Trading diagnostics logging cadence (seconds)
        self._trading_log_every_seconds = float(getattr(gb, "trading_log_every_seconds", 120.0) if gb else 120.0)

        self._lock = threading.Lock()
        self._conn: Optional[sqlite3.Connection] = None

        # cached schemas (table -> cols)
        self._barrier_cols: Dict[str, str] = {}
        self._outcomes_cols: Dict[str, str] = {}
        self._episodes_cols: Dict[str, str] = {}

        # diagnostics
        self._diag = GBLabelerDiag()
        self._trading_diag = GBTradingDiag()

        # best-effort: reflect config flag in diag
        try:
            gb_trading = getattr(settings, "gb_trading", None)
            self._trading_diag.enabled = bool(getattr(gb_trading, "enabled", None)) if gb_trading is not None else None
        except Exception:
            self._trading_diag.enabled = None

        self._init_db()

    # ============================================================
    # DB init / helpers
    # ============================================================

    def _resolve_db_path(self) -> Path:
        """
        FIX: unified path resolution from PROJECT ROOT (not from src/).

        monitor.py is at: <root>/src/bot/gb/monitor.py
        so parents[3] == <root>
        """
        p = Path(self._db_path)
        if p.is_absolute():
            return p
        project_root = Path(__file__).resolve().parents[3]  # ...\Salesdlya TG GUI
        return (project_root / p).resolve()

    @staticmethod
    def _table_exists(conn: sqlite3.Connection, table: str) -> bool:
        r = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name=? LIMIT 1",
            (table,),
        ).fetchone()
        return r is not None

    @staticmethod
    def _table_columns(conn: sqlite3.Connection, table: str) -> Dict[str, str]:
        try:
            rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
            return {str(r[1]): str(r[2]) for r in rows}
        except Exception:
            return {}

    def _ensure_column(self, conn: sqlite3.Connection, table: str, col: str, col_type: str) -> None:
        cols = self._table_columns(conn, table)
        if col in cols:
            return
        try:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {col_type};")
        except Exception:
            # ignore (concurrent migration / SQLite limitations)
            pass

    def _refresh_schema_cache_locked(self) -> None:
        if self._conn is None:
            return
        self._barrier_cols = (
            self._table_columns(self._conn, "barrier_labels") if self._table_exists(self._conn, "barrier_labels") else {}
        )
        self._outcomes_cols = (
            self._table_columns(self._conn, "outcomes") if self._table_exists(self._conn, "outcomes") else {}
        )
        self._episodes_cols = (
            self._table_columns(self._conn, "episodes") if self._table_exists(self._conn, "episodes") else {}
        )

    @staticmethod
    def _apply_sqlite_pragmas(conn: sqlite3.Connection) -> None:
        """
        Locking hardening:
          - WAL: allows concurrent readers + one writer
          - busy_timeout: wait for locks instead of failing immediately
        """
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
        except Exception:
            pass
        try:
            conn.execute("PRAGMA synchronous=NORMAL;")
        except Exception:
            pass
        try:
            conn.execute(f"PRAGMA busy_timeout={int(_SQLITE_BUSY_TIMEOUT_MS)};")
        except Exception:
            pass

    def _init_db(self) -> None:
        path = self._resolve_db_path()
        path.parent.mkdir(parents=True, exist_ok=True)

        # FIX (db is locked): timeout=30s + WAL + busy_timeout=30000ms
        conn = sqlite3.connect(
            str(path),
            check_same_thread=False,
            timeout=float(_SQLITE_CONNECT_TIMEOUT_S),
        )
        conn.row_factory = sqlite3.Row

        self._apply_sqlite_pragmas(conn)

        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS gb_signals (
              id INTEGER PRIMARY KEY AUTOINCREMENT,

              bot_level INTEGER NOT NULL,

              symbol TEXT NOT NULL,
              scenario TEXT NOT NULL,
              timestamp_ms INTEGER NOT NULL,

              horizon_minutes INTEGER NOT NULL,
              side TEXT NOT NULL,

              tp_bps INTEGER NOT NULL,
              sl_bps INTEGER NOT NULL,

              p_win REAL,
              p_touch REAL,
              p_win_cond REAL,

              entry_price REAL,
              tp_price REAL,
              sl_price REAL,

              model_version TEXT,

              created_at_ms INTEGER NOT NULL,

              resolved INTEGER NOT NULL DEFAULT 0,
              resolved_at_ms INTEGER,
              realized_win INTEGER,
              realized_reason TEXT,

              UNIQUE(bot_level, symbol, scenario, timestamp_ms, horizon_minutes, side, tp_bps, sl_bps)
            );

            CREATE INDEX IF NOT EXISTS idx_gb_signals_resolved_created
              ON gb_signals(resolved, created_at_ms);

            CREATE INDEX IF NOT EXISTS idx_gb_signals_level_resolved_created
              ON gb_signals(bot_level, resolved, created_at_ms);

            CREATE TABLE IF NOT EXISTS gb_monitor_state (
              bot_level INTEGER PRIMARY KEY,
              last_trigger_ms INTEGER,
              last_stats_ms INTEGER
            );
            """
        )

        # Migration-safe (if table existed without two-stage cols)
        self._ensure_column(conn, "gb_signals", "p_touch", "REAL")
        self._ensure_column(conn, "gb_signals", "p_win_cond", "REAL")

        self._conn = conn
        with self._lock:
            self._refresh_schema_cache_locked()

        try:
            conn.commit()
        except Exception:
            pass

        logger.info(
            "GBMonitor DB ready: %s (configured db_path=%s, timeout=%.0fs, busy_timeout=%dms)",
            str(path),
            str(self._db_path),
            float(_SQLITE_CONNECT_TIMEOUT_S),
            int(_SQLITE_BUSY_TIMEOUT_MS),
        )

    def close(self) -> None:
        with self._lock:
            if self._conn is None:
                return
            try:
                self._conn.execute("PRAGMA wal_checkpoint(FULL);")
                self._conn.commit()
            except Exception:
                pass
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

    # ============================================================
    # Diagnostics API (called by labeler/router optionally)
    # ============================================================

    def report_outcomes_insert(self, *, ok: bool, exc: Optional[BaseException] = None, text: Optional[str] = None) -> None:
        with self._lock:
            if ok:
                self._diag.outcomes_insert_ok += 1
                return
            self._diag.outcomes_insert_fail += 1
            msg = text
            if msg is None and exc is not None:
                msg = f"{type(exc).__name__}: {exc}"
            self._diag.outcomes_last_exception = (msg or "unknown_error")[:1200]
            self._diag.outcomes_last_exception_at_ms = _utc_now_ms()

    def report_barrier_insert(self, *, ok: bool, exc: Optional[BaseException] = None, text: Optional[str] = None) -> None:
        with self._lock:
            if ok:
                self._diag.barrier_insert_ok += 1
                return
            self._diag.barrier_insert_fail += 1
            msg = text
            if msg is None and exc is not None:
                msg = f"{type(exc).__name__}: {exc}"
            self._diag.barrier_last_exception = (msg or "unknown_error")[:1200]
            self._diag.barrier_last_exception_at_ms = _utc_now_ms()

    # ----------------------------
    # NEW: trading diagnostics
    # ----------------------------

    def report_trading_route_result(self, result: Any, *, now_ms: Optional[int] = None) -> None:
        """
        Router -> Monitor hook.

        Accepts either dict-like or object-like payload. Fields (best-effort):
          - enabled: bool
          - action: str
          - reason: str
          - symbol: str
          - episode_key: str
          - sent: bool
          - dropped: bool
          - error: bool
          - error_text / error_message: str
          - decision_latency_ms / latency_ms: int
          - send_latency_ms: int
          - total_latency_ms: int

        This method is safe to call from hot path: it is lightweight and never raises.
        """
        try:
            now_ms = int(now_ms or _utc_now_ms())
            enabled = _get_attr(result, "enabled", None)
            action = str(_get_attr(result, "action", "") or "").strip().upper() or None
            reason = str(_get_attr(result, "reason", "") or "").strip() or None
            symbol = str(_get_attr(result, "symbol", "") or "").strip().upper() or None
            episode_key = str(_get_attr(result, "episode_key", "") or "").strip() or None

            sent = bool(_get_attr(result, "sent", False))
            dropped = bool(_get_attr(result, "dropped", False))
            error = bool(_get_attr(result, "error", False))

            err_text = (
                _get_attr(result, "error_text", None)
                or _get_attr(result, "error_message", None)
                or _get_attr(result, "exc", None)
            )
            if err_text is not None and not isinstance(err_text, str):
                err_text = f"{type(err_text).__name__}: {err_text}"

            dlat = _get_attr(result, "decision_latency_ms", None)
            if dlat is None:
                dlat = _get_attr(result, "latency_ms", None)
            slat = _get_attr(result, "send_latency_ms", None)
            tlat = _get_attr(result, "total_latency_ms", None)

            self._report_trading(
                enabled=enabled,
                action=action,
                reason=reason,
                symbol=symbol,
                episode_key=episode_key,
                sent=sent,
                dropped=dropped,
                error=error,
                error_text=str(err_text) if err_text else None,
                decision_latency_ms=int(_si(dlat, 0)) if dlat is not None else None,
                send_latency_ms=int(_si(slat, 0)) if slat is not None else None,
                total_latency_ms=int(_si(tlat, 0)) if tlat is not None else None,
                now_ms=now_ms,
            )
        except Exception:
            # never break caller
            return

    def _report_trading(
        self,
        *,
        enabled: Optional[bool],
        action: Optional[str],
        reason: Optional[str],
        symbol: Optional[str],
        episode_key: Optional[str],
        sent: bool,
        dropped: bool,
        error: bool,
        error_text: Optional[str],
        decision_latency_ms: Optional[int],
        send_latency_ms: Optional[int],
        total_latency_ms: Optional[int],
        now_ms: int,
    ) -> None:
        with self._lock:
            td = self._trading_diag

            if enabled is not None:
                td.enabled = bool(enabled)

            td.decisions_total += 1
            td.last_action = action or td.last_action
            td.last_reason = reason or td.last_reason
            td.last_symbol = symbol or td.last_symbol
            td.last_episode_key = episode_key or td.last_episode_key
            td.last_decision_at_ms = int(now_ms)

            if action:
                td.actions[action] = int(td.actions.get(action, 0)) + 1

            if sent:
                td.sent += 1
                td.last_sent_at_ms = int(now_ms)
            if dropped:
                td.dropped += 1
                td.last_drop_at_ms = int(now_ms)
                rr = (reason or "dropped")[:120]
                td.drop_reasons[rr] = int(td.drop_reasons.get(rr, 0)) + 1
            if error:
                td.errors += 1
                td.last_error_at_ms = int(now_ms)
                if error_text:
                    td.last_error = str(error_text)[:1200]

            if decision_latency_ms is not None and decision_latency_ms >= 0:
                td.decision_latency_ms.append(int(decision_latency_ms))
                td.decision_latency_ema_ms = _ema(td.decision_latency_ema_ms, float(decision_latency_ms))
            if send_latency_ms is not None and send_latency_ms >= 0:
                td.send_latency_ms.append(int(send_latency_ms))
                td.send_latency_ema_ms = _ema(td.send_latency_ema_ms, float(send_latency_ms))
            if total_latency_ms is not None and total_latency_ms >= 0:
                td.total_latency_ms.append(int(total_latency_ms))
                td.total_latency_ema_ms = _ema(td.total_latency_ema_ms, float(total_latency_ms))

            self._maybe_log_trading_summary_locked(now_ms=now_ms)

    def _maybe_log_trading_summary_locked(self, *, now_ms: int) -> None:
        """
        Throttled summary log. This is a "monitor-side" visibility layer; even if router logs
        individual decisions, this gives you periodic rollups and the *top drop reasons*.
        """
        td = self._trading_diag
        every_ms = int(max(5.0, float(self._trading_log_every_seconds)) * 1000.0)

        if td.last_summary_log_at_ms is not None and (int(now_ms) - int(td.last_summary_log_at_ms)) < every_ms:
            return

        # Don't spam on totally idle state
        if td.decisions_total <= 0:
            return

        td.last_summary_log_at_ms = int(now_ms)

        # top reasons/actions (compact)
        top_reasons = Counter(td.drop_reasons).most_common(3)
        top_actions = Counter(td.actions).most_common(3)

        # latencies
        dlat = _deque_stats_ms(td.decision_latency_ms)
        slat = _deque_stats_ms(td.send_latency_ms)

        logger.info(
            "GB_TRADING_MONITOR summary: enabled=%s decisions=%d sent=%d dropped=%d errors=%d "
            "top_actions=%s top_drop_reasons=%s "
            "latency_ms(decision p50=%.0f p95=%.0f ema=%.0f; send p50=%.0f p95=%.0f ema=%.0f) "
            "last(action=%s reason=%s symbol=%s)",
            str(td.enabled),
            int(td.decisions_total),
            int(td.sent),
            int(td.dropped),
            int(td.errors),
            str(top_actions),
            str(top_reasons),
            float(dlat["p50_ms"] or 0.0),
            float(dlat["p95_ms"] or 0.0),
            float(td.decision_latency_ema_ms or 0.0),
            float(slat["p50_ms"] or 0.0),
            float(slat["p95_ms"] or 0.0),
            float(td.send_latency_ema_ms or 0.0),
            str(td.last_action or ""),
            str(td.last_reason or ""),
            str(td.last_symbol or ""),
        )

    def get_status(self, *, now_ms: Optional[int] = None, recent_window_minutes: int = 60) -> Dict[str, Any]:
        now_ms = int(now_ms or _utc_now_ms())
        recent_ms = int(max(1, int(recent_window_minutes)) * 60_000)

        with self._lock:
            if self._conn is None:
                return {"enabled": False, "db_path": self._db_path, "error": "db_not_initialized"}

            self._refresh_schema_cache_locked()

            last_exc = None
            last_exc_at = None
            if self._diag.outcomes_last_exception_at_ms and (
                (last_exc_at is None) or (int(self._diag.outcomes_last_exception_at_ms) > int(last_exc_at))
            ):
                last_exc = f"outcomes: {self._diag.outcomes_last_exception}"
                last_exc_at = int(self._diag.outcomes_last_exception_at_ms)

            if self._diag.barrier_last_exception_at_ms and (
                (last_exc_at is None) or (int(self._diag.barrier_last_exception_at_ms) > int(last_exc_at))
            ):
                last_exc = f"barrier: {self._diag.barrier_last_exception}"
                last_exc_at = int(self._diag.barrier_last_exception_at_ms)

            # trading snapshot (lightweight + stable)
            td = self._trading_diag
            td_top_drop = Counter(td.drop_reasons).most_common(5)
            td_top_actions = Counter(td.actions).most_common(5)

            out: Dict[str, Any] = {
                "enabled": True,
                "db_path": self._db_path,
                "db_path_resolved": str(self._resolve_db_path()),
                "tables": {
                    "episodes": bool(self._episodes_cols),
                    "outcomes": bool(self._outcomes_cols),
                    "barrier_labels": bool(self._barrier_cols),
                    "gb_signals": True,
                },
                "outcomes_schema": {
                    "has_computed_at": ("computed_at" in self._outcomes_cols),
                    "computed_at_type": self._outcomes_cols.get("computed_at"),
                },
                "barrier_schema": {
                    "has_any_label": bool(
                        ("label" in self._barrier_cols)
                        or ("win" in self._barrier_cols)
                        or ("result" in self._barrier_cols)
                        or ("hit_kind" in self._barrier_cols)
                    ),
                },
                "labeler_diag": {
                    "outcomes_insert_ok": int(self._diag.outcomes_insert_ok),
                    "outcomes_insert_fail": int(self._diag.outcomes_insert_fail),
                    "outcomes_last_exception": self._diag.outcomes_last_exception,
                    "outcomes_last_exception_at_ms": self._diag.outcomes_last_exception_at_ms,
                    "barrier_insert_ok": int(self._diag.barrier_insert_ok),
                    "barrier_insert_fail": int(self._diag.barrier_insert_fail),
                    "barrier_last_exception": self._diag.barrier_last_exception,
                    "barrier_last_exception_at_ms": self._diag.barrier_last_exception_at_ms,
                    "last_exc": last_exc,
                    "last_exc_at_ms": last_exc_at,
                },
                "trading_diag": {
                    "enabled": td.enabled,
                    "decisions_total": int(td.decisions_total),
                    "sent": int(td.sent),
                    "dropped": int(td.dropped),
                    "errors": int(td.errors),
                    "last_action": td.last_action,
                    "last_reason": td.last_reason,
                    "last_symbol": td.last_symbol,
                    "last_episode_key": td.last_episode_key,
                    "last_decision_at_ms": td.last_decision_at_ms,
                    "last_sent_at_ms": td.last_sent_at_ms,
                    "last_drop_at_ms": td.last_drop_at_ms,
                    "last_error_at_ms": td.last_error_at_ms,
                    "last_error": td.last_error,
                    "top_actions": td_top_actions,
                    "top_drop_reasons": td_top_drop,
                    "latency_stats": {
                        "decision": _deque_stats_ms(td.decision_latency_ms),
                        "send": _deque_stats_ms(td.send_latency_ms),
                        "total": _deque_stats_ms(td.total_latency_ms),
                        "decision_ema_ms": td.decision_latency_ema_ms,
                        "send_ema_ms": td.send_latency_ema_ms,
                        "total_ema_ms": td.total_latency_ema_ms,
                    },
                },
                "outcomes_probe": {
                    "recent_window_minutes": int(recent_window_minutes),
                    "recent_count": 0,
                    "last_computed_at_ms": None,
                    "last_row_key": None,
                },
            }

            if not self._outcomes_cols:
                return out

            try:
                if "computed_at" in self._outcomes_cols:
                    r = self._conn.execute(
                        "SELECT COUNT(1) AS n FROM outcomes WHERE computed_at >= ?",
                        (int(now_ms - recent_ms),),
                    ).fetchone()
                    out["outcomes_probe"]["recent_count"] = int(r["n"]) if r is not None and r["n"] is not None else 0

                    r2 = self._conn.execute(
                        """
                        SELECT symbol, scenario, timestamp_ms, horizon_minutes, computed_at
                        FROM outcomes
                        WHERE computed_at IS NOT NULL
                        ORDER BY computed_at DESC
                        LIMIT 1
                        """
                    ).fetchone()
                    if r2 is not None:
                        out["outcomes_probe"]["last_computed_at_ms"] = int(_si(r2["computed_at"], 0)) or None
                        out["outcomes_probe"]["last_row_key"] = (
                            f"{r2['symbol']}|{r2['scenario']}|{r2['timestamp_ms']}|H{r2['horizon_minutes']}"
                        )
                else:
                    r3 = self._conn.execute("SELECT COUNT(1) AS n FROM outcomes").fetchone()
                    out["outcomes_probe"]["recent_count"] = int(r3["n"]) if r3 is not None and r3["n"] is not None else 0
            except Exception as e:  # noqa: BLE001
                out["outcomes_probe"]["error"] = f"{type(e).__name__}: {e}"

            return out

    # ============================================================
    # Public API: router-facing entrypoint
    # ============================================================

    def record_sent_trade(self, trade: GBTradeRecord) -> None:
        try:
            lvl = self._parse_level_to_int(getattr(trade, "bot_level", None))
            key = GBSignalKey(
                symbol=str(getattr(trade, "symbol", "") or ""),
                scenario=str(getattr(trade, "scenario", "") or ""),
                timestamp_ms=int(_si(getattr(trade, "timestamp_ms", 0), 0)),
            )
            self.record_sent(
                bot_level=lvl,
                key=key,
                horizon_minutes=int(_si(getattr(trade, "horizon_minutes", 0), 0)),
                side=str(getattr(trade, "side", "na") or "na"),
                tp_pct=float(_sf(getattr(trade, "tp_pct", 0.0), 0.0)),
                sl_pct=float(_sf(getattr(trade, "sl_pct", 0.0), 0.0)),
                p_win=(
                    float(_sf(getattr(trade, "p_win", None), 0.0))
                    if getattr(trade, "p_win", None) is not None
                    else None
                ),
                entry_price=(
                    float(_sf(getattr(trade, "entry_price", None), 0.0))
                    if getattr(trade, "entry_price", None) is not None
                    else None
                ),
                tp_price=(
                    float(_sf(getattr(trade, "tp_price", None), 0.0))
                    if getattr(trade, "tp_price", None) is not None
                    else None
                ),
                sl_price=(
                    float(_sf(getattr(trade, "sl_price", None), 0.0))
                    if getattr(trade, "sl_price", None) is not None
                    else None
                ),
                model_version=(str(getattr(trade, "model_version", "") or "") or None),
                created_at_ms=int(_si(getattr(trade, "created_at_ms", None), _utc_now_ms())),
                p_touch=(
                    float(_sf(getattr(trade, "p_touch", None), 0.0))
                    if getattr(trade, "p_touch", None) is not None
                    else None
                ),
                p_win_cond=(
                    float(_sf(getattr(trade, "p_win_cond", None), 0.0))
                    if getattr(trade, "p_win_cond", None) is not None
                    else None
                ),
            )
        except Exception as e:  # noqa: BLE001
            logger.debug("GBMonitor.record_sent_trade failed: %s", e)

    @staticmethod
    def _parse_level_to_int(level: Any) -> int:
        if level is None:
            return 60
        if isinstance(level, (int, float)):
            v = int(level)
            return v if v in (60, 70, 90) else 60
        s = str(level).strip().lower()
        if s.startswith("gb"):
            s = s[2:]
        try:
            v = int(float(s))
            return v if v in (60, 70, 90) else 60
        except Exception:
            return 60

    # ============================================================
    # Public API: record sent signal (internal)
    # ============================================================

    def record_sent(
        self,
        *,
        bot_level: int,
        key: GBSignalKey,
        horizon_minutes: int,
        side: str,
        tp_pct: float,
        sl_pct: float,
        p_win: Optional[float],
        entry_price: Optional[float],
        tp_price: Optional[float] = None,
        sl_price: Optional[float] = None,
        model_version: Optional[str] = None,
        created_at_ms: Optional[int] = None,
        # Two-stage
        p_touch: Optional[float] = None,
        p_win_cond: Optional[float] = None,
    ) -> None:
        if created_at_ms is None:
            created_at_ms = _utc_now_ms()

        tp_bps = _pct_to_bps(tp_pct)
        sl_bps = _pct_to_bps(sl_pct)

        ep = float(entry_price) if entry_price is not None else None

        side_l = str(side or "").lower()
        if tp_price is None and ep is not None:
            if side_l == "long":
                tp_price = ep * (1.0 + float(tp_pct) / 100.0)
            else:
                tp_price = ep * (1.0 - float(tp_pct) / 100.0)
        if sl_price is None and ep is not None:
            if side_l == "long":
                sl_price = ep * (1.0 - float(sl_pct) / 100.0)
            else:
                sl_price = ep * (1.0 + float(sl_pct) / 100.0)

        with self._lock:
            if self._conn is None:
                return
            try:
                self._conn.execute(
                    """
                    INSERT OR IGNORE INTO gb_signals
                      (bot_level, symbol, scenario, timestamp_ms, horizon_minutes, side,
                       tp_bps, sl_bps, p_win, p_touch, p_win_cond,
                       entry_price, tp_price, sl_price, model_version, created_at_ms)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        int(bot_level),
                        str(key.symbol),
                        str(key.scenario),
                        int(key.timestamp_ms),
                        int(horizon_minutes),
                        side_l,
                        int(tp_bps),
                        int(sl_bps),
                        float(p_win) if p_win is not None else None,
                        float(p_touch) if p_touch is not None else None,
                        float(p_win_cond) if p_win_cond is not None else None,
                        float(ep) if ep is not None else None,
                        float(tp_price) if tp_price is not None else None,
                        float(sl_price) if sl_price is not None else None,
                        str(model_version) if model_version else None,
                        int(created_at_ms),
                    ),
                )
                self._conn.commit()
            except Exception as e:  # noqa: BLE001
                logger.warning("GBMonitor.record_sent failed: %s", e)

    # ============================================================
    # Public API: tick resolve + quality decisions
    # ============================================================

    def tick(self, *, now_ms: Optional[int] = None, now: Any = None, **_: Any) -> int:
        _ = now
        now_ms = int(now_ms or _utc_now_ms())

        with self._lock:
            if self._conn is None:
                return 0

            self._refresh_schema_cache_locked()
            if not self._barrier_cols:
                return 0

            rows = self._conn.execute(
                """
                SELECT id, bot_level, symbol, scenario, timestamp_ms, horizon_minutes, side, tp_bps, sl_bps
                FROM gb_signals
                WHERE resolved = 0
                ORDER BY created_at_ms ASC
                LIMIT ?
                """,
                (int(self._resolve_batch),),
            ).fetchall()

        if not rows:
            return 0

        resolved_cnt = 0
        for r in rows:
            sid = int(r["id"])
            sym = str(r["symbol"])
            scn = str(r["scenario"])
            ts_ms = int(r["timestamp_ms"])
            H = int(r["horizon_minutes"])
            side = str(r["side"]).lower()
            tp_bps = int(r["tp_bps"])
            sl_bps = int(r["sl_bps"])

            out = self._lookup_barrier_label(
                symbol=sym,
                scenario=scn,
                timestamp_ms=ts_ms,
                horizon_minutes=H,
                side=side,
                tp_bps=tp_bps,
                sl_bps=sl_bps,
            )
            if out is None:
                continue

            win, reason = out
            self._resolve_signal(signal_id=sid, now_ms=now_ms, win=win, reason=reason)
            resolved_cnt += 1

        return resolved_cnt

    def get_rolling_stats(self, *, bot_level: int) -> Optional[GBRollingStats]:
        with self._lock:
            if self._conn is None:
                return None

            rows = self._conn.execute(
                """
                SELECT realized_win, resolved_at_ms
                FROM gb_signals
                WHERE bot_level = ? AND resolved = 1 AND realized_win IS NOT NULL
                ORDER BY resolved_at_ms DESC
                LIMIT ?
                """,
                (int(bot_level), int(self._rolling_window)),
            ).fetchall()

        if not rows:
            return None

        resolved_n = len(rows)
        wins = sum(1 for rr in rows if int(rr["realized_win"]) == 1)
        winrate = _safe_div(float(wins), float(resolved_n))

        last_resolved = None
        try:
            last_resolved = int(rows[0]["resolved_at_ms"]) if rows[0]["resolved_at_ms"] is not None else None
        except Exception:
            last_resolved = None

        return GBRollingStats(
            bot_level=int(bot_level),
            window_n=int(self._rolling_window),
            resolved_n=int(resolved_n),
            wins=int(wins),
            winrate=float(winrate),
            last_resolved_at_ms=last_resolved,
        )

    def should_retrain(self, *, bot_level: int, now_ms: Optional[int] = None) -> GBTriggerDecision:
        now_ms = int(now_ms or _utc_now_ms())

        stats = self.get_rolling_stats(bot_level=bot_level)
        if stats is None or stats.resolved_n < int(self._min_signals_for_rolling):
            return GBTriggerDecision(
                bot_level=int(bot_level),
                should_retrain=False,
                reason=f"insufficient_samples<{self._min_signals_for_rolling}",
                stats=stats,
            )

        floor = float(self._floors.get(int(bot_level), 0.0))
        if stats.winrate >= floor:
            return GBTriggerDecision(
                bot_level=int(bot_level),
                should_retrain=False,
                reason=f"winrate_ok>={floor:.2f}",
                stats=stats,
            )

        last_trigger = self._get_last_trigger_ms(bot_level=int(bot_level))
        cooldown_ms = int(float(self._cooldown_hours) * 3600_000.0)
        if last_trigger is not None and (now_ms - int(last_trigger)) < cooldown_ms:
            return GBTriggerDecision(
                bot_level=int(bot_level),
                should_retrain=False,
                reason="cooldown_active",
                stats=stats,
            )

        self._set_last_trigger_ms(bot_level=int(bot_level), now_ms=now_ms)
        return GBTriggerDecision(
            bot_level=int(bot_level),
            should_retrain=True,
            reason=f"winrate_below_floor<{floor:.2f}",
            stats=stats,
        )

    # ============================================================
    # Internal: barrier lookup + resolve
    # ============================================================

    def _lookup_barrier_label(
        self,
        *,
        symbol: str,
        scenario: str,
        timestamp_ms: int,
        horizon_minutes: int,
        side: str,
        tp_bps: int,
        sl_bps: int,
    ) -> Optional[Tuple[int, str]]:
        with self._lock:
            if self._conn is None:
                return None
            cols = self._barrier_cols or {}
            if not cols:
                return None

            side_l = str(side).lower()

            def _ambiguous_to_lose(reason_in: str) -> Tuple[int, str]:
                if self._ambiguous_as_lose:
                    return 0, "ambiguous_as_lose"
                return 0, reason_in

            def _fetch_row(select_sql: str, params: Tuple[Any, ...]) -> Optional[sqlite3.Row]:
                try:
                    return self._conn.execute(select_sql, params).fetchone()
                except Exception:
                    return None

            # 1) Newer schema: label + decided_by (pct)
            if ("label" in cols) and ("tp_pct" in cols) and ("sl_pct" in cols):
                row = _fetch_row(
                    """
                    SELECT label, decided_by, hit_kind
                    FROM barrier_labels
                    WHERE symbol = ?
                      AND scenario = ?
                      AND timestamp_ms = ?
                      AND horizon_minutes = ?
                      AND side = ?
                      AND ROUND(tp_pct * 100.0) = ?
                      AND ROUND(sl_pct * 100.0) = ?
                    ORDER BY COALESCE(computed_at, 0) DESC
                    LIMIT 1
                    """,
                    (
                        str(symbol),
                        str(scenario),
                        int(timestamp_ms),
                        int(horizon_minutes),
                        side_l,
                        int(tp_bps),
                        int(sl_bps),
                    ),
                )
                if row is not None:
                    decided_by = str(row["decided_by"] or "").strip().lower()
                    hit_kind = str(row["hit_kind"] or "").strip().lower() if "hit_kind" in row.keys() else ""
                    if decided_by == "both" or hit_kind == "both":
                        return _ambiguous_to_lose("ambiguous_both")
                    lbl = int(_si(row["label"], 0))
                    return (1 if lbl == 1 else 0), "barrier_label"

            # 2) Older schema: win/result + tp_bps/sl_bps or pct
            win_col = "win" if "win" in cols else ("result" if "result" in cols else None)
            ambiguous_col = "ambiguous" if "ambiguous" in cols else ("ambiguous_hit" if "ambiguous_hit" in cols else None)

            if win_col is not None:
                has_bps = ("tp_bps" in cols) and ("sl_bps" in cols)
                if has_bps:
                    row = _fetch_row(
                        f"""
                        SELECT {win_col} AS win,
                               {ambiguous_col + " AS ambiguous" if ambiguous_col else "NULL AS ambiguous"},
                               hit_kind
                        FROM barrier_labels
                        WHERE symbol = ?
                          AND scenario = ?
                          AND timestamp_ms = ?
                          AND horizon_minutes = ?
                          AND side = ?
                          AND tp_bps = ?
                          AND sl_bps = ?
                        ORDER BY COALESCE(computed_at, 0) DESC
                        LIMIT 1
                        """,
                        (
                            str(symbol),
                            str(scenario),
                            int(timestamp_ms),
                            int(horizon_minutes),
                            side_l,
                            int(tp_bps),
                            int(sl_bps),
                        ),
                    )
                else:
                    if not ("tp_pct" in cols and "sl_pct" in cols):
                        row = None
                    else:
                        row = _fetch_row(
                            f"""
                            SELECT {win_col} AS win,
                                   {ambiguous_col + " AS ambiguous" if ambiguous_col else "NULL AS ambiguous"},
                                   hit_kind
                            FROM barrier_labels
                            WHERE symbol = ?
                              AND scenario = ?
                              AND timestamp_ms = ?
                              AND horizon_minutes = ?
                              AND side = ?
                              AND ROUND(tp_pct * 100.0) = ?
                              AND ROUND(sl_pct * 100.0) = ?
                            ORDER BY COALESCE(computed_at, 0) DESC
                            LIMIT 1
                            """,
                            (
                                str(symbol),
                                str(scenario),
                                int(timestamp_ms),
                                int(horizon_minutes),
                                side_l,
                                int(tp_bps),
                                int(sl_bps),
                            ),
                        )

                if row is not None:
                    ambiguous = row["ambiguous"]
                    ambiguous_i = int(_si(ambiguous, 0)) if ambiguous is not None else 0
                    hit_kind = str(row["hit_kind"] or "").strip().lower() if "hit_kind" in row.keys() else ""
                    if ambiguous_i > 0 or hit_kind == "both":
                        return _ambiguous_to_lose("ambiguous_flag")

                    win = int(_si(row["win"], 0))
                    return (1 if win == 1 else 0), "barrier_label"

            # 3) hit_kind-only fallback
            if "hit_kind" in cols:
                has_bps = ("tp_bps" in cols) and ("sl_bps" in cols)
                if has_bps:
                    row = _fetch_row(
                        """
                        SELECT hit_kind
                        FROM barrier_labels
                        WHERE symbol = ?
                          AND scenario = ?
                          AND timestamp_ms = ?
                          AND horizon_minutes = ?
                          AND side = ?
                          AND tp_bps = ?
                          AND sl_bps = ?
                        ORDER BY COALESCE(computed_at, 0) DESC
                        LIMIT 1
                        """,
                        (
                            str(symbol),
                            str(scenario),
                            int(timestamp_ms),
                            int(horizon_minutes),
                            side_l,
                            int(tp_bps),
                            int(sl_bps),
                        ),
                    )
                else:
                    if not ("tp_pct" in cols and "sl_pct" in cols):
                        row = None
                    else:
                        row = _fetch_row(
                            """
                            SELECT hit_kind
                            FROM barrier_labels
                            WHERE symbol = ?
                              AND scenario = ?
                              AND timestamp_ms = ?
                              AND horizon_minutes = ?
                              AND side = ?
                              AND ROUND(tp_pct * 100.0) = ?
                              AND ROUND(sl_pct * 100.0) = ?
                            ORDER BY COALESCE(computed_at, 0) DESC
                            LIMIT 1
                            """,
                            (
                                str(symbol),
                                str(scenario),
                                int(timestamp_ms),
                                int(horizon_minutes),
                                side_l,
                                int(tp_bps),
                                int(sl_bps),
                            ),
                        )

                if row is None:
                    return None

                hk = str(row["hit_kind"] or "").strip().lower()
                if hk == "tp":
                    return 1, "hit_kind_tp"
                if hk == "sl":
                    return 0, "hit_kind_sl"
                if hk == "both":
                    return _ambiguous_to_lose("hit_kind_both")
                if hk == "none":
                    return 0, "hit_kind_none"
                return 0, f"hit_kind_{hk or 'unknown'}"

            return None

    def _resolve_signal(self, *, signal_id: int, now_ms: int, win: int, reason: str) -> None:
        with self._lock:
            if self._conn is None:
                return
            try:
                self._conn.execute(
                    """
                    UPDATE gb_signals
                    SET resolved = 1,
                        resolved_at_ms = ?,
                        realized_win = ?,
                        realized_reason = ?
                    WHERE id = ? AND resolved = 0
                    """,
                    (int(now_ms), int(win), str(reason)[:200], int(signal_id)),
                )
                self._conn.commit()
            except Exception as e:  # noqa: BLE001
                logger.warning("GBMonitor resolve failed: %s", e)

    # ============================================================
    # Internal: state table
    # ============================================================

    def _get_last_trigger_ms(self, *, bot_level: int) -> Optional[int]:
        with self._lock:
            if self._conn is None:
                return None
            try:
                r = self._conn.execute(
                    "SELECT last_trigger_ms FROM gb_monitor_state WHERE bot_level = ? LIMIT 1",
                    (int(bot_level),),
                ).fetchone()
                if r is None or r[0] is None:
                    return None
                return int(r[0])
            except Exception:
                return None

    def _set_last_trigger_ms(self, *, bot_level: int, now_ms: int) -> None:
        with self._lock:
            if self._conn is None:
                return
            try:
                self._conn.execute(
                    """
                    INSERT INTO gb_monitor_state (bot_level, last_trigger_ms, last_stats_ms)
                    VALUES (?, ?, ?)
                    ON CONFLICT(bot_level) DO UPDATE SET
                      last_trigger_ms = excluded.last_trigger_ms,
                      last_stats_ms = excluded.last_stats_ms
                    """,
                    (int(bot_level), int(now_ms), int(now_ms)),
                )
                self._conn.commit()
            except Exception:
                pass

    def _get_last_stats_ms(self, *, bot_level: int) -> Optional[int]:
        with self._lock:
            if self._conn is None:
                return None
            try:
                r = self._conn.execute(
                    "SELECT last_stats_ms FROM gb_monitor_state WHERE bot_level = ? LIMIT 1",
                    (int(bot_level),),
                ).fetchone()
                if r is None or r[0] is None:
                    return None
                return int(r[0])
            except Exception:
                return None

    def _set_last_stats_ms(self, *, bot_level: int, now_ms: int) -> None:
        with self._lock:
            if self._conn is None:
                return
            try:
                self._conn.execute(
                    """
                    INSERT INTO gb_monitor_state (bot_level, last_trigger_ms, last_stats_ms)
                    VALUES (?, NULL, ?)
                    ON CONFLICT(bot_level) DO UPDATE SET
                      last_stats_ms = excluded.last_stats_ms
                    """,
                    (int(bot_level), int(now_ms)),
                )
                self._conn.commit()
            except Exception:
                pass


__all__ = [
    "GBMonitor",
    "GBTradeRecord",
    "GBSignalKey",
    "GBSignalRecord",
    "GBRollingStats",
    "GBTriggerDecision",
    "GBLabelerDiag",
    "GBTradingDiag",
]
