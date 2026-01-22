# src/bot/episode_store.py
from __future__ import annotations

import json
import logging
import sqlite3
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EpisodeRow:
    episode_id: int
    symbol: str
    ts: str
    scenario: str
    payload_json: str
    score: float = 0.0


# ----------------------------
# Time helpers
# ----------------------------

def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _to_iso(ts: datetime) -> str:
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    return ts.astimezone(timezone.utc).isoformat()


def _parse_iso(s: str) -> datetime:
    try:
        dt = datetime.fromisoformat(s)
    except Exception:
        try:
            dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        except Exception:
            dt = datetime.now(timezone.utc)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _safe_float(x: Any, default: float = 0.0) -> float:
    try:
        if x is None:
            return default
        v = float(x)
        if v != v:
            return default
        if v in (float("inf"), float("-inf")):
            return default
        return v
    except Exception:
        return default


def _pct(entry: float, value: float) -> float:
    entry = _safe_float(entry, 0.0)
    value = _safe_float(value, 0.0)
    if entry <= 0:
        return 0.0
    return (value / entry - 1.0) * 100.0


# ----------------------------
# DB path resolver (tolerant)
# ----------------------------

def _extract_db_path(maybe_settings_or_path: Any, explicit_db_path: Optional[str] = None) -> str:
    if explicit_db_path:
        return str(explicit_db_path)

    if isinstance(maybe_settings_or_path, (str, Path)):
        return str(maybe_settings_or_path)

    s = maybe_settings_or_path
    if s is None:
        return "data/episodes.sqlite"

    candidates = [
        ("storage", "episodes_db_path"),
        ("learning", "episodes_db_path"),
        ("paths", "episodes_db_path"),
        ("episode_store", "db_path"),
        ("episode_store", "path"),
        ("episode_store", "sqlite_path"),
        ("paths", "episode_db_path"),
    ]
    for a, b in candidates:
        try:
            cur = getattr(s, a, None)
            if cur is None:
                continue
            v = getattr(cur, b, None)
            if v:
                return str(v)
        except Exception:
            continue

    for flat in ("episode_db_path", "episode_store_db_path", "episodes_db_path"):
        try:
            v = getattr(s, flat, None)
            if v:
                return str(v)
        except Exception:
            continue

    try:
        base = getattr(s, "data_dir", None) or getattr(getattr(s, "general", None), "data_dir", None)
        if base:
            return str(Path(str(base)) / "episodes.sqlite")
    except Exception:
        pass

    return "data/episodes.sqlite"


class EpisodeStore:
    """
    SQLite episodes + labels.

    Важно:
      - новых полей БД под новые метрики не требуется: они живут в payload_json.
      - spot_available / data_quality продолжаем сохранять в payload_json (через meta.* и ctx.*),
        чтобы learning/диагностика не ломались без миграций.
    """

    def __init__(self, settings_or_db_path: Any, db_path: Optional[str] = None) -> None:
        self._settings = settings_or_db_path if not isinstance(settings_or_db_path, (str, Path)) else None

        path_str = _extract_db_path(settings_or_db_path, db_path)
        self._path = Path(path_str)
        self._path.parent.mkdir(parents=True, exist_ok=True)

        try:
            logger.info("EpisodeStore DB: %s", self._path.resolve())
        except Exception:
            logger.info("EpisodeStore DB: %s", str(self._path))

        self._conn = sqlite3.connect(self._path.as_posix(), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute("PRAGMA foreign_keys=ON;")

        es = getattr(self._settings, "episode_store", None) if self._settings is not None else None
        self._label_per_tick = int(max(1, _safe_float(getattr(es, "label_per_tick", None), 50.0)))
        self._label_every_seconds = float(max(0.0, _safe_float(getattr(es, "label_every_seconds", None), 15.0)))
        self._label_ready_buffer_seconds = float(max(0.0, _safe_float(getattr(es, "label_ready_buffer_seconds", None), 90.0)))

        self._kline_interval_minutes = int(max(1, _safe_float(getattr(es, "kline_interval_minutes", None), 5.0)))
        self._kline_retry_attempts = int(max(1, _safe_float(getattr(es, "kline_retry_attempts", None), 2.0)))
        self._kline_retry_sleep_seconds = float(max(0.0, _safe_float(getattr(es, "kline_retry_sleep_seconds", None), 0.25)))

        # soft dedup window (minutes)
        self._dedup_window_minutes = int(_safe_float(getattr(es, "dedup_window_minutes", None), 10.0))
        if self._dedup_window_minutes < 0:
            self._dedup_window_minutes = 0

        self._last_tick_mono: float = 0.0

        self._m15 = timedelta(minutes=15)
        self._h1 = timedelta(hours=1)
        self._h4 = timedelta(hours=4)
        self._h6 = timedelta(hours=6)
        self._h24 = timedelta(hours=24)

        self._kline_category = "linear"
        self._skipped_logged = 0

        self._ensure_schema()

    def close(self) -> None:
        try:
            self._conn.close()
        except Exception:
            pass

    # ----------------------------
    # Schema + migrations
    # ----------------------------

    def _table_columns(self, table: str) -> List[str]:
        try:
            rows = self._conn.execute(f"PRAGMA table_info({table});").fetchall()
            return [str(r["name"]) for r in rows]
        except Exception:
            return []

    def _ensure_schema(self) -> None:
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS episodes (
              id INTEGER PRIMARY KEY AUTOINCREMENT,
              symbol TEXT NOT NULL,
              ts TEXT NOT NULL,
              scenario TEXT NOT NULL,
              score REAL NOT NULL DEFAULT 0.0,
              payload_json TEXT NOT NULL,
              created_at TEXT NOT NULL
            );
            """
        )
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS labels (
              episode_id INTEGER PRIMARY KEY,
              ret_1h REAL NOT NULL,
              ret_4h REAL NOT NULL,
              ret_24h REAL NOT NULL,
              max_up_15m REAL NOT NULL DEFAULT 0.0,
              max_down_15m REAL NOT NULL DEFAULT 0.0,
              max_up_1h REAL NOT NULL DEFAULT 0.0,
              max_down_1h REAL NOT NULL DEFAULT 0.0,
              max_up_6h REAL NOT NULL DEFAULT 0.0,
              max_down_6h REAL NOT NULL DEFAULT 0.0,
              max_up_24h REAL NOT NULL,
              max_down_24h REAL NOT NULL,
              labeled_at TEXT NOT NULL,
              FOREIGN KEY(episode_id) REFERENCES episodes(id) ON DELETE CASCADE
            );
            """
        )

        self._conn.execute("CREATE INDEX IF NOT EXISTS idx_episodes_symbol_ts ON episodes(symbol, ts);")
        self._conn.execute("CREATE INDEX IF NOT EXISTS idx_episodes_ts ON episodes(ts);")
        self._conn.execute("CREATE INDEX IF NOT EXISTS idx_episodes_scenario_ts ON episodes(scenario, ts);")
        self._conn.execute("CREATE INDEX IF NOT EXISTS idx_episodes_symbol_scenario_ts ON episodes(symbol, scenario, ts);")

        # Migration: score column
        cols = set(self._table_columns("episodes"))
        if "score" not in cols:
            try:
                self._conn.execute("ALTER TABLE episodes ADD COLUMN score REAL DEFAULT 0.0;")
                self._conn.execute("UPDATE episodes SET score = 0.0 WHERE score IS NULL;")
                logger.info("EpisodeStore migration: added episodes.score column")
            except Exception as e:  # noqa: BLE001
                logger.warning("EpisodeStore migration failed (add score): %s", e)

        # Migration: label horizons
        label_cols = set(self._table_columns("labels"))
        migrations = [
            ("max_up_15m", "REAL NOT NULL DEFAULT 0.0"),
            ("max_down_15m", "REAL NOT NULL DEFAULT 0.0"),
            ("max_up_1h", "REAL NOT NULL DEFAULT 0.0"),
            ("max_down_1h", "REAL NOT NULL DEFAULT 0.0"),
            ("max_up_6h", "REAL NOT NULL DEFAULT 0.0"),
            ("max_down_6h", "REAL NOT NULL DEFAULT 0.0"),
        ]
        for col, ddl in migrations:
            if col not in label_cols:
                try:
                    self._conn.execute(f"ALTER TABLE labels ADD COLUMN {col} {ddl};")
                    logger.info("EpisodeStore migration: added labels.%s column", col)
                except Exception as e:  # noqa: BLE001
                    logger.warning("EpisodeStore migration failed (add labels.%s): %s", col, e)

        self._conn.commit()

    # ----------------------------
    # tick(): label old episodes
    # ----------------------------

    def tick(self, *args: Any, **kwargs: Any) -> None:
        if self._label_every_seconds > 0:
            if (time.monotonic() - self._last_tick_mono) < self._label_every_seconds:
                return
        self._last_tick_mono = time.monotonic()

        api = kwargs.get("api", None)
        if api is None:
            for a in args:
                if a is not None and a.__class__.__name__.lower().find("bybit") >= 0:
                    api = a
                    break
        if api is None:
            return

        now = kwargs.get("now", None)
        if not isinstance(now, datetime):
            now = datetime.now(timezone.utc)

        older_than = now - self._h24 - timedelta(seconds=int(self._label_ready_buffer_seconds))
        rows = self.list_unlabeled_episodes_older_than(older_than=older_than, limit=int(self._label_per_tick))
        if not rows:
            return

        for row in rows:
            try:
                ts0 = _parse_iso(row.ts)
            except Exception:
                continue

            try:
                labels, reason, details = self._compute_labels_via_klines_explain(api=api, symbol=row.symbol, ts0=ts0, now=now)
                if labels is None:
                    self._maybe_log_skip(row.episode_id, row.symbol, row.ts, reason or "unknown", details or "")
                    continue

                (
                    ret_1h,
                    ret_4h,
                    ret_24h,
                    max_up_15m,
                    max_down_15m,
                    max_up_1h,
                    max_down_1h,
                    max_up_6h,
                    max_down_6h,
                    max_up_24h,
                    max_down_24h,
                ) = labels

                self.set_labels(
                    episode_id=row.episode_id,
                    ret_1h=ret_1h,
                    ret_4h=ret_4h,
                    ret_24h=ret_24h,
                    max_up_15m=max_up_15m,
                    max_down_15m=max_down_15m,
                    max_up_1h=max_up_1h,
                    max_down_1h=max_down_1h,
                    max_up_6h=max_up_6h,
                    max_down_6h=max_down_6h,
                    max_up_24h=max_up_24h,
                    max_down_24h=max_down_24h,
                )
            except Exception as e:  # noqa: BLE001
                logger.debug("episode labeling failed id=%s symbol=%s: %s", row.episode_id, row.symbol, e)

    def _maybe_log_skip(self, episode_id: int, symbol: str, ts: str, reason: str, details: str) -> None:
        self._skipped_logged += 1
        if self._skipped_logged % 20 == 1:
            logger.debug("skip labeling id=%s %s ts=%s reason=%s details=%s", episode_id, symbol, ts, reason, details)

    # ----------------------------
    # Labeling by klines
    # ----------------------------

    def _compute_labels_via_klines_explain(
        self,
        *,
        api: Any,
        symbol: str,
        ts0: datetime,
        now: Optional[datetime] = None,
    ) -> Tuple[Optional[Tuple[float, ...]], Optional[str], Optional[str]]:
        if now is None:
            now = datetime.now(timezone.utc)

        if ts0.tzinfo is None:
            ts0 = ts0.replace(tzinfo=timezone.utc)
        ts0 = ts0.astimezone(timezone.utc)

        iv_min = int(max(1, self._kline_interval_minutes))
        iv_sec = iv_min * 60

        start = ts0 - timedelta(seconds=iv_sec)
        end = ts0 + self._h24 + timedelta(seconds=iv_sec)

        attempts = int(max(1, self._kline_retry_attempts))

        kl: List[Dict[str, Any]] = []
        fetch_reason: Optional[str] = None
        fetch_details: Optional[str] = None

        for i in range(attempts):
            kl, fetch_reason, fetch_details = self._fetch_klines_paged(
                api=api,
                symbol=symbol,
                start=start,
                end=end,
                interval=str(iv_min),
                limit=1000,
                max_pages=6,
            )
            if kl:
                break

            if fetch_reason not in ("no_klines",):
                break

            try:
                time.sleep(self._kline_retry_sleep_seconds * (1.0 + 0.7 * i))
            except Exception:
                pass
            end = end - timedelta(seconds=iv_sec)

        if not kl:
            return None, (fetch_reason or "no_klines"), (fetch_details or "")

        kl.sort(key=lambda x: x["ts"])

        target_end = ts0 + self._h24
        end_tolerance = max(2 * iv_sec, 600)

        last_ts = kl[-1].get("ts")
        if not isinstance(last_ts, datetime):
            return None, "insufficient_bars", "last_ts is invalid"

        if (target_end - last_ts).total_seconds() > end_tolerance:
            need_24 = int((24 * 60) / max(1, iv_min))
            min_bars = max(50, int(need_24 * 0.75))
            if len(kl) < min_bars:
                return None, "insufficient_bars", f"bars={len(kl)} (<{min_bars}), interval={iv_min}m"

        tol = max(120, int(iv_sec * 1.2))

        entry = self._nearest_candle_with_tolerance(kl, ts0, tolerance_seconds=tol)
        if entry is None:
            return None, "missing_entry", f"no candle near ts0 (±{tol}s, interval={iv_min}m)"

        entry_close = entry.get("close")
        if entry_close is None or entry_close <= 0:
            return None, "missing_close", "entry close is null/<=0"

        c1 = self._nearest_candle_with_tolerance(kl, ts0 + self._h1, tolerance_seconds=tol)
        c4 = self._nearest_candle_with_tolerance(kl, ts0 + self._h4, tolerance_seconds=tol)
        c24 = self._nearest_candle_with_tolerance(kl, ts0 + self._h24, tolerance_seconds=max(tol, int(iv_sec * 1.8)))

        if c1 is None:
            return None, "missing_c1", "no candle near ts0+1h"
        if c4 is None:
            return None, "missing_c4", "no candle near ts0+4h"
        if c24 is None:
            return None, "missing_c24", "no candle near ts0+24h"

        ret_1h = _pct(entry_close, c1.get("close") or entry_close)
        ret_4h = _pct(entry_close, c4.get("close") or entry_close)
        ret_24h = _pct(entry_close, c24.get("close") or entry_close)

        entry_h = entry.get("high") if entry.get("high") is not None else entry_close
        entry_l = entry.get("low") if entry.get("low") is not None else entry_close

        t15 = ts0 + self._m15
        t1 = ts0 + self._h1
        t6 = ts0 + self._h6
        t24 = ts0 + self._h24

        hi_15 = float(entry_h)
        lo_15 = float(entry_l)
        hi_1 = float(entry_h)
        lo_1 = float(entry_l)
        hi_6 = float(entry_h)
        lo_6 = float(entry_l)
        hi_24 = float(entry_h)
        lo_24 = float(entry_l)

        for c in kl:
            cts = c.get("ts")
            if not isinstance(cts, datetime):
                continue
            if cts < ts0:
                continue
            if cts > t24 + timedelta(seconds=end_tolerance):
                break

            h = c.get("high")
            l = c.get("low")

            if h is not None:
                fh = float(h)
                if cts <= t15 + timedelta(seconds=end_tolerance):
                    hi_15 = max(hi_15, fh)
                if cts <= t1 + timedelta(seconds=end_tolerance):
                    hi_1 = max(hi_1, fh)
                if cts <= t6 + timedelta(seconds=end_tolerance):
                    hi_6 = max(hi_6, fh)
                hi_24 = max(hi_24, fh)

            if l is not None:
                fl = float(l)
                if cts <= t15 + timedelta(seconds=end_tolerance):
                    lo_15 = min(lo_15, fl)
                if cts <= t1 + timedelta(seconds=end_tolerance):
                    lo_1 = min(lo_1, fl)
                if cts <= t6 + timedelta(seconds=end_tolerance):
                    lo_6 = min(lo_6, fl)
                lo_24 = min(lo_24, fl)

        max_up_15m = _pct(entry_close, hi_15)
        max_down_15m = _pct(entry_close, lo_15)
        max_up_1h = _pct(entry_close, hi_1)
        max_down_1h = _pct(entry_close, lo_1)
        max_up_6h = _pct(entry_close, hi_6)
        max_down_6h = _pct(entry_close, lo_6)
        max_up_24h = _pct(entry_close, hi_24)
        max_down_24h = _pct(entry_close, lo_24)

        return (
            float(ret_1h),
            float(ret_4h),
            float(ret_24h),
            float(max_up_15m),
            float(max_down_15m),
            float(max_up_1h),
            float(max_down_1h),
            float(max_up_6h),
            float(max_down_6h),
            float(max_up_24h),
            float(max_down_24h),
        ), None, None

    def _nearest_candle_with_tolerance(
        self,
        candles: List[Dict[str, Any]],
        target: datetime,
        tolerance_seconds: int = 300,
    ) -> Optional[Dict[str, Any]]:
        if not candles:
            return None

        if target.tzinfo is None:
            target = target.replace(tzinfo=timezone.utc)
        target = target.astimezone(timezone.utc)

        best: Optional[Dict[str, Any]] = None
        best_dt = 10**18
        tol = max(1, int(tolerance_seconds))

        for c in candles:
            ts = c.get("ts")
            if not isinstance(ts, datetime):
                continue
            dt = abs((ts - target).total_seconds())
            if dt <= tol and dt < best_dt:
                best = c
                best_dt = dt

        return best

    def _fetch_klines_paged(
        self,
        *,
        api: Any,
        symbol: str,
        start: datetime,
        end: datetime,
        interval: str,
        limit: int = 1000,
        max_pages: int = 6,
    ) -> Tuple[List[Dict[str, Any]], Optional[str], Optional[str]]:
        if start.tzinfo is None:
            start = start.replace(tzinfo=timezone.utc)
        if end.tzinfo is None:
            end = end.replace(tzinfo=timezone.utc)

        start_ms = int(start.timestamp() * 1000)
        end_ms = int(end.timestamp() * 1000)
        if end_ms <= start_ms:
            return [], "no_klines", "end<=start"

        all_candles: List[Dict[str, Any]] = []
        page = 0
        last_ms = start_ms

        while page < max_pages:
            page += 1

            try:
                resp = api.get_kline(
                    category=self._kline_category,
                    symbol=symbol,
                    interval=str(interval),
                    start=last_ms,
                    end=end_ms,
                    limit=int(limit),
                )
            except Exception as e:  # noqa: BLE001
                return [], "bybit_error", f"exception: {e}"

            ret_code = None
            ret_msg = None
            try:
                ret_code = resp.get("retCode")
                ret_msg = resp.get("retMsg")
            except Exception:
                pass

            if ret_code not in (None, 0, "0"):
                msg_l = str(ret_msg).lower()
                if "rate" in msg_l or "too many" in msg_l or "limit" in msg_l:
                    return [], "rate_limited", f"retCode={ret_code} retMsg={ret_msg}"
                return [], "bybit_retcode", f"retCode={ret_code} retMsg={ret_msg}"

            batch = self._parse_bybit_kline_list(resp)
            if not batch:
                return [], "no_klines", f"empty kline list (symbol={symbol})"

            all_candles.extend(batch)
            all_candles.sort(key=lambda x: x["ts"])

            last_ts = all_candles[-1]["ts"]
            last_ms = int(last_ts.timestamp() * 1000) + 1

            if last_ms >= end_ms:
                break
            if len(batch) < int(limit):
                break

            try:
                time.sleep(self._kline_retry_sleep_seconds)
            except Exception:
                pass

        # dedup by ts
        out: List[Dict[str, Any]] = []
        seen = set()
        for c in all_candles:
            ts = c.get("ts")
            if ts in seen:
                continue
            seen.add(ts)
            out.append(c)

        out.sort(key=lambda x: x["ts"])
        return out, None, None

    def _parse_bybit_kline_list(self, resp: Dict[str, Any]) -> List[Dict[str, Any]]:
        try:
            result = resp.get("result") or {}
            lst = result.get("list") or []
        except Exception:
            lst = []

        out: List[Dict[str, Any]] = []
        for row in lst:
            try:
                start_ms = int(float(row[0]))
                ts = datetime.fromtimestamp(start_ms / 1000.0, tz=timezone.utc)
                o = _safe_float(row[1], 0.0)
                h = _safe_float(row[2], 0.0)
                l = _safe_float(row[3], 0.0)
                c = _safe_float(row[4], 0.0)
                v = _safe_float(row[5], 0.0)
                t = _safe_float(row[6], 0.0)
                out.append({"ts": ts, "open": o, "high": h, "low": l, "close": c, "volume": v, "turnover": t})
            except Exception:
                continue
        return out

    # ----------------------------
    # Labels write/read
    # ----------------------------

    def set_labels(
        self,
        *,
        episode_id: int,
        ret_1h: float,
        ret_4h: float,
        ret_24h: float,
        max_up_15m: float,
        max_down_15m: float,
        max_up_1h: float,
        max_down_1h: float,
        max_up_6h: float,
        max_down_6h: float,
        max_up_24h: float,
        max_down_24h: float,
    ) -> None:
        self._conn.execute(
            """
            INSERT INTO labels(
              episode_id,
              ret_1h, ret_4h, ret_24h,
              max_up_15m, max_down_15m,
              max_up_1h, max_down_1h,
              max_up_6h, max_down_6h,
              max_up_24h, max_down_24h,
              labeled_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(episode_id) DO UPDATE SET
              ret_1h=excluded.ret_1h,
              ret_4h=excluded.ret_4h,
              ret_24h=excluded.ret_24h,
              max_up_15m=excluded.max_up_15m,
              max_down_15m=excluded.max_down_15m,
              max_up_1h=excluded.max_up_1h,
              max_down_1h=excluded.max_down_1h,
              max_up_6h=excluded.max_up_6h,
              max_down_6h=excluded.max_down_6h,
              max_up_24h=excluded.max_up_24h,
              max_down_24h=excluded.max_down_24h,
              labeled_at=excluded.labeled_at
            """,
            (
                int(episode_id),
                float(ret_1h),
                float(ret_4h),
                float(ret_24h),
                float(max_up_15m),
                float(max_down_15m),
                float(max_up_1h),
                float(max_down_1h),
                float(max_up_6h),
                float(max_down_6h),
                float(max_up_24h),
                float(max_down_24h),
                _utcnow_iso(),
            ),
        )
        self._conn.commit()

    def list_labeled_episodes(self, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        sql = """
        SELECT
          e.id AS episode_id,
          e.symbol,
          e.ts,
          e.scenario,
          e.score,
          e.payload_json,
          l.ret_1h,
          l.ret_4h,
          l.ret_24h,
          l.max_up_15m,
          l.max_down_15m,
          l.max_up_1h,
          l.max_down_1h,
          l.max_up_6h,
          l.max_down_6h,
          l.max_up_24h,
          l.max_down_24h
        FROM episodes e
        JOIN labels l ON l.episode_id = e.id
        ORDER BY e.id DESC
        """
        params: Tuple[Any, ...] = ()
        if limit is not None:
            sql += " LIMIT ?"
            params = (int(limit),)

        rows = self._conn.execute(sql, params).fetchall()
        out: List[Dict[str, Any]] = []
        for r in rows:
            try:
                payload = json.loads(r["payload_json"]) if r["payload_json"] else {}
            except Exception:
                payload = {}
            out.append(
                {
                    "episode_id": int(r["episode_id"]),
                    "symbol": str(r["symbol"]),
                    "ts": str(r["ts"]),
                    "scenario": str(r["scenario"]),
                    "score": float(r["score"]),
                    "payload": payload,
                    "ret_1h": float(r["ret_1h"]),
                    "ret_4h": float(r["ret_4h"]),
                    "ret_24h": float(r["ret_24h"]),
                    "max_up_15m": float(r["max_up_15m"]),
                    "max_down_15m": float(r["max_down_15m"]),
                    "max_up_1h": float(r["max_up_1h"]),
                    "max_down_1h": float(r["max_down_1h"]),
                    "max_up_6h": float(r["max_up_6h"]),
                    "max_down_6h": float(r["max_down_6h"]),
                    "max_up_24h": float(r["max_up_24h"]),
                    "max_down_24h": float(r["max_down_24h"]),
                }
            )
        return out

    def list_unlabeled_episodes_older_than(self, *, older_than: datetime, limit: int = 500) -> List[EpisodeRow]:
        sql = """
        SELECT e.id, e.symbol, e.ts, e.scenario, e.payload_json, e.score
        FROM episodes e
        LEFT JOIN labels l ON l.episode_id = e.id
        WHERE l.episode_id IS NULL
          AND e.ts <= ?
        ORDER BY e.id ASC
        LIMIT ?
        """
        rows = self._conn.execute(sql, (_to_iso(older_than), int(limit))).fetchall()
        out: List[EpisodeRow] = []
        for r in rows:
            out.append(
                EpisodeRow(
                    episode_id=int(r["id"]),
                    symbol=str(r["symbol"]),
                    ts=str(r["ts"]),
                    scenario=str(r["scenario"]),
                    payload_json=str(r["payload_json"]),
                    score=_safe_float(r["score"], 0.0),
                )
            )
        return out

    # ----------------------------
    # Episodes write/read
    # ----------------------------

    def _find_recent_duplicate_episode_id(
        self,
        *,
        symbol: str,
        scenario: str,
        ts: datetime,
        window_minutes: int,
    ) -> Optional[int]:
        try:
            if window_minutes <= 0:
                return None

            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)
            ts = ts.astimezone(timezone.utc)

            lo = ts - timedelta(minutes=int(window_minutes))
            hi = ts + timedelta(minutes=int(window_minutes))

            row = self._conn.execute(
                """
                SELECT id
                FROM episodes
                WHERE symbol = ?
                  AND scenario = ?
                  AND ts BETWEEN ? AND ?
                ORDER BY id DESC
                LIMIT 1
                """,
                (str(symbol), str(scenario), _to_iso(lo), _to_iso(hi)),
            ).fetchone()

            if row and row["id"] is not None:
                return int(row["id"])
        except Exception:
            return None
        return None

    def _ensure_payload_meta(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """
        Гарантируем, что meta.spot_available/meta.data_quality попадут в payload_json.
        (backward/forward compat: learning.py может ожидать meta.* и/или ctx.*)
        """
        try:
            # meta.spot_available
            if "meta.spot_available" not in payload:
                if "ctx.spot_available" in payload:
                    payload["meta.spot_available"] = payload.get("ctx.spot_available")
                elif "spot_available" in payload:
                    payload["meta.spot_available"] = payload.get("spot_available")

            # meta.data_quality
            if "meta.data_quality" not in payload:
                if payload.get("ctx.data_quality"):
                    payload["meta.data_quality"] = payload.get("ctx.data_quality")
                elif payload.get("data_quality"):
                    payload["meta.data_quality"] = payload.get("data_quality")

            # normalize values
            if "meta.spot_available" in payload:
                v = payload.get("meta.spot_available")
                if isinstance(v, (int, float)):
                    if v in (1, 1.0):
                        payload["meta.spot_available"] = True
                    elif v in (0, 0.0):
                        payload["meta.spot_available"] = False

            if "meta.spot_available" in payload and "meta.data_quality" not in payload:
                payload["meta.data_quality"] = "full" if bool(payload.get("meta.spot_available")) else "partial"

            # mirror to ctx.*
            if "meta.spot_available" in payload and "ctx.spot_available" not in payload:
                payload["ctx.spot_available"] = payload.get("meta.spot_available")
            if "meta.data_quality" in payload and "ctx.data_quality" not in payload:
                payload["ctx.data_quality"] = payload.get("meta.data_quality")
        except Exception:
            return payload

        return payload

    def add_episode(
        self,
        *,
        symbol: str,
        ts: datetime,
        scenario: str,
        payload: Dict[str, Any],
        score: float = 0.0,
    ) -> int:
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        ts = ts.astimezone(timezone.utc)

        existing_id = self._find_recent_duplicate_episode_id(
            symbol=str(symbol),
            scenario=str(scenario),
            ts=ts,
            window_minutes=int(self._dedup_window_minutes),
        )
        if existing_id is not None and existing_id > 0:
            logger.info(
                "EpisodeStore dedup: skip duplicate (symbol=%s scenario=%s ts=%s) -> existing_id=%s",
                str(symbol),
                str(scenario),
                _to_iso(ts),
                existing_id,
            )
            return int(existing_id)

        if isinstance(payload, dict):
            payload = self._ensure_payload_meta(dict(payload))

        payload_json = json.dumps(payload, ensure_ascii=False)

        cur = self._conn.execute(
            """
            INSERT INTO episodes(symbol, ts, scenario, score, payload_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (str(symbol), _to_iso(ts), str(scenario), float(score), payload_json, _utcnow_iso()),
        )
        self._conn.commit()
        try:
            return int(cur.lastrowid)
        except Exception:
            row = self._conn.execute("SELECT last_insert_rowid() AS id;").fetchone()
            return int(row["id"]) if row and row["id"] is not None else 0

    def get_episode_payload(self, episode_id: int) -> Dict[str, Any]:
        row = self._conn.execute("SELECT payload_json FROM episodes WHERE id = ? LIMIT 1", (int(episode_id),)).fetchone()
        if not row:
            return {}
        try:
            return json.loads(row["payload_json"]) if row["payload_json"] else {}
        except Exception:
            return {}

    @property
    def db_path(self) -> str:
        return str(self._path)