# src/bot/outputs.py
from __future__ import annotations

import asyncio
import json
import logging
import queue
import random
import threading
import time
from dataclasses import asdict, dataclass, is_dataclass
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import aiohttp

from .config import Settings
from .models import Signal

logger = logging.getLogger(__name__)

# ============================================================
#  Shared formatting (console + telegram)
# ============================================================

_TELEGRAM_HARD_LIMIT = 4096
_TELEGRAM_SAFE_LIMIT = 3800


def _safe_float(x: Any, default: float = 0.0) -> float:
    try:
        if x is None:
            return default
        v = float(x)
        if v != v or v in (float("inf"), float("-inf")):
            return default
        return v
    except Exception:
        return default


def _safe_scenario_str(sig: Signal) -> str:
    try:
        sc = getattr(sig, "scenario", None)
        if sc is None:
            return "signal"
        if hasattr(sc, "value"):
            return str(getattr(sc, "value"))
        return str(sc)
    except Exception:
        return "signal"


def _safe_symbol_str(sig: Signal) -> str:
    try:
        s = getattr(sig, "symbol", None)
        return str(s) if s else "UNKNOWN"
    except Exception:
        return "UNKNOWN"


def _safe_header(sig: Signal) -> str:
    try:
        if hasattr(sig, "short_label") and callable(getattr(sig, "short_label")):
            h = sig.short_label()  # type: ignore[misc]
            if h:
                return str(h)
    except Exception:
        pass

    sym = _safe_symbol_str(sig)
    scen = _safe_scenario_str(sig)
    return f"{sym} | {scen}"


def _format_data_quality_line(sig: Signal) -> Optional[str]:
    details = getattr(sig, "details", None) or {}
    try:
        dq = details.get("data_quality")
        spot_av = details.get("spot_available")
    except Exception:
        return None

    if dq is None and spot_av is None:
        return None

    dq_s = str(dq) if dq is not None else "unknown"
    spot_av_b = bool(spot_av) if spot_av is not None else None

    if dq_s == "partial":
        if spot_av_b is False:
            return "Data quality: partial (spot unavailable)"
        return "Data quality: partial"

    return None


def _format_message(sig: Signal) -> str:
    """
    IMPORTANT: This must match Telegram formatting semantics (includes snapshot).
    ConsoleOutput relies on this too.
    """
    try:
        ts = getattr(sig, "ts", None)
        ts_str = ts.strftime("%Y-%m-%d %H:%M:%S UTC") if ts else "unknown time"
    except Exception:
        ts_str = "unknown time"

    header = _safe_header(sig)
    score_str = f"Score: {_safe_float(getattr(sig, 'score', 0.0), 0.0):.3f}"

    dq_line = _format_data_quality_line(sig)

    try:
        msg_body = str(getattr(sig, "message", "") or "")
    except Exception:
        msg_body = ""

    if dq_line and ("Data quality:" not in msg_body):
        base = f"{header}\n{ts_str}\n{score_str}\n{dq_line}\n\n{msg_body}"
    else:
        base = f"{header}\n{ts_str}\n{score_str}\n\n{msg_body}"

    snapshot = None
    try:
        snapshot = (getattr(sig, "details", None) or {}).get("snapshot")
    except Exception:
        snapshot = None

    if snapshot:
        return f"{base}\n\n{snapshot}"
    return base


# ============================================================
#  Telegram chunking
# ============================================================


def _chunk_text(text: str, limit: int = _TELEGRAM_SAFE_LIMIT) -> List[str]:
    if not text:
        return [""]

    if limit <= 0 or len(text) <= limit:
        return [text]

    chunks: List[str] = []
    cur: List[str] = []
    cur_len = 0

    for line in text.splitlines(True):  # keepends=True
        if len(line) > limit:
            if cur:
                chunks.append("".join(cur).rstrip("\n"))
                cur = []
                cur_len = 0

            start = 0
            while start < len(line):
                part = line[start : start + limit]
                chunks.append(part.rstrip("\n"))
                start += limit
            continue

        if cur_len + len(line) > limit:
            if cur:
                chunks.append("".join(cur).rstrip("\n"))
            cur = [line]
            cur_len = len(line)
        else:
            cur.append(line)
            cur_len += len(line)

    if cur:
        chunks.append("".join(cur).rstrip("\n"))

    safe_chunks: List[str] = []
    for ch in chunks:
        if len(ch) <= _TELEGRAM_HARD_LIMIT:
            safe_chunks.append(ch)
        else:
            i = 0
            while i < len(ch):
                safe_chunks.append(ch[i : i + _TELEGRAM_SAFE_LIMIT])
                i += _TELEGRAM_SAFE_LIMIT

    safe_chunks = [c for c in safe_chunks if c.strip() != ""]
    return safe_chunks if safe_chunks else [text[:limit]]


# ============================================================
#  JSON-safe serialization helper (FileOutput)
# ============================================================


def _json_default(obj: Any) -> Any:
    """
    Make json.dumps() resilient:
      - dataclass -> asdict()
      - pydantic v2 -> model_dump()
      - pydantic v1 -> dict()
      - Enum -> value
      - datetime -> isoformat()
      - Path -> str
      - set/tuple -> list
      - bytes -> decode
      - fallback -> str(obj)
    """
    try:
        if is_dataclass(obj):
            return asdict(obj)
    except Exception:
        pass

    try:
        md = getattr(obj, "model_dump", None)
        if callable(md):
            return md()
    except Exception:
        pass

    try:
        dct = getattr(obj, "dict", None)
        if callable(dct):
            return dct()
    except Exception:
        pass

    try:
        if isinstance(obj, Enum):
            return obj.value
    except Exception:
        pass

    try:
        if isinstance(obj, datetime):
            return obj.isoformat()
    except Exception:
        pass

    try:
        if isinstance(obj, Path):
            return str(obj)
    except Exception:
        pass

    try:
        if isinstance(obj, (set, tuple)):
            return list(obj)
    except Exception:
        pass

    try:
        if isinstance(obj, bytes):
            return obj.decode("utf-8", errors="replace")
    except Exception:
        pass

    return str(obj)


# ============================================================
#  Small config getters
# ============================================================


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


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(float(lo), min(float(v), float(hi)))


def _sleep_backoff_sync(attempt: int, base: float, max_s: float) -> None:
    b = max(0.05, float(base)) * (2 ** max(0, int(attempt)))
    b = min(float(max_s), b)
    b *= 0.8 + 0.4 * random.random()
    time.sleep(max(0.01, float(b)))


def _to_str(v: Any) -> str:
    if v is None:
        return ""
    try:
        return str(v).strip()
    except Exception:
        return ""


def _to_int(v: Any) -> Optional[int]:
    if v is None:
        return None
    try:
        return int(v)
    except Exception:
        return None


def _pick_thread_id(obj: Any) -> Optional[int]:
    """
    Thread/topic id naming is inconsistent across configs and older code.
    Support both:
      - message_thread_id (Telegram official API field)
      - thread_id (user configs sometimes use this)
      - telegram_thread_id (legacy)
    """
    v = _get_attr(obj, "message_thread_id", None)
    if v is None:
        v = _get_attr(obj, "thread_id", None)
    if v is None:
        v = _get_attr(obj, "telegram_thread_id", None)
    return _to_int(v)


# ============================================================
#  Reliable Telegram sender (queue + retry + auto reinit)
# ============================================================


@dataclass
class _TelegramJob:
    token: str
    chat_id: str
    chunks: List[str]
    header: str = ""
    parse_mode: Optional[str] = None
    disable_web_preview: bool = True

    # forum topics support (optional)
    message_thread_id: Optional[int] = None

    attempt: int = 0
    next_chunk_idx: int = 0
    created_ts: float = 0.0

    def __post_init__(self) -> None:
        if not self.created_ts:
            self.created_ts = time.time()


class _ReliableTelegramSender:
    """
    One background worker per sender instance.
    - Sync .enqueue(...) from main thread(s)
    - Worker owns asyncio loop + aiohttp session
    - Retries with exponential backoff
    - If loop/session dies => auto reinit and continue from queue
    """

    TELEGRAM_API_URL = "https://api.telegram.org"

    def __init__(
        self,
        *,
        name: str,
        max_queue: int,
        resend_attempts: int,
        resend_backoff_s: float,
        timeout_total_s: float,
        backoff_max_s: float,
        inter_chunk_delay_s: float = 0.08,
    ) -> None:
        self._name = str(name)
        self._log = logging.getLogger(f"signals.telegram.{self._name}")

        self._max_queue = int(max(1, max_queue))
        self._resend_attempts = int(max(0, resend_attempts))
        self._resend_backoff_s = float(max(0.05, resend_backoff_s))
        self._timeout_total_s = float(_clamp(timeout_total_s, 2.0, 60.0))
        self._backoff_max_s = float(_clamp(backoff_max_s, 1.0, 120.0))
        self._inter_chunk_delay_s = float(_clamp(inter_chunk_delay_s, 0.0, 1.0))

        self._q: "queue.Queue[_TelegramJob]" = queue.Queue(maxsize=self._max_queue)
        self._stop_evt = threading.Event()

        self._thread: Optional[threading.Thread] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._session: Optional[aiohttp.ClientSession] = None

        self._start_lock = threading.Lock()
        self._started = False

        # Pending buffer to avoid "Failed to schedule send" on early startup
        self._pending_lock = threading.Lock()
        self._pending: List[_TelegramJob] = []

        self._ensure_started()

    def _ensure_started(self) -> None:
        with self._start_lock:
            if self._started and self._thread is not None and self._thread.is_alive():
                return

            # reset state; worker will recreate loop/session
            self._stop_evt.clear()
            self._thread = threading.Thread(target=self._run_thread, name=f"{self._name}-tg-sender", daemon=True)
            self._thread.start()
            self._started = True

    def close(self, *, timeout_s: float = 3.0) -> None:
        try:
            self._stop_evt.set()
        except Exception:
            pass

        # try to stop the loop quickly
        try:
            if self._loop is not None and not self._loop.is_closed():
                self._loop.call_soon_threadsafe(self._loop.stop)
        except Exception:
            pass

        try:
            if self._thread is not None:
                self._thread.join(timeout=float(max(0.1, timeout_s)))
        except Exception:
            pass

        self._thread = None
        self._loop = None
        self._session = None
        self._started = False

    def enqueue(self, job: _TelegramJob) -> None:
        # Always try to keep a worker alive
        self._ensure_started()

        # If queue is full, do not silently drop.
        # Policy: drop OLDEST with loud log, then enqueue the new one.
        if self._q.full():
            dropped = False
            try:
                old = self._q.get_nowait()
                dropped = True
                self._log.error(
                    "Telegram queue overflow (max_queue=%s) -> dropping OLDEST job header=%s age=%.1fs",
                    self._max_queue,
                    old.header or "na",
                    max(0.0, time.time() - float(old.created_ts or time.time())),
                )
            except Exception:
                pass
            if dropped:
                try:
                    self._q.task_done()
                except Exception:
                    pass

        # put_nowait may still fail if multiple writers; then buffer into pending and retry shortly.
        try:
            self._q.put_nowait(job)
            return
        except Exception:
            with self._pending_lock:
                self._pending.append(job)
            self._log.warning("Telegram enqueue failed (queue contention). Buffered pending=%s", len(self._pending))

    def _drain_pending_into_queue_best_effort(self) -> None:
        with self._pending_lock:
            if not self._pending:
                return
            pending = self._pending
            self._pending = []

        for j in pending:
            try:
                self._q.put_nowait(j)
            except Exception:
                # if still no capacity, keep in pending
                with self._pending_lock:
                    self._pending.insert(0, j)
                    for jj in pending[pending.index(j) + 1 :]:
                        self._pending.append(jj)
                break

    def _run_thread(self) -> None:
        try:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            self._loop = loop
            loop.create_task(self._worker_main())
            loop.run_forever()
        except Exception as e:  # noqa: BLE001
            self._log.exception("Telegram sender thread crashed: %s", e)
        finally:
            try:
                if self._loop is not None and not self._loop.is_closed():
                    self._loop.run_until_complete(self._close_session_async())
            except Exception:
                pass
            try:
                if self._loop is not None and not self._loop.is_closed():
                    self._loop.close()
            except Exception:
                pass

    async def _init_session_async(self) -> None:
        if self._session is not None and not self._session.closed:
            return
        try:
            timeout = aiohttp.ClientTimeout(total=float(self._timeout_total_s))
            self._session = aiohttp.ClientSession(timeout=timeout)
            self._log.info("Telegram session initialized (timeout=%.2fs)", float(self._timeout_total_s))
        except Exception as e:  # noqa: BLE001
            self._session = None
            self._log.warning("Telegram session init failed: %s", e)

    async def _close_session_async(self) -> None:
        try:
            if self._session is not None:
                await self._session.close()
        except Exception:
            pass
        self._session = None

    async def _worker_main(self) -> None:
        await self._init_session_async()

        while not self._stop_evt.is_set():
            # periodically drain pending
            try:
                self._drain_pending_into_queue_best_effort()
            except Exception:
                pass

            # blocking get in thread-safe queue via to_thread
            try:
                job = await asyncio.to_thread(self._q.get, True, 0.5)
            except Exception:
                continue

            try:
                await self._send_job(job)
            except Exception as e:  # noqa: BLE001
                self._log.exception("Telegram send job crashed (will retry if attempts left): %s", e)
                await self._handle_retry(job, reason=str(e) or "exception")
            finally:
                try:
                    self._q.task_done()
                except Exception:
                    pass

        # graceful stop
        await self._close_session_async()

    async def _handle_retry(self, job: _TelegramJob, *, reason: str) -> None:
        if job.attempt >= self._resend_attempts:
            self._log.error(
                "Telegram send FAILED permanently after %s attempts: header=%s reason=%s",
                job.attempt + 1,
                job.header or "na",
                reason,
            )
            return

        job.attempt += 1

        # session may be poisoned; recreate before retry
        try:
            await self._close_session_async()
        except Exception:
            pass

        backoff = min(self._backoff_max_s, self._resend_backoff_s * (2 ** max(0, job.attempt - 1)))
        backoff *= 0.8 + 0.4 * random.random()

        self._log.warning(
            "Telegram send retry scheduled: attempt=%s/%s backoff=%.2fs header=%s reason=%s",
            job.attempt + 1,
            self._resend_attempts + 1,
            backoff,
            job.header or "na",
            reason,
        )
        try:
            await asyncio.sleep(max(0.01, float(backoff)))
        except Exception:
            pass

        # re-enqueue (best-effort); if overflow happens it will be loudly logged
        self.enqueue(job)

    async def _send_job(self, job: _TelegramJob) -> None:
        if not job.chunks:
            return

        if self._session is None or self._session.closed:
            await self._init_session_async()
        if self._session is None:
            await self._handle_retry(job, reason="no_session")
            return

        # send remaining chunks in order; on failure -> retry remaining from current index
        total = len(job.chunks)
        idx = int(max(0, job.next_chunk_idx))

        while idx < total:
            ok, reason = await self._send_one_chunk(
                token=job.token,
                chat_id=job.chat_id,
                text=job.chunks[idx],
                parse_mode=job.parse_mode,
                disable_web_preview=job.disable_web_preview,
                message_thread_id=job.message_thread_id,
            )
            if not ok:
                job.next_chunk_idx = idx
                await self._handle_retry(job, reason=reason or "send_failed")
                return

            idx += 1
            job.next_chunk_idx = idx

            if total > 1 and idx < total and self._inter_chunk_delay_s > 0:
                try:
                    await asyncio.sleep(self._inter_chunk_delay_s)
                except Exception:
                    pass

        # success
        age = max(0.0, time.time() - float(job.created_ts or time.time()))
        self._log.info(
            "Telegram delivered: chunks=%s attempts_used=%s age=%.2fs header=%s",
            total,
            job.attempt + 1,
            age,
            job.header or "na",
        )

    async def _send_one_chunk(
        self,
        *,
        token: str,
        chat_id: str,
        text: str,
        parse_mode: Optional[str],
        disable_web_preview: bool,
        message_thread_id: Optional[int],
    ) -> tuple[bool, str]:
        if self._session is None or self._session.closed:
            return False, "no_session"

        url = f"{self.TELEGRAM_API_URL}/bot{token}/sendMessage"
        payload: Dict[str, Any] = {
            "chat_id": str(chat_id),
            "text": str(text or ""),
            "disable_web_page_preview": bool(disable_web_preview),
        }
        if parse_mode:
            payload["parse_mode"] = str(parse_mode)
        if message_thread_id is not None:
            try:
                payload["message_thread_id"] = int(message_thread_id)
            except Exception:
                pass

        t0 = time.time()
        try:
            async with self._session.post(url, json=payload) as resp:
                dt = time.time() - t0
                if resp.status != 200:
                    body = await resp.text()
                    return False, f"http_{resp.status}:{body[:600]}"
                if dt >= 2.5:
                    self._log.warning("Telegram chunk sent SLOW dt=%.3fs", dt)
                return True, "ok"
        except Exception as e:  # noqa: BLE001
            return False, f"exception:{e}"


# ============================================================
#  Base interface
# ============================================================


class BaseOutput:
    def send(self, signal: Signal) -> None:
        raise NotImplementedError

    def close(self) -> None:
        return None


# ============================================================
#  Console output
# ============================================================


class ConsoleOutput(BaseOutput):
    def __init__(self) -> None:
        self._log = logging.getLogger("signals.console")

    def send(self, signal: Signal) -> None:
        text = _format_message(signal)
        self._log.info("%s", text)
        print(text)
        print("-" * 80)


# ============================================================
#  File output
# ============================================================


class FileOutput(BaseOutput):
    def __init__(self, file_path: str) -> None:
        self._path = Path(file_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self._path.open("a", encoding="utf-8")
        self._log = logging.getLogger("signals.file")

    def send(self, signal: Signal) -> None:
        scenario_s = _safe_scenario_str(signal)
        record = {
            "ts": getattr(signal, "ts", None).isoformat() if getattr(signal, "ts", None) else None,
            "symbol": _safe_symbol_str(signal),
            "scenario": scenario_s,
            "score": _safe_float(getattr(signal, "score", 0.0), 0.0),
            "message": getattr(signal, "message", None),
            "details": getattr(signal, "details", None),
        }
        self._file.write(json.dumps(record, ensure_ascii=False, default=_json_default) + "\n")
        self._file.flush()
        self._log.debug("Signal written to %s: %s", self._path, _safe_header(signal))

    def close(self) -> None:
        try:
            self._file.close()
        except Exception as e:  # noqa: BLE001
            self._log.warning("Error closing signals file %s: %s", self._path, e)


# ============================================================
#  Telegram output (reliable, queued, auto-reinit)
# ============================================================


class TelegramOutput(BaseOutput):
    def __init__(self, bot_token: str, chat_id: str, *, settings: Optional[Settings] = None) -> None:
        if not bot_token or not chat_id:
            raise ValueError("TelegramOutput requires both bot_token and chat_id")

        self._bot_token = str(bot_token)
        self._chat_id = str(chat_id)
        self._log = logging.getLogger("signals.telegram_main")

        # New config path (preferred): settings.telegram.*
        tg_cfg = _get_attr(settings, "telegram", None) if settings is not None else None

        # Backward compatible paths (legacy): settings.output.*
        out_cfg = _get_attr(settings, "output", None) if settings is not None else None

        max_queue = int(_get_attr(tg_cfg, "max_queue", None) or _get_attr(out_cfg, "telegram_max_queue", 200) or 200)
        resend_attempts = int(
            _get_attr(tg_cfg, "resend_attempts", None) or _get_attr(out_cfg, "telegram_max_retries", 3) or 3
        )
        resend_backoff = float(
            _get_attr(tg_cfg, "resend_backoff", None) or _get_attr(out_cfg, "telegram_backoff_base_seconds", 0.6) or 0.6
        )

        timeout_s = float(
            _get_attr(tg_cfg, "timeout_seconds", None) or _get_attr(out_cfg, "telegram_timeout_seconds", 8.0) or 8.0
        )
        backoff_max_s = float(
            _get_attr(tg_cfg, "backoff_max_seconds", None)
            or _get_attr(out_cfg, "telegram_backoff_max_seconds", 8.0)
            or 8.0
        )

        # Optional: forum topic thread id (best-effort)
        self._message_thread_id: Optional[int] = None
        if out_cfg is not None:
            v = _get_attr(out_cfg, "telegram_message_thread_id", None)
            if v is None:
                v = _get_attr(out_cfg, "telegram_thread_id", None)
            if v is None:
                v = _get_attr(tg_cfg, "message_thread_id", None)
            if v is not None:
                try:
                    self._message_thread_id = int(v)
                except Exception:
                    self._message_thread_id = None

        self._sender = _ReliableTelegramSender(
            name="main",
            max_queue=max_queue,
            resend_attempts=resend_attempts,
            resend_backoff_s=resend_backoff,
            timeout_total_s=timeout_s,
            backoff_max_s=backoff_max_s,
        )

        self._log.info(
            "TelegramOutput initialized (max_queue=%s resend_attempts=%s resend_backoff=%.2fs timeout=%.2fs)",
            max_queue,
            resend_attempts,
            resend_backoff,
            timeout_s,
        )

    def send(self, signal: Signal) -> None:
        full_text = _format_message(signal)
        chunks = _chunk_text(full_text, _TELEGRAM_SAFE_LIMIT)

        header = _safe_header(signal)
        self._log.info("Telegram enqueue: chunks=%s header=%s", len(chunks), header)

        job = _TelegramJob(
            token=self._bot_token,
            chat_id=self._chat_id,
            chunks=chunks,
            header=header,
            parse_mode=None,
            disable_web_preview=True,
            message_thread_id=self._message_thread_id,
        )
        self._sender.enqueue(job)

    def close(self) -> None:
        try:
            self._sender.close(timeout_s=3.0)
        except Exception:
            pass


# ============================================================
#  GB Telegram: 3 separate bots/tokens (reliable too)
# ============================================================


@dataclass(frozen=True)
class TelegramTarget:
    token: str
    chat_id: str
    message_thread_id: Optional[int] = None


class MultiTelegramGBOutput:
    """
    Dedicated sender for Gradient Boosting routing levels:
      - gb60, gb70, gb90

    Router uses:
      send_gb(level="gb60"|"gb70"|"gb90", text="...")

    Config supported:
      settings.telegram_gb.enabled
      settings.telegram_gb.bot60.enabled/token/chat_id/message_thread_id
      settings.telegram_gb.bot70.enabled/token/chat_id/message_thread_id
      settings.telegram_gb.bot90.enabled/token/chat_id/message_thread_id
    """

    def __init__(self, targets: Dict[str, TelegramTarget], *, settings: Optional[Settings] = None) -> None:
        self._targets = dict(targets)
        self._log = logging.getLogger("signals.telegram_gb")

        if not self._targets:
            self._sender = None
            return

        # Prefer: settings.telegram_gb.* overrides; fall back to settings.telegram.* and legacy output.*
        tg_base = _get_attr(settings, "telegram", None) if settings is not None else None
        tg_gb = _get_attr(settings, "telegram_gb", None) if settings is not None else None
        if tg_gb is None and settings is not None:
            tg_gb = _get_attr(settings, "gb_telegram", None)
        out_cfg = _get_attr(settings, "output", None) if settings is not None else None

        max_queue = int(
            _get_attr(tg_gb, "max_queue", None)
            or _get_attr(tg_base, "max_queue", None)
            or _get_attr(out_cfg, "telegram_max_queue", 200)
            or 200
        )
        resend_attempts = int(
            _get_attr(tg_gb, "resend_attempts", None)
            or _get_attr(tg_base, "resend_attempts", None)
            or _get_attr(out_cfg, "telegram_max_retries", 3)
            or 3
        )
        resend_backoff = float(
            _get_attr(tg_gb, "resend_backoff", None)
            or _get_attr(tg_base, "resend_backoff", None)
            or _get_attr(out_cfg, "telegram_backoff_base_seconds", 0.6)
            or 0.6
        )
        timeout_s = float(
            _get_attr(tg_gb, "timeout_seconds", None)
            or _get_attr(tg_base, "timeout_seconds", None)
            or _get_attr(out_cfg, "telegram_timeout_seconds", 8.0)
            or 8.0
        )
        backoff_max_s = float(
            _get_attr(tg_gb, "backoff_max_seconds", None)
            or _get_attr(tg_base, "backoff_max_seconds", None)
            or _get_attr(out_cfg, "telegram_backoff_max_seconds", 8.0)
            or 8.0
        )

        self._sender = _ReliableTelegramSender(
            name="gb",
            max_queue=max_queue,
            resend_attempts=resend_attempts,
            resend_backoff_s=resend_backoff,
            timeout_total_s=timeout_s,
            backoff_max_s=backoff_max_s,
        )

        self._log.info(
            "MultiTelegramGBOutput initialized (levels=%s max_queue=%s resend_attempts=%s)",
            ",".join(sorted(self._targets.keys())),
            max_queue,
            resend_attempts,
        )

    @property
    def enabled(self) -> bool:
        return bool(self._targets) and self._sender is not None

    def close(self) -> None:
        try:
            if self._sender is not None:
                self._sender.close(timeout_s=3.0)
        except Exception:
            pass

    def send_gb(
        self,
        *,
        level: str,
        text: str,
        parse_mode: Optional[str] = None,
        disable_web_preview: bool = True,
    ) -> None:
        if self._sender is None:
            return

        lvl = str(level).strip().lower()
        tgt = self._targets.get(lvl) or self._targets.get(self._normalize_level_alias(lvl))
        if tgt is None:
            self._log.debug("GB telegram target not configured for level=%s", lvl)
            return

        chunks = _chunk_text(str(text or ""), _TELEGRAM_SAFE_LIMIT)
        job = _TelegramJob(
            token=tgt.token,
            chat_id=tgt.chat_id,
            chunks=chunks,
            header=f"gb:{lvl}",
            parse_mode=parse_mode,
            disable_web_preview=bool(disable_web_preview),
            message_thread_id=tgt.message_thread_id,
        )
        self._log.info("GB Telegram enqueue: level=%s chunks=%s", lvl, len(chunks))
        self._sender.enqueue(job)

    @staticmethod
    def _normalize_level_alias(level: str) -> str:
        if level in ("60", "bot60", "gb_60", "gb-60", "level60"):
            return "gb60"
        if level in ("70", "bot70", "gb_70", "gb-70", "level70"):
            return "gb70"
        if level in ("90", "bot90", "gb_90", "gb-90", "level90"):
            return "gb90"
        return level


def _extract_gb_targets_from_settings(settings: Settings) -> Dict[str, TelegramTarget]:
    out: Dict[str, TelegramTarget] = {}

    tg_gb = getattr(settings, "telegram_gb", None)
    if tg_gb is None:
        tg_gb = getattr(settings, "gb_telegram", None)
    if tg_gb is None:
        return out

    # global gate
    try:
        enabled_global = getattr(tg_gb, "enabled", None)
        if enabled_global is False:
            return out
    except Exception:
        pass

    def add(level: str, token: Any, chat_id: Any, message_thread_id: Any = None) -> None:
        t = _to_str(token)
        c = _to_str(chat_id)
        if t and c:
            out[level] = TelegramTarget(token=t, chat_id=c, message_thread_id=_to_int(message_thread_id))

    def add_from_bot(level: str, bot_obj: Any) -> None:
        if bot_obj is None:
            return
        try:
            bot_enabled = getattr(bot_obj, "enabled", None)
            if bot_enabled is False:
                return
        except Exception:
            pass
        add(
            level,
            getattr(bot_obj, "token", None),
            getattr(bot_obj, "chat_id", None),
            getattr(bot_obj, "message_thread_id", None),
        )

    try:
        add_from_bot("gb60", getattr(tg_gb, "bot60", None))
        add_from_bot("gb70", getattr(tg_gb, "bot70", None))
        add_from_bot("gb90", getattr(tg_gb, "bot90", None))
    except Exception:
        pass

    if "gb60" not in out:
        add("gb60", getattr(tg_gb, "gb60_token", None), getattr(tg_gb, "gb60_chat_id", None))
    if "gb70" not in out:
        add("gb70", getattr(tg_gb, "gb70_token", None), getattr(tg_gb, "gb70_chat_id", None))
    if "gb90" not in out:
        add("gb90", getattr(tg_gb, "gb90_token", None), getattr(tg_gb, "gb90_chat_id", None))

    if "gb60" not in out:
        add("gb60", getattr(tg_gb, "bot60_token", None), getattr(tg_gb, "bot60_chat_id", None))
    if "gb70" not in out:
        add("gb70", getattr(tg_gb, "bot70_token", None), getattr(tg_gb, "bot70_chat_id", None))
    if "gb90" not in out:
        add("gb90", getattr(tg_gb, "bot90_token", None), getattr(tg_gb, "bot90_chat_id", None))

    try:
        levels = getattr(tg_gb, "levels", None)
        if isinstance(levels, dict):
            for lvl in ("gb60", "gb70", "gb90"):
                if lvl in out:
                    continue
                v = levels.get(lvl) or levels.get(lvl.upper())
                if isinstance(v, dict):
                    if v.get("enabled") is False:
                        continue
                    add(lvl, v.get("token"), v.get("chat_id"), v.get("message_thread_id"))
    except Exception:
        pass

    if isinstance(tg_gb, dict):
        for lvl in ("gb60", "gb70", "gb90"):
            if lvl in out:
                continue
            v = tg_gb.get(lvl)
            if isinstance(v, dict):
                if v.get("enabled") is False:
                    continue
                add(lvl, v.get("token"), v.get("chat_id"), v.get("message_thread_id"))

    return out


# ============================================================
#  NEW: Trading Telegram output (separate bot/channel)
# ============================================================


class MultiTelegramTradingOutput:
    """
    Dedicated sender for "trading ideas" stream (tickets/policy-layer).

    Public API:
      send_trading(text="...", level="trade")

    We keep it intentionally simple: one logical level "trade".
    """

    def __init__(self, targets: Dict[str, TelegramTarget], *, settings: Optional[Settings] = None) -> None:
        self._targets = dict(targets)
        self._log = logging.getLogger("signals.telegram_trading")

        if not self._targets:
            self._sender = None
            return

        tg_base = _get_attr(settings, "telegram", None) if settings is not None else None

        # Optional: allow reliability overrides under telegram_trading.* (dict-based / future extensions)
        tg_trade = None
        if settings is not None:
            tg_trade = _get_attr(settings, "telegram_trading", None) or _get_attr(settings, "trading_telegram", None)

        out_cfg = _get_attr(settings, "output", None) if settings is not None else None

        max_queue = int(
            _get_attr(tg_trade, "max_queue", None)
            or _get_attr(tg_base, "max_queue", None)
            or _get_attr(out_cfg, "telegram_max_queue", 200)
            or 200
        )
        resend_attempts = int(
            _get_attr(tg_trade, "resend_attempts", None)
            or _get_attr(tg_base, "resend_attempts", None)
            or _get_attr(out_cfg, "telegram_max_retries", 3)
            or 3
        )
        resend_backoff = float(
            _get_attr(tg_trade, "resend_backoff", None)
            or _get_attr(tg_base, "resend_backoff", None)
            or _get_attr(out_cfg, "telegram_backoff_base_seconds", 0.6)
            or 0.6
        )
        timeout_s = float(
            _get_attr(tg_trade, "timeout_seconds", None)
            or _get_attr(tg_base, "timeout_seconds", None)
            or _get_attr(out_cfg, "telegram_timeout_seconds", 8.0)
            or 8.0
        )
        backoff_max_s = float(
            _get_attr(tg_trade, "backoff_max_seconds", None)
            or _get_attr(tg_base, "backoff_max_seconds", None)
            or _get_attr(out_cfg, "telegram_backoff_max_seconds", 8.0)
            or 8.0
        )

        self._sender = _ReliableTelegramSender(
            name="trading",
            max_queue=max_queue,
            resend_attempts=resend_attempts,
            resend_backoff_s=resend_backoff,
            timeout_total_s=timeout_s,
            backoff_max_s=backoff_max_s,
        )

        self._log.info(
            "MultiTelegramTradingOutput initialized (targets=%s max_queue=%s resend_attempts=%s)",
            ",".join(sorted(self._targets.keys())),
            max_queue,
            resend_attempts,
        )

    @property
    def enabled(self) -> bool:
        return bool(self._targets) and self._sender is not None

    def close(self) -> None:
        try:
            if self._sender is not None:
                self._sender.close(timeout_s=3.0)
        except Exception:
            pass

    def send_trading(
        self,
        *,
        text: str,
        level: str = "trade",
        parse_mode: Optional[str] = None,
        disable_web_preview: bool = True,
    ) -> None:
        if self._sender is None:
            return

        lvl = str(level or "trade").strip().lower() or "trade"
        tgt = self._targets.get(lvl) or self._targets.get("trade")
        if tgt is None:
            self._log.debug("Trading telegram target not configured for level=%s", lvl)
            return

        chunks = _chunk_text(str(text or ""), _TELEGRAM_SAFE_LIMIT)
        job = _TelegramJob(
            token=tgt.token,
            chat_id=tgt.chat_id,
            chunks=chunks,
            header=f"trade:{lvl}",
            parse_mode=parse_mode,
            disable_web_preview=bool(disable_web_preview),
            message_thread_id=tgt.message_thread_id,
        )
        self._log.info("Trading Telegram enqueue: level=%s chunks=%s", lvl, len(chunks))
        self._sender.enqueue(job)


def _extract_trading_targets_from_settings(settings: Settings) -> Dict[str, TelegramTarget]:
    """
    Extract a single "trade" target from config.

    Required by routing/trading contour:
      - MUST look at settings.telegram_trading first (token/chat_id/thread_id/message_thread_id)
      - If not present/empty, fall back to legacy/nested layouts.

    Returns:
      {"trade": TelegramTarget(...)} or {}
    """
    out: Dict[str, TelegramTarget] = {}

    def _add_trade(token: Any, chat_id: Any, thread_id: Any = None) -> None:
        t = _to_str(token)
        c = _to_str(chat_id)
        if t and c:
            out["trade"] = TelegramTarget(token=t, chat_id=c, message_thread_id=_to_int(thread_id))

    # ------------------------------------------------------------
    # 1) Preferred: settings.telegram_trading (from config.yaml)
    # ------------------------------------------------------------
    tg_trade = getattr(settings, "telegram_trading", None) or getattr(settings, "trading_telegram", None)
    if tg_trade is not None:
        try:
            if _get_attr(tg_trade, "enabled", True) is False:
                return {}
        except Exception:
            pass

        # Preferred flat fields
        token = _get_attr(tg_trade, "token", None)
        chat_id = _get_attr(tg_trade, "chat_id", None)
        thr = _pick_thread_id(tg_trade)
        _add_trade(token, chat_id, thr)

        if out:
            return out

        # Back/forward compat: nested bot target
        bot = _get_attr(tg_trade, "bot", None)
        if bot is not None:
            try:
                if _get_attr(bot, "enabled", True) is False:
                    return {}
            except Exception:
                pass
            _add_trade(_get_attr(bot, "token", None), _get_attr(bot, "chat_id", None), _pick_thread_id(bot))
            if out:
                return out

    # ------------------------------------------------------------
    # 2) Nested: settings.gb_trading.* (legacy/plausible layouts)
    # ------------------------------------------------------------
    gb_trading = getattr(settings, "gb_trading", None) or getattr(settings, "gbTrading", None)
    if gb_trading is not None:
        try:
            if _get_attr(gb_trading, "enabled", True) is False:
                return {}
        except Exception:
            pass

        # gb_trading.telegram (target-like)
        tgt = _get_attr(gb_trading, "telegram", None) or _get_attr(gb_trading, "trading_telegram", None)
        if tgt is not None:
            try:
                if _get_attr(tgt, "enabled", True) is False:
                    return {}
            except Exception:
                pass
            _add_trade(_get_attr(tgt, "token", None), _get_attr(tgt, "chat_id", None), _pick_thread_id(tgt))
            if out:
                return out

        # gb_trading.output.trade (dict-like)
        v = _get_nested(gb_trading, "output.trade", None)
        if isinstance(v, dict):
            if v.get("enabled") is False:
                return {}
            _add_trade(v.get("token"), v.get("chat_id"), v.get("message_thread_id") or v.get("thread_id"))
            if out:
                return out

        # gb_trading.trade (dict-like)
        v = _get_attr(gb_trading, "trade", None)
        if isinstance(v, dict):
            if v.get("enabled") is False:
                return {}
            _add_trade(v.get("token"), v.get("chat_id"), v.get("message_thread_id") or v.get("thread_id"))
            if out:
                return out

    # ------------------------------------------------------------
    # 3) Dict-based top-level fallback (only if Settings allows extra fields)
    # ------------------------------------------------------------
    try:
        d = getattr(settings, "__dict__", {}) or {}
        v = d.get("telegram_trading") or d.get("trading_telegram")
        if isinstance(v, dict):
            if v.get("enabled") is False:
                return {}
            _add_trade(v.get("token"), v.get("chat_id"), v.get("message_thread_id") or v.get("thread_id"))
            if out:
                return out
    except Exception:
        pass

    return out


# ============================================================
#  OutputManager: aggregator + GB sender accessor + Trading accessor
# ============================================================


class OutputManager:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._outputs: List[BaseOutput] = []
        self._log = logging.getLogger("signals.manager")

        # Always build these (even if disabled by config): router will receive a non-None object.
        self._gb_output = MultiTelegramGBOutput(_extract_gb_targets_from_settings(settings), settings=settings)
        self._trading_output = MultiTelegramTradingOutput(_extract_trading_targets_from_settings(settings), settings=settings)

        out_cfg = getattr(settings, "output", None)
        if out_cfg is None:
            self._log.error("Settings has no 'output' section. Check config.py / Settings model.")
            # Still keep GB/Trading outputs accessible
            return

        if bool(getattr(out_cfg, "console_enabled", False)):
            self._outputs.append(ConsoleOutput())

        file_path = getattr(out_cfg, "file_path", None)
        if bool(getattr(out_cfg, "file_enabled", False)) and file_path:
            self._outputs.append(FileOutput(str(file_path)))

        if bool(getattr(out_cfg, "telegram_enabled", False)):
            token = getattr(settings, "telegram_bot_token", None)
            chat_id = getattr(out_cfg, "telegram_chat_id", None)
            if token and chat_id:
                try:
                    self._outputs.append(TelegramOutput(str(token), str(chat_id), settings=settings))
                except ValueError as e:
                    self._log.warning("Telegram output disabled: %s", e)
            else:
                self._log.warning("Telegram output enabled, but TELEGRAM_BOT_TOKEN or telegram_chat_id is missing")

        # NEW: telegram_main for metric snapshots
        tg_main_cfg = getattr(settings, "telegram_main", None)
        if tg_main_cfg is not None and bool(getattr(tg_main_cfg, "enabled", False)):
            main_token = getattr(tg_main_cfg, "token", None)
            main_chat_id = getattr(tg_main_cfg, "chat_id", None)
            main_thread_id = getattr(tg_main_cfg, "message_thread_id", None)
            if main_token and main_chat_id:
                try:
                    main_output = TelegramOutput(str(main_token), str(main_chat_id), settings=settings)
                    # Set thread_id if specified
                    if main_thread_id is not None:
                        try:
                            main_output._message_thread_id = int(main_thread_id)
                        except (ValueError, TypeError):
                            pass
                    self._outputs.append(main_output)
                    self._log.info("telegram_main output enabled: chat_id=%s", main_chat_id)
                except ValueError as e:
                    self._log.warning("telegram_main output disabled: %s", e)
            else:
                self._log.warning("telegram_main enabled but token or chat_id missing")

        if not self._outputs:
            self._log.warning("No outputs configured  signals will be ignored")

        if self._gb_output.enabled:
            self._log.info("GB Telegram outputs enabled: %s", ",".join(sorted(self._gb_output._targets.keys())))
        else:
            self._log.info("GB Telegram outputs disabled (telegram_gb not configured yet).")

        if self._trading_output.enabled:
            self._log.info(
                "Trading Telegram output enabled: %s", ",".join(sorted(self._trading_output._targets.keys()))
            )
        else:
            self._log.info("Trading Telegram output disabled (telegram_trading not configured yet).")

    def get_gb_output(self) -> MultiTelegramGBOutput:
        return self._gb_output

    def get_trading_output(self) -> MultiTelegramTradingOutput:
        return self._trading_output

    def send_gb(self, *, level: str, text: str, **kwargs: Any) -> None:
        try:
            self._gb_output.send_gb(level=level, text=text, **kwargs)
        except Exception as e:  # noqa: BLE001
            self._log.warning("Error sending GB message: %s", e)

    def send_trading(self, *, text: str, level: str = "trade", **kwargs: Any) -> None:
        try:
            self._trading_output.send_trading(text=text, level=level, **kwargs)
        except Exception as e:  # noqa: BLE001
            self._log.warning("Error sending TRADING message: %s", e)

    def publish(self, signal: Union[Signal, tuple, list]) -> None:
        sig: Optional[Signal] = None

        if isinstance(signal, Signal):
            sig = signal
        elif isinstance(signal, (tuple, list)) and signal:
            kind = signal[0]
            if kind == "signal" and len(signal) >= 2 and isinstance(signal[1], Signal):
                sig = signal[1]
            else:
                self._log.debug("publish called with non-Signal tuple/list: %r", signal)
        else:
            self._log.debug("publish called with unsupported type: %r", type(signal))

        if sig is None:
            return

        for out in self._outputs:
            try:
                out.send(sig)
            except Exception as e:  # noqa: BLE001
                self._log.warning("Error sending signal to %s: %s", out.__class__.__name__, e)

    def close(self) -> None:
        for out in self._outputs:
            try:
                out.close()
            except Exception as e:  # noqa: BLE001
                self._log.warning("Error closing output %s: %s", out.__class__.__name__, e)

        try:
            self._gb_output.close()
        except Exception as e:  # noqa: BLE001
            self._log.warning("Error closing GB telegram output: %s", e)

        try:
            self._trading_output.close()
        except Exception as e:  # noqa: BLE001
            self._log.warning("Error closing Trading telegram output: %s", e)
