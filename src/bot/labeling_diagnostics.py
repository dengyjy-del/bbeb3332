# src/bot/labeling_diagnostics.py
from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


def _to_iso(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat()


def _safe_int(x: Any) -> Optional[int]:
    try:
        if x is None or x == "":
            return None
        return int(x)
    except Exception:
        return None


def _parse_tf_minutes(settings: Any) -> int:
    """
    Достаём таймфрейм для labeling из конфига.

    Поддерживаем:
      - settings.episode_store.kline_interval_minutes (как в EpisodeStore)
      - settings.episode_store.label_timeframe_minutes / label_timeframe (legacy)
    """
    tf_min = 5  # default align with EpisodeStore default

    if settings is None:
        return tf_min

    es = getattr(settings, "episode_store", None)
    if es is None:
        return tf_min

    # prefer EpisodeStore setting
    v = _safe_int(getattr(es, "kline_interval_minutes", None))
    if v and v > 0:
        return int(v)

    # legacy keys
    v_min = _safe_int(getattr(es, "label_timeframe_minutes", None))
    if v_min and v_min > 0:
        return int(v_min)

    v_str = getattr(es, "label_timeframe", None)
    v_str_i = _safe_int(v_str)
    if v_str_i and v_str_i > 0:
        return int(v_str_i)

    return tf_min


def _bars_needed(horizon: timedelta, tf_minutes: int) -> int:
    tf_minutes = max(1, int(tf_minutes))
    horizon_min = int(round(horizon.total_seconds() / 60.0))
    return int(math.ceil(horizon_min / tf_minutes))


def _required_age(horizon: timedelta, tf_minutes: int) -> timedelta:
    need = _bars_needed(horizon, tf_minutes)
    return timedelta(minutes=int(need) * max(1, int(tf_minutes)))


@dataclass
class LabelingStats:
    episodes_total: int
    episodes_delta: int
    labeled_total: int
    labeled_delta: int
    unlabeled_total: int
    ready: Dict[str, int]
    pending: Dict[str, int]


class EpisodeLabelingDiagnostics:
    """
    Печатает раз в N секунд диагностическую строку по разметке.

    Важно: готовность оцениваем по возрасту эпизода (required_age + slack),
    чтобы не вводить в заблуждение (особенно при tf=5m).
    """

    def __init__(
        self,
        settings: Any = None,
        episode_store: Any = None,
        episode_store_obj: Any = None,
        store: Any = None,
        log_every_seconds: Optional[float] = None,
    ) -> None:
        self._settings = settings
        self._store = episode_store or episode_store_obj or store

        cfg_val = None
        if settings is not None:
            # несколько вариантов размещения diagnostics в конфиге
            lcfg = getattr(settings, "learning", None)
            dcfg = getattr(lcfg, "diagnostics", None) if lcfg else None
            cfg_val = getattr(dcfg, "log_every_seconds", None) if dcfg else None

            if cfg_val is None:
                es = getattr(settings, "episode_store", None)
                dc = getattr(es, "diagnostics", None) if es else None
                cfg_val = getattr(dc, "log_every_seconds", None) if dc else None

        self._log_every_seconds = float(
            log_every_seconds if log_every_seconds is not None else (cfg_val if cfg_val is not None else 60.0)
        )
        if self._log_every_seconds < 1.0:
            self._log_every_seconds = 1.0

        self._last_log_mono: float = 0.0
        self._last_labeled_total: Optional[int] = None
        self._last_episodes_total: Optional[int] = None

        # горизонты (как в EpisodeStore)
        self._h1 = timedelta(hours=1)
        self._h4 = timedelta(hours=4)
        self._h24 = timedelta(hours=24)

        # labeling timeframe (minutes)
        self._label_tf_minutes: int = _parse_tf_minutes(settings)

        # slack: подождать хотя бы одну свечу (или минимум 120s)
        self._ready_slack_seconds: int = max(120, int(self._label_tf_minutes) * 60)

        # сколько свечей нужно на горизонты (для логов)
        self._need_1h = _bars_needed(self._h1, self._label_tf_minutes)
        self._need_4h = _bars_needed(self._h4, self._label_tf_minutes)
        self._need_24h = _bars_needed(self._h24, self._label_tf_minutes)

        # возраст, необходимый для разметки
        self._age_1h = _required_age(self._h1, self._label_tf_minutes)
        self._age_4h = _required_age(self._h4, self._label_tf_minutes)
        self._age_24h = _required_age(self._h24, self._label_tf_minutes)

    # ------------------------------------------------------------------
    # Compatibility: main.py может звать should_log(now) / should_log()
    # ------------------------------------------------------------------
    def should_log(self, *args: Any, **kwargs: Any) -> bool:
        _ = kwargs.get("now", None)
        if args:
            _ = args[0]

        now_mono = time.monotonic()
        if self._last_log_mono <= 0:
            return True
        return (now_mono - self._last_log_mono) >= self._log_every_seconds

    # ------------------------------------------------------------------
    def maybe_log(self, *args: Any, **kwargs: Any) -> None:
        try:
            now = kwargs.get("now", None)
            if now is None and args:
                now = args[0]
            if not isinstance(now, datetime):
                now = datetime.now(timezone.utc)

            if not self.should_log(now):
                return

            self._last_log_mono = time.monotonic()
            stats = self.compute(now=now)

            logger.info(
                "Labeling stats | episodes=%s (+%s) | labels=%s (+%s) | unlabeled=%s | ready: 1h=%s,4h=%s,24h=%s | pending: 1h=%s,4h=%s,24h=%s | tf=%sm need? 1h:%s 4h:%s 24h:%s",
                stats.episodes_total,
                stats.episodes_delta,
                stats.labeled_total,
                stats.labeled_delta,
                stats.unlabeled_total,
                stats.ready.get("1h", 0),
                stats.ready.get("4h", 0),
                stats.ready.get("24h", 0),
                stats.pending.get("1h", 0),
                stats.pending.get("4h", 0),
                stats.pending.get("24h", 0),
                self._label_tf_minutes,
                self._need_1h,
                self._need_4h,
                self._need_24h,
            )
        except Exception as e:  # noqa: BLE001
            logger.warning("Diagnostics failed: %s", e)

    # ------------------------------------------------------------------
    def compute(self, now: Optional[datetime] = None) -> LabelingStats:
        if not isinstance(now, datetime):
            now = datetime.now(timezone.utc)

        conn = getattr(self._store, "_conn", None)
        if conn is None:
            return LabelingStats(
                episodes_total=0,
                episodes_delta=0,
                labeled_total=0,
                labeled_delta=0,
                unlabeled_total=0,
                ready={"1h": 0, "4h": 0, "24h": 0},
                pending={"1h": 0, "4h": 0, "24h": 0},
            )

        episodes_total = int(conn.execute("SELECT COUNT(1) AS c FROM episodes;").fetchone()["c"])
        labeled_total = int(conn.execute("SELECT COUNT(1) AS c FROM labels;").fetchone()["c"])

        # deltas since last log
        episodes_delta = max(0, episodes_total - (self._last_episodes_total or episodes_total))
        labeled_delta = max(0, labeled_total - (self._last_labeled_total or labeled_total))
        self._last_episodes_total = episodes_total
        self._last_labeled_total = labeled_total

        unlabeled_total = int(
            conn.execute(
                """
                SELECT COUNT(1) AS c
                FROM episodes e
                LEFT JOIN labels l ON l.episode_id = e.id
                WHERE l.episode_id IS NULL
                """
            ).fetchone()["c"]
        )

        slack = timedelta(seconds=int(self._ready_slack_seconds))

        def ready_count(required_age: timedelta) -> int:
            cutoff = now - required_age - slack
            return int(
                conn.execute(
                    """
                    SELECT COUNT(1) AS c
                    FROM episodes e
                    LEFT JOIN labels l ON l.episode_id = e.id
                    WHERE l.episode_id IS NULL
                      AND e.ts <= ?
                    """,
                    (_to_iso(cutoff),),
                ).fetchone()["c"]
            )

        r1 = ready_count(self._age_1h)
        r4 = ready_count(self._age_4h)
        r24 = ready_count(self._age_24h)

        return LabelingStats(
            episodes_total=episodes_total,
            episodes_delta=episodes_delta,
            labeled_total=labeled_total,
            labeled_delta=labeled_delta,
            unlabeled_total=unlabeled_total,
            ready={"1h": r1, "4h": r4, "24h": r24},
            pending={"1h": max(0, unlabeled_total - r1), "4h": max(0, unlabeled_total - r4), "24h": max(0, unlabeled_total - r24)},
        )

    # ------------------------------------------------------------------
    # Backward-compatible helpers used in some older mains
    # ------------------------------------------------------------------
    def compute_from_unlabeled_ts(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        try:
            now = kwargs.get("now")
            if not isinstance(now, datetime):
                now = datetime.now(timezone.utc)
            s = self.compute(now=now)
            return {
                "episodes_total": s.episodes_total,
                "episodes_delta": s.episodes_delta,
                "labeled_total": s.labeled_total,
                "labeled_delta": s.labeled_delta,
                "unlabeled_total": s.unlabeled_total,
                "ready": s.ready,
                "pending": s.pending,
            }
        except Exception:
            return {
                "episodes_total": 0,
                "episodes_delta": 0,
                "labeled_total": 0,
                "labeled_delta": 0,
                "unlabeled_total": 0,
                "ready": {},
                "pending": {},
            }

    def log(self, *args: Any, **kwargs: Any) -> None:
        self.maybe_log(*args, **kwargs)


# Backward compatibility alias (старые импорты)
LabelingDiagnostics = EpisodeLabelingDiagnostics