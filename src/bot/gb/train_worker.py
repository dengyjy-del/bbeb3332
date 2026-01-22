# src/bot/gb/train_worker.py
from __future__ import annotations

import json
import logging
import os
import traceback
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _utc_now_ms() -> int:
    return int(datetime.now(timezone.utc).timestamp() * 1000)


def _project_root() -> Path:
    # train_worker.py is: <root>/src/bot/gb/train_worker.py -> parents[3] == <root>
    return Path(__file__).resolve().parents[3]


def _resolve_rel_to_root(p: Path) -> Path:
    if p.is_absolute():
        return p
    return (_project_root() / p).resolve()


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    """
    Atomic write: write to temp file then replace.
    Important because trainer/main may read concurrently.
    """
    path = _resolve_rel_to_root(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _safe_read_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        path = _resolve_rel_to_root(path)
        if not path.exists():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _load_settings_from_config(config_path: str) -> Any:
    # Import inside worker function to be Windows-spawn safe.
    from ..config import load_settings

    return load_settings(config_path)


def _load_settings_from_dict(settings_dict: Dict[str, Any]) -> Any:
    # Import inside worker function to avoid heavy import at process start.
    from ..config import Settings

    return Settings.model_validate(settings_dict)


def _resolve_artifacts_dir(settings: Any) -> Path:
    """
    Canon: settings.gb.models_dir, fallback: settings.gb.trainer.artifacts_dir, else models/gb.
    If relative, resolve relative to project root (same behavior as trainer).
    """
    gb = getattr(settings, "gb", None)
    if gb is None:
        raise RuntimeError("Settings object has no 'gb' section; cannot resolve artifacts_dir.")

    models_dir = getattr(gb, "models_dir", None)
    if models_dir:
        return _resolve_rel_to_root(Path(str(models_dir)))

    trainer = getattr(gb, "trainer", None)
    if trainer is not None:
        artifacts_dir = getattr(trainer, "artifacts_dir", None)
        if artifacts_dir:
            return _resolve_rel_to_root(Path(str(artifacts_dir)))

    return _resolve_rel_to_root(Path("models/gb"))


def _resolve_status_path(settings: Any, artifacts_dir: Path, status_file_override: Optional[str] = None) -> Path:
    gb = getattr(settings, "gb", None)
    trainer = getattr(gb, "trainer", None) if gb is not None else None

    status_file = status_file_override
    if not status_file and trainer is not None:
        status_file = getattr(trainer, "status_file", None)

    status_file = str(status_file or "train_status.json")
    return _resolve_rel_to_root(artifacts_dir / status_file)


def _resolve_metadata_path(settings: Any, artifacts_dir: Path) -> Path:
    gb = getattr(settings, "gb", None)
    trainer = getattr(gb, "trainer", None) if gb is not None else None

    metadata_file = None
    if trainer is not None:
        metadata_file = getattr(trainer, "metadata_file", None)

    metadata_file = str(metadata_file or "metadata.json")
    return _resolve_rel_to_root(artifacts_dir / metadata_file)


def _normalize_extra(extra: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Keep worker-side defaults minimal and safe.
    Main contract for this task:
      - prefer outcomes table "outcomes" (dataset.py must still have fallback internally)
    """
    out: Dict[str, Any] = {}
    if isinstance(extra, dict):
        out.update(extra)

    # Explicit preference (safe even if dataset.py does fallback).
    out.setdefault("outcomes_table", "outcomes")
    return out


def _call_real_training(
    settings: Any,
    model_version: Optional[str],
    grid_version: Optional[str],
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Runs the "real" training code.

    Design goals:
      - Prefer explicit blocking entrypoint in trainer.py (train_blocking).
      - Keep backward compatible fallbacks.
      - Be resilient to unexpected **extra kwargs in older signatures.
      - Return a dict result (best-effort).
    """
    extra_norm = _normalize_extra(extra)

    from . import trainer as trainer_mod  # type: ignore

    # 1) Preferred explicit entrypoint
    fn = getattr(trainer_mod, "train_blocking", None)
    if callable(fn):
        res = fn(settings=settings, model_version=model_version, grid_version=grid_version, extra=extra_norm)
        return res if isinstance(res, dict) else {"result": res}

    # 2) Backward compatible fallbacks (best-effort; retry without extra on TypeError)
    for fn_name in (
        "train_models_blocking",
        "run_train_blocking",
        "run_blocking_train",
    ):
        f = getattr(trainer_mod, fn_name, None)
        if callable(f):
            try:
                res = f(settings=settings, model_version=model_version, grid_version=grid_version, **extra_norm)
            except TypeError:
                res = f(settings=settings, model_version=model_version, grid_version=grid_version)
            return res if isinstance(res, dict) else {"result": res}

    TrainerCls = getattr(trainer_mod, "GBTrainer", None)
    if TrainerCls is None:
        raise RuntimeError("trainer module has no GBTrainer and no blocking train entrypoint.")

    try:
        trainer = TrainerCls(settings=settings)
    except TypeError:
        trainer = TrainerCls(settings)

    candidate_methods = [
        "train",
        "train_models",
        "run_train",
        "_train",
        "fit",
        "retrain",
        "maybe_train",
    ]

    for mname in candidate_methods:
        m = getattr(trainer, mname, None)
        if not callable(m):
            continue

        # Try progressively, and if **extra breaks old signatures — retry without extra.
        try:
            try:
                res = m(model_version=model_version, grid_version=grid_version, **extra_norm)
            except TypeError:
                try:
                    res = m(version=model_version, grid_version=grid_version, **extra_norm)
                except TypeError:
                    try:
                        res = m(model_version=model_version, **extra_norm)
                    except TypeError:
                        try:
                            res = m(version=model_version, **extra_norm)
                        except TypeError:
                            try:
                                res = m(**extra_norm)
                            except TypeError:
                                res = m()
            return res if isinstance(res, dict) else {"result": res}
        except TypeError:
            # Retry without extra (signature mismatch)
            try:
                try:
                    res = m(model_version=model_version, grid_version=grid_version)
                except TypeError:
                    try:
                        res = m(version=model_version, grid_version=grid_version)
                    except TypeError:
                        try:
                            res = m(model_version=model_version)
                        except TypeError:
                            try:
                                res = m(version=model_version)
                            except TypeError:
                                res = m()
                return res if isinstance(res, dict) else {"result": res}
            except Exception:
                raise
        except Exception:
            raise

    raise RuntimeError("Could not find a callable training method on GBTrainer.")


@dataclass(frozen=True)
class TrainJobArgs:
    """
    Keep args pickle-friendly for Windows (spawn).
    Prefer passing config_path (string) rather than a heavy Settings object.
    """
    config_path: Optional[str] = None
    settings_dict: Optional[Dict[str, Any]] = None

    model_version: Optional[str] = None
    grid_version: Optional[str] = None

    # Optional override for where to write status (relative to artifacts_dir from settings)
    status_file: Optional[str] = None

    # Optional extra kwargs forwarded into trainer (kept JSON/pickle-friendly)
    extra: Optional[Dict[str, Any]] = None


def run_train_job(
    config_path: Optional[str] = None,
    settings_dict: Optional[Dict[str, Any]] = None,
    model_version: Optional[str] = None,
    grid_version: Optional[str] = None,
    status_file: Optional[str] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    """
    Top-level function suitable as multiprocessing.Process target (Windows spawn safe).

    GUARANTEE:
      - try/except/finally wraps the whole job
      - ALWAYS writes state=finished_ok or state=finished_fail
      - Does not re-raise (avoid noisy process tracebacks)
      - Emits a single definitive log line at the end

    Status contract written by this worker:
      - running:        {"state":"running", ...}
      - finished_ok:    {"state":"finished_ok","ok":true, ...}
      - finished_fail:  {"state":"finished_fail","ok":false,"error":...,"traceback":...}

    Note for this task:
      - worker injects extra.outcomes_table="outcomes" by default (dataset.py must still fallback internally).
    """
    args = TrainJobArgs(
        config_path=config_path,
        settings_dict=settings_dict,
        model_version=model_version,
        grid_version=grid_version,
        status_file=status_file,
        extra=_normalize_extra(extra),
    )

    started_at_iso = _utc_now_iso()
    started_at_ms = _utc_now_ms()

    # Always have a fallback status path (in case settings can't be loaded)
    fallback_status_file = str(args.status_file or "train_status.json")
    fallback_status_path = _resolve_rel_to_root(Path("models/gb") / fallback_status_file)

    status_path: Path = fallback_status_path
    artifacts_dir: Optional[Path] = None
    metadata_path_default: Optional[Path] = None

    ok: bool = False
    err: Optional[str] = None
    tb: Optional[str] = None
    result: Optional[Dict[str, Any]] = None
    out_model_version: Optional[str] = args.model_version
    uses_touch_model: Optional[bool] = None
    meta_path_final: Optional[Path] = None
    trainer_status: Optional[str] = None

    # Write "running" best-effort to fallback path first.
    try:
        _atomic_write_json(
            status_path,
            {
                "state": "running",
                "ok": None,
                "pid": os.getpid(),
                "started_at": started_at_iso,
                "started_at_ms": started_at_ms,
                "finished_at": None,
                "finished_at_ms": None,
                "model_version": args.model_version,
                "grid_version": args.grid_version,
                "uses_touch_model": None,
                "error": None,
                "traceback": None,
                "extra": args.extra,
            },
        )
    except Exception:
        pass

    try:
        if not args.config_path and not args.settings_dict:
            raise ValueError("run_train_job requires either config_path or settings_dict.")

        # 1) Load settings
        if args.config_path:
            settings = _load_settings_from_config(args.config_path)
        else:
            settings = _load_settings_from_dict(args.settings_dict or {})

        # 2) Resolve artifacts_dir + real status_path (+ metadata_path for post-check)
        artifacts_dir = _resolve_artifacts_dir(settings)
        status_path = _resolve_status_path(settings, artifacts_dir, status_file_override=args.status_file)
        metadata_path_default = _resolve_metadata_path(settings, artifacts_dir)

        # Overwrite "running" into the REAL status path
        try:
            _atomic_write_json(
                status_path,
                {
                    "state": "running",
                    "ok": None,
                    "pid": os.getpid(),
                    "started_at": started_at_iso,
                    "started_at_ms": started_at_ms,
                    "finished_at": None,
                    "finished_at_ms": None,
                    "model_version": args.model_version,
                    "grid_version": args.grid_version,
                    "uses_touch_model": None,
                    "error": None,
                    "traceback": None,
                    "extra": args.extra,
                },
            )
        except Exception:
            pass

        # 3) Run training
        result = _call_real_training(
            settings=settings,
            model_version=args.model_version,
            grid_version=args.grid_version,
            extra=args.extra,
        )

        # 4) Normalize trainer status / model_version
        if isinstance(result, dict):
            trainer_status = str(result.get("status") or "").strip().lower()

        if isinstance(result, dict):
            for k in ("model_version", "version", "trained_model_version"):
                if result.get(k):
                    out_model_version = str(result[k])
                    break

        # 5) Resolve metadata path (prefer trainer result if it reports models_dir/metadata_file)
        meta_path = metadata_path_default or _resolve_rel_to_root(Path("models/gb") / "metadata.json")
        if isinstance(result, dict):
            md = result.get("models_dir")
            mf = result.get("metadata_file")
            if md:
                mdp = _resolve_rel_to_root(Path(str(md)))
                meta_path = (mdp / str(mf)) if mf else (mdp / meta_path.name)
        meta_path_final = meta_path

        meta = _safe_read_json(meta_path) or {}

        # Determine uses_touch_model (best-effort)
        if isinstance(result, dict) and "uses_touch_model" in result:
            try:
                uses_touch_model = bool(result.get("uses_touch_model"))
            except Exception:
                uses_touch_model = None
        if uses_touch_model is None and isinstance(meta, dict) and "uses_touch_model" in meta:
            try:
                uses_touch_model = bool(meta.get("uses_touch_model"))
            except Exception:
                uses_touch_model = None

        # 6) Decide success
        #
        # IMPORTANT for this project:
        #  - "skip_*" (e.g., empty dataset) is NOT a worker failure; it must close the job as finished_ok,
        #    so the scheduler does not get stuck in "already_running" loops.
        ok_statuses = {
            "ok",
            "finished_ok",
            "finished_blocking",
            "trained",
            "success",
            # non-fatal skips:
            "skip",
            "skipped",
            "skip_empty_dataset",
            "skipped_one_class",
            "disabled",
            "not_due",
        }

        if trainer_status in ok_statuses or (trainer_status or "").startswith("skip"):
            ok = True
            err = None
        else:
            ok = False
            err = f"trainer_status={trainer_status or 'unknown'}"

    except BaseException as e:  # includes KeyboardInterrupt/SystemExit
        ok = False
        err = f"{type(e).__name__}: {e}"
        tb = traceback.format_exc()

        # best-effort: read uses_touch_model if metadata exists
        try:
            if metadata_path_default is not None:
                meta = _safe_read_json(metadata_path_default) or {}
                if isinstance(meta, dict) and "uses_touch_model" in meta:
                    uses_touch_model = bool(meta.get("uses_touch_model"))
        except Exception:
            pass

    finally:
        finished_at_iso = _utc_now_iso()
        finished_at_ms = _utc_now_ms()
        state = "finished_ok" if ok else "finished_fail"

        finished_payload: Dict[str, Any] = {
            "state": state,
            "ok": bool(ok),
            "pid": os.getpid(),
            "started_at": started_at_iso,
            "started_at_ms": started_at_ms,
            "finished_at": finished_at_iso,
            "finished_at_ms": finished_at_ms,
            "model_version": out_model_version,
            "grid_version": args.grid_version,
            "uses_touch_model": uses_touch_model,
            "trainer_status": trainer_status,
            "error": (None if ok else err),
            "traceback": (None if ok else tb),
            "extra": args.extra,
        }
        if result is not None:
            finished_payload["result"] = result
        if meta_path_final is not None:
            finished_payload["metadata_path"] = str(meta_path_final)
        if artifacts_dir is not None:
            finished_payload["artifacts_dir"] = str(artifacts_dir)

        # Guaranteed status write (best-effort)
        try:
            _atomic_write_json(status_path, finished_payload)
        except Exception:
            # last resort: fallback path
            try:
                _atomic_write_json(fallback_status_path, finished_payload)
            except Exception:
                pass

        # Required worker log line
        try:
            logger.info(
                "GBTrainWorker: finished ok=%s trainer_status=%s model_version=%s grid_version=%s state=%s status_path=%s error=%s",
                bool(ok),
                str(trainer_status or "na"),
                str(out_model_version or "na"),
                str(args.grid_version or "na"),
                str(state),
                str(status_path),
                str((None if ok else err) or ""),
            )
        except Exception:
            pass

        return