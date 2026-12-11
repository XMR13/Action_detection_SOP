from __future__ import annotations

import json
import math
import csv
import io
import shutil
import stat as stat_module
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Literal, Optional, Tuple
import re
from datetime import datetime, date as Date
import copy
import functools
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import uuid

import cv2

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from .auth import BasicAuthConfig, BasicAuthMiddleware, issue_session_token
from .alert_index import AlertArtifact, AlertIndex
from .review_store import (
    get_alert_review,
    get_alert_reviews_by_uid,
    get_review,
    get_reviews_by_uid,
    init_db,
    upsert_alert_review,
    upsert_review,
)
from .session_index import SessionArtifact, SessionIndex
from .helmet_report import MAX_HELMET_XLSX_ALERTS, build_helmet_workbook
from .settings import WebMvpSettings
from .sop_report import MAX_SOP_XLSX_SESSIONS, build_sop_workbook
from .sop_status import (
    ReviewOverrideError,
    evaluate_sop_status,
    effective_review_for_session,
    normalize_session_checklist_payload,
    operator_verdict,
    validate_review_overrides,
    validate_roll_review_decision,
)
from ..shifts import as_wib, assign_shift_for_interval, parse_iso_datetime
from ..source_security import redact_source_credentials, redact_source_fields

API_CONTRACT_VERSION = "2026-10-06.v1"
_MAX_REVIEW_NOTE_LEN = 4000


def _display_status(value: str) -> str:
    # Render "NOT_DONE" as "NOT DONE" to match UI labels.
    return value.replace("_", " ").upper() if value else "-"

def _parse_iso_ts(value: Any) -> float:
    dt = parse_iso_datetime(value)
    return as_wib(dt).timestamp() if dt is not None else 0.0


def _compute_shift_fields_from_isos(start_iso: Any, end_iso: Any) -> Dict[str, Any]:
    start_dt = parse_iso_datetime(start_iso) or parse_iso_datetime(end_iso)
    if start_dt is None:
        return {}
    end_dt = parse_iso_datetime(end_iso) or start_dt
    assignment = assign_shift_for_interval(start_dt=start_dt, end_dt=end_dt)
    if assignment is None:
        return {}
    return assignment.to_iso_fields()


# Every request filters the whole session history by shift date, so the shift
# of every stored session is looked up on every call. Shift windows are fixed
# in code, so the result depends only on the two timestamps: cache it.
_cached_shift_fields_from_isos = functools.lru_cache(maxsize=262_144)(_compute_shift_fields_from_isos)


def _shift_fields_from_isos(*, start_iso: Any, end_iso: Any) -> Dict[str, Any]:
    try:
        fields = _cached_shift_fields_from_isos(start_iso, end_iso)
    except TypeError:  # unhashable values in a malformed record
        fields = _compute_shift_fields_from_isos(start_iso, end_iso)
    return dict(fields)  # callers get their own copy of the cached dict


def _record_shift_fields(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Prefer timestamps so older records with calendar-based dates read correctly.

    Timestamp-free records retain valid saved shift metadata. Their folder date
    is a final fallback, because no shift can be inferred from a date alone.
    """
    calculated = _shift_fields_from_isos(
        start_iso=payload.get("start_time_iso"), end_iso=payload.get("end_time_iso"),
    )
    if calculated:
        return calculated
    shift_date = str(payload.get("shift_date") or "")
    return {
        "shift_id": str(payload.get("shift_id") or ""),
        "shift_name": str(payload.get("shift_name") or ""),
        "shift_date": shift_date if _parse_date_ymd(shift_date) is not None else "",
    }


def _reporting_date(payload: Dict[str, Any], *, storage_date: str) -> str:
    """Website dates follow the assigned shift, independently of artifact paths."""
    return str(_record_shift_fields(payload).get("shift_date") or storage_date)


def _normalize_shift_filter(value: Any) -> str:
    """
    Normalze filter data
    """
    raw = str(value or "").strip().upper().replace(" ", "").replace("_", "")
    #basics if staement for normalziing the if statements
    if raw in {"S1", "SHIFT1", "1"}:
        return "S1"
    if raw in {"S2", "SHIFT2", "2"}:
        return "S2"
    if raw in {"S3", "SHIFT3", "3"}:
        return "S3"
    return "ALL"


def _sessions_root_signature_ns(data_dir: Path) -> int:
    """
    Cheap change detector for ingestion into sessions folders under `data_dir`.

    The runner MVP commonly writes to `<data_dir>/<run_name>/sessions/<date>/...`,
    while the "web-first" layout is `<data_dir>/sessions/<date>/...`.

    We watch:
    - `<data_dir>/sessions`
    - `<data_dir>/*/sessions` (one-level nested runner outputs)

    For each sessions root, we look at:
    - the root mtime
    - mtimes of the immediate date subdirectories
    - mtimes of the session subdirectories

    Creating a new session directory updates the parent date directory mtime,
    and writing its finalized checklist updates the session directory mtime.
    This detects both new sessions and completed sessions without reading JSON.
    """

    def mtime_ns(p: Path) -> int:
        try:
            return int(p.stat().st_mtime_ns)
        except FileNotFoundError:
            return 0
        except OSError:
            return 0

    def iter_session_roots() -> List[Path]:
        roots: List[Path] = []
        direct = data_dir / "sessions"
        if direct.exists() and direct.is_dir():
            roots.append(direct)
        try:
            for child in data_dir.iterdir():
                if not child.is_dir():
                    continue
                if child.name.startswith(".") or child.name in {"_web_cache"}:
                    continue
                nested = child / "sessions"
                if nested.exists() and nested.is_dir():
                    roots.append(nested)
        except OSError:
            # If the directory is temporarily unavailable, keep signature stable.
            pass
        # Dedupe by resolved path.
        unique: Dict[str, Path] = {}
        for r in roots:
            try:
                unique[str(r.resolve())] = r
            except OSError:
                unique[str(r)] = r
        return list(unique.values())

    sig = 0
    for root in iter_session_roots():
        sig = max(sig, mtime_ns(root))
        try:
            for date_dir in root.iterdir():
                if not date_dir.is_dir():
                    continue
                sig = max(sig, mtime_ns(date_dir))
                try:
                    for session_dir in date_dir.iterdir():
                        if session_dir.is_dir():
                            sig = max(sig, mtime_ns(session_dir))
                except OSError:
                    continue
        except OSError:
            continue
    return sig


def _alerts_root_signature_ns(data_dir: Path) -> int:
    def mtime_ns(p: Path) -> int:
        try:
            return int(p.stat().st_mtime_ns)
        except FileNotFoundError:
            return 0
        except OSError:
            return 0

    roots: List[Path] = []
    direct = data_dir / "alerts"
    if direct.exists() and direct.is_dir():
        roots.append(direct)
    try:
        for child in data_dir.iterdir():
            if not child.is_dir():
                continue
            if child.name.startswith(".") or child.name in {"_web_cache"}:
                continue
            nested = child / "alerts"
            if nested.exists() and nested.is_dir():
                roots.append(nested)
    except OSError:
        pass

    sig = 0
    unique: Dict[str, Path] = {}
    for root in roots:
        try:
            unique[str(root.resolve())] = root
        except OSError:
            unique[str(root)] = root
    for root in unique.values():
        sig = max(sig, mtime_ns(root))
        try:
            for child in root.iterdir():
                if child.is_dir():
                    sig = max(sig, mtime_ns(child))
        except OSError:
            continue
    return sig


def _utc_iso_from_timestamp(ts: float) -> Optional[str]:
    if ts <= 0:
        return None
    try:
        return datetime.utcfromtimestamp(ts).isoformat(timespec="seconds") + "Z"
    except Exception:
        return None


def _dir_stats(path: Path) -> Dict[str, Any]:
    files = 0
    total_bytes = 0
    newest_mtime = 0.0
    exists = path.exists()
    is_dir = path.is_dir()
    if exists and is_dir:
        try:
            for child in path.rglob("*"):
                try:
                    if not child.is_file():
                        continue
                    st = child.stat()
                except OSError:
                    continue
                files += 1
                total_bytes += int(st.st_size)
                newest_mtime = max(newest_mtime, float(st.st_mtime))
        except OSError:
            pass
    return {
        "path": str(path),
        "exists": bool(exists),
        "files": int(files),
        "bytes": int(total_bytes),
        "last_modified_utc": _utc_iso_from_timestamp(newest_mtime),
    }


def _spool_bucket_stats(path: Path, *, now_ts: Optional[float] = None) -> Dict[str, Any]:
    now = float(now_ts if now_ts is not None else time.time())
    stats = _dir_stats(path)
    oldest_pending_ts = 0.0
    newest_pending_ts = 0.0
    if path.exists() and path.is_dir():
        try:
            for child in path.glob("*.json"):
                try:
                    st = child.stat()
                except OSError:
                    continue
                ts = float(st.st_mtime)
                oldest_pending_ts = ts if oldest_pending_ts <= 0 else min(oldest_pending_ts, ts)
                newest_pending_ts = max(newest_pending_ts, ts)
        except OSError:
            pass
    stats["oldest_item_utc"] = _utc_iso_from_timestamp(oldest_pending_ts)
    stats["newest_item_utc"] = _utc_iso_from_timestamp(newest_pending_ts)
    stats["oldest_item_age_s"] = max(0.0, now - oldest_pending_ts) if oldest_pending_ts > 0 else None
    return stats


def _spool_pending_retry_stats(path: Path, *, now_ts: Optional[float] = None) -> Dict[str, Any]:
    """Queue retry for attempting to upload the files and folders"""
    now = float(now_ts if now_ts is not None else time.time())
    ready_now_files = 0
    retry_due_files = 0
    retry_scheduled_files = 0
    invalid_payload_files = 0
    max_attempts_seen = 0
    oldest_task_created_ts = 0.0
    next_retry_ts = 0.0


    if path.exists() and path.is_dir():
        try:
            #ts stand for timestamp
            for child in path.glob("*.json"):
                fallback_created_ts = 0.0
                try:
                    st = child.stat()
                    fallback_created_ts = float(st.st_mtime)
                except OSError:
                    fallback_created_ts = 0.0
                try:
                    payload_raw = child.read_text(encoding="utf-8")
                    payload = json.loads(payload_raw)
                except Exception:
                    invalid_payload_files += 1
                    continue
                if not isinstance(payload, dict):
                    invalid_payload_files += 1
                    continue

                attempts_raw = payload.get("attempts", 0)
                try:
                    attempts = max(0, int(attempts_raw))
                except Exception:
                    attempts = 0
                max_attempts_seen = max(max_attempts_seen, attempts)

                created_ts = _parse_iso_ts(payload.get("created_at_utc")) or fallback_created_ts
                if created_ts > 0:
                    oldest_task_created_ts = created_ts if oldest_task_created_ts <= 0 else min(oldest_task_created_ts, created_ts)

                next_retry_raw = payload.get("next_retry_ts", 0.0)
                try:
                    due_ts = float(next_retry_raw)
                except Exception:
                    due_ts = 0.0
                if due_ts <= 0:
                    ready_now_files += 1
                    continue
                if due_ts <= now:
                    ready_now_files += 1
                    if attempts > 0:
                        retry_due_files += 1
                    next_retry_ts = due_ts if next_retry_ts <= 0 else min(next_retry_ts, due_ts)
                    continue
                retry_scheduled_files += 1
                next_retry_ts = due_ts if next_retry_ts <= 0 else min(next_retry_ts, due_ts)
        except OSError:
            pass

    oldest_task_age_s: Optional[float] = None
    if oldest_task_created_ts > 0:
        oldest_task_age_s = max(0.0, now - oldest_task_created_ts)
    next_retry_in_s: Optional[float] = None
    if next_retry_ts > 0:
        next_retry_in_s = max(0.0, next_retry_ts - now)

    return {
        "ready_now_files": int(ready_now_files),
        "retry_due_files": int(retry_due_files),
        "retry_scheduled_files": int(retry_scheduled_files),
        "invalid_payload_files": int(invalid_payload_files),
        "max_attempts_seen": int(max_attempts_seen),
        "oldest_task_created_utc": _utc_iso_from_timestamp(oldest_task_created_ts),
        "oldest_task_age_s": oldest_task_age_s,
        "next_retry_utc": _utc_iso_from_timestamp(next_retry_ts),
        "next_retry_in_s": next_retry_in_s,
    }


def _spool_state_file_stats(spool_root: Path, *, now_ts: Optional[float] = None) -> Dict[str, Any]:
    now = float(now_ts if now_ts is not None else time.time())
    state_path = spool_root / "state.json"
    out: Dict[str, Any] = {
        "path": str(state_path),
        "exists": state_path.exists(),
        "parse_error": None,
        "generated_at_utc": None,
        "generated_age_s": None,
        "is_stale": None,
        "watch_mode": None,
        "cycle": None,
        "last_success_utc": None,
        "last_dead_utc": None,
    }
    if not state_path.exists() or not state_path.is_file():
        return out
    try:
        payload = json.loads(state_path.read_text(encoding="utf-8"))
    except Exception as exc:
        out["parse_error"] = str(exc)
        return out
    if not isinstance(payload, dict):
        out["parse_error"] = "state payload must be object"
        return out

    generated_at = payload.get("generated_at_utc")
    generated_ts = _parse_iso_ts(generated_at)
    generated_age_s: Optional[float] = None
    is_stale: Optional[bool] = None
    if generated_ts > 0:
        generated_age_s = max(0.0, now - generated_ts)
        is_stale = generated_age_s > 300.0

    out["generated_at_utc"] = generated_at if isinstance(generated_at, str) else None
    out["generated_age_s"] = generated_age_s
    out["is_stale"] = is_stale
    out["watch_mode"] = bool(payload.get("watch_mode")) if "watch_mode" in payload else None
    out["cycle"] = int(payload.get("cycle")) if isinstance(payload.get("cycle"), (int, float)) else None
    out["last_success_utc"] = payload.get("last_success_utc") if isinstance(payload.get("last_success_utc"), str) else None
    out["last_dead_utc"] = payload.get("last_dead_utc") if isinstance(payload.get("last_dead_utc"), str) else None
    return out


def _safe_file_size(path: Path) -> int:
    try:
        if path.exists() and path.is_file():
            return int(path.stat().st_size)
    except OSError:
        return 0
    return 0


def _disk_health(
    disk: Any,
    *,
    warning_used_pct: float,
    critical_used_pct: float,
) -> Dict[str, Any]:
    total = max(0, int(disk.total))
    used = max(0, int(disk.used))
    free = max(0, int(disk.free))
    used_pct = (used / total * 100.0) if total > 0 else 0.0
    free_pct = (free / total * 100.0) if total > 0 else 0.0
    warning = float(warning_used_pct)
    critical = float(critical_used_pct)
    if critical < warning:
        critical = warning

    #the issues as a list of string
    issues: List[str] = []
    status = "ok"
    if used_pct >= critical:
        status = "critical"
        issues.append("disk_used_pct_critical")
    elif used_pct >= warning:
        status = "warning"
        issues.append("disk_used_pct_warning")

    return {
        "status": status,
        "issues": issues,
        "used_pct": round(float(used_pct), 3),
        "free_pct": round(float(free_pct), 3),
        "warning_used_pct": round(float(warning), 3),
        "critical_used_pct": round(float(critical), 3),
    }


def _session_storage_breakdown(sessions: List[SessionArtifact]) -> Dict[str, Any]:
    checklist_bytes = 0
    run_config_bytes = 0
    thumbnail_bytes = 0
    evidence_json_bytes = 0
    evidence_clip_bytes = 0
    annotated_video_bytes = 0
    evidence_clip_files = 0
    annotated_video_files = 0

    for session in sessions:
        checklist_bytes += _safe_file_size(session.paths.checklist_json)
        run_config_bytes += _safe_file_size(session.paths.run_config_json)
        thumbnail_bytes += _safe_file_size(session.paths.thumbnail_jpg)
        evidence_json_bytes += _safe_file_size(session.paths.evidence_json)

        annotated_path = session.paths.session_dir / "annotated.mp4"
        annotated_size = _safe_file_size(annotated_path)
        if annotated_size > 0:
            annotated_video_files += 1
            annotated_video_bytes += annotated_size

        evidence_dir = session.paths.session_dir / "evidence"
        if evidence_dir.exists() and evidence_dir.is_dir():
            try:
                for clip in evidence_dir.iterdir():
                    if clip.suffix.lower() not in {".mp4", ".webm"} or not clip.is_file():
                        continue
                    clip_size = _safe_file_size(clip)
                    if clip_size <= 0:
                        continue
                    evidence_clip_files += 1
                    evidence_clip_bytes += clip_size
            except OSError:
                continue

    categories = {
        "checklists": {"files": len(sessions), "bytes": int(checklist_bytes)},
        "run_configs": {"files": sum(1 for s in sessions if s.paths.run_config_json.exists()), "bytes": int(run_config_bytes)},
        "thumbnails": {"files": sum(1 for s in sessions if s.paths.thumbnail_jpg.exists()), "bytes": int(thumbnail_bytes)},
        "evidence_manifests": {"files": sum(1 for s in sessions if s.paths.evidence_json.exists()), "bytes": int(evidence_json_bytes)},
        "evidence_clips": {"files": int(evidence_clip_files), "bytes": int(evidence_clip_bytes)},
        "annotated_videos": {"files": int(annotated_video_files), "bytes": int(annotated_video_bytes)},
    }
    total_bytes = sum(int(item["bytes"]) for item in categories.values())
    total_files = sum(int(item["files"]) for item in categories.values())
    return {
        "categories": categories,
        "total_files": int(total_files),
        "total_bytes": int(total_bytes),
    }


# A session row checks its evidence files 3-4 times (review evidence, clip
# count, first clip), each time resolving paths on disk. Inside one request
# (see _evidence_check_scope) each answer is remembered, so the disk is checked
# once per file. Nothing is kept between requests: retention can delete a
# video at any time and the next request must see that.
_evidence_check_memo: ContextVar[Optional[Dict[Tuple[Any, ...], Any]]] = ContextVar(
    "evidence_check_memo", default=None
)


@contextmanager
def _evidence_check_scope() -> Iterator[None]:
    token = _evidence_check_memo.set({})
    try:
        yield
    finally:
        _evidence_check_memo.reset(token)


def _with_evidence_check_scope(fn: Any) -> Any:
    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        with _evidence_check_scope():
            return fn(*args, **kwargs)

    return wrapper


def _remember_evidence_check(key: Tuple[Any, ...], compute: Any) -> Any:
    memo = _evidence_check_memo.get()
    if memo is None:
        return compute()
    if key not in memo:
        memo[key] = compute()
    return memo[key]


def _single_evidence_video(session: SessionArtifact) -> Optional[Dict[str, Any]]:
    video = session.evidence.get("video")
    if not isinstance(video, dict) or not isinstance(video.get("file"), str):
        return None
    key = ("video", str(session.paths.session_dir), session.session_uid,
           json.dumps(video, sort_keys=True, default=str))
    result = _remember_evidence_check(key, lambda: _compute_single_evidence_video(session))
    return copy.deepcopy(result) if result is not None else None  # callers may change their copy


def _session_file_path(session: SessionArtifact, rel_path: str) -> Path:
    """Path of a file inside the session folder, for existence checks.

    Plain relative paths with no symlink inside the session folder skip the two
    full-path resolves of _safe_session_dir (one lstat per path component each),
    which dominated the session list on long date ranges. Anything else (.., an
    absolute path, a symlink) still goes through _safe_session_dir.
    """
    parts = rel_path.split("/")
    if rel_path and not rel_path.startswith("/") and all(p not in ("", ".", "..") for p in parts):
        path = session.paths.session_dir
        for part in parts:
            path = path / part
            if path.is_symlink():
                break
        else:
            return path
    return _safe_session_dir(session.paths.session_dir, session, rel_path)


def _compute_single_evidence_video(session: SessionArtifact) -> Optional[Dict[str, Any]]:
    video = session.evidence.get("video")
    if not isinstance(video, dict) or not isinstance(video.get("file"), str):
        return None
    try:
        relative = video["file"].replace("\\", "/")
        path = _session_file_path(session, relative)
        if path.suffix.lower() != ".webm":
            return None
        stat = path.stat()
        if not stat_module.S_ISREG(stat.st_mode) or stat.st_size <= 0:
            return None
        duration = float(video["duration_s"])
        fps = float(video["fps"])
        count = float(video["frame_count"])
        if (not all(math.isfinite(v) for v in (duration, fps, count))
                or not 0 < fps <= 240 or not 0 < count <= 10_000 or not count.is_integer()
                or not math.isclose(duration, count / fps, abs_tol=1e-6)):
            return None
        events = video.get("events", [])
        if not isinstance(events, list):
            return None
        for event in events:
            if not isinstance(event, dict) or not isinstance(event.get("name"), str):
                return None
            position = float(event["playback_time_s"])
            source_time = float(event["source_time_s"])
            if not math.isfinite(source_time) or not math.isfinite(position) or not 0 <= position < duration:
                return None
        url = f"/media/{session.session_uid}/{relative}?v={stat.st_size}-{stat.st_mtime_ns}"
        return {"file": relative, "url": url, "playback_url": url,
                "fps": fps, "frame_count": int(count), "duration_s": duration,
                "events": [{"name": e["name"], "label": str(e.get("label", e["name"])),
                            "playback_time_s": float(e["playback_time_s"]),
                            "source_time_s": float(e["source_time_s"])} for e in events]}
    except (HTTPException, KeyError, TypeError, ValueError, OSError):
        return None


def _legacy_clip_file_exists(session: SessionArtifact, rel_file: str) -> bool:
    key = ("clip", str(session.paths.session_dir), rel_file)
    return bool(_remember_evidence_check(key, lambda: _compute_legacy_clip_file_exists(session, rel_file)))


def _compute_legacy_clip_file_exists(session: SessionArtifact, rel_file: str) -> bool:
    try:
        path = _session_file_path(session, rel_file)
    except (HTTPException, TypeError, ValueError, RuntimeError, OSError):
        return False
    return path.is_file()


def _clip_count(session: SessionArtifact) -> int:
    if _single_evidence_video(session) is not None:
        return 1
    clips = session.evidence.get("clips")
    if isinstance(clips, list):
        count = 0
        for clip in clips:
            if not isinstance(clip, dict):
                continue
            rel_file = clip.get("file")
            if not isinstance(rel_file, str) or not rel_file:
                continue
            if _legacy_clip_file_exists(session, rel_file.replace("\\", "/")):
                count += 1
        return count
    return 0


def _first_clip_rel_file(session: SessionArtifact) -> Optional[str]:
    video = _single_evidence_video(session)
    if video is not None:
        return video["file"]
    clips = session.evidence.get("clips")
    if not isinstance(clips, list) or not clips:
        return None
    for clip in clips:
        if not isinstance(clip, dict):
            continue
        rel_file = clip.get("file")
        if not isinstance(rel_file, str) or not rel_file:
            continue
        # Evidence writer may emit Windows-style separators; normalize for URLs.
        rel_file = rel_file.replace("\\", "/")
        if _legacy_clip_file_exists(session, rel_file):
            return rel_file
    return None


def _matches_evidence_filter(*, clip_count: int, has_thumbnail: bool, evidence_filter: str) -> bool:
    mode = str(evidence_filter or "ANY").upper()
    if mode == "CLIP_THUMB":
        return clip_count > 0 and has_thumbnail
    if mode == "CLIP_ONLY":
        return clip_count > 0 and not has_thumbnail
    if mode == "THUMB_ONLY":
        return clip_count <= 0 and has_thumbnail
    return True


def _has_review_evidence(session: SessionArtifact) -> bool:
    return _clip_count(session) > 0 or session.paths.thumbnail_jpg.exists()


def _effective_review_for_web(*, session: SessionArtifact, review: Any, settings: WebMvpSettings) -> Any:
    return effective_review_for_session(
        session=session,
        review=review,
        auto_approve_done_enabled=settings.auto_approve_done_enabled,
        auto_approve_min_duration_s=settings.auto_approve_min_duration_s,
        has_evidence=_has_review_evidence(session),
        auto_scope_enabled=settings.auto_scope_enabled,
    )


def _safe_session_dir(data_dir: Path, session: SessionArtifact, rel_path: str) -> Path:
    base = session.paths.session_dir.resolve()
    target = (session.paths.session_dir / rel_path).resolve()
    if base == target:
        return target
    try:
        target.relative_to(base)
    except ValueError as e:
        raise HTTPException(status_code=400, detail="Invalid media path") from e
    return target


def _safe_alert_dir(alert: AlertArtifact, rel_path: str) -> Path:
    base = alert.paths.alert_dir.resolve()
    target = (alert.paths.alert_dir / rel_path).resolve()
    if base == target:
        return target
    try:
        target.relative_to(base)
    except ValueError as e:
        raise HTTPException(status_code=400, detail="Invalid media path") from e
    return target


def _safe_cache_file_name(rel_path: str, src_path: Path) -> str:
    src_stat = src_path.stat()
    digest_src = f"{rel_path}|{src_path.name}|{src_stat.st_size}|{src_stat.st_mtime_ns}"
    digest = hashlib.sha1(digest_src.encode("utf-8"), usedforsecurity=False).hexdigest()[:20]
    return f"{digest}.mp4"


def _try_transcode_with_ffmpeg(*, src_path: Path, dst_path: Path) -> bool:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return False
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(src_path),
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-movflags",
        "+faststart",
        str(dst_path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, check=False)
    except Exception:
        return False
    if proc.returncode != 0:
        return False
    return dst_path.exists() and dst_path.stat().st_size > 0


def _try_transcode_with_opencv(*, src_path: Path, dst_path: Path) -> bool:
    cap = cv2.VideoCapture(str(src_path))
    if not cap.isOpened():
        return False
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if fps <= 0:
            fps = 10.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if width <= 0 or height <= 0:
            ok, frame0 = cap.read()
            if not ok or frame0 is None:
                return False
            height, width = frame0.shape[:2]
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        for fourcc_tag in ("avc1", "H264", "X264"):
            if dst_path.exists():
                dst_path.unlink(missing_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*fourcc_tag)
            writer = cv2.VideoWriter(str(dst_path), fourcc, fps, (width, height))
            if not writer.isOpened():
                continue
            wrote = 0
            try:
                while True:
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        break
                    writer.write(frame)
                    wrote += 1
            finally:
                writer.release()
            if wrote > 0 and dst_path.exists() and dst_path.stat().st_size > 0:
                return True
        return False
    finally:
        cap.release()


def _ensure_browser_playback_path(*, settings: WebMvpSettings, session_uid: str, rel_path: str, src_path: Path) -> Path:
    # Cache transcodes by source path + source mtime/size so stale results are auto-rotated.
    cache_dir = settings.data_dir / "_web_cache" / "transcoded" / session_uid
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached_name = _safe_cache_file_name(rel_path=rel_path, src_path=src_path)
    cached_path = cache_dir / cached_name
    if cached_path.exists() and cached_path.stat().st_size > 0:
        return cached_path

    tmp = cached_path.with_suffix(".tmp.mp4")
    tmp.unlink(missing_ok=True)

    ok = _try_transcode_with_ffmpeg(src_path=src_path, dst_path=tmp)
    if not ok:
        ok = _try_transcode_with_opencv(src_path=src_path, dst_path=tmp)
    if ok and tmp.exists() and tmp.stat().st_size > 0:
        tmp.replace(cached_path)
        return cached_path

    tmp.unlink(missing_ok=True)
    # Fallback to original when transcode tools/codecs are unavailable.
    return src_path


def _safe_rel_path(rel_path: str) -> Path:
    rel_path = rel_path.replace("\\", "/")
    p = Path(rel_path)
    if p.is_absolute():
        raise HTTPException(status_code=400, detail="Invalid rel_path (absolute)")
    if not rel_path.strip():
        raise HTTPException(status_code=400, detail="Invalid rel_path (empty)")
    parts = [part for part in p.parts if part not in (".", "")]
    if any(part == ".." for part in parts):
        raise HTTPException(status_code=400, detail="Invalid rel_path (parent traversal)")
    return Path(*parts)


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


class LoginIn(BaseModel):
    username: str = Field(...)
    password: str = Field(...)


class ReviewUpsertIn(BaseModel):
    scope_reason: Optional[Literal["PASSING_THROUGH", "ALREADY_WRAPPED", "OTHER"]] = None
    review_status: Literal["QUALIFIED", "NOT_QUALIFIED", "PENDING", "OUT_OF_SCOPE"] = Field(...)
    review_note: str = Field(default="")
    overrides: Dict[str, Any] = Field(default_factory=dict)


class AlertReviewUpsertIn(BaseModel):
    status: Literal["PENDING", "CONFIRMED", "DISMISSED"] = Field(...)
    review_note: str = Field(default="")


class SessionUpsertIn(BaseModel):
    model_config = ConfigDict(extra="allow")

    session_uid: str = Field(...)
    session_id: str = Field(...)
    start_date: Optional[str] = Field(default=None, description="YYYY-MM-DD; used for storage layout.")
    end_date: Optional[str] = Field(default=None, description="YYYY-MM-DD; used if start_date is missing.")


class AlertUpsertIn(BaseModel):
    model_config = ConfigDict(extra="allow")

    alert_uid: str = Field(...)
    alert_type: str = Field(...)
    start_date: Optional[str] = Field(default=None, description="YYYY-MM-DD; used for storage layout.")
    end_date: Optional[str] = Field(default=None, description="YYYY-MM-DD; used if start_date is missing.")


def _storage_date(payload: SessionUpsertIn) -> str:
    if payload.start_date and isinstance(payload.start_date, str):
        return payload.start_date
    if payload.end_date and isinstance(payload.end_date, str):
        return payload.end_date
    raise HTTPException(status_code=400, detail="Missing start_date/end_date (YYYY-MM-DD)")


def _alert_storage_date(payload: AlertUpsertIn) -> str:
    if payload.start_date and isinstance(payload.start_date, str):
        return payload.start_date
    if payload.end_date and isinstance(payload.end_date, str):
        return payload.end_date
    raise HTTPException(status_code=400, detail="Missing start_date/end_date (YYYY-MM-DD)")


_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_SAFE_TOKEN_RE = re.compile(r"^[A-Za-z0-9_.-]{1,128}$")


def _validate_date_ymd(date: str) -> None:
    if not _DATE_RE.match(date):
        raise HTTPException(status_code=400, detail="Invalid date (expected YYYY-MM-DD)")
    if _parse_date_ymd(date) is None:
        raise HTTPException(status_code=400, detail="Invalid date (calendar day out of range)")


def _parse_date_ymd(date_raw: str) -> Optional[Date]:
    if not isinstance(date_raw, str):
        return None
    return _parse_date_ymd_str(date_raw)


@functools.lru_cache(maxsize=65_536)
def _parse_date_ymd_str(date_raw: str) -> Optional[Date]:
    # Cached: the date filter parses every stored session's date on each request.
    if not _DATE_RE.match(date_raw):
        return None
    try:
        return datetime.strptime(date_raw, "%Y-%m-%d").date()
    except Exception:
        return None


def _validate_token(value: str, *, label: str) -> None:
    if not value or not _SAFE_TOKEN_RE.match(value):
        raise HTTPException(status_code=400, detail=f"Invalid {label}")


def _validate_session_uid(session_uid: str) -> None:
    # We generate uuid4 hex today; accept safe tokens so we can evolve later.
    _validate_token(session_uid, label="session_uid")


def _validate_alert_uid(alert_uid: str) -> None:
    _validate_token(alert_uid, label="alert_uid")


def _validate_session_id(session_id: str) -> None:
    _validate_token(session_id, label="session_id")


def _validate_review_note(review_note: str) -> None:
    if len(review_note) > _MAX_REVIEW_NOTE_LEN:
        raise HTTPException(status_code=400, detail=f"review_note too long (max {_MAX_REVIEW_NOTE_LEN})")


def _validate_review_overrides(*, checklist: Dict[str, Any], raw: Dict[str, Any]) -> Dict[str, str]:
    try:
        return validate_review_overrides(checklist=checklist, raw=raw)
    except ReviewOverrideError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


def _validate_writable_checklist(path: Path) -> None:
    """Protect archived files even when the session index has not rescanned."""
    if not path.exists():
        return
    try:
        checklist = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise HTTPException(status_code=400, detail="Existing checklist cannot be read; rescan or repair it before uploading") from e
    if not isinstance(checklist, dict):
        raise HTTPException(status_code=400, detail="Existing checklist must be a JSON object")
    _validate_review_overrides(checklist=checklist, raw={})


def _resolve_date_window(
    *,
    date: Optional[str],
    date_from: Optional[str],
    date_to: Optional[str],
) -> Tuple[Optional[Date], Optional[Date], Optional[str], Optional[str]]:
    if date and (date_from or date_to):
        raise HTTPException(status_code=400, detail="Use either `date` or `date_from/date_to`, not both")
    if date:
        _validate_date_ymd(date)
        d = _parse_date_ymd(date)
        if d is None:
            raise HTTPException(status_code=400, detail="Invalid date (expected YYYY-MM-DD)")
        return d, d, date, date
    if date_from:
        _validate_date_ymd(date_from)
    if date_to:
        _validate_date_ymd(date_to)
    from_d = _parse_date_ymd(date_from) if date_from else None
    to_d = _parse_date_ymd(date_to) if date_to else None
    if date_from and from_d is None:
        raise HTTPException(status_code=400, detail="Invalid `date_from` (expected YYYY-MM-DD)")
    if date_to and to_d is None:
        raise HTTPException(status_code=400, detail="Invalid `date_to` (expected YYYY-MM-DD)")
    if from_d and to_d and from_d > to_d:
        raise HTTPException(status_code=400, detail="Invalid date range (`date_from` > `date_to`)")
    return from_d, to_d, date_from, date_to


def _filter_sessions_by_date_window(
    sessions: List[SessionArtifact],
    *,
    date: Optional[str],
    date_from: Optional[str],
    date_to: Optional[str],
) -> Tuple[List[SessionArtifact], Optional[str], Optional[str]]:
    lower, upper, lower_raw, upper_raw = _resolve_date_window(date=date, date_from=date_from, date_to=date_to)
    if lower or upper:
        filtered: List[SessionArtifact] = []
        for session in sessions:
            session_date = _parse_date_ymd(_reporting_date(session.checklist, storage_date=session.date))
            if session_date is None:
                # No usable shift or storage date for this legacy record.
                continue
            if lower and session_date < lower:
                continue
            if upper and session_date > upper:
                continue
            filtered.append(session)
        sessions = filtered
    return sessions, lower_raw, upper_raw


def _filter_alerts_by_date_window(
    alerts: List[AlertArtifact],
    *,
    date: Optional[str],
    date_from: Optional[str],
    date_to: Optional[str],
) -> Tuple[List[AlertArtifact], Optional[str], Optional[str]]:
    lower, upper, lower_raw, upper_raw = _resolve_date_window(date=date, date_from=date_from, date_to=date_to)
    if lower or upper:
        filtered: List[AlertArtifact] = []
        for alert in alerts:
            alert_date = _parse_date_ymd(_reporting_date(alert.payload, storage_date=alert.date))
            if alert_date is None:
                continue
            if lower and alert_date < lower:
                continue
            if upper and alert_date > upper:
                continue
            filtered.append(alert)
        alerts = filtered
    return alerts, lower_raw, upper_raw


def _alert_effective_status(*, alert: AlertArtifact, review: Any) -> str:
    if review is not None:
        return str(review.status or "PENDING").upper()
    raw = str(alert.payload.get("status") or "PENDING").upper()
    if raw in {"PENDING", "CONFIRMED", "DISMISSED"}:
        return raw
    return "PENDING"


def _float_or_zero(value: Any) -> float:
    try:
        return float(value or 0.0)
    except Exception:
        return 0.0


def _int_or_zero(value: Any) -> int:
    try:
        return int(value or 0)
    except Exception:
        return 0


def _csv_safe_cell(value: Any) -> Any:
    """Keep string cells from being interpreted as spreadsheet formulas."""
    if isinstance(value, str) and value[:1] in {"=", "+", "-", "@"}:
        return "'" + value
    return value


def _alert_sort_ts(alert: AlertArtifact) -> float:
    return (
        _parse_iso_ts(alert.payload.get("start_time_iso"))
        or _parse_iso_ts(alert.payload.get("end_time_iso"))
        or _float_or_zero(alert.payload.get("end_time_s"))
        or _float_or_zero(alert.payload.get("start_time_s"))
    )


def create_app(settings: WebMvpSettings) -> FastAPI:
    init_db(settings.db_path)
    index = SessionIndex(data_dir=settings.data_dir)
    alert_index = AlertIndex(data_dir=settings.data_dir)
    refresh_lock = threading.Lock()

    app = FastAPI(title="SOP Review MVP", version="0.1.0")
    auth_cfg = BasicAuthConfig(username=settings.admin_username, password=settings.admin_password)
    app.add_middleware(
        BasicAuthMiddleware,
        cfg=auth_cfg,
    )

    ui_dir = settings.ui_dir
    app.mount("/ui", StaticFiles(directory=str(ui_dir), html=True), name="ui")

    @app.on_event("startup")
    def _startup() -> None:
        with refresh_lock:
            index.refresh()
            alert_index.refresh()

        # Optional server-side auto-rescan. Clients don't need to click Rescan
        # to see new uploads, and all clients observe updates via /api/config.
        auto_s = float(getattr(settings, "auto_rescan_seconds", 0.0) or 0.0)
        if auto_s <= 0:
            return

        stop_evt = threading.Event()

        def loop() -> None:
            last_sig = _sessions_root_signature_ns(settings.data_dir)
            last_alert_sig = _alerts_root_signature_ns(settings.data_dir)
            # Sleep first so startup doesn't immediately re-scan twice.
            while not stop_evt.wait(timeout=auto_s):
                sig = _sessions_root_signature_ns(settings.data_dir)
                alert_sig = _alerts_root_signature_ns(settings.data_dir)
                if sig <= last_sig and alert_sig <= last_alert_sig:
                    continue
                try:
                    with refresh_lock:
                        if sig > last_sig:
                            index.refresh()
                            last_sig = sig
                        if alert_sig > last_alert_sig:
                            alert_index.refresh()
                            last_alert_sig = alert_sig
                except Exception:
                    # Keep loop alive; next poll will attempt again.
                    continue

        t = threading.Thread(target=loop, name="web_mvp_auto_rescan", daemon=True)
        app.state._auto_rescan_stop = stop_evt
        app.state._auto_rescan_thread = t
        t.start()

    @app.on_event("shutdown")
    def _shutdown() -> None:
        stop_evt = getattr(app.state, "_auto_rescan_stop", None)
        t = getattr(app.state, "_auto_rescan_thread", None)
        if isinstance(stop_evt, threading.Event):
            stop_evt.set()
        if isinstance(t, threading.Thread):
            t.join(timeout=2.0)

    @app.get("/", include_in_schema=False)
    def _root() -> RedirectResponse:
        return RedirectResponse(url="/ui/index.html")

    @app.get("/api/health")
    def health() -> Dict[str, str]:
        return {
            "status": "ok",
            "api_contract_version": API_CONTRACT_VERSION,
        }

    @app.post("/api/auth/login")
    def login(payload: LoginIn) -> JSONResponse:
        if not settings.admin_password:
            raise HTTPException(status_code=400, detail="Auth disabled (no admin password configured)")
        if payload.username != settings.admin_username or payload.password != settings.admin_password:
            raise HTTPException(status_code=401, detail="Invalid credentials")

        token = issue_session_token(cfg=auth_cfg, username=settings.admin_username)
        resp = JSONResponse({"status": "ok"})
        resp.set_cookie(
            key=auth_cfg.cookie_name,
            value=token,
            max_age=int(auth_cfg.cookie_max_age_s),
            httponly=True,
            samesite="lax",
            path="/",
        )
        return resp

    @app.post("/api/auth/logout")
    def logout() -> JSONResponse:
        resp = JSONResponse({"status": "ok"})
        resp.delete_cookie(key=auth_cfg.cookie_name, path="/")
        return resp

    @app.post("/api/admin/rescan")
    def rescan() -> Dict[str, str]:
        with refresh_lock:
            index.refresh()
            alert_index.refresh()
        return {
            "status": "ok",
            "last_scan_utc": index.last_scan_utc or "",
            "session_count": str(len(index.list())),
            "alert_count": str(len(alert_index.list())),
        }

    @app.get("/api/admin/storage")
    def storage() -> Dict[str, Any]:
        sessions = index.list()
        disk = shutil.disk_usage(settings.data_dir)
        disk_health = _disk_health(
            disk,
            warning_used_pct=settings.disk_warning_used_pct,
            critical_used_pct=settings.disk_critical_used_pct,
        )
        clip_count = sum(_clip_count(s) for s in sessions)
        thumb_count = sum(1 for s in sessions if s.paths.thumbnail_jpg.exists())
        annotated_count = sum(1 for s in sessions if (s.paths.session_dir / "annotated.mp4").exists())
        return {
            "status": "ok",
            "data_dir": str(settings.data_dir),
            "db_path": str(settings.db_path),
            "last_scan_utc": index.last_scan_utc,
            "alert_last_scan_utc": alert_index.last_scan_utc,
            "session_count": len(sessions),
            "alert_count": len(alert_index.list()),
            "clip_count": clip_count,
            "thumbnail_count": thumb_count,
            "annotated_count": annotated_count,
            "disk_total_bytes": int(disk.total),
            "disk_used_bytes": int(disk.used),
            "disk_free_bytes": int(disk.free),
            "disk_health": disk_health,
        }

    @app.get("/api/admin/ops")
    def ops() -> Dict[str, Any]:
        sessions = index.list()
        alerts = alert_index.list()
        disk = shutil.disk_usage(settings.data_dir)
        disk_health = _disk_health(
            disk=disk,
            warning_used_pct=settings.disk_warning_used_pct,
            critical_used_pct=settings.disk_critical_used_pct,
        )
        now_ts = time.time()
        spool_root = settings.data_dir / "uploader_spool"
        cache_root = settings.data_dir / "_web_cache"
        reports_root = settings.data_dir / "reports"
        session_storage = _session_storage_breakdown(sessions)
        spool_pending = _spool_bucket_stats(spool_root / "pending", now_ts=now_ts)
        spool_done = _spool_bucket_stats(spool_root / "done", now_ts=now_ts)
        spool_dead = _spool_bucket_stats(spool_root / "dead", now_ts=now_ts)
        spool_pending_retry = _spool_pending_retry_stats(spool_root / "pending", now_ts=now_ts)
        spool_state_file = _spool_state_file_stats(spool_root, now_ts=now_ts)
        spool_total_bytes = int(spool_pending["bytes"]) + int(spool_done["bytes"]) + int(spool_dead["bytes"])
        spool_issues: List[str] = []
        dead_files = int(spool_dead["files"])
        pending_files = int(spool_pending["files"])
        if dead_files > 0:
            spool_issues.append("dead_tasks_present")
        if int(spool_pending_retry["invalid_payload_files"]) > 0:
            spool_issues.append("invalid_pending_payload")
        if bool(spool_state_file.get("parse_error")):
            spool_issues.append("state_file_parse_error")
        if spool_state_file.get("is_stale") is True:
            spool_issues.append("state_file_stale")
        if int(spool_pending_retry["retry_due_files"]) > 0:
            spool_issues.append("retry_due_backlog")
        if pending_files > 0 and dead_files <= 0:
            spool_issues.append("pending_backlog")

        spool_health_status = "ok"
        if dead_files > 0:
            spool_health_status = "error"
        elif len(spool_issues) > 0:
            spool_health_status = "warning"

        db_exists = settings.db_path.exists()
        db_size = 0
        db_mtime_utc: Optional[str] = None
        if db_exists:
            try:
                st = settings.db_path.stat()
                db_size = int(st.st_size)
                db_mtime_utc = _utc_iso_from_timestamp(float(st.st_mtime))
            except OSError:
                db_size = 0
                db_mtime_utc = None

        reports = _dir_stats(reports_root)
        cache = _dir_stats(cache_root)
        managed_total_files = (
            int(session_storage["total_files"])
            + int(reports["files"])
            + int(cache["files"])
            + (1 if db_exists else 0)
            + int(spool_pending["files"])
            + int(spool_done["files"])
            + int(spool_dead["files"])
        )
        managed_total_bytes = (
            int(session_storage["total_bytes"])
            + int(reports["bytes"])
            + int(cache["bytes"])
            + int(db_size)
            + int(spool_total_bytes)
        )
        managed_storage_pct_of_disk = (
            (float(managed_total_bytes) / float(disk.total) * 100.0)
            if int(disk.total) > 0
            else 0.0
        )

        return {
            "status": "ok",
            "last_scan_utc": index.last_scan_utc,
            "alert_last_scan_utc": alert_index.last_scan_utc,
            "session_count": len(sessions),
            "alert_count": len(alerts),
            "disk": {
                "path": str(settings.data_dir),
                "total_bytes": int(disk.total),
                "used_bytes": int(disk.used),
                "free_bytes": int(disk.free),
                "health": disk_health,
            },
            "database": {
                "path": str(settings.db_path),
                "exists": db_exists,
                "bytes": db_size,
                "last_modified_utc": db_mtime_utc,
            },
            "managed_storage": {
                "total_files": int(managed_total_files),
                "total_bytes": int(managed_total_bytes),
                "percent_of_disk": round(float(managed_storage_pct_of_disk), 3),
                "sessions": session_storage,
                "reports": reports,
                "cache": cache,
                "database": {"files": 1 if db_exists else 0, "bytes": int(db_size)},
                "uploader_spool": {"files": int(spool_pending["files"]) + int(spool_done["files"]) + int(spool_dead["files"]), "bytes": int(spool_total_bytes)},
            },
            "reports": reports,
            "cache": cache,
            "uploader_spool": {
                "path": str(spool_root),
                "exists": spool_root.exists(),
                "pending": spool_pending,
                "done": spool_done,
                "dead": spool_dead,
                "pending_retry": spool_pending_retry,
                "state_file": spool_state_file,
                "health": {"status": spool_health_status, "issues": spool_issues},
            },
            "settings": {
                "auto_rescan_seconds": float(getattr(settings, "auto_rescan_seconds", 0.0) or 0.0),
                "auto_approve_done_enabled": settings.auto_approve_done_enabled,
                "auto_approve_min_duration_s": settings.auto_approve_min_duration_s,
                "auto_scope_enabled": settings.auto_scope_enabled,
                "hide_excluded_enabled": settings.hide_excluded_enabled,
                "disk_warning_used_pct": settings.disk_warning_used_pct,
                "disk_critical_used_pct": settings.disk_critical_used_pct,
            },
        }

    @app.post("/api/admin/storage/test")
    def storage_test() -> Dict[str, Any]:
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        marker = settings.data_dir / f".sop_storage_test_{uuid.uuid4().hex}.tmp"
        try:
            marker.write_bytes(b"ok\n")
            marker.unlink(missing_ok=True)
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Storage test failed: {e}") from e
        return {"status": "ok"}

    @app.get("/api/config")
    def config() -> Dict[str, Any]:
        return {
            "data_dir": str(settings.data_dir),
            "db_path": str(settings.db_path),
            "last_scan_utc": index.last_scan_utc,
            "session_count": len(index.list()),
            "alert_count": len(alert_index.list()),
            "auto_rescan_seconds": float(getattr(settings, "auto_rescan_seconds", 0.0) or 0.0),
            "auto_approve_done_enabled": settings.auto_approve_done_enabled,
            "auto_approve_min_duration_s": settings.auto_approve_min_duration_s,
            "auto_scope_enabled": settings.auto_scope_enabled,
            "hide_excluded_enabled": settings.hide_excluded_enabled,
            "api_contract_version": API_CONTRACT_VERSION,
        }

    @app.get("/api/stats")
    @_with_evidence_check_scope
    def stats(
        *,
        date: Optional[str] = None,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
    ) -> Dict[str, Any]:
        sessions = index.list()
        sessions, applied_date_from, applied_date_to = _filter_sessions_by_date_window(
            sessions,
            date=date,
            date_from=date_from,
            date_to=date_to,
        )
        reviews = get_reviews_by_uid(settings.db_path, (s.session_uid for s in sessions))
        pending = 0
        approved = 0
        rejected = 0
        decided = 0
        human_reviewed = 0
        auto_approved = 0
        auto_out_of_scope = 0
        manual_overrides = 0
        manual_helmet_overrides = 0

        helmet_sessions = 0
        helmet_decided = 0
        machine_done = 0
        machine_not_done = 0
        machine_unknown = 0
        final_done = 0
        final_not_done = 0
        final_unknown = 0

        machine_sop_done = 0
        machine_sop_not_done = 0
        machine_sop_unknown = 0
        final_sop_done = 0
        final_sop_not_done = 0
        final_sop_unknown = 0
        out_of_scope = 0
        verdict_done = 0
        verdict_not_done = 0
        verdict_needs_review = 0

        for s in sessions:
            r = reviews.get(s.session_uid)
            sop_status = evaluate_sop_status(session=s, review=r)
            eff = _effective_review_for_web(session=s, review=r, settings=settings)
            status = eff.status
            if settings.hide_excluded_enabled and status == "OUT_OF_SCOPE":
                out_of_scope += 1
                if eff.source == "AUTO":
                    auto_out_of_scope += 1
                continue
            verdict = operator_verdict(review_status=status, final_sop=sop_status.final_sop)
            if verdict == "OUT_OF_SCOPE":
                out_of_scope += 1
            elif verdict == "DONE":
                verdict_done += 1
            elif verdict == "NOT_DONE":
                verdict_not_done += 1
            else:
                verdict_needs_review += 1
            if status == "OUT_OF_SCOPE":
                decided += 1
            elif status == "QUALIFIED":
                approved += 1
                decided += 1
            elif status == "NOT_QUALIFIED":
                rejected += 1
                decided += 1
            else:
                pending += 1

            if r is not None:
                human_reviewed += 1
                if r.overrides:
                    manual_overrides += 1
            if eff.source == "AUTO" and status == "QUALIFIED":
                auto_approved += 1
            elif eff.source == "AUTO" and status == "OUT_OF_SCOPE":
                auto_out_of_scope += 1

            if sop_status.profile == "operator_mvp_a":
                helmet_sessions += 1
                if status in {"QUALIFIED", "NOT_QUALIFIED"}:
                    helmet_decided += 1

                machine_helmet = sop_status.machine_helmet
                if machine_helmet == "DONE":
                    machine_done += 1
                elif machine_helmet == "NOT_DONE":
                    machine_not_done += 1
                else:
                    machine_unknown += 1

                final_helmet = sop_status.final_helmet
                override = r.overrides.get("helmet") if r is not None else None
                if isinstance(override, str) and override:
                    if final_helmet != machine_helmet:
                        manual_helmet_overrides += 1

                if final_helmet == "DONE":
                    final_done += 1
                elif final_helmet == "NOT_DONE":
                    final_not_done += 1
                else:
                    final_unknown += 1

            machine_sop = sop_status.machine_sop
            if machine_sop == "DONE":
                machine_sop_done += 1
            elif machine_sop == "NOT_DONE":
                machine_sop_not_done += 1
            else:
                machine_sop_unknown += 1

            if status == "OUT_OF_SCOPE":
                continue
            final_sop = sop_status.final_sop
            if final_sop == "DONE":
                final_sop_done += 1
            elif final_sop == "NOT_DONE":
                final_sop_not_done += 1
            else:
                final_sop_unknown += 1

        if settings.hide_excluded_enabled:
            total = verdict_done + verdict_not_done + verdict_needs_review
            resolved = verdict_done + verdict_not_done
            in_scope = total
        else:
            total = len(sessions)
            resolved = verdict_done + verdict_not_done + out_of_scope
            in_scope = total - out_of_scope
        eligible_decisions = verdict_done + verdict_not_done
        review_completion_pct = (float(resolved) * 100.0 / float(total)) if total > 0 else 0.0
        final_unknown_pct = (float(final_unknown) * 100.0 / float(helmet_sessions)) if helmet_sessions > 0 else 0.0
        reviewed_final_done_pct = (float(final_done) * 100.0 / float(helmet_decided)) if helmet_decided > 0 else 0.0
        final_sop_unknown_pct = (float(final_sop_unknown) * 100.0 / float(in_scope)) if in_scope > 0 else 0.0
        reviewed_final_sop_done_pct = (float(verdict_done) * 100.0 / float(eligible_decisions)) if eligible_decisions > 0 else None
        return {
            "total_sessions": total,
            "pending": pending,
            "approved": approved,
            "rejected": rejected,
            # Keep `unknown` for compatibility with existing UI cards.
            "unknown": final_unknown,
            "reviewed": decided,
            "human_reviewed": human_reviewed,
            "auto_approved": auto_approved,
            "auto_out_of_scope": auto_out_of_scope,
            "review_completion_pct": review_completion_pct,
            "manual_overrides": manual_overrides,
            "manual_helmet_overrides": manual_helmet_overrides,
            "helmet_session_count": helmet_sessions,
            "machine_helmet_done": machine_done,
            "machine_helmet_not_done": machine_not_done,
            "machine_helmet_unknown": machine_unknown,
            "final_helmet_done": final_done,
            "final_helmet_not_done": final_not_done,
            "final_helmet_unknown": final_unknown,
            "final_unknown_pct": final_unknown_pct,
            "reviewed_final_done_pct": reviewed_final_done_pct,
            "machine_sop_done": machine_sop_done,
            "machine_sop_not_done": machine_sop_not_done,
            "machine_sop_unknown": machine_sop_unknown,
            "final_sop_done": final_sop_done,
            "final_sop_not_done": final_sop_not_done,
            "final_sop_unknown": final_sop_unknown,
            "out_of_scope": out_of_scope,
            "excluded_sessions": out_of_scope,
            "hide_excluded": settings.hide_excluded_enabled,
            "in_scope_sessions": in_scope,
            "compliance_pct": reviewed_final_sop_done_pct,
            "verdict_done": verdict_done,
            "verdict_not_done": verdict_not_done,
            "verdict_needs_review": verdict_needs_review,
            "final_sop_unknown_pct": final_sop_unknown_pct,
            "reviewed_final_sop_done_pct": reviewed_final_sop_done_pct,
            "date_from": applied_date_from,
            "date_to": applied_date_to,
        }

    def _filtered_alert_rows(
        *,
        date: Optional[str],
        date_from: Optional[str],
        date_to: Optional[str],
        status: Literal["PENDING", "CONFIRMED", "DISMISSED", "ALL"],
        sort: Literal["NEWEST", "OLDEST"],
    ) -> Tuple[List[Dict[str, Any]], Optional[str], Optional[str], str]:
        alerts = alert_index.list()
        alerts, applied_date_from, applied_date_to = _filter_alerts_by_date_window(
            alerts,
            date=date,
            date_from=date_from,
            date_to=date_to,
        )
        reviews = get_alert_reviews_by_uid(settings.db_path, (a.alert_uid for a in alerts))
        status_filter = str(status or "PENDING").upper()
        out: List[Dict[str, Any]] = []
        for alert in alerts:
            review = reviews.get(alert.alert_uid)
            eff_status = _alert_effective_status(alert=alert, review=review)
            if status_filter != "ALL" and eff_status != status_filter:
                continue
            has_thumbnail = alert.paths.thumbnail_jpg.exists()
            sort_ts = _alert_sort_ts(alert)

            #the output should be a list of dictionaries
            out.append(
                {
                    "alert_uid": alert.alert_uid,
                    "date": _reporting_date(alert.payload, storage_date=alert.date),
                    "storage_date": alert.date,
                    **_record_shift_fields(alert.payload),
                    "alert_type": alert.alert_type,
                    "safety_profile": str(alert.payload.get("safety_profile") or ""),
                    "status": eff_status,
                    "review_status": eff_status,
                    "review_source": "HUMAN" if review is not None else "MACHINE",
                    "review_note": str(review.review_note) if review is not None else "",
                    "review_updated_at_utc": review.updated_at_utc if review is not None else None,
                    "machine_status": str(alert.payload.get("machine_status") or ""),
                    "start_time_iso": alert.payload.get("start_time_iso"),
                    "end_time_iso": alert.payload.get("end_time_iso"),
                    "start_time_s": _float_or_zero(alert.payload.get("start_time_s")),
                    "end_time_s": _float_or_zero(alert.payload.get("end_time_s")),
                    "source": redact_source_credentials(str(alert.payload.get("source") or "")),
                    "camera_id": redact_source_credentials(str(alert.payload.get("camera_id")))
                    if alert.payload.get("camera_id")
                    else None,
                    "safety_area_id": str(alert.payload.get("safety_area_id") or ""),
                    "person_count": _int_or_zero(alert.payload.get("person_count")),
                    "related_session_uid": alert.payload.get("related_session_uid"),
                    "has_thumbnail": has_thumbnail,
                    "thumbnail_url": f"/alert-media/{alert.alert_uid}/thumbnail.jpg" if has_thumbnail else None,
                    "_sort_ts": sort_ts,
                }
            )

        if sort == "OLDEST":
            out.sort(key=lambda x: (float(x.get("_sort_ts") or 0.0), str(x.get("alert_uid") or "")))
        else:
            out.sort(key=lambda x: (-float(x.get("_sort_ts") or 0.0), str(x.get("alert_uid") or "")))
        return out, applied_date_from, applied_date_to, status_filter

    @app.get("/api/alerts")
    def list_alerts(
        *,
        date: Optional[str] = None,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
        status: Literal["PENDING", "CONFIRMED", "DISMISSED", "ALL"] = Query(default="PENDING"),
        sort: Literal["NEWEST", "OLDEST"] = Query(default="NEWEST"),
        page: int = Query(default=1, ge=1),
        page_size: int = Query(default=25, ge=1, le=2000),
    ) -> Dict[str, Any]:
        rows, applied_date_from, applied_date_to, status_filter = _filtered_alert_rows(
            date=date,
            date_from=date_from,
            date_to=date_to,
            status=status,
            sort=sort,
        )
        total = len(rows)
        start_idx = (int(page) - 1) * int(page_size)
        end_idx = start_idx + int(page_size)
        page_rows = rows[start_idx:end_idx]
        total_pages = ((total + int(page_size) - 1) // int(page_size)) if total > 0 else 0
        for row in page_rows:
            row.pop("_sort_ts", None)
        return {
            "alerts": page_rows,
            "last_scan_utc": alert_index.last_scan_utc,
            "date_from": applied_date_from,
            "date_to": applied_date_to,
            "status": status_filter,
            "sort": sort,
            "total": total,
            "page": int(page),
            "page_size": int(page_size),
            "total_pages": total_pages,
            "has_prev": total > 0 and page > 1,
            "has_next": end_idx < total,
        }

    @app.get("/api/alerts/export.csv")
    def export_alerts_csv(
        *,
        date: Optional[str] = None,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
        status: Literal["PENDING", "CONFIRMED", "DISMISSED", "ALL"] = Query(default="PENDING"),
        sort: Literal["NEWEST", "OLDEST"] = Query(default="NEWEST"),
    ) -> Response:
        """Export all alerts matching the review-queue filters, ignoring pagination."""
        rows, _, _, _ = _filtered_alert_rows(
            date=date,
            date_from=date_from,
            date_to=date_to,
            status=status,
            sort=sort,
        )

        headers = [
            "alert_uid",
            "date",
            "alert_type",
            "safety_profile",
            "camera_id",
            "safety_area_id",
            "start_time",
            "end_time",
            "duration_s",
            "person_count",
            "machine_status",
            "review_status",
            "review_source",
            "review_note",
            "review_updated_at_utc",
            "related_session_uid",
            "has_thumbnail",
            "shift_date",
            "storage_date",
        ]

        #buf is used for geting it to stream the data
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=headers, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            start_s = _float_or_zero(row.get("start_time_s"))
            end_s = _float_or_zero(row.get("end_time_s"))
            writer.writerow(
                {
                    "alert_uid": _csv_safe_cell(row.get("alert_uid")),
                    "date": _csv_safe_cell(row.get("date")),
                    "alert_type": _csv_safe_cell(row.get("alert_type")),
                    "safety_profile": _csv_safe_cell(row.get("safety_profile")),
                    "camera_id": _csv_safe_cell(row.get("camera_id")),
                    "safety_area_id": _csv_safe_cell(row.get("safety_area_id")),
                    "start_time": _csv_safe_cell(row.get("start_time_iso")),
                    "end_time": _csv_safe_cell(row.get("end_time_iso")),
                    "duration_s": round(max(0.0, end_s - start_s), 3),
                    "person_count": _int_or_zero(row.get("person_count")),
                    "machine_status": _csv_safe_cell(row.get("machine_status")),
                    "review_status": _csv_safe_cell(row.get("review_status") or row.get("status")),
                    "review_source": _csv_safe_cell(row.get("review_source")),
                    "review_note": _csv_safe_cell(row.get("review_note")),
                    "review_updated_at_utc": _csv_safe_cell(row.get("review_updated_at_utc")),
                    "related_session_uid": _csv_safe_cell(row.get("related_session_uid")),
                    "has_thumbnail": row.get("has_thumbnail"),
                    "shift_date": _csv_safe_cell(row.get("shift_date")),
                    "storage_date": _csv_safe_cell(row.get("storage_date")),
                }
            )

        return Response(
            content=buf.getvalue(),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="helmet_alerts.csv"'},
        )

    @app.get("/api/alerts/export.xlsx")
    def export_alerts_xlsx(
        *,
        date: Optional[str] = None,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
        status: Literal["PENDING", "CONFIRMED", "DISMISSED", "ALL"] = Query(default="PENDING"),
        sort: Literal["NEWEST", "OLDEST"] = Query(default="NEWEST"),
    ) -> Response:
        """Export the filtered alert population as the approved RW3 workbook."""
        rows, applied_date_from, applied_date_to, _ = _filtered_alert_rows(
            date=date,
            date_from=date_from,
            date_to=date_to,
            status=status,
            sort=sort,
        )
        if len(rows) > MAX_HELMET_XLSX_ALERTS:
            raise HTTPException(
                status_code=413,
                detail=(
                    f"Too many alerts for one workbook ({len(rows)} > "
                    f"{MAX_HELMET_XLSX_ALERTS}). Narrow the date range or status."
                ),
            )

        related_session_ids: Dict[str, str] = {}
        for row in rows:
            session_uid = str(row.get("related_session_uid") or "").strip()
            if not session_uid or session_uid in related_session_ids:
                continue
            session = index.get(session_uid)
            if session is not None:
                related_session_ids[session_uid] = str(session.session_id or session_uid)

        workbook = build_helmet_workbook(
            rows=rows,
            applied_date_from=applied_date_from,
            applied_date_to=applied_date_to,
            related_session_ids=related_session_ids,
        )
        return Response(
            content=workbook.content,
            media_type=(
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            ),
            headers={
                "Content-Disposition": f'attachment; filename="{workbook.filename}"',
            },
        )

    @app.get("/api/alerts/{alert_uid}")
    def get_alert(alert_uid: str) -> Dict[str, Any]:
        _validate_alert_uid(alert_uid)
        alert = alert_index.get(alert_uid)
        if alert is None:
            raise HTTPException(status_code=404, detail="Alert not found")
        review = get_alert_review(settings.db_path, alert_uid)
        eff_status = _alert_effective_status(alert=alert, review=review)
        artifacts: List[Dict[str, str]] = []
        for rel in ("alert.json", "thumbnail.jpg"):
            p = alert.paths.alert_dir / rel
            if p.exists():
                artifacts.append({"name": rel, "url": f"/alert-media/{alert.alert_uid}/{rel}"})
        clip = alert.paths.alert_dir / "clip.mp4"
        if clip.exists():
            artifacts.append({"name": "clip.mp4", "url": f"/alert-media/{alert.alert_uid}/clip.mp4"})
        public_alert = redact_source_fields(alert.payload)
        return {
            "alert_uid": alert.alert_uid,
            "date": _reporting_date(alert.payload, storage_date=alert.date),
            "storage_date": alert.date,
            **_record_shift_fields(alert.payload),
            "alert_type": alert.alert_type,
            "alert": public_alert,
            "status": eff_status,
            "review_source": "HUMAN" if review is not None else "MACHINE",
            "review": None if review is None else review.__dict__,
            "has_thumbnail": alert.paths.thumbnail_jpg.exists(),
            "thumbnail_url": f"/alert-media/{alert.alert_uid}/thumbnail.jpg" if alert.paths.thumbnail_jpg.exists() else None,
            "artifacts": artifacts,
        }

    @app.put("/api/alerts/{alert_uid}")
    def put_alert(alert_uid: str, payload: AlertUpsertIn) -> Dict[str, Any]:
        if payload.alert_uid != alert_uid:
            raise HTTPException(status_code=400, detail="alert_uid mismatch")

        date = _alert_storage_date(payload)
        _validate_alert_uid(alert_uid)
        _validate_date_ymd(date)
        if payload.start_date:
            _validate_date_ymd(payload.start_date)
        if payload.end_date:
            _validate_date_ymd(payload.end_date)

        alert_dir = settings.data_dir / "alerts" / date / alert_uid
        alert_dir.mkdir(parents=True, exist_ok=True)
        alert_payload = redact_source_fields(payload.model_dump(mode="json"))
        alert_payload.setdefault("status", "PENDING")
        _atomic_write_json(alert_dir / "alert.json", alert_payload)
        alert_index.refresh()
        return {
            "status": "ok",
            "alert_uid": alert_uid,
            "date": date,
            "alert_type": payload.alert_type,
        }

    @app.put("/api/alerts/{alert_uid}/review")
    def put_alert_review(alert_uid: str, payload: AlertReviewUpsertIn) -> Dict[str, Any]:
        _validate_alert_uid(alert_uid)
        alert = alert_index.get(alert_uid)
        if alert is None:
            raise HTTPException(status_code=404, detail="Alert not found")
        _validate_review_note(payload.review_note)
        rec = upsert_alert_review(
            db_path=settings.db_path,
            alert_uid=alert_uid,
            status=payload.status,
            review_note=payload.review_note,
        )
        return {"review": rec.__dict__}

    @app.post("/api/alerts/{alert_uid}/artifacts")
    async def post_alert_artifact(
        alert_uid: str,
        request: Request,
        rel_path: str = Query(..., description="Relative path under the alert dir, e.g. thumbnail.jpg"),
    ) -> Dict[str, Any]:
        _validate_alert_uid(alert_uid)
        alert = alert_index.get(alert_uid)
        if alert is None:
            alert_index.refresh()
            alert = alert_index.get(alert_uid)
        if alert is None:
            raise HTTPException(status_code=404, detail="Alert not found (upsert first)")

        rel = _safe_rel_path(rel_path)
        base = alert.paths.alert_dir.resolve()
        target = (alert.paths.alert_dir / rel).resolve()
        try:
            target.relative_to(base)
        except ValueError as e:
            raise HTTPException(status_code=400, detail="Invalid rel_path") from e

        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + ".tmp")
        with tmp.open("wb") as f:
            async for chunk in request.stream():
                if chunk:
                    f.write(chunk)
        tmp.replace(target)
        alert_index.refresh()

        rel_url = str(rel).replace("\\", "/")
        return {
            "status": "ok",
            "rel_path": rel_url,
            "url": f"/alert-media/{alert_uid}/{rel_url}",
        }

    @_with_evidence_check_scope
    def _filtered_session_rows(
        *,
        date: Optional[str],
        date_from: Optional[str],
        date_to: Optional[str],
        review_status: Optional[Literal["QUALIFIED", "NOT_QUALIFIED", "PENDING", "OUT_OF_SCOPE"]],
        operator_verdict_filter: Optional[Literal["DONE", "NOT_DONE", "NEEDS_REVIEW", "OUT_OF_SCOPE"]],
        evidence: Literal["ANY", "CLIP_THUMB", "CLIP_ONLY", "THUMB_ONLY"],
        shift: str,
        sort: Literal["NEWEST", "OLDEST", "MACHINE_UNKNOWN_FIRST", "PENDING_FIRST", "NEEDS_REVIEW_FIRST"],
        reviewable_only: bool = False,
        include_excluded: bool = False,
    ) -> Tuple[List[Dict[str, Any]], Optional[str], Optional[str], str]:
        sessions = index.list()
        sessions, applied_date_from, applied_date_to = _filter_sessions_by_date_window(
            sessions,
            date=date,
            date_from=date_from,
            date_to=date_to,
        )
        reviews = get_reviews_by_uid(settings.db_path, (s.session_uid for s in sessions))
        shift_filter = _normalize_shift_filter(shift)
        out: List[Dict[str, Any]] = []
        for s in sessions:
            r = reviews.get(s.session_uid)
            eff = _effective_review_for_web(session=s, review=r, settings=settings)
            if settings.hide_excluded_enabled and not include_excluded and eff.status == "OUT_OF_SCOPE":
                continue
            rs = eff.status
            if review_status and rs != review_status:
                continue

            has_thumbnail = s.paths.thumbnail_jpg.exists()
            clip_count = _clip_count(s)
            if not _matches_evidence_filter(
                clip_count=clip_count,
                has_thumbnail=has_thumbnail,
                evidence_filter=evidence,
            ):
                continue

            start_iso = s.checklist.get("start_time_iso")
            end_iso = s.checklist.get("end_time_iso")
            start_s = float(s.checklist.get("start_time_s") or 0.0)
            end_s = float(s.checklist.get("end_time_s") or 0.0)
            duration_s = max(0.0, end_s - start_s)
            start_ts = _parse_iso_ts(start_iso) or _parse_iso_ts(end_iso)
            shift_fields = _record_shift_fields(s.checklist)
            resolved_shift_id = str(shift_fields.get("shift_id") or "").strip().upper()
            if shift_filter != "ALL" and resolved_shift_id != shift_filter:
                continue

            sop_status = evaluate_sop_status(session=s, review=r)
            if reviewable_only and sop_status.summary.get("read_only", False):
                continue
            verdict = operator_verdict(review_status=rs, final_sop=sop_status.final_sop)
            if operator_verdict_filter and verdict != operator_verdict_filter:
                continue

            out.append(
                {
                    "session_uid": s.session_uid,
                    "date": str(shift_fields.get("shift_date") or s.date),
                    "storage_date": s.date,
                    "session_id": s.session_id,
                    "start_time_iso": start_iso,
                    "end_time_iso": end_iso,
                    "shift_id": str(shift_fields.get("shift_id") or ""),
                    "shift_name": str(shift_fields.get("shift_name") or ""),
                    "shift_date": str(shift_fields.get("shift_date") or ""),
                    "duration_s": duration_s,
                    "machine_helmet": sop_status.machine_helmet,
                    "machine_sop": sop_status.machine_sop,
                    "machine_roi_dwell": sop_status.machine_roi_dwell,
                    "review_status": rs,
                    "scope_reason": r.scope_reason if r else None,
                    "review_note": r.review_note if r else "",
                    "review_source": eff.source,
                    "auto_review_reason": eff.auto_reason,
                    "final_helmet": sop_status.final_helmet,
                    "final_sop": sop_status.final_sop,
                    "operator_verdict": verdict,
                    "sop": sop_status.summary,
                    "has_thumbnail": has_thumbnail,
                    "thumbnail_url": f"/media/{s.session_uid}/thumbnail.jpg" if has_thumbnail else None,
                    "clip_count": clip_count,
                    "first_clip_url": (
                        f"/media/{s.session_uid}/{_first_clip_rel_file(s)}" if _first_clip_rel_file(s) else None
                    ),
                    "_sort_start_ts": start_ts,
                }
            )

        if sort == "OLDEST":
            out.sort(key=lambda x: (float(x.get("_sort_start_ts") or 0.0), str(x.get("session_uid") or "")))
        elif sort == "MACHINE_UNKNOWN_FIRST":
            out.sort(
                key=lambda x: (
                    0 if str(x.get("machine_sop") or "").upper() == "UNKNOWN" else 1,
                    -float(x.get("_sort_start_ts") or 0.0),
                    str(x.get("session_uid") or ""),
                )
            )
        elif sort == "PENDING_FIRST":
            out.sort(
                key=lambda x: (
                    0 if str(x.get("review_status") or "").upper() == "PENDING" else 1,
                    -float(x.get("_sort_start_ts") or 0.0),
                    str(x.get("session_uid") or ""),
                )
            )
        elif sort == "NEEDS_REVIEW_FIRST":
            out.sort(
                key=lambda x: (
                    0 if x.get("operator_verdict") == "NEEDS_REVIEW" else 1,
                    -float(x.get("_sort_start_ts") or 0.0),
                    str(x.get("session_uid") or ""),
                )
            )
        else:
            out.sort(key=lambda x: (-float(x.get("_sort_start_ts") or 0.0), str(x.get("session_uid") or "")))

        return out, applied_date_from, applied_date_to, shift_filter

    @app.get("/api/sessions")
    def list_sessions(
        *,
        date: Optional[str] = None,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
        review_status: Optional[Literal["QUALIFIED", "NOT_QUALIFIED", "PENDING", "OUT_OF_SCOPE"]] = None,
        operator_verdict: Optional[Literal["DONE", "NOT_DONE", "NEEDS_REVIEW", "OUT_OF_SCOPE"]] = None,
        evidence: Literal["ANY", "CLIP_THUMB", "CLIP_ONLY", "THUMB_ONLY"] = Query(default="ANY"),
        shift: str = Query(default="ALL"),
        sort: Literal["NEWEST", "OLDEST", "MACHINE_UNKNOWN_FIRST", "PENDING_FIRST", "NEEDS_REVIEW_FIRST"] = Query(default="NEWEST"),
        page: int = Query(default=1, ge=1),
        page_size: Optional[int] = Query(default=None, ge=1, le=2000),
        limit: int = Query(default=200, ge=1, le=2000),
        reviewable_only: bool = False,
        include_excluded: bool = False,
    ) -> Dict[str, Any]:
        out, applied_date_from, applied_date_to, shift_filter = _filtered_session_rows(
            date=date,
            date_from=date_from,
            date_to=date_to,
            review_status=review_status,
            operator_verdict_filter=operator_verdict,
            reviewable_only=reviewable_only,
            evidence=evidence,
            shift=shift,
            sort=sort,
            include_excluded=include_excluded,
        )

        effective_page_size = int(page_size) if page_size is not None else int(limit)
        total = len(out)
        start_idx = (int(page) - 1) * effective_page_size
        end_idx = start_idx + effective_page_size
        page_rows = out[start_idx:end_idx]
        total_pages = ((total + effective_page_size - 1) // effective_page_size) if total > 0 else 0
        has_prev = total > 0 and page > 1
        has_next = end_idx < total

        for row in page_rows:
            row.pop("_sort_start_ts", None)
        return {
            "sessions": page_rows,
            "last_scan_utc": index.last_scan_utc,
            "date_from": applied_date_from,
            "date_to": applied_date_to,
            "evidence": evidence,
            "shift": shift_filter,
            "total": total,
            "page": int(page),
            "page_size": effective_page_size,
            "total_pages": total_pages,
            "has_prev": has_prev,
            "has_next": has_next,
        }

    #export csv capabilites
    @app.get("/api/sessions/export.csv")
    def export_sessions_csv(
        *,
        date: Optional[str] = None,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
        review_status: Optional[Literal["QUALIFIED", "NOT_QUALIFIED", "PENDING", "OUT_OF_SCOPE"]] = None,
        operator_verdict: Optional[Literal["DONE", "NOT_DONE", "NEEDS_REVIEW", "OUT_OF_SCOPE"]] = None,
        evidence: Literal["ANY", "CLIP_THUMB", "CLIP_ONLY", "THUMB_ONLY"] = Query(default="ANY"),
        shift: str = Query(default="ALL"),
        sort: Literal["NEWEST", "OLDEST", "MACHINE_UNKNOWN_FIRST", "PENDING_FIRST", "NEEDS_REVIEW_FIRST"] = Query(default="NEWEST"),
        include_excluded: bool = False,
    ) -> Response:

        """
        Function for expoerting csv from sessions data
        that is filtered to match the data from review queue page.
        """
        rows, _, _, _ = _filtered_session_rows(
            date=date,
            date_from=date_from,
            date_to=date_to,
            review_status=review_status,
            operator_verdict_filter=operator_verdict,
            evidence=evidence,
            shift=shift,
            sort=sort,
            include_excluded=include_excluded,
        )

        #write headers for the output
        headers = [
            "session_uid",
            "session_id",
            "date",
            "shift",
            "start_time",
            "end_time",
            "duration_s",
            "machine_sop",
            "review_status",
            "review_source",
            "final_sop",
            "operator_verdict",
            "scope_reason",
            "auto_review_reason",
            "review_note",
            "machine_cleaned",
            "machine_labeled",
            "machine_overall_status",
            "final_cleaned",
            "final_labeled",
            "final_overall_status",
            "clip_count",
            "has_thumbnail",
            "shift_date",
            "storage_date",
        ]

        #create a temporary object files
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=headers, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            sop = row.get("sop") if isinstance(row.get("sop"), dict) else {}
            machine = sop.get("machine") if isinstance(sop.get("machine"), dict) else {}
            final = sop.get("final") if isinstance(sop.get("final"), dict) else {}
            shift_label = str(row.get("shift_name") or row.get("shift_id") or "")
            #write in csv
            writer.writerow(
                {
                    "session_uid": row.get("session_uid"),
                    "session_id": row.get("session_id"),
                    "date": row.get("date"),
                    "shift": shift_label,
                    "start_time": row.get("start_time_iso"),
                    "end_time": row.get("end_time_iso"),
                    "duration_s": round(float(row.get("duration_s") or 0.0), 3),
                    "machine_sop": row.get("machine_sop"),
                    "review_status": row.get("review_status"),
                    "review_source": row.get("review_source"),
                    "final_sop": row.get("final_sop"),
                    "operator_verdict": row.get("operator_verdict"),
                    "scope_reason": row.get("scope_reason"),
                    "auto_review_reason": row.get("auto_review_reason"),
                    "review_note": _csv_safe_cell(row.get("review_note") or ""),
                    "machine_cleaned": machine.get("cleaned"),
                    "machine_labeled": machine.get("labeled"),
                    "machine_overall_status": machine.get("overall_status"),
                    "final_cleaned": final.get("cleaned"),
                    "final_labeled": final.get("labeled"),
                    "final_overall_status": final.get("overall_status"),
                    "clip_count": row.get("clip_count"),
                    "has_thumbnail": row.get("has_thumbnail"),
                    "shift_date": _csv_safe_cell(row.get("shift_date")),
                    "storage_date": _csv_safe_cell(row.get("storage_date")),
                }
            )

        #return it as a object response
        return Response(
            content=buf.getvalue(),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="sop_review_queue.csv"'},
        )

    @app.get("/api/sessions/export.xlsx")
    def export_sessions_xlsx(
        *,
        date: Optional[str] = None,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
        shift: str = Query(default="ALL"),
        include_excluded: bool = False,
    ) -> Response:
        # include_excluded is accepted for URL parity but always ignored here:
        # sop_report drops OUT_OF_SCOPE rows from the workbook, so passing them
        # through would only inflate the MAX_SOP_XLSX_SESSIONS 413 check.
        _ = include_excluded
        rows, applied_date_from, applied_date_to, _ = _filtered_session_rows(
            date=date,
            date_from=date_from,
            date_to=date_to,
            review_status=None,
            operator_verdict_filter=None,
            evidence="ANY",
            shift=shift,
            sort="OLDEST",
            include_excluded=False,
        )
        if len(rows) > MAX_SOP_XLSX_SESSIONS:
            raise HTTPException(
                status_code=413,
                detail=(
                    f"Too many sessions for one workbook ({len(rows)} > "
                    f"{MAX_SOP_XLSX_SESSIONS}). Narrow the date range."
                ),
            )

        workbook = build_sop_workbook(
            rows=rows,
            applied_date_from=applied_date_from,
            applied_date_to=applied_date_to,
        )
        return Response(
            content=workbook.content,
            media_type=(
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            ),
            headers={
                "Content-Disposition": f'attachment; filename="{workbook.filename}"',
            },
        )

    @app.get("/api/sessions/{session_uid}")
    def get_session(session_uid: str) -> Dict[str, Any]:
        _validate_session_uid(session_uid)
        s = index.get(session_uid)
        if s is None:
            raise HTTPException(status_code=404, detail="Session not found")
        r = get_review(settings.db_path, session_uid)
        eff = _effective_review_for_web(session=s, review=r, settings=settings)
        sop_status = evaluate_sop_status(session=s, review=r)

        shift_fields = _record_shift_fields(s.checklist)

        clips: List[Dict[str, Any]] = []
        if isinstance(s.evidence.get("clips"), list):
            for clip in s.evidence["clips"]:
                if not isinstance(clip, dict):
                    continue
                rel_file = clip.get("file")
                if not isinstance(rel_file, str) or not rel_file:
                    continue
                rel_file = rel_file.replace("\\", "/")
                if not _legacy_clip_file_exists(s, rel_file):
                    continue
                clips.append(
                    {
                        **clip,
                        "url": f"/media/{s.session_uid}/{rel_file}",
                        "playback_url": f"/media-playback/{s.session_uid}/{rel_file}",
                    }
                )

        artifacts: List[Dict[str, str]] = []
        for rel in ("checklist.json", "run_config.json", "thumbnail.jpg", "evidence.json", "annotated.mp4"):
            p = s.paths.session_dir / rel
            if p.exists():
                artifacts.append({"name": rel, "url": f"/media/{s.session_uid}/{rel}"})
        if (s.paths.session_dir / "evidence").exists():
            for mp4 in sorted((s.paths.session_dir / "evidence").iterdir()):
                if mp4.suffix.lower() not in {".mp4", ".webm"} or not mp4.is_file():
                    continue
                rel = str(mp4.relative_to(s.paths.session_dir))
                artifacts.append({"name": rel, "url": f"/media/{s.session_uid}/{rel}"})

        annotated_path = s.paths.session_dir / "annotated.mp4"
        has_annotated = annotated_path.exists()
        combined_video = _single_evidence_video(s)
        excluded = eff.status == "OUT_OF_SCOPE"
        excluded_source = eff.source if excluded and eff.source in {"MANUAL", "AUTO"} else None
        if excluded_source == "MANUAL":
            excluded_reason = r.scope_reason if r else None
        elif excluded_source == "AUTO":
            excluded_reason = eff.auto_reason
        else:
            excluded_reason = None
        return {
            "session_uid": s.session_uid,
            "date": str(shift_fields.get("shift_date") or s.date),
            "storage_date": s.date,
            "session_id": s.session_id,
            "checklist": s.checklist,
            "shift_id": str(shift_fields.get("shift_id") or ""),
            "shift_name": str(shift_fields.get("shift_name") or ""),
            "shift_date": str(shift_fields.get("shift_date") or ""),
            "machine_helmet": sop_status.machine_helmet,
            "machine_sop": sop_status.machine_sop,
            "machine_roi_dwell": sop_status.machine_roi_dwell,
            "final_helmet": sop_status.final_helmet,
            "final_sop": sop_status.final_sop,
            "operator_verdict": operator_verdict(review_status=eff.status, final_sop=sop_status.final_sop),
            "sop": sop_status.summary,
            "review_status": eff.status,
            "scope_reason": r.scope_reason if r else None,
            "review_source": eff.source,
            "auto_review_reason": eff.auto_reason,
            "excluded": excluded,
            "excluded_source": excluded_source,
            "excluded_reason": excluded_reason,
            "review": None if r is None else r.__dict__,
            "clips": clips,
            "combined_video": combined_video,
            "has_thumbnail": s.paths.thumbnail_jpg.exists(),
            "thumbnail_url": f"/media/{s.session_uid}/thumbnail.jpg" if s.paths.thumbnail_jpg.exists() else None,
            "has_annotated": has_annotated,
            "annotated_url": f"/media/{s.session_uid}/annotated.mp4" if has_annotated else None,
            "annotated_playback_url": f"/media-playback/{s.session_uid}/annotated.mp4" if has_annotated else None,
            "artifacts": artifacts,
        }

    @app.put("/api/sessions/{session_uid}")
    def put_session(session_uid: str, payload: SessionUpsertIn) -> Dict[str, Any]:
        if payload.session_uid != session_uid:
            raise HTTPException(status_code=400, detail="session_uid mismatch")

        date = _storage_date(payload)
        _validate_session_uid(session_uid)
        _validate_session_id(payload.session_id)
        if payload.start_date:
            _validate_date_ymd(payload.start_date)
        if payload.end_date:
            _validate_date_ymd(payload.end_date)
        _validate_date_ymd(date)

        session_dir = settings.data_dir / "sessions" / date / session_uid
        checklist_path = session_dir / "checklist.json"
        # Validate before touching storage; archived operator records cannot be
        # replaced by a roll upload using the same UID.
        try:
            checklist_payload = normalize_session_checklist_payload(payload.model_dump(mode="json"))
            existing = index.get(session_uid)
            if existing is not None:
                _validate_review_overrides(checklist=existing.checklist, raw={})
        except ReviewOverrideError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        _validate_writable_checklist(checklist_path)

        # In ingestion mode, store by UID to avoid collisions across devices/runs.
        session_dir.mkdir(parents=True, exist_ok=True)
        _atomic_write_json(checklist_path, checklist_payload)

        index.refresh()
        return {
            "status": "ok",
            "session_uid": session_uid,
            "date": date,
            "session_id": payload.session_id,
        }

    @app.put("/api/sessions/{session_uid}/review")
    def put_review(session_uid: str, payload: ReviewUpsertIn) -> Dict[str, Any]:
        _validate_session_uid(session_uid)
        s = index.get(session_uid)
        if s is None:
            raise HTTPException(status_code=404, detail="Session not found")
        _validate_review_note(payload.review_note)
        raw_overrides = payload.overrides
        if payload.review_status == "OUT_OF_SCOPE" and "overrides" not in payload.model_fields_set:
            previous = get_review(settings.db_path, session_uid)
            if previous is not None:
                raw_overrides = previous.overrides
        validated_overrides = _validate_review_overrides(checklist=s.checklist, raw=raw_overrides)
        try:
            validate_roll_review_decision(
                session=s, review_status=payload.review_status, overrides=validated_overrides,
                scope_reason=payload.scope_reason, review_note=payload.review_note,
            )
        except ReviewOverrideError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        rec = upsert_review(
            db_path=settings.db_path,
            session_uid=session_uid,
            review_status=payload.review_status,
            review_note=payload.review_note,
            overrides=validated_overrides,
            scope_reason=payload.scope_reason,
        )
        return {"review": rec.__dict__}

    @app.post("/api/sessions/{session_uid}/artifacts")
    async def post_artifact(
        session_uid: str,
        request: Request,
        rel_path: str = Query(..., description="Relative path under the session dir, e.g. evidence/cleaned_done_01.mp4"),
    ) -> Dict[str, Any]:
        _validate_session_uid(session_uid)
        s = index.get(session_uid)
        if s is None:
            # Allow for eventual consistency (client may upload fast after upsert).
            index.refresh()
            s = index.get(session_uid)
        if s is None:
            raise HTTPException(status_code=404, detail="Session not found (upsert first)")
        _validate_review_overrides(checklist=s.checklist, raw={})
        _validate_writable_checklist(s.paths.checklist_json)

        rel = _safe_rel_path(rel_path)
        if rel == Path("checklist.json"):
            raise HTTPException(status_code=400, detail="Upload checklist metadata through PUT /api/sessions/{session_uid}")
        base = s.paths.session_dir.resolve()
        target = (s.paths.session_dir / rel).resolve()
        try:
            target.relative_to(base)
        except ValueError as e:
            raise HTTPException(status_code=400, detail="Invalid rel_path") from e

        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + ".tmp")
        with tmp.open("wb") as f:
            async for chunk in request.stream():
                if chunk:
                    f.write(chunk)
        tmp.replace(target)

        # Refresh index so evidence/thumbnail manifests show immediately.
        index.refresh()

        rel_url = str(rel).replace("\\", "/")
        return {
            "status": "ok",
            "rel_path": rel_url,
            "url": f"/media/{session_uid}/{rel_url}",
        }

    @app.get("/media/{session_uid}/{rel_path:path}", include_in_schema=False)
    def media(session_uid: str, rel_path: str) -> FileResponse:
        _validate_session_uid(session_uid)
        s = index.get(session_uid)
        if s is None:
            raise HTTPException(status_code=404, detail="Session not found")
        target = _safe_session_dir(settings.data_dir, s, rel_path)
        if not target.exists() or not target.is_file():
            raise HTTPException(status_code=404, detail="File not found")
        return FileResponse(str(target))

    @app.get("/media-playback/{session_uid}/{rel_path:path}", include_in_schema=False)
    def media_playback(session_uid: str, rel_path: str) -> FileResponse:
        _validate_session_uid(session_uid)
        s = index.get(session_uid)
        if s is None:
            raise HTTPException(status_code=404, detail="Session not found")
        target = _safe_session_dir(settings.data_dir, s, rel_path)
        if not target.exists() or not target.is_file():
            raise HTTPException(status_code=404, detail="File not found")

        normalized_rel = rel_path.replace("\\", "/")
        if target.suffix.lower() != ".mp4":
            return FileResponse(str(target))

        playback = _ensure_browser_playback_path(
            settings=settings,
            session_uid=session_uid,
            rel_path=normalized_rel,
            src_path=target,
        )
        return FileResponse(str(playback))

    @app.get("/alert-media/{alert_uid}/{rel_path:path}", include_in_schema=False)
    def alert_media(alert_uid: str, rel_path: str) -> FileResponse:
        _validate_alert_uid(alert_uid)
        alert = alert_index.get(alert_uid)
        if alert is None:
            raise HTTPException(status_code=404, detail="Alert not found")
        target = _safe_alert_dir(alert, rel_path)
        if not target.exists() or not target.is_file():
            raise HTTPException(status_code=404, detail="File not found")
        return FileResponse(str(target))

    return app
