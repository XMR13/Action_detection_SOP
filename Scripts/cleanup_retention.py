from __future__ import annotations

import argparse
import datetime
import json
import os
import shutil
import sys
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Tuple

VIDEO_SUFFIXES = frozenset({".webm", ".mp4"})


@dataclass(frozen=True)
class RetentionPolicy:
    """Validated runtime representation of the configured retention policy."""
    transcoded_cache_days: float
    annotated_video_days: float
    evidence_clip_days: float
    uploader_done_days: float
    uploader_dead_days: float


@dataclass(frozen=True)
class StoragePolicy:
    enabled: bool
    min_free_gb: float            # GiB: min_free_bytes = int(min_free_gb * 1024**3)
    min_keep_days: int


@dataclass(frozen=True)
class StorageDayAction:
    date: str                     # "YYYY-MM-DD"
    session_clips: int            # video files under sessions/<date>/
    alert_clips: int              # video files under alerts/<date>/
    bytes_freed: int              # total size of those files
    paths: List[Path]             # files removed (apply) or that would be removed (dry run), sorted


@dataclass(frozen=True)
class StorageOverwriteSummary:
    dry_run: bool
    enabled: bool
    triggered: bool               # free_bytes_before < min_free_bytes (and enabled)
    min_free_bytes: int
    free_bytes_before: int
    free_bytes_after: int         # apply: re-measured; dry run: before + projected bytes_freed
    days: List[StorageDayAction]  # in processing order (oldest first)
    protected_days: List[str]     # sorted ascending
    exhausted: bool               # triggered and still < min_free_bytes after all candidates


@dataclass(frozen=True)
class RetentionAction:
    category: str
    path: Path
    age_days: float
    size_bytes: int


@dataclass(frozen=True)
class RetentionSummary:
    dry_run: bool
    deleted_files: int
    deleted_bytes: int
    matched_files: int
    matched_bytes: int


_POLICY_KEYS = {field.name for field in fields(RetentionPolicy)}
_STORAGE_KEYS = {field.name for field in fields(StoragePolicy)}

def _parse_scalar(value: str) -> object:
    value = value.strip()
    if not value:
        return ""
    if (value.startswith('"') and value.endswith('"')) or (value.startswith("'") and value.endswith("'")):
        return value[1:-1]
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


def _load_simple_yaml_mapping(path: Path) -> Dict[str, object]:
    """
    Load the small YAML subset used by configs/retention.yaml without adding
    a PyYAML dependency to the deployment environment.
    """

    root: Dict[str, object] = {}
    current_section: Optional[str] = None
    for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue

        indent = len(line) - len(line.lstrip(" "))
        stripped = line.strip()
        if ":" not in stripped:
            raise ValueError(f"{path}:{line_no}: expected 'key: value'")
        key, value = stripped.split(":", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            raise ValueError(f"{path}:{line_no}: empty key")

        if indent == 0:
            if value:
                root[key] = _parse_scalar(value)
                current_section = None
            else:
                section: Dict[str, object] = {}
                root[key] = section
                current_section = key
            continue

        if current_section is None or not isinstance(root.get(current_section), dict):
            raise ValueError(f"{path}:{line_no}: nested value without a parent section")
        section = root[current_section]
        assert isinstance(section, dict)
        section[key] = _parse_scalar(value)

    return root


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def load_config(config_path: Path) -> Tuple[Optional[Path], RetentionPolicy, StoragePolicy]:
    payload = _load_simple_yaml_mapping(config_path)
    raw_data_dir = payload.get("data_dir")
    data_dir = Path(str(raw_data_dir)) if raw_data_dir not in (None, "") else None

    raw_retention = payload.get("retention", {})
    if not isinstance(raw_retention, dict):
        raise ValueError(f"{config_path}: retention must be a mapping")

    unknown_keys = sorted(set(raw_retention) - _POLICY_KEYS)
    if unknown_keys:
        raise ValueError(f"{config_path}: unsupported retention keys: {', '.join(unknown_keys)}")

    missing_keys = sorted(_POLICY_KEYS - set(raw_retention))
    if missing_keys:
        raise ValueError(f"{config_path}: missing retention keys: {', '.join(missing_keys)}")

    policy_values: Dict[str, float] = {}
    for key in _POLICY_KEYS:
        value = raw_retention[key]
        if not _is_number(value):
            raise ValueError(f"{config_path}: retention.{key} must be a number")
        numeric = float(value)  # type: ignore[arg-type]
        if not numeric >= 0:
            raise ValueError(f"{config_path}: retention.{key} must be >= 0")
        policy_values[key] = numeric

    if "storage" not in payload:
        raise ValueError(
            f"{config_path}: missing storage section: storage.enabled, "
            "storage.min_free_gb and storage.min_keep_days are required"
        )
    raw_storage = payload.get("storage")
    if not isinstance(raw_storage, dict):
        raise ValueError(f"{config_path}: storage must be a mapping")

    unknown_storage_keys = sorted(set(raw_storage) - _STORAGE_KEYS)
    if unknown_storage_keys:
        raise ValueError(f"{config_path}: unsupported storage keys: {', '.join(unknown_storage_keys)}")

    missing_storage_keys = sorted(_STORAGE_KEYS - set(raw_storage))
    if missing_storage_keys:
        raise ValueError(f"{config_path}: missing storage keys: {', '.join(missing_storage_keys)}")

    raw_enabled = raw_storage["enabled"]
    if isinstance(raw_enabled, bool):
        enabled = raw_enabled
    elif raw_enabled == "true":
        enabled = True
    elif raw_enabled == "false":
        enabled = False
    else:
        raise ValueError(f"{config_path}: storage.enabled must be true or false")

    raw_min_free = raw_storage["min_free_gb"]
    if not _is_number(raw_min_free):
        raise ValueError(f"{config_path}: storage.min_free_gb must be a number")
    min_free_gb = float(raw_min_free)  # type: ignore[arg-type]
    if not min_free_gb > 0:
        raise ValueError(f"{config_path}: storage.min_free_gb must be > 0")

    raw_min_keep = raw_storage["min_keep_days"]
    if not _is_number(raw_min_keep):
        raise ValueError(f"{config_path}: storage.min_keep_days must be an integer >= 1")
    min_keep_float = float(raw_min_keep)  # type: ignore[arg-type]
    if not min_keep_float.is_integer() or min_keep_float < 1:
        raise ValueError(f"{config_path}: storage.min_keep_days must be an integer >= 1")
    min_keep_days = int(min_keep_float)

    storage_policy = StoragePolicy(
        enabled=enabled,
        min_free_gb=min_free_gb,
        min_keep_days=min_keep_days,
    )

    return data_dir, RetentionPolicy(**policy_values), storage_policy


def _load_policy_config(config_path: Path) -> Tuple[Optional[Path], RetentionPolicy, StoragePolicy]:
    return load_config(config_path)


def _override_policy(base: RetentionPolicy, overrides: Mapping[str, Optional[float]]) -> RetentionPolicy:
    policy_values = asdict(base)
    for key, value in overrides.items():
        if value is not None:
            policy_values[key] = float(value)
    return RetentionPolicy(**policy_values)


def _file_age_days(path: Path, *, now_ts: float) -> float:
    return max(0.0, (now_ts - float(path.stat().st_mtime)) / 86400.0)


def _iter_files(root: Path, pattern: str) -> Iterable[Path]:
    if not root.exists() or not root.is_dir():
        return ()
    return (path for path in root.rglob(pattern) if path.is_file())


def _eligible_files(*, data_dir: Path, policy: RetentionPolicy, now_ts: Optional[float] = None) -> List[RetentionAction]:
    now = float(now_ts if now_ts is not None else time.time())
    candidates: List[Tuple[str, Iterable[Path], float]] = [
        ("transcoded_cache", _iter_files(data_dir / "_web_cache" / "transcoded", "*.mp4"), float(policy.transcoded_cache_days)),
        ("annotated_video", _iter_files(data_dir / "sessions", "annotated.mp4"), float(policy.annotated_video_days)),
        ("evidence_clip", _iter_files(data_dir / "sessions", "*.mp4"), float(policy.evidence_clip_days)),
        ("evidence_clip", _iter_files(data_dir / "sessions", "*.webm"), float(policy.evidence_clip_days)),
        ("uploader_done", _iter_files(data_dir / "uploader_spool" / "done", "*.json"), float(policy.uploader_done_days)),
        ("uploader_dead", _iter_files(data_dir / "uploader_spool" / "dead", "*.json"), float(policy.uploader_dead_days)),
    ]
    out: List[RetentionAction] = []
    for category, files, min_days in candidates:
        if min_days <= 0:
            continue
        for path in files:
            if category == "evidence_clip" and "evidence" not in path.parts:
                continue
            try:
                age_days = _file_age_days(path, now_ts=now)
                size_bytes = int(path.stat().st_size)
            except OSError:
                continue
            if age_days < min_days:
                continue
            out.append(
                RetentionAction(
                    category=category,
                    path=path,
                    age_days=age_days,
                    size_bytes=size_bytes,
                )
            )
    out.sort(key=lambda item: (item.category, str(item.path)))
    return out


def apply_retention(
    *,
    data_dir: Path,
    policy: RetentionPolicy,
    dry_run: bool,
    now_ts: Optional[float] = None,
    actions: Optional[List[RetentionAction]] = None,
) -> RetentionSummary:
    if actions is None:
        actions = _eligible_files(data_dir=data_dir, policy=policy, now_ts=now_ts)
    matched_bytes = sum(item.size_bytes for item in actions)
    deleted_files = 0
    deleted_bytes = 0
    for item in actions:
        if dry_run:
            continue
        try:
            item.path.unlink(missing_ok=True)
        except OSError:
            continue
        deleted_files += 1
        deleted_bytes += int(item.size_bytes)
    return RetentionSummary(
        dry_run=dry_run,
        deleted_files=deleted_files,
        deleted_bytes=deleted_bytes,
        matched_files=len(actions),
        matched_bytes=matched_bytes,
    )


def _parse_date_name(name: str) -> Optional[datetime.date]:
    try:
        parsed = datetime.datetime.strptime(name, "%Y-%m-%d").date()
    except ValueError:
        return None
    if parsed.strftime("%Y-%m-%d") != name:
        return None
    return parsed


def _measure_free_bytes(data_dir: Path, disk_usage_fn: Callable[[Path], Any]) -> int:
    try:
        return int(disk_usage_fn(data_dir).free)
    except OSError:
        for parent in data_dir.parents:
            if parent.exists():
                return int(disk_usage_fn(parent).free)
        raise


def _collect_date_directories(data_dir: Path) -> Dict[str, datetime.date]:
    dates: Dict[str, datetime.date] = {}
    for root_name in ("sessions", "alerts"):
        root = data_dir / root_name
        if root.is_symlink() or not root.is_dir():
            continue
        try:
            children = list(root.iterdir())
        except OSError:
            continue
        for child in children:
            if child.is_symlink():
                continue
            try:
                if not child.is_dir():
                    continue
            except OSError:
                continue
            parsed = _parse_date_name(child.name)
            if parsed is not None:
                dates[child.name] = parsed
    return dates


def _video_files_under(root: Path) -> List[Path]:
    if root.is_symlink() or not root.is_dir():
        return []
    try:
        resolved_root = root.resolve()
    except OSError:
        return []
    out: List[Path] = []
    for dirpath, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
        dirnames[:] = [
            dirname for dirname in dirnames
            if not (Path(dirpath) / dirname).is_symlink()
        ]
        for filename in filenames:
            path = Path(dirpath) / filename
            if path.suffix.lower() not in VIDEO_SUFFIXES:
                continue
            if path.is_symlink():
                continue
            try:
                if not path.is_file():
                    continue
                resolved = path.resolve()
            except OSError:
                continue
            try:
                resolved.relative_to(resolved_root)
            except ValueError:
                continue
            out.append(path)
    out.sort(key=lambda item: str(item))
    return out


def apply_storage_overwrite(
    *,
    data_dir: Path,
    policy: StoragePolicy,
    dry_run: bool,
    today: Optional[datetime.date] = None,
    disk_usage_fn: Callable[[Path], Any] = shutil.disk_usage,
) -> StorageOverwriteSummary:
    effective_today = today if today is not None else datetime.date.today()
    min_free_bytes = int(policy.min_free_gb * 1024**3)
    free_before = _measure_free_bytes(data_dir, disk_usage_fn)

    date_map = _collect_date_directories(data_dir)
    sorted_dates = sorted(date_map)
    if policy.min_keep_days > 0:
        newest = set(sorted_dates[-policy.min_keep_days:])
    else:
        newest = set()
    protected_set = set(newest)
    for name, parsed in date_map.items():
        if parsed >= effective_today:
            protected_set.add(name)
    protected_days = sorted(protected_set)

    if not policy.enabled:
        return StorageOverwriteSummary(
            dry_run=dry_run,
            enabled=False,
            triggered=False,
            min_free_bytes=min_free_bytes,
            free_bytes_before=free_before,
            free_bytes_after=free_before,
            days=[],
            protected_days=protected_days,
            exhausted=False,
        )

    triggered = free_before < min_free_bytes
    free = free_before
    days: List[StorageDayAction] = []

    if triggered:
        candidates = [name for name in sorted_dates if name not in protected_set]
        for date_name in candidates:
            if free >= min_free_bytes:
                break
            session_paths = _video_files_under(data_dir / "sessions" / date_name)
            alert_paths = _video_files_under(data_dir / "alerts" / date_name)
            if not session_paths and not alert_paths:
                continue

            # Resolve sizes once; skip files that vanish / cannot be stat'ed.
            session_files: List[Tuple[Path, int]] = []
            for path in session_paths:
                try:
                    session_files.append((path, int(path.stat().st_size)))
                except OSError:
                    continue
            alert_files: List[Tuple[Path, int]] = []
            for path in alert_paths:
                try:
                    alert_files.append((path, int(path.stat().st_size)))
                except OSError:
                    continue
            if not session_files and not alert_files:
                continue

            if dry_run:
                all_paths = sorted(
                    [path for path, _ in session_files] + [path for path, _ in alert_files],
                    key=lambda item: str(item),
                )
                bytes_freed = sum(size for _, size in session_files + alert_files)
                days.append(
                    StorageDayAction(
                        date=date_name,
                        session_clips=len(session_files),
                        alert_clips=len(alert_files),
                        bytes_freed=bytes_freed,
                        paths=all_paths,
                    )
                )
                free += bytes_freed
            else:
                removed_session: List[Path] = []
                removed_alert: List[Path] = []
                bytes_freed = 0
                for path, size in session_files:
                    try:
                        path.unlink()
                    except OSError:
                        continue
                    removed_session.append(path)
                    bytes_freed += size
                for path, size in alert_files:
                    try:
                        path.unlink()
                    except OSError:
                        continue
                    removed_alert.append(path)
                    bytes_freed += size
                removed_all = sorted(removed_session + removed_alert, key=lambda item: str(item))
                days.append(
                    StorageDayAction(
                        date=date_name,
                        session_clips=len(removed_session),
                        alert_clips=len(removed_alert),
                        bytes_freed=bytes_freed,
                        paths=removed_all,
                    )
                )
                free = _measure_free_bytes(data_dir, disk_usage_fn)

    exhausted = bool(triggered and free < min_free_bytes)
    return StorageOverwriteSummary(
        dry_run=dry_run,
        enabled=True,
        triggered=triggered,
        min_free_bytes=min_free_bytes,
        free_bytes_before=free_before,
        free_bytes_after=free,
        days=days,
        protected_days=protected_days,
        exhausted=exhausted,
    )


def _actions_to_json(actions: List[RetentionAction]) -> List[Dict[str, object]]:
    return [
        {
            "category": item.category,
            "path": str(item.path),
            "age_days": round(float(item.age_days), 3),
            "size_bytes": int(item.size_bytes),
        }
        for item in actions
    ]


def _storage_summary_to_json(summary: StorageOverwriteSummary) -> Dict[str, object]:
    return {
        "dry_run": summary.dry_run,
        "enabled": summary.enabled,
        "triggered": summary.triggered,
        "min_free_bytes": int(summary.min_free_bytes),
        "free_bytes_before": int(summary.free_bytes_before),
        "free_bytes_after": int(summary.free_bytes_after),
        "days": [
            {
                "date": day.date,
                "session_clips": int(day.session_clips),
                "alert_clips": int(day.alert_clips),
                "bytes_freed": int(day.bytes_freed),
                "paths": [str(path) for path in day.paths],
            }
            for day in summary.days
        ],
        "protected_days": list(summary.protected_days),
        "exhausted": summary.exhausted,
    }


def _write_last_run(data_dir: Path, payload_text: str) -> None:
    retention_dir = data_dir / "_retention"
    retention_dir.mkdir(parents=True, exist_ok=True)
    target = retention_dir / "last_run.json"
    tmp_path = retention_dir / ".last_run.json.tmp"
    tmp_path.write_text(payload_text, encoding="utf-8")
    os.replace(tmp_path, target)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Cleanup retention-managed generated artifacts under a SOP data directory.")
    parser.add_argument("--config", type=Path, required=True, help="Retention YAML config containing all policy values.")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--transcoded-cache-days", type=float, default=None)
    parser.add_argument("--annotated-video-days", type=float, default=None)
    parser.add_argument("--evidence-clip-days", type=float, default=None)
    parser.add_argument("--uploader-done-days", type=float, default=None)
    parser.add_argument("--uploader-dead-days", type=float, default=None)
    parser.add_argument("--apply", action="store_true", help="Delete matched files. Default is dry-run.")
    args = parser.parse_args(argv)

    config_data_dir, policy, storage_policy = load_config(args.config)
    data_dir = config_data_dir if config_data_dir is not None else Path.cwd() / "data"
    if args.data_dir is not None:
        data_dir = args.data_dir

    policy = _override_policy(
        policy,
        {
            "transcoded_cache_days": args.transcoded_cache_days,
            "annotated_video_days": args.annotated_video_days,
            "evidence_clip_days": args.evidence_clip_days,
            "uploader_done_days": args.uploader_done_days,
            "uploader_dead_days": args.uploader_dead_days,
        },
    )

    dry_run = not bool(args.apply)
    actions = _eligible_files(data_dir=data_dir, policy=policy)
    summary = apply_retention(data_dir=data_dir, policy=policy, dry_run=dry_run, actions=actions)
    storage_summary = apply_storage_overwrite(
        data_dir=data_dir,
        policy=storage_policy,
        dry_run=dry_run,
    )

    for day in storage_summary.days:
        total_clips = day.session_clips + day.alert_clips
        mib = day.bytes_freed / (1024 * 1024)
        print(
            f"overwrite {day.date}: removed {total_clips} clips "
            f"({day.session_clips} session, {day.alert_clips} alert), {mib:.1f} MiB",
            file=sys.stderr,
        )
    if storage_summary.exhausted:
        print(
            f"CRITICAL: storage overwrite exhausted: free space {storage_summary.free_bytes_after} bytes "
            f"is still below minimum {storage_summary.min_free_bytes} bytes; only protected days remain",
            file=sys.stderr,
        )

    payload = {
        "config": str(args.config),
        "data_dir": str(data_dir),
        "policy": asdict(policy),
        "summary": asdict(summary),
        "actions": _actions_to_json(actions),
        "storage_policy": asdict(storage_policy),
        "storage": _storage_summary_to_json(storage_summary),
    }
    payload_text = json.dumps(payload, indent=2, sort_keys=True)
    if bool(args.apply):
        _write_last_run(data_dir, payload_text + "\n")
    print(payload_text)
    return 3 if storage_summary.exhausted else 0


if __name__ == "__main__":
    raise SystemExit(main())
