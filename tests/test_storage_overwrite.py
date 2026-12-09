from __future__ import annotations

import asyncio
import base64
import datetime
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from urllib.parse import urlencode, urlsplit

import pytest

from Scripts.cleanup_retention import (
    VIDEO_SUFFIXES,
    StoragePolicy,
    apply_storage_overwrite,
    load_config,
    main,
)

GIB = 1024**3
TODAY = datetime.date(2026, 12, 9)
_VIDEO_SUFFIXES = frozenset({".webm", ".mp4"})


class _AsgiResponse:
    def __init__(self, status_code: int, content: bytes) -> None:
        self.status_code = status_code
        self.content = content

    @property
    def text(self) -> str:
        return self.content.decode("utf-8", errors="replace")

    def json(self) -> Any:
        return json.loads(self.content.decode("utf-8"))


class _AsgiClient:
    """Minimal ASGI client used only when httpx/TestClient is unavailable.

    The deployed test venv in plan section 8 has fastapi but not necessarily
    httpx (starlette's TestClient needs it). Driving the ASGI app directly
    keeps the web check executable there instead of silently skipping.
    """

    def __init__(self, app: Any) -> None:
        self._app = app

    def _request(
        self,
        method: str,
        url: str,
        *,
        headers: Optional[Mapping[str, str]] = None,
        params: Optional[Mapping[str, object]] = None,
        json_payload: Optional[object] = None,
        content: Optional[bytes] = None,
    ) -> _AsgiResponse:
        split = urlsplit(url)
        query = urlencode(params or {})
        if split.query:
            query = f"{split.query}&{query}" if query else split.query
        body = content or b""
        request_headers: List[Tuple[bytes, bytes]] = [
            (key.lower().encode("latin-1"), value.encode("latin-1"))
            for key, value in (headers or {}).items()
        ]
        if json_payload is not None:
            body = json.dumps(json_payload).encode("utf-8")
            request_headers.append((b"content-type", b"application/json"))
        request_headers.append((b"content-length", str(len(body)).encode("ascii")))
        scope: Dict[str, Any] = {
            "type": "http",
            "http_version": "1.1",
            "method": method.upper(),
            "scheme": "http",
            "path": split.path,
            "raw_path": split.path.encode("utf-8"),
            "query_string": query.encode("ascii"),
            "root_path": "",
            "headers": request_headers,
            "client": ("testclient", 50000),
            "server": ("testserver", 80),
        }
        sent: List[Dict[str, Any]] = []
        request_sent = False

        async def receive() -> Dict[str, Any]:
            nonlocal request_sent
            if not request_sent:
                request_sent = True
                return {"type": "http.request", "body": body, "more_body": False}
            return {"type": "http.disconnect"}

        async def send(message: Dict[str, Any]) -> None:
            sent.append(message)

        asyncio.run(self._app(scope, receive, send))
        status_code = 500
        response_body = b""
        for message in sent:
            if message["type"] == "http.response.start":
                status_code = int(message["status"])
            elif message["type"] == "http.response.body":
                response_body += message.get("body", b"")
        return _AsgiResponse(status_code=status_code, content=response_body)

    def get(self, url: str, **kwargs: Any) -> _AsgiResponse:
        return self._request("GET", url, headers=kwargs.get("headers"), params=kwargs.get("params"))

    def put(self, url: str, **kwargs: Any) -> _AsgiResponse:
        return self._request(
            "PUT",
            url,
            headers=kwargs.get("headers"),
            params=kwargs.get("params"),
            json_payload=kwargs.get("json"),
            content=kwargs.get("content"),
        )

    def post(self, url: str, **kwargs: Any) -> _AsgiResponse:
        return self._request(
            "POST",
            url,
            headers=kwargs.get("headers"),
            params=kwargs.get("params"),
            json_payload=kwargs.get("json"),
            content=kwargs.get("content"),
        )


def _build_web_client(app: Any) -> Any:
    try:
        from fastapi.testclient import TestClient
    except (ImportError, RuntimeError):
        # starlette raises RuntimeError (not ImportError) when httpx is absent.
        return _AsgiClient(app)
    return TestClient(app)


class FakeDiskUsage:
    """Fake ``shutil.disk_usage`` whose free space grows as videos are deleted.

    ``free`` is ``base_free`` plus the total size of video files that have
    disappeared from the tree under the queried path since the first call.
    That mirrors the contract: deleting a file from the tmp tree really does
    increase the reported free space on the next measurement.
    """

    def __init__(self, base_free: int) -> None:
        self.base_free = int(base_free)
        self.calls = 0
        self._initial_video_bytes: Optional[int] = None

    @staticmethod
    def _video_bytes_under(root: Path) -> int:
        if not root.exists():
            return 0
        total = 0
        for path in root.rglob("*"):
            if path.is_symlink() or not path.is_file():
                continue
            if path.suffix.lower() in _VIDEO_SUFFIXES:
                total += int(path.stat().st_size)
        return total

    def __call__(self, path: Path) -> SimpleNamespace:
        self.calls += 1
        current = self._video_bytes_under(Path(path))
        if self._initial_video_bytes is None:
            self._initial_video_bytes = current
        freed = max(0, self._initial_video_bytes - current)
        return SimpleNamespace(total=self.base_free + freed + current, used=current, free=self.base_free + freed)


def _storage_policy(
    *,
    min_free_bytes: int = 1024,
    min_keep_days: int = 1,
    enabled: bool = True,
) -> StoragePolicy:
    return StoragePolicy(
        enabled=enabled,
        min_free_gb=min_free_bytes / GIB,
        min_keep_days=min_keep_days,
    )


def _write(path: Path, content: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, int):
        path.write_bytes(b"x" * content)
    elif isinstance(content, bytes):
        path.write_bytes(content)
    else:
        path.write_text(str(content), encoding="utf-8")
    return path


def _make_session(
    data_dir: Path,
    date: str,
    *,
    session: str = "session_001",
    videos: Optional[Mapping[str, int]] = None,
    extra: Optional[Mapping[str, object]] = None,
    records: bool = True,
) -> Path:
    base = data_dir / "sessions" / date / session
    if records:
        _write(base / "checklist.json", b'{"session_uid": "session_001"}')
        _write(base / "evidence.json", b'{"clips": []}')
        _write(base / "run_config.json", b'{"cfg": 1}')
        _write(base / "thumbnail.jpg", b"fakejpg")
    for rel, size in (videos or {}).items():
        _write(base / rel, int(size))
    for rel, content in (extra or {}).items():
        _write(base / rel, content)
    return base


def _make_alert(
    data_dir: Path,
    date: str,
    *,
    alert: str = "alert_001",
    videos: Optional[Mapping[str, int]] = None,
    extra: Optional[Mapping[str, object]] = None,
    records: bool = True,
) -> Path:
    base = data_dir / "alerts" / date / alert
    if records:
        _write(base / "alert.json", b'{"alert_uid": "alert_001"}')
        _write(base / "thumbnail.jpg", b"fakejpg")
    for rel, size in (videos or {}).items():
        _write(base / rel, int(size))
    for rel, content in (extra or {}).items():
        _write(base / rel, content)
    return base


def _protected_day(data_dir: Path, date: str = "2026-12-08") -> Path:
    return _make_session(data_dir, date, session="session_protected", videos={"evidence/clip.mp4": 512})


def test_video_suffixes_contract_constant() -> None:
    assert VIDEO_SUFFIXES == frozenset({".webm", ".mp4"})


@pytest.mark.parametrize("base_free", [1024, 4096])
def test_no_trigger_when_free_space_at_or_above_minimum(tmp_path: Path, base_free: int) -> None:
    data_dir = tmp_path / "data"
    video = _make_session(data_dir, "2026-10-01", videos={"evidence/clip.webm": 1024}) / "evidence" / "clip.webm"
    _protected_day(data_dir)
    fake = FakeDiskUsage(base_free=base_free)

    summary = apply_storage_overwrite(
        data_dir=data_dir,
        policy=_storage_policy(min_free_bytes=1024, min_keep_days=1),
        dry_run=False,
        today=TODAY,
        disk_usage_fn=fake,
    )

    assert summary.enabled is True
    assert summary.triggered is False
    assert summary.exhausted is False
    assert summary.days == []
    assert summary.free_bytes_before == base_free
    assert summary.free_bytes_after == base_free
    assert summary.min_free_bytes == 1024
    assert video.exists()


def test_deletes_oldest_day_first_and_stops_as_soon_as_enough_free(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    oldest_video = _make_session(data_dir, "2026-10-01", videos={"evidence/clip.webm": 1024}) / "evidence" / "clip.webm"
    middle_video = _make_session(data_dir, "2026-10-02", videos={"evidence/clip.webm": 1024}) / "evidence" / "clip.webm"
    _protected_day(data_dir)
    fake = FakeDiskUsage(base_free=0)

    summary = apply_storage_overwrite(
        data_dir=data_dir,
        policy=_storage_policy(min_free_bytes=1024, min_keep_days=1),
        dry_run=False,
        today=TODAY,
        disk_usage_fn=fake,
    )

    assert summary.triggered is True
    assert summary.exhausted is False
    assert [day.date for day in summary.days] == ["2026-10-01"]
    assert summary.days[0].bytes_freed == 1024
    assert summary.days[0].session_clips == 1
    assert summary.days[0].alert_clips == 0
    assert summary.free_bytes_before == 0
    assert summary.free_bytes_after == 1024
    assert not oldest_video.exists()
    assert middle_video.exists()


def test_processes_days_oldest_first_until_threshold_met(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    videos = {
        "2026-10-01": _make_session(data_dir, "2026-10-01", videos={"evidence/clip.webm": 1024}) / "evidence" / "clip.webm",
        "2026-10-02": _make_session(data_dir, "2026-10-02", videos={"evidence/clip.webm": 1024}) / "evidence" / "clip.webm",
        "2026-10-03": _make_session(data_dir, "2026-10-03", videos={"evidence/clip.webm": 1024}) / "evidence" / "clip.webm",
    }
    _protected_day(data_dir)
    fake = FakeDiskUsage(base_free=0)

    summary = apply_storage_overwrite(
        data_dir=data_dir,
        policy=_storage_policy(min_free_bytes=2048, min_keep_days=1),
        dry_run=False,
        today=TODAY,
        disk_usage_fn=fake,
    )

    assert [day.date for day in summary.days] == ["2026-10-01", "2026-10-02"]
    assert summary.free_bytes_after == 2048
    assert summary.exhausted is False
    assert not videos["2026-10-01"].exists()
    assert not videos["2026-10-02"].exists()
    assert videos["2026-10-03"].exists()


def test_only_video_deleted_records_folders_and_unknown_files_survive(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    session_dir = _make_session(
        data_dir,
        "2026-10-01",
        videos={
            "evidence/clip01.webm": 256,
            "evidence/nested/clip02.mp4": 256,
            "annotated.mp4": 256,
            "evidence/.evidence-123.webm": 128,
        },
        extra={
            "notes.txt": b"hello",
            "export.csv": b"a,b\n",
            "trace.jsonl": b"{}\n",
            "blob.bin": b"\x00\x01",
            "evidence/partial.webm.partial": b"partial",
            "THUMBNAIL.JPG": b"fakejpg",
        },
    )
    alert_dir = _make_alert(
        data_dir,
        "2026-10-01",
        videos={"clip.mp4": 128},
        extra={"notes.xyz": b"unknown"},
    )
    _protected_day(data_dir)
    fake = FakeDiskUsage(base_free=0)

    summary = apply_storage_overwrite(
        data_dir=data_dir,
        policy=_storage_policy(min_free_bytes=1024, min_keep_days=1),
        dry_run=False,
        today=TODAY,
        disk_usage_fn=fake,
    )

    assert summary.exhausted is False
    assert [day.date for day in summary.days] == ["2026-10-01"]
    day = summary.days[0]
    assert day.session_clips == 4
    assert day.alert_clips == 1
    assert day.bytes_freed == 1024
    assert day.paths == sorted(day.paths)
    assert all(isinstance(path, Path) for path in day.paths)

    expected_survivors = [
        session_dir / "checklist.json",
        session_dir / "evidence.json",
        session_dir / "run_config.json",
        session_dir / "thumbnail.jpg",
        session_dir / "notes.txt",
        session_dir / "export.csv",
        session_dir / "trace.jsonl",
        session_dir / "blob.bin",
        session_dir / "evidence" / "partial.webm.partial",
        session_dir / "THUMBNAIL.JPG",
        alert_dir / "alert.json",
        alert_dir / "thumbnail.jpg",
        alert_dir / "notes.xyz",
    ]
    for path in expected_survivors:
        assert path.exists(), path

    for path in day.paths:
        assert not path.exists(), path

    for folder in (session_dir, session_dir / "evidence", session_dir / "evidence" / "nested", alert_dir):
        assert folder.is_dir(), folder


def test_diagnostics_helmet_untouched_even_when_oldest_and_disk_full(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    helmet_dir = data_dir / "diagnostics" / "helmet" / "2020-01-01"
    _write(helmet_dir / "log.jsonl", b'{"event": "boot"}\n')
    _write(helmet_dir / "clip.mp4", 512)
    _write(data_dir / "reports" / "2020-01-01" / "report.mp4", 512)
    candidate_video = _make_session(data_dir, "2026-10-01", videos={"evidence/clip.webm": 512}) / "evidence" / "clip.webm"
    _protected_day(data_dir)

    summary = apply_storage_overwrite(
        data_dir=data_dir,
        # Far more than the candidate frees, so the pass exhausts every candidate.
        policy=_storage_policy(min_free_bytes=GIB, min_keep_days=1),
        dry_run=False,
        today=TODAY,
        disk_usage_fn=FakeDiskUsage(base_free=0),
    )

    assert summary.triggered is True
    assert summary.exhausted is True
    assert [day.date for day in summary.days] == ["2026-10-01"]
    assert not candidate_video.exists()
    assert (helmet_dir / "log.jsonl").read_bytes() == b'{"event": "boot"}\n'
    assert (helmet_dir / "clip.mp4").exists()
    assert (data_dir / "reports" / "2020-01-01" / "report.mp4").exists()


def test_day_with_no_video_left_is_skipped(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    empty_day = _make_session(data_dir, "2026-10-01", videos={})
    _make_alert(data_dir, "2026-10-01", videos={})
    next_video = _make_session(data_dir, "2026-10-02", videos={"evidence/clip.webm": 1024}) / "evidence" / "clip.webm"
    _protected_day(data_dir)

    summary = apply_storage_overwrite(
        data_dir=data_dir,
        policy=_storage_policy(min_free_bytes=1024, min_keep_days=1),
        dry_run=False,
        today=TODAY,
        disk_usage_fn=FakeDiskUsage(base_free=0),
    )

    assert [day.date for day in summary.days] == ["2026-10-02"]
    assert not next_video.exists()
    assert (empty_day / "checklist.json").exists()
    assert empty_day.is_dir()
    assert summary.exhausted is False


def test_min_keep_days_protected_at_zero_free_and_exhausted(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    candidate = _make_session(data_dir, "2026-10-01", videos={"evidence/clip.webm": 512}) / "evidence" / "clip.webm"
    # No folder for `today` itself: the newest two dates in the set are protected.
    recent1 = _make_session(data_dir, "2026-12-05", videos={"evidence/clip.webm": 512}) / "evidence" / "clip.webm"
    recent2 = _make_session(data_dir, "2026-12-06", videos={"evidence/clip.mp4": 512}) / "evidence" / "clip.mp4"
    candidate_record = data_dir / "sessions" / "2026-10-01" / "session_001" / "checklist.json"

    summary = apply_storage_overwrite(
        data_dir=data_dir,
        policy=_storage_policy(min_free_bytes=GIB, min_keep_days=2),
        dry_run=False,
        today=TODAY,
        disk_usage_fn=FakeDiskUsage(base_free=0),
    )

    assert summary.triggered is True
    assert summary.exhausted is True
    assert summary.protected_days == ["2026-12-05", "2026-12-06"]
    assert [day.date for day in summary.days] == ["2026-10-01"]
    assert not candidate.exists()
    assert candidate_record.exists()
    assert recent1.exists()
    assert recent2.exists()


def test_today_and_future_dates_protected_at_zero_free_and_exhausted(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    candidate = _make_session(data_dir, "2026-10-01", videos={"evidence/clip.webm": 512}) / "evidence" / "clip.webm"
    today_video = _make_session(data_dir, "2026-12-09", videos={"evidence/clip.webm": 512}) / "evidence" / "clip.webm"
    future_video = _make_alert(data_dir, "2026-12-10", videos={"clip.mp4": 512}) / "clip.mp4"

    summary = apply_storage_overwrite(
        data_dir=data_dir,
        # min_keep_days=1 protects only the newest date (2026-12-10) by count;
        # 2026-12-09 is protected solely by the >= today rule.
        policy=_storage_policy(min_free_bytes=GIB, min_keep_days=1),
        dry_run=False,
        today=TODAY,
        disk_usage_fn=FakeDiskUsage(base_free=0),
    )

    assert summary.exhausted is True
    assert summary.protected_days == ["2026-12-09", "2026-12-10"]
    assert [day.date for day in summary.days] == ["2026-10-01"]
    assert not candidate.exists()
    assert today_video.exists()
    assert future_video.exists()


def test_sessions_and_alerts_same_date_together_and_single_root_dates(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    _make_session(
        data_dir,
        "2026-10-01",
        videos={"evidence/a.webm": 256, "evidence/b.mp4": 256},
    )
    _make_alert(data_dir, "2026-10-02", videos={"clip.mp4": 512})
    both_session = _make_session(data_dir, "2026-10-03", videos={"evidence/a.webm": 256})
    both_alert = _make_alert(data_dir, "2026-10-03", videos={"clip.mp4": 256})
    _protected_day(data_dir)

    summary = apply_storage_overwrite(
        data_dir=data_dir,
        # Exactly the first two days' video: the third day must be left alone.
        policy=_storage_policy(min_free_bytes=1024, min_keep_days=1),
        dry_run=False,
        today=TODAY,
        disk_usage_fn=FakeDiskUsage(base_free=0),
    )

    assert [(day.date, day.session_clips, day.alert_clips) for day in summary.days] == [
        ("2026-10-01", 2, 0),
        ("2026-10-02", 0, 1),
    ]
    assert all(not path.exists() for day in summary.days for path in day.paths)
    assert (both_session / "evidence" / "a.webm").exists()
    assert (both_alert / "clip.mp4").exists()


def test_uppercase_and_mixed_case_video_extensions_are_deleted(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    session_dir = _make_session(
        data_dir,
        "2026-10-01",
        videos={
            "evidence/CLIP.MP4": 256,
            "evidence/CLIP.WEBM": 256,
            "evidence/clip.Mp4": 256,
            "evidence/clip.WeBm": 256,
        },
        extra={"evidence/keep.JPG": b"fakejpg", "evidence/keep.JSON": b"{}"},
    )
    _protected_day(data_dir)

    summary = apply_storage_overwrite(
        data_dir=data_dir,
        policy=_storage_policy(min_free_bytes=1024, min_keep_days=1),
        dry_run=False,
        today=TODAY,
        disk_usage_fn=FakeDiskUsage(base_free=0),
    )

    assert summary.days[0].session_clips == 4
    assert summary.days[0].bytes_freed == 1024
    for name in ("CLIP.MP4", "CLIP.WEBM", "clip.Mp4", "clip.WeBm"):
        assert not (session_dir / "evidence" / name).exists(), name
    assert (session_dir / "evidence" / "keep.JPG").exists()
    assert (session_dir / "evidence" / "keep.JSON").exists()


def test_non_date_folders_and_files_ignored(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    ignored_videos = [
        _write(data_dir / "sessions" / "not-a-date" / "session_001" / "evidence" / "clip.mp4", 128),
        _write(data_dir / "sessions" / "2026-13-40" / "session_001" / "clip.mp4", 128),
        _write(data_dir / "sessions" / "archive" / "clip.webm", 128),
        _write(data_dir / "sessions" / "session_001" / "2020-01-01" / "clip.mp4", 128),
        _write(data_dir / "alerts" / "2026-02-31" / "alert_001" / "clip.mp4", 128),
        _write(data_dir / "alerts" / "misc" / "clip.mp4", 128),
    ]
    # A regular file whose name happens to be a date is not a date directory.
    date_named_file = _write(data_dir / "sessions" / "2026-09-01", b"not a directory")
    ignored_videos.append(date_named_file)
    candidate = _make_session(data_dir, "2026-10-01", videos={"evidence/clip.webm": 512}) / "evidence" / "clip.webm"
    _protected_day(data_dir)

    summary = apply_storage_overwrite(
        data_dir=data_dir,
        policy=_storage_policy(min_free_bytes=GIB, min_keep_days=1),
        dry_run=False,
        today=TODAY,
        disk_usage_fn=FakeDiskUsage(base_free=0),
    )

    assert summary.exhausted is True
    assert [day.date for day in summary.days] == ["2026-10-01"]
    assert not candidate.exists()
    for path in ignored_videos:
        assert path.exists(), path
    assert "not-a-date" not in summary.protected_days
    assert all(day.date[:4].isdigit() and len(day.date) == 10 for day in summary.days)


def test_symlinked_video_and_directory_outside_data_dir_are_not_deleted(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    outside_file = _write(tmp_path / "outside" / "target.mp4", b"outside-video")
    outside_dir = tmp_path / "outside_dir"
    outside_nested = _write(outside_dir / "nested" / "target.webm", b"nested-outside")

    session_dir = _make_session(data_dir, "2026-10-01", videos={"evidence/real.webm": 1024})
    evidence_dir = session_dir / "evidence"
    (evidence_dir / "linked.mp4").symlink_to(outside_file)
    (evidence_dir / "linked_dir").symlink_to(outside_dir, target_is_directory=True)
    _protected_day(data_dir)

    summary = apply_storage_overwrite(
        data_dir=data_dir,
        policy=_storage_policy(min_free_bytes=1024, min_keep_days=1),
        dry_run=False,
        today=TODAY,
        disk_usage_fn=FakeDiskUsage(base_free=0),
    )

    assert summary.days[0].session_clips == 1
    assert summary.days[0].bytes_freed == 1024
    assert not (evidence_dir / "real.webm").exists()
    assert outside_file.read_bytes() == b"outside-video"
    assert outside_nested.read_bytes() == b"nested-outside"
    assert (evidence_dir / "linked.mp4").is_symlink()
    assert (evidence_dir / "linked_dir").is_symlink()
    assert (evidence_dir / "linked.mp4") not in summary.days[0].paths


def test_dry_run_deletes_nothing_and_reports_projected_free_space(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    first = _make_session(data_dir, "2026-10-01", videos={"evidence/clip.webm": 1024})
    second_alert = _make_alert(data_dir, "2026-10-02", videos={"clip.mp4": 1024})
    _protected_day(data_dir)
    fake = FakeDiskUsage(base_free=100)

    summary = apply_storage_overwrite(
        data_dir=data_dir,
        policy=_storage_policy(min_free_bytes=2048, min_keep_days=1),
        dry_run=True,
        today=TODAY,
        disk_usage_fn=fake,
    )

    assert summary.dry_run is True
    assert summary.triggered is True
    assert summary.exhausted is False
    assert [day.date for day in summary.days] == ["2026-10-01", "2026-10-02"]
    projected = sum(day.bytes_freed for day in summary.days)
    assert projected == 2048
    assert summary.free_bytes_before == 100
    assert summary.free_bytes_after == summary.free_bytes_before + projected
    # Nothing was unlinked, so the on-disk fake still reports the base value.
    assert fake(data_dir).free == 100
    assert (first / "evidence" / "clip.webm").exists()
    assert (second_alert / "clip.mp4").exists()
    for day in summary.days:
        assert day.paths == sorted(day.paths)
        assert all(path.exists() for path in day.paths)


def test_disabled_storage_policy_does_nothing(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    video = _make_session(data_dir, "2026-10-01", videos={"evidence/clip.webm": 512}) / "evidence" / "clip.webm"
    fake = FakeDiskUsage(base_free=0)

    summary = apply_storage_overwrite(
        data_dir=data_dir,
        policy=_storage_policy(enabled=False),
        dry_run=False,
        today=TODAY,
        disk_usage_fn=fake,
    )

    assert summary.enabled is False
    assert summary.triggered is False
    assert summary.exhausted is False
    assert summary.days == []
    assert summary.free_bytes_before == summary.free_bytes_after == 0
    assert fake.calls == 1
    assert video.exists()


def test_missing_sessions_and_alerts_roots_exhausts_without_error(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()

    summary = apply_storage_overwrite(
        data_dir=data_dir,
        policy=_storage_policy(min_free_bytes=1024, min_keep_days=1),
        dry_run=False,
        today=TODAY,
        disk_usage_fn=FakeDiskUsage(base_free=0),
    )

    assert summary.triggered is True
    assert summary.exhausted is True
    assert summary.days == []
    assert summary.protected_days == []
    assert summary.free_bytes_after == 0


# ---------------------------------------------------------------------------
# Config validation (plan section 8)
# ---------------------------------------------------------------------------

_DEFAULT_RETENTION_LINES: Tuple[str, ...] = (
    "  transcoded_cache_days: 7",
    "  annotated_video_days: 14",
    "  evidence_clip_days: 0",
    "  uploader_done_days: 14",
    "  uploader_dead_days: 14",
)
_DEFAULT_STORAGE_LINES: Tuple[str, ...] = (
    "  enabled: true",
    "  min_free_gb: 3",
    "  min_keep_days: 2",
)


def _storage_lines(
    *,
    enabled: str = "true",
    min_free_gb: str = "3",
    min_keep_days: str = "2",
    extra: Sequence[str] = (),
    omit: Sequence[str] = (),
) -> Tuple[str, ...]:
    pairs = (
        ("enabled", enabled),
        ("min_free_gb", min_free_gb),
        ("min_keep_days", min_keep_days),
    )
    lines = [f"  {key}: {value}" for key, value in pairs if key not in omit]
    lines.extend(extra)
    return tuple(lines)


def _write_config(
    path: Path,
    *,
    retention_lines: Sequence[str] = _DEFAULT_RETENTION_LINES,
    storage_lines: Optional[Sequence[str]] = _DEFAULT_STORAGE_LINES,
    data_dir: Optional[Path] = None,
) -> Path:
    lines: List[str] = []
    if data_dir is not None:
        lines.append(f"data_dir: {data_dir}")
    lines.append("retention:")
    lines.extend(retention_lines)
    if storage_lines is not None:
        lines.append("storage:")
        lines.extend(storage_lines)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_load_config_returns_data_dir_retention_and_storage_policies(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    config_path = _write_config(
        tmp_path / "retention.yaml",
        storage_lines=_storage_lines(enabled="true", min_free_gb="1.5", min_keep_days="2.0"),
        data_dir=data_dir,
    )

    loaded_data_dir, retention, storage = load_config(config_path)

    assert loaded_data_dir == data_dir
    assert retention.transcoded_cache_days == 7.0
    assert retention.evidence_clip_days == 0.0
    assert storage.enabled is True
    assert storage.min_free_gb == 1.5
    assert storage.min_keep_days == 2
    assert type(storage.min_keep_days) is int


def test_load_config_without_data_dir_returns_none(tmp_path: Path) -> None:
    config_path = _write_config(tmp_path / "retention.yaml")
    loaded_data_dir, _retention, storage = load_config(config_path)
    assert loaded_data_dir is None
    assert storage.enabled is True


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("1", 1), ("2", 2), ("2.0", 2), ("3.0", 3)],
)
def test_load_config_accepts_integral_min_keep_days(tmp_path: Path, raw: str, expected: int) -> None:
    config_path = _write_config(
        tmp_path / "retention.yaml",
        storage_lines=_storage_lines(min_keep_days=raw),
    )
    _data_dir, _retention, storage = load_config(config_path)
    assert storage.min_keep_days == expected
    assert type(storage.min_keep_days) is int


def test_load_config_accepts_all_zero_retention_days(tmp_path: Path) -> None:
    zero_lines = tuple(f"  {key}: 0" for key in (
        "transcoded_cache_days",
        "annotated_video_days",
        "evidence_clip_days",
        "uploader_done_days",
        "uploader_dead_days",
    ))
    config_path = _write_config(tmp_path / "retention.yaml", retention_lines=zero_lines)
    _data_dir, retention, _storage = load_config(config_path)
    assert retention.transcoded_cache_days == 0.0
    assert retention.annotated_video_days == 0.0
    assert retention.evidence_clip_days == 0.0
    assert retention.uploader_done_days == 0.0
    assert retention.uploader_dead_days == 0.0


_REJECTED_STORAGE_CASES: List[Tuple[Optional[Tuple[str, ...]], str, str]] = [
    (None, "storage", "missing-storage-section"),
    ((), "storage", "empty-storage-section"),
    (_storage_lines(omit=("enabled",)), "enabled", "missing-enabled"),
    (_storage_lines(omit=("min_free_gb",)), "min_free_gb", "missing-min_free_gb"),
    (_storage_lines(omit=("min_keep_days",)), "min_keep_days", "missing-min_keep_days"),
    (_storage_lines(extra=("  bogus_key: 1",)), "bogus_key", "unknown-storage-key"),
    (_storage_lines(enabled="yes"), "enabled", "enabled-yes"),
    (_storage_lines(enabled="on"), "enabled", "enabled-on"),
    (_storage_lines(enabled="True"), "enabled", "enabled-True"),
    (_storage_lines(enabled="TRUE"), "enabled", "enabled-TRUE"),
    (_storage_lines(enabled="1"), "enabled", "enabled-1"),
    (_storage_lines(enabled="0"), "enabled", "enabled-0"),
    (_storage_lines(min_free_gb="0"), "min_free_gb", "min_free_gb-zero"),
    (_storage_lines(min_free_gb="-1"), "min_free_gb", "min_free_gb-negative"),
    (_storage_lines(min_free_gb="abc"), "min_free_gb", "min_free_gb-non-numeric"),
    (_storage_lines(min_keep_days="0"), "min_keep_days", "min_keep_days-zero"),
    (_storage_lines(min_keep_days="-1"), "min_keep_days", "min_keep_days-negative"),
    (_storage_lines(min_keep_days="1.5"), "min_keep_days", "min_keep_days-fractional"),
    (_storage_lines(min_keep_days="2.5"), "min_keep_days", "min_keep_days-fractional-2.5"),
    (_storage_lines(min_keep_days="abc"), "min_keep_days", "min_keep_days-non-numeric"),
]


@pytest.mark.parametrize(
    ("storage_lines", "match"),
    [case[:2] for case in _REJECTED_STORAGE_CASES],
    ids=[case[2] for case in _REJECTED_STORAGE_CASES],
)
def test_load_config_rejects_invalid_storage(
    tmp_path: Path,
    storage_lines: Optional[Tuple[str, ...]],
    match: str,
) -> None:
    config_path = _write_config(tmp_path / "retention.yaml", storage_lines=storage_lines)
    with pytest.raises(ValueError, match=match):
        load_config(config_path)


def test_load_config_rejects_scalar_storage_section(tmp_path: Path) -> None:
    config_path = tmp_path / "retention.yaml"
    config_path.write_text(
        "retention:\n" + "\n".join(_DEFAULT_RETENTION_LINES) + "\nstorage: 3\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="storage"):
        load_config(config_path)


def _retention_with(key: str, value: str) -> Tuple[str, ...]:
    lines = []
    for line in _DEFAULT_RETENTION_LINES:
        if line.strip().startswith(f"{key}:"):
            lines.append(f"  {key}: {value}")
        else:
            lines.append(line)
    return tuple(lines)


_REJECTED_RETENTION_CASES: List[Tuple[Tuple[str, ...], str, str]] = [
    (_DEFAULT_RETENTION_LINES + ("  bogus_days: 3",), "bogus_days", "unknown-retention-key"),
    (
        tuple(line for line in _DEFAULT_RETENTION_LINES if "uploader_dead_days" not in line),
        "uploader_dead_days",
        "missing-retention-key",
    ),
    (_retention_with("transcoded_cache_days", "-1"), "transcoded_cache_days", "negative-retention-days"),
    (_retention_with("annotated_video_days", "abc"), "annotated_video_days", "non-numeric-retention-days"),
    (_retention_with("evidence_clip_days", "-0.5"), "evidence_clip_days", "negative-fractional-retention-days"),
]


@pytest.mark.parametrize(
    ("retention_lines", "match"),
    [case[:2] for case in _REJECTED_RETENTION_CASES],
    ids=[case[2] for case in _REJECTED_RETENTION_CASES],
)
def test_load_config_rejects_invalid_retention(
    tmp_path: Path,
    retention_lines: Tuple[str, ...],
    match: str,
) -> None:
    config_path = _write_config(tmp_path / "retention.yaml", retention_lines=retention_lines)
    with pytest.raises(ValueError, match=match):
        load_config(config_path)


# ---------------------------------------------------------------------------
# CLI / main()
# ---------------------------------------------------------------------------

_ZERO_RETENTION_LINES: Tuple[str, ...] = (
    "  transcoded_cache_days: 0",
    "  annotated_video_days: 0",
    "  evidence_clip_days: 0",
    "  uploader_done_days: 0",
    "  uploader_dead_days: 0",
)


def _main_config(tmp_path: Path, data_dir: Path, *, storage_lines: Sequence[str]) -> Path:
    return _write_config(
        tmp_path / "retention.yaml",
        retention_lines=_ZERO_RETENTION_LINES,
        storage_lines=storage_lines,
        data_dir=data_dir,
    )


def test_main_dry_run_reports_storage_and_writes_no_last_run(tmp_path: Path, capsys) -> None:
    data_dir = tmp_path / "data"
    _make_session(data_dir, "2026-10-01", videos={"evidence/clip.webm": 512})
    config_path = _main_config(
        tmp_path,
        data_dir,
        # Disabled storage keeps this independent of the real disk size.
        storage_lines=_storage_lines(enabled="false"),
    )

    assert main(["--config", str(config_path)]) == 0
    payload = json.loads(capsys.readouterr().out)

    assert payload["storage_policy"]["enabled"] is False
    assert payload["storage"]["enabled"] is False
    assert payload["storage"]["triggered"] is False
    assert payload["storage"]["dry_run"] is True
    assert not (data_dir / "_retention" / "last_run.json").exists()


def test_main_apply_writes_last_run_json_only_with_apply(tmp_path: Path, capsys) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True)
    config_path = _main_config(
        tmp_path,
        data_dir,
        storage_lines=_storage_lines(enabled="false"),
    )

    assert main(["--config", str(config_path), "--apply"]) == 0
    payload = json.loads(capsys.readouterr().out)

    last_run_path = data_dir / "_retention" / "last_run.json"
    assert last_run_path.exists()
    last_run = json.loads(last_run_path.read_text(encoding="utf-8"))
    assert last_run["config"] == payload["config"]
    assert last_run["data_dir"] == payload["data_dir"]
    assert last_run["storage_policy"] == payload["storage_policy"]
    assert last_run["storage"] == payload["storage"]
    assert last_run["policy"] == payload["policy"]
    assert last_run["summary"] == payload["summary"]
    assert last_run["actions"] == payload["actions"]
    # Atomic write leaves no temp file behind.
    assert sorted(p.name for p in (data_dir / "_retention").iterdir()) == ["last_run.json"]


def _exhausted_main_fixture(tmp_path: Path) -> Tuple[Path, Path, List[Path]]:
    data_dir = tmp_path / "data"
    candidate_record = _make_session(
        data_dir,
        "2020-01-01",
        videos={"evidence/clip.webm": 512},
    ) / "checklist.json"
    _make_alert(data_dir, "2020-01-01", videos={"clip.mp4": 512})
    protected_videos = [
        _make_session(data_dir, "2020-01-02", videos={"evidence/clip.webm": 512}) / "evidence" / "clip.webm",
        _make_session(data_dir, "2020-01-03", videos={"evidence/clip.webm": 512}) / "evidence" / "clip.webm",
    ]
    config_path = _main_config(
        tmp_path,
        data_dir,
        # 1,000,000 GiB of required free space is unreachable on any real disk,
        # which makes exhaustion deterministic without injecting a fake disk
        # into main() (the contract fixes main(argv) -> int).
        storage_lines=_storage_lines(enabled="true", min_free_gb="1000000", min_keep_days="2"),
    )
    return config_path, candidate_record, protected_videos


def test_main_returns_3_when_storage_exhausted(tmp_path: Path, capsys) -> None:
    config_path, candidate_record, protected_videos = _exhausted_main_fixture(tmp_path)  # type: ignore[misc]
    data_dir = tmp_path / "data"

    exit_code = main(["--config", str(config_path), "--apply"])
    captured = capsys.readouterr()
    payload = json.loads(captured.out)

    assert exit_code == 3
    assert payload["storage"]["exhausted"] is True
    assert payload["storage"]["triggered"] is True
    assert payload["storage"]["enabled"] is True
    assert payload["storage"]["dry_run"] is False
    assert [day["date"] for day in payload["storage"]["days"]] == ["2020-01-01"]
    day_payload = payload["storage"]["days"][0]
    assert day_payload["session_clips"] == 1
    assert day_payload["alert_clips"] == 1
    assert day_payload["bytes_freed"] == 1024
    assert all(isinstance(path, str) for path in day_payload["paths"])
    assert not (data_dir / "sessions" / "2020-01-01" / "session_001" / "evidence" / "clip.webm").exists()
    assert not (data_dir / "alerts" / "2020-01-01" / "alert_001" / "clip.mp4").exists()
    assert candidate_record.exists()
    for video in protected_videos:
        assert video.exists()
    stderr_lines = captured.err.splitlines()
    assert any(line.startswith("overwrite 2020-01-01:") for line in stderr_lines)
    assert any(line.startswith("CRITICAL") for line in stderr_lines)
    assert (data_dir / "_retention" / "last_run.json").exists()


def test_main_dry_run_exhausted_reports_plan_and_deletes_nothing(tmp_path: Path, capsys) -> None:
    config_path, _candidate_record, protected_videos = _exhausted_main_fixture(tmp_path)  # type: ignore[misc]
    data_dir = tmp_path / "data"

    exit_code = main(["--config", str(config_path)])
    captured = capsys.readouterr()
    payload = json.loads(captured.out)

    assert exit_code == 3
    assert payload["storage"]["exhausted"] is True
    assert payload["storage"]["dry_run"] is True
    projected = sum(day["bytes_freed"] for day in payload["storage"]["days"])
    assert projected == 1024
    assert payload["storage"]["free_bytes_after"] == payload["storage"]["free_bytes_before"] + projected
    assert (data_dir / "sessions" / "2020-01-01" / "session_001" / "evidence" / "clip.webm").exists()
    assert (data_dir / "alerts" / "2020-01-01" / "alert_001" / "clip.mp4").exists()
    for video in protected_videos:
        assert video.exists()
    assert any(line.startswith("CRITICAL") for line in captured.err.splitlines())
    assert not (data_dir / "_retention" / "last_run.json").exists()


# ---------------------------------------------------------------------------
# Web check: records survive video removal (plan section 4, "Web check")
# ---------------------------------------------------------------------------


def test_web_session_and_alert_detail_still_return_records_after_video_removal(tmp_path: Path) -> None:
    from Action_Detection_SOP.web_mvp.app import create_app
    from Action_Detection_SOP.web_mvp.settings import WebMvpSettings

    def auth_headers() -> Dict[str, str]:
        token = base64.b64encode(b"admin:secret").decode("ascii")
        return {"Authorization": f"Basic {token}"}

    ui_dir = tmp_path / "ui"
    ui_dir.mkdir(parents=True, exist_ok=True)
    (ui_dir / "index.html").write_text("<html><body>ok</body></html>", encoding="utf-8")
    data_dir = tmp_path / "data"
    settings = WebMvpSettings(
        data_dir=data_dir,
        db_path=tmp_path / "reviews.sqlite3",
        ui_dir=ui_dir,
        admin_username="admin",
        admin_password="secret",
    )
    client = _build_web_client(create_app(settings))

    def put_session(session_uid: str, start_date: str) -> None:
        payload = {
            "session_uid": session_uid,
            "session_id": "s001",
            "start_date": start_date,
            "sop_profile": "roll_sop_v1",
            "cleaned": "DONE",
            "labeled": "DONE",
            "overall_status": "SESUAI SOP",
        }
        res = client.put(f"/api/sessions/{session_uid}", headers=auth_headers(), json=payload)
        assert res.status_code == 200, res.text

    def post_session_artifact(session_uid: str, rel_path: str, body: bytes) -> None:
        res = client.post(
            f"/api/sessions/{session_uid}/artifacts",
            headers=auth_headers(),
            params={"rel_path": rel_path},
            content=body,
        )
        assert res.status_code == 200, res.text

    def put_alert(alert_uid: str, start_date: str) -> None:
        payload = {
            "alert_uid": alert_uid,
            "alert_type": "NO_HELMET",
            "safety_profile": "helmet_alert_v1",
            "status": "PENDING",
            "machine_status": "NO_HELMET",
            "start_date": start_date,
            "end_date": start_date,
            "start_time_s": 1.0,
            "end_time_s": 5.0,
            "source": "camera-1",
            "camera_id": "cam_1",
            "safety_area_id": "helmet_area_main",
            "person_count": 1,
            "thumbnail": "thumbnail.jpg",
        }
        res = client.put(f"/api/alerts/{alert_uid}", headers=auth_headers(), json=payload)
        assert res.status_code == 200, res.text

    def post_alert_artifact(alert_uid: str, rel_path: str, body: bytes) -> None:
        res = client.post(
            f"/api/alerts/{alert_uid}/artifacts",
            headers=auth_headers(),
            params={"rel_path": rel_path},
            content=body,
        )
        assert res.status_code == 200, res.text

    single_video_evidence = {
        "video": {
            "file": "evidence/video.webm",
            "duration_s": 5.0,
            "fps": 10.0,
            "frame_count": 50,
            "events": [
                {
                    "name": "cleaned",
                    "playback_time_s": 1.0,
                    "source_time_s": 1.0,
                }
            ],
        }
    }

    # Old session + alert on 2026-10-01, plus a newer protected session whose
    # video must survive (newest date, min_keep_days=1).
    put_session("uid_old_web", "2026-10-01")
    post_session_artifact("uid_old_web", "thumbnail.jpg", b"fakejpg")
    post_session_artifact("uid_old_web", "run_config.json", b'{"cfg":1}')
    post_session_artifact(
        "uid_old_web",
        "evidence.json",
        json.dumps(single_video_evidence).encode("utf-8"),
    )
    post_session_artifact("uid_old_web", "evidence/video.webm", b"v" * 512)
    post_session_artifact("uid_old_web", "annotated.mp4", b"a" * 256)

    put_alert("alert_old_web", "2026-10-01")
    post_alert_artifact("alert_old_web", "thumbnail.jpg", b"fakejpg")
    post_alert_artifact("alert_old_web", "clip.mp4", b"c" * 256)

    put_session("uid_new_web", "2026-12-08")
    post_session_artifact("uid_new_web", "thumbnail.jpg", b"fakejpg")
    post_session_artifact(
        "uid_new_web",
        "evidence.json",
        json.dumps(single_video_evidence).encode("utf-8"),
    )
    post_session_artifact("uid_new_web", "evidence/video.webm", b"v" * 512)

    # Pre-condition: before removal the videos really are advertised.
    before_session = client.get("/api/sessions/uid_old_web", headers=auth_headers())
    assert before_session.status_code == 200
    assert before_session.json()["combined_video"] is not None
    before_artifacts = {item["name"] for item in before_session.json()["artifacts"]}
    assert "evidence/video.webm" in before_artifacts
    assert "annotated.mp4" in before_artifacts

    before_alert = client.get("/api/alerts/alert_old_web", headers=auth_headers())
    assert before_alert.status_code == 200
    assert "clip.mp4" in {item["name"] for item in before_alert.json()["artifacts"]}

    old_video_bytes = 0
    for root in (data_dir / "sessions" / "2026-10-01", data_dir / "alerts" / "2026-10-01"):
        for path in root.rglob("*"):
            if path.is_file() and path.suffix.lower() in _VIDEO_SUFFIXES:
                old_video_bytes += int(path.stat().st_size)
    assert old_video_bytes == 512 + 256 + 256

    summary = apply_storage_overwrite(
        data_dir=data_dir,
        policy=_storage_policy(min_free_bytes=old_video_bytes, min_keep_days=1),
        dry_run=False,
        today=TODAY,
        disk_usage_fn=FakeDiskUsage(base_free=0),
    )
    assert [day.date for day in summary.days] == ["2026-10-01"]
    assert summary.exhausted is False
    assert not (data_dir / "sessions" / "2026-10-01" / "uid_old_web" / "evidence" / "video.webm").exists()
    assert not (data_dir / "sessions" / "2026-10-01" / "uid_old_web" / "annotated.mp4").exists()
    assert not (data_dir / "alerts" / "2026-10-01" / "alert_old_web" / "clip.mp4").exists()
    assert (data_dir / "sessions" / "2026-12-08" / "uid_new_web" / "evidence" / "video.webm").exists()

    session_res = client.get("/api/sessions/uid_old_web", headers=auth_headers())
    assert session_res.status_code == 200
    session_payload = session_res.json()
    assert session_payload["session_uid"] == "uid_old_web"
    assert session_payload["checklist"]["session_uid"] == "uid_old_web"
    assert session_payload["has_thumbnail"] is True
    assert session_payload["combined_video"] is None
    assert session_payload["clips"] == []
    session_artifact_names = {item["name"] for item in session_payload["artifacts"]}
    assert "checklist.json" in session_artifact_names
    assert "thumbnail.jpg" in session_artifact_names
    assert all(
        not name.lower().endswith((".mp4", ".webm")) for name in session_artifact_names
    ), session_artifact_names

    rows_res = client.get(
        "/api/sessions",
        headers=auth_headers(),
        params={"page": 1, "page_size": 25},
    )
    assert rows_res.status_code == 200
    old_row = next(
        row for row in rows_res.json()["sessions"] if row["session_uid"] == "uid_old_web"
    )
    assert old_row["clip_count"] == 0

    alert_res = client.get("/api/alerts/alert_old_web", headers=auth_headers())
    assert alert_res.status_code == 200
    alert_payload = alert_res.json()
    assert alert_payload["alert_uid"] == "alert_old_web"
    assert alert_payload["alert"]["alert_uid"] == "alert_old_web"
    assert alert_payload["has_thumbnail"] is True
    assert {item["name"] for item in alert_payload["artifacts"]} == {
        "alert.json",
        "thumbnail.jpg",
    }


# ---------------------------------------------------------------------------
# Web check: legacy evidence.json "clips" format (pre-2026-10-12 sessions)
# ---------------------------------------------------------------------------


def _web_auth_headers() -> Dict[str, str]:
    token = base64.b64encode(b"admin:secret").decode("ascii")
    return {"Authorization": f"Basic {token}"}


def _build_legacy_web_client(tmp_path: Path) -> Tuple[Any, Path]:
    from Action_Detection_SOP.web_mvp.app import create_app
    from Action_Detection_SOP.web_mvp.settings import WebMvpSettings

    ui_dir = tmp_path / "ui"
    ui_dir.mkdir(parents=True, exist_ok=True)
    (ui_dir / "index.html").write_text("<html><body>ok</body></html>", encoding="utf-8")
    data_dir = tmp_path / "data"
    settings = WebMvpSettings(
        data_dir=data_dir,
        db_path=tmp_path / "reviews.sqlite3",
        ui_dir=ui_dir,
        admin_username="admin",
        admin_password="secret",
    )
    return _build_web_client(create_app(settings)), data_dir


def _put_web_session(client: Any, session_uid: str, start_date: str) -> None:
    payload = {
        "session_uid": session_uid,
        "session_id": "s001",
        "start_date": start_date,
        "sop_profile": "roll_sop_v1",
        "cleaned": "DONE",
        "labeled": "DONE",
        "overall_status": "SESUAI SOP",
    }
    res = client.put(f"/api/sessions/{session_uid}", headers=_web_auth_headers(), json=payload)
    assert res.status_code == 200, res.text


def _post_web_session_artifact(client: Any, session_uid: str, rel_path: str, body: bytes) -> None:
    res = client.post(
        f"/api/sessions/{session_uid}/artifacts",
        headers=_web_auth_headers(),
        params={"rel_path": rel_path},
        content=body,
    )
    assert res.status_code == 200, res.text


def _make_legacy_clips_session(client: Any, session_uid: str, start_date: str) -> None:
    _put_web_session(client, session_uid, start_date)
    _post_web_session_artifact(client, session_uid, "thumbnail.jpg", b"fakejpg")
    _post_web_session_artifact(client, session_uid, "run_config.json", b'{"cfg":1}')
    _post_web_session_artifact(
        client,
        session_uid,
        "evidence.json",
        json.dumps(
            {
                "clips": [
                    {"file": "evidence/c01.mp4"},
                    {"file": "evidence/c02.webm"},
                ]
            }
        ).encode("utf-8"),
    )
    _post_web_session_artifact(client, session_uid, "evidence/c01.mp4", b"c" * 512)
    _post_web_session_artifact(client, session_uid, "evidence/c02.webm", b"c" * 512)


def _session_list_row(client: Any, session_uid: str) -> Dict[str, Any]:
    res = client.get(
        "/api/sessions",
        headers=_web_auth_headers(),
        params={"page": 1, "page_size": 25},
    )
    assert res.status_code == 200, res.text
    return next(row for row in res.json()["sessions"] if row["session_uid"] == session_uid)


def test_web_legacy_clips_session_after_storage_overwrite_has_no_clips(tmp_path: Path) -> None:
    client, data_dir = _build_legacy_web_client(tmp_path)
    _make_legacy_clips_session(client, "uid_legacy_old", "2026-10-01")

    # Newer protected session so min_keep_days=1 shields only that date.
    _put_web_session(client, "uid_legacy_new", "2026-12-08")
    _post_web_session_artifact(client, "uid_legacy_new", "thumbnail.jpg", b"fakejpg")
    _post_web_session_artifact(client, "uid_legacy_new", "evidence/clip.mp4", b"c" * 512)

    before = client.get("/api/sessions/uid_legacy_old", headers=_web_auth_headers())
    assert before.status_code == 200
    assert [clip["file"] for clip in before.json()["clips"]] == [
        "evidence/c01.mp4",
        "evidence/c02.webm",
    ]
    before_row = _session_list_row(client, "uid_legacy_old")
    assert before_row["clip_count"] == 2
    assert before_row["first_clip_url"] == "/media/uid_legacy_old/evidence/c01.mp4"

    summary = apply_storage_overwrite(
        data_dir=data_dir,
        policy=_storage_policy(min_free_bytes=1024, min_keep_days=1),
        dry_run=False,
        today=TODAY,
        disk_usage_fn=FakeDiskUsage(base_free=0),
    )
    assert [day.date for day in summary.days] == ["2026-10-01"]
    assert summary.exhausted is False
    assert not (data_dir / "sessions" / "2026-10-01" / "uid_legacy_old" / "evidence" / "c01.mp4").exists()
    assert not (data_dir / "sessions" / "2026-10-01" / "uid_legacy_old" / "evidence" / "c02.webm").exists()
    assert (data_dir / "sessions" / "2026-12-08" / "uid_legacy_new" / "evidence" / "clip.mp4").exists()

    detail = client.get("/api/sessions/uid_legacy_old", headers=_web_auth_headers())
    assert detail.status_code == 200
    payload = detail.json()
    assert payload["session_uid"] == "uid_legacy_old"
    assert payload["clips"] == []
    artifact_names = {item["name"] for item in payload["artifacts"]}
    assert "checklist.json" in artifact_names
    assert "thumbnail.jpg" in artifact_names
    assert all(not name.lower().endswith((".mp4", ".webm")) for name in artifact_names), artifact_names

    row = _session_list_row(client, "uid_legacy_old")
    assert row["clip_count"] == 0
    assert row["first_clip_url"] is None


def test_web_legacy_clips_lists_only_the_clip_whose_file_remains(tmp_path: Path) -> None:
    client, data_dir = _build_legacy_web_client(tmp_path)
    _make_legacy_clips_session(client, "uid_legacy_partial", "2026-10-01")

    before_row = _session_list_row(client, "uid_legacy_partial")
    assert before_row["clip_count"] == 2
    assert before_row["first_clip_url"] == "/media/uid_legacy_partial/evidence/c01.mp4"

    # The storage overwrite is day-granular (it removes every video of a day),
    # so a single missing legacy clip is simulated by removing one file.
    (data_dir / "sessions" / "2026-10-01" / "uid_legacy_partial" / "evidence" / "c01.mp4").unlink()

    detail = client.get("/api/sessions/uid_legacy_partial", headers=_web_auth_headers())
    assert detail.status_code == 200
    payload = detail.json()
    assert [clip["file"] for clip in payload["clips"]] == ["evidence/c02.webm"]
    assert payload["clips"][0]["url"] == "/media/uid_legacy_partial/evidence/c02.webm"
    assert payload["clips"][0]["playback_url"] == "/media-playback/uid_legacy_partial/evidence/c02.webm"
    artifact_names = {item["name"] for item in payload["artifacts"]}
    assert "evidence/c02.webm" in artifact_names
    assert "evidence/c01.mp4" not in artifact_names

    row = _session_list_row(client, "uid_legacy_partial")
    assert row["clip_count"] == 1
    assert row["first_clip_url"] == "/media/uid_legacy_partial/evidence/c02.webm"
