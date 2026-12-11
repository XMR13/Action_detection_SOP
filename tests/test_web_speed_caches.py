"""Caches added for dashboard speed keep the same answers as before."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

import Action_Detection_SOP.web_mvp.app as web_app
from Action_Detection_SOP.web_mvp.session_index import SessionIndex


def _write_session(root: Path, date: str, name: str, **checklist: object) -> Path:
    session_dir = root / "sessions" / date / name
    session_dir.mkdir(parents=True, exist_ok=True)
    payload = {"session_uid": name, "session_id": name, "sop_profile": "roll_sop_v1", **checklist}
    (session_dir / "checklist.json").write_text(json.dumps(payload), encoding="utf-8")
    return session_dir


def _bump(path: Path) -> None:
    st = path.stat()
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))


def test_rescan_reuses_unchanged_and_rereads_changed_sessions(tmp_path: Path) -> None:
    data = tmp_path / "data"
    _write_session(data, "2026-12-11", "a", overall_status="SESUAI SOP")
    changed_dir = _write_session(data, "2026-12-11", "b", overall_status="UNKNOWN")
    index = SessionIndex(data_dir=data)
    index.refresh()
    first_a, first_b = index.get("a"), index.get("b")

    (changed_dir / "checklist.json").write_text(
        json.dumps({"session_uid": "b", "session_id": "b", "overall_status": "TIDAK SESUAI SOP"}),
        encoding="utf-8",
    )
    _bump(changed_dir / "checklist.json")
    _write_session(data, "2026-12-11", "c")
    index.refresh()

    assert index.get("a") is first_a  # unchanged: not re-read
    assert index.get("b") is not first_b
    assert index.get("b").checklist["overall_status"] == "TIDAK SESUAI SOP"
    assert index.get("c") is not None


def test_rescan_rereads_when_evidence_appears_and_drops_removed_sessions(tmp_path: Path) -> None:
    data = tmp_path / "data"
    session_dir = _write_session(data, "2026-12-11", "a")
    gone_dir = _write_session(data, "2026-12-11", "gone")
    index = SessionIndex(data_dir=data)
    index.refresh()
    assert index.get("a").evidence == {}

    (session_dir / "evidence.json").write_text(json.dumps({"clips": []}), encoding="utf-8")
    (gone_dir / "checklist.json").unlink()
    index.refresh()

    assert index.get("a").evidence == {"clips": []}
    assert index.get("gone") is None


def test_nested_run_output_sessions_are_still_found(tmp_path: Path) -> None:
    data = tmp_path / "data"
    _write_session(data, "2026-12-11", "direct")
    nested = data / "copied_run" / "sessions" / "2026-12-10" / "session_007"
    nested.mkdir(parents=True)
    (nested / "checklist.json").write_text(json.dumps({"session_id": "007"}), encoding="utf-8")
    index = SessionIndex(data_dir=data)
    index.refresh()

    uids = {s.session_uid for s in index.list()}
    assert "direct" in uids
    assert "copied_run__2026-12-10__007" in uids


def test_shift_fields_cache_returns_independent_copies() -> None:
    first = web_app._shift_fields_from_isos(start_iso="2026-12-11T03:00:00+07:00", end_iso=None)
    assert (first["shift_id"], first["shift_date"]) == ("S3", "2026-12-10")
    first["shift_date"] = "changed"
    again = web_app._shift_fields_from_isos(start_iso="2026-12-11T03:00:00+07:00", end_iso=None)
    assert again["shift_date"] == "2026-12-10"
    assert web_app._shift_fields_from_isos(start_iso=["unhashable"], end_iso=None) == {}


def test_parse_date_ymd_is_unchanged() -> None:
    assert str(web_app._parse_date_ymd("2026-12-11")) == "2026-12-11"
    assert web_app._parse_date_ymd("2026-02-30") is None
    assert web_app._parse_date_ymd("11-12-2026") is None
    assert web_app._parse_date_ymd(None) is None  # type: ignore[arg-type]


def test_evidence_file_symlinked_outside_session_is_rejected(tmp_path: Path) -> None:
    data = tmp_path / "data"
    session_dir = _write_session(data, "2026-12-11", "a")
    outside = tmp_path / "outside.webm"
    outside.write_bytes(b"x" * 64)
    try:
        (session_dir / "evidence.webm").symlink_to(outside)
    except OSError:
        pytest.skip("symlinks not available")
    (session_dir / "evidence.json").write_text(json.dumps({"video": {
        "file": "evidence.webm", "duration_s": 4.0, "fps": 10.0, "frame_count": 40, "events": []}}),
        encoding="utf-8")
    (session_dir / "clip.mp4").symlink_to(outside)
    index = SessionIndex(data_dir=data)
    index.refresh()
    session = index.get("a")

    assert web_app._single_evidence_video(session) is None
    assert web_app._legacy_clip_file_exists(session, "clip.mp4") is False
    assert web_app._legacy_clip_file_exists(session, "../outside.webm") is False


def test_evidence_checks_are_remembered_only_inside_one_request(tmp_path: Path) -> None:
    data = tmp_path / "data"
    session_dir = _write_session(data, "2026-12-11", "a")
    (session_dir / "evidence.webm").write_bytes(b"x" * 64)
    (session_dir / "evidence.json").write_text(json.dumps({"video": {
        "file": "evidence.webm", "duration_s": 4.0, "fps": 10.0, "frame_count": 40, "events": []}}),
        encoding="utf-8")
    index = SessionIndex(data_dir=data)
    index.refresh()
    session = index.get("a")

    with web_app._evidence_check_scope():
        assert web_app._single_evidence_video(session) is not None
        (session_dir / "evidence.webm").unlink()
        # Same request: the first answer is reused.
        assert web_app._single_evidence_video(session) is not None
    # Next request: retention deleted the video and that is visible at once.
    assert web_app._single_evidence_video(session) is None
