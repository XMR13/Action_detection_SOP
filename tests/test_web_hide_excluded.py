"""Hide excluded (OUT_OF_SCOPE) sessions behind SOP_HIDE_EXCLUDED over HTTP."""
from __future__ import annotations

import csv
import io
import json
from collections.abc import Iterator
from pathlib import Path

import pytest

import Action_Detection_SOP.web_mvp.app as web_app_module

uvicorn = pytest.importorskip("uvicorn")
pytest.importorskip("fastapi")

from test_web_scope_http import (
    HttpRequest,
    _appearance,
    _get_sessions_xlsx,
    _json,
    _put_roll,
    _put_roll_at,
    _read_sop_workbook,
    _serve,
)


@pytest.fixture
def request_hide_off(tmp_path: Path) -> Iterator[HttpRequest]:
    with _serve(tmp_path, auto_scope_enabled=True) as request:
        yield request


@pytest.fixture
def request_hide_on(tmp_path: Path) -> Iterator[HttpRequest]:
    with _serve(tmp_path, auto_scope_enabled=True, hide_excluded_enabled=True) as request:
        yield request


def _populate(request: HttpRequest) -> None:
    # Sesuai SOP, auto-approved (no manual review).
    _put_roll_at(request, "sesuai", "2026-09-30T08:00:00+07:00",
                 cleaned="DONE", labeled="DONE", overall_status="SESUAI SOP")
    # Tidak Sesuai SOP, manual NOT_QUALIFIED.
    _put_roll_at(request, "tidak_sesuai", "2026-09-30T09:00:00+07:00",
                 cleaned="NOT_DONE", labeled="NOT_DONE", overall_status="TIDAK SESUAI SOP")
    assert request("PUT", "/api/sessions/tidak_sesuai/review", {
        "review_status": "NOT_QUALIFIED",
    })[0] == 200
    # Perlu ditinjau (pending, no review).
    _put_roll_at(request, "perlu_ditinjau", "2026-09-30T10:00:00+07:00")
    # Manual OUT_OF_SCOPE.
    _put_roll_at(request, "manual_excluded", "2026-09-30T11:00:00+07:00")
    assert request("PUT", "/api/sessions/manual_excluded/review", {
        "review_status": "OUT_OF_SCOPE", "scope_reason": "ALREADY_WRAPPED",
    })[0] == 200
    # Auto-excluded: white -> white appearance with auto_scope on.
    _put_roll_at(
        request, "auto_excluded", "2026-09-30T12:00:00+07:00",
        cleaned="DONE", labeled="DONE", overall_status="SESUAI SOP",
        appearance=_appearance("white", "white"),
    )
    detail = _json(request, "/api/sessions/auto_excluded")
    assert detail["operator_verdict"] == "OUT_OF_SCOPE"
    assert detail["auto_review_reason"] == "auto_scope_base_paper"


def _csv_uids(request: HttpRequest, path: str) -> list[str]:
    code, body = request("GET", path)
    assert code == 200, body.decode()
    return [row["session_uid"] for row in csv.DictReader(io.StringIO(body.decode()))]


def test_switch_off_unchanged(request_hide_off: HttpRequest) -> None:
    _populate(request_hide_off)
    listing = _json(request_hide_off, "/api/sessions")
    assert listing["total"] == 5
    assert {row["session_uid"] for row in listing["sessions"]} == {
        "sesuai", "tidak_sesuai", "perlu_ditinjau", "manual_excluded", "auto_excluded",
    }
    assert len(_csv_uids(request_hide_off, "/api/sessions/export.csv")) == 5
    stats = _json(request_hide_off, "/api/stats")
    assert stats["total_sessions"] == 5
    assert stats["out_of_scope"] == 2
    assert stats["auto_out_of_scope"] == 1
    assert stats["excluded_sessions"] == 2
    assert stats["hide_excluded"] is False
    assert stats["in_scope_sessions"] == 3
    # Switch off: every counter keeps today's values (excluded rolls counted).
    assert stats["reviewed"] == 4
    assert stats["human_reviewed"] == 2
    assert (
        stats["machine_sop_done"] + stats["machine_sop_not_done"] + stats["machine_sop_unknown"]
    ) == 5
    assert (
        stats["final_sop_done"] + stats["final_sop_not_done"] + stats["final_sop_unknown"]
    ) == 3
    assert stats["auto_out_of_scope"] == 1
    assert _json(request_hide_off, "/api/config")["hide_excluded_enabled"] is False


def test_switch_on_hides_excluded_from_list_csv_xlsx_and_stats(
    request_hide_on: HttpRequest,
) -> None:
    _populate(request_hide_on)
    listing = _json(request_hide_on, "/api/sessions")
    assert listing["total"] == 3
    assert {row["session_uid"] for row in listing["sessions"]} == {
        "sesuai", "tidak_sesuai", "perlu_ditinjau",
    }
    assert _json(request_hide_on, "/api/sessions?include_excluded=1")["total"] == 5
    # OUT_OF_SCOPE filters return 0 rows without include_excluded.
    assert _json(request_hide_on, "/api/sessions?operator_verdict=OUT_OF_SCOPE")["total"] == 0
    assert _json(request_hide_on, "/api/sessions?review_status=OUT_OF_SCOPE")["total"] == 0
    assert _json(
        request_hide_on, "/api/sessions?include_excluded=1&operator_verdict=OUT_OF_SCOPE"
    )["total"] == 2

    assert set(_csv_uids(request_hide_on, "/api/sessions/export.csv")) == {
        "sesuai", "tidak_sesuai", "perlu_ditinjau",
    }
    assert len(_csv_uids(request_hide_on, "/api/sessions/export.csv?include_excluded=1")) == 5

    # xlsx still builds, and excluded rows stay out even with include_excluded=1.
    for path in (
        "/api/sessions/export.xlsx?date_from=2026-09-01&date_to=2026-10-01",
        "/api/sessions/export.xlsx?date_from=2026-09-01&date_to=2026-10-01&include_excluded=1",
    ):
        body, _headers = _get_sessions_xlsx(request_hide_on, path)
        assert body[:2] == b"PK"
        _summary_cells, detail_by_session = _read_sop_workbook(body)
        assert set(detail_by_session) == {"sesuai", "tidak_sesuai", "perlu_ditinjau"}

    stats = _json(request_hide_on, "/api/stats")
    assert stats["total_sessions"] == 3
    assert stats["excluded_sessions"] == 2
    assert stats["out_of_scope"] == 2
    assert stats["auto_out_of_scope"] == 1
    assert stats["in_scope_sessions"] == 3
    assert stats["review_completion_pct"] == pytest.approx(200.0 / 3.0)
    assert stats["hide_excluded"] is True
    # Switch on: every count leaves excluded sessions out (except the OOS trio).
    assert stats["pending"] == 1
    assert stats["approved"] == 1
    assert stats["rejected"] == 1
    assert stats["reviewed"] == 2
    assert stats["human_reviewed"] == 1
    assert stats["auto_approved"] == 1
    assert (
        stats["machine_sop_done"] + stats["machine_sop_not_done"] + stats["machine_sop_unknown"]
    ) == 3
    assert (
        stats["final_sop_done"] + stats["final_sop_not_done"] + stats["final_sop_unknown"]
    ) == 3
    assert stats["out_of_scope"] == 2
    assert stats["auto_out_of_scope"] == 1
    assert _json(request_hide_on, "/api/config")["hide_excluded_enabled"] is True


def test_xlsx_include_excluded_ignored_and_not_counted_toward_limit(
    request_hide_on: HttpRequest, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _populate(request_hide_on)
    base = "/api/sessions/export.xlsx?date_from=2026-09-01&date_to=2026-10-01"
    # Same 3 sessions with and without include_excluded=1.
    for path in (base, base + "&include_excluded=1"):
        body, _headers = _get_sessions_xlsx(request_hide_on, path)
        _summary_cells, detail_by_session = _read_sop_workbook(body)
        assert set(detail_by_session) == {"sesuai", "tidak_sesuai", "perlu_ditinjau"}
    # Excluded rows must not count toward the workbook session limit:
    # with the limit lowered to 3, honouring include_excluded would 413 (5 rows).
    monkeypatch.setattr(web_app_module, "MAX_SOP_XLSX_SESSIONS", 3)
    code, body = request_hide_on("GET", base + "&include_excluded=1")
    assert code == 200, body.decode(errors="ignore")


def test_switch_on_empty_stats(request_hide_on: HttpRequest) -> None:
    stats = _json(request_hide_on, "/api/stats")
    assert stats["total_sessions"] == 0
    assert stats["excluded_sessions"] == 0
    assert stats["review_completion_pct"] == 0
    assert stats["hide_excluded"] is True
    assert _json(request_hide_on, "/api/sessions")["total"] == 0


def test_detail_excluded_fields(request_hide_on: HttpRequest) -> None:
    _populate(request_hide_on)
    manual = _json(request_hide_on, "/api/sessions/manual_excluded")
    assert manual["excluded"] is True
    assert manual["excluded_source"] == "MANUAL"
    assert manual["excluded_reason"] == "ALREADY_WRAPPED"

    auto = _json(request_hide_on, "/api/sessions/auto_excluded")
    assert auto["excluded"] is True
    assert auto["excluded_source"] == "AUTO"
    assert auto["excluded_reason"] == "auto_scope_base_paper"

    normal = _json(request_hide_on, "/api/sessions/sesuai")
    assert normal["excluded"] is False
    assert normal["excluded_source"] is None
    assert normal["excluded_reason"] is None


def test_detail_excluded_fields_present_with_switch_off(
    request_hide_off: HttpRequest,
) -> None:
    _populate(request_hide_off)
    manual = _json(request_hide_off, "/api/sessions/manual_excluded")
    assert (manual["excluded"], manual["excluded_source"], manual["excluded_reason"]) == (
        True, "MANUAL", "ALREADY_WRAPPED",
    )
    normal = _json(request_hide_off, "/api/sessions/perlu_ditinjau")
    assert (normal["excluded"], normal["excluded_source"], normal["excluded_reason"]) == (
        False, None, None,
    )


def test_put_review_out_of_scope_then_hidden(request_hide_on: HttpRequest) -> None:
    _populate(request_hide_on)
    _put_roll(request_hide_on, "to_exclude", "UNKNOWN", "UNKNOWN")
    assert "to_exclude" in {
        row["session_uid"] for row in _json(request_hide_on, "/api/sessions")["sessions"]
    }
    code, body = request_hide_on("PUT", "/api/sessions/to_exclude/review", {
        "review_status": "OUT_OF_SCOPE", "scope_reason": "PASSING_THROUGH",
    })
    assert code == 200, body.decode()
    uids = {row["session_uid"] for row in _json(request_hide_on, "/api/sessions")["sessions"]}
    assert "to_exclude" not in uids
    included = {
        row["session_uid"]
        for row in _json(request_hide_on, "/api/sessions?include_excluded=1")["sessions"]
    }
    assert "to_exclude" in included
    detail = _json(request_hide_on, "/api/sessions/to_exclude")
    assert (detail["excluded"], detail["excluded_source"], detail["excluded_reason"]) == (
        True, "MANUAL", "PASSING_THROUGH",
    )
    # Sanity: detail JSON round-trips (no non-serialisable values leaked).
    json.dumps(detail)
