from __future__ import annotations

from types import SimpleNamespace

import pytest

from Action_Detection_SOP.web_mvp.review_store import ReviewRecord
from Action_Detection_SOP.web_mvp.sop_status import (
    ReviewOverrideError,
    effective_review_for_session,
    evaluate_sop_status,
    normalize_session_checklist_payload,
    operator_verdict,
    validate_review_overrides,
    validate_roll_review_decision,
)


def _session(checklist: dict[str, object]) -> SimpleNamespace:
    return SimpleNamespace(checklist=checklist)


def _review(overrides: dict[str, object]) -> ReviewRecord:
    return ReviewRecord(
        session_uid="uid",
        review_status="PENDING",
        review_note="",
        overrides=overrides,
        created_at_utc="2026-06-10T00:00:00+00:00",
        updated_at_utc="2026-06-10T00:00:00+00:00",
    )


def test_operator_verdict_requires_matching_review_and_final_sop() -> None:
    assert operator_verdict(review_status="QUALIFIED", final_sop="DONE") == "DONE"
    assert operator_verdict(review_status="NOT_QUALIFIED", final_sop="NOT_DONE") == "NOT_DONE"
    assert operator_verdict(review_status="PENDING", final_sop="DONE") == "NEEDS_REVIEW"
    assert operator_verdict(review_status="QUALIFIED", final_sop="NOT_DONE") == "NEEDS_REVIEW"
    assert operator_verdict(review_status="NOT_QUALIFIED", final_sop="DONE") == "NEEDS_REVIEW"


def test_roll_review_decision_requires_matching_final_result() -> None:
    session = _session(
        {"sop_profile": "roll_sop_v1", "cleaned": "DONE", "labeled": "DONE", "overall_status": "SESUAI SOP"}
    )
    with pytest.raises(ReviewOverrideError, match="Tidak sesuai SOP"):
        validate_roll_review_decision(session=session, review_status="NOT_QUALIFIED", overrides={})
    validate_roll_review_decision(
        session=session,
        review_status="NOT_QUALIFIED",
        overrides={"overall_status": "TIDAK SESUAI SOP"},
    )


def test_out_of_scope_is_manual_and_preserves_machine_results() -> None:
    session = _session({"sop_profile": "roll_sop_v1", "cleaned": "UNKNOWN", "labeled": "NOT_DONE"})
    review = ReviewRecord("roll", "OUT_OF_SCOPE", "", {}, "created", "updated", "PASSING_THROUGH")
    validate_roll_review_decision(session=session, review_status="OUT_OF_SCOPE", overrides={},
                                  scope_reason="PASSING_THROUGH")
    status = evaluate_sop_status(session=session, review=review)
    assert status.machine_sop == status.final_sop == "NOT_DONE"
    assert operator_verdict(review_status=review.review_status, final_sop=status.final_sop) == "OUT_OF_SCOPE"
    effective = effective_review_for_session(session=session, review=review, auto_approve_done_enabled=True,
                                             auto_approve_min_duration_s=0, has_evidence=True)
    assert (effective.status, effective.source) == ("OUT_OF_SCOPE", "MANUAL")


@pytest.mark.parametrize("reason,note", [(None, ""), ("INVALID", ""), ("OTHER", "  ")])
def test_out_of_scope_requires_valid_reason_and_other_explanation(reason: str | None, note: str) -> None:
    session = _session({"sop_profile": "roll_sop_v1", "cleaned": "UNKNOWN", "labeled": "UNKNOWN"})
    with pytest.raises(ReviewOverrideError):
        validate_roll_review_decision(session=session, review_status="OUT_OF_SCOPE", overrides={},
                                      scope_reason=reason, review_note=note)


def test_scope_reason_cannot_be_used_for_approval_or_legacy_profile() -> None:
    roll = _session({"sop_profile": "roll_sop_v1", "cleaned": "DONE", "labeled": "DONE"})
    with pytest.raises(ReviewOverrideError):
        validate_roll_review_decision(session=roll, review_status="QUALIFIED", overrides={},
                                      scope_reason="PASSING_THROUGH")
    with pytest.raises(ReviewOverrideError):
        validate_roll_review_decision(session=_session({}), review_status="OUT_OF_SCOPE", overrides={},
                                      scope_reason="PASSING_THROUGH")


def test_archived_operator_summary_preserves_stored_fields_and_overrides() -> None:
    summary = evaluate_sop_status(
        session=_session({"operator_present": "DONE", "roi_dwell": "DONE", "helmet": "UNKNOWN"}),
        review=_review({"helmet": "DONE"}),
    ).summary

    assert summary["profile"] == "operator_mvp_a"
    assert summary["machine"]["status"] == "UNKNOWN"
    assert summary["final"]["status"] == "DONE"
    assert summary["final"]["helmet"] == "DONE"
    assert summary["read_only"] is True


@pytest.mark.parametrize("status", ["QUALIFIED", "NOT_QUALIFIED", "PENDING"])
def test_archived_operator_review_is_preserved_without_auto_approval(status: str) -> None:
    session = _session({
        "operator_present": "DONE", "roi_dwell": "DONE", "helmet": "DONE",
        "start_time_s": 0.0, "end_time_s": 100.0,
    })
    review = ReviewRecord("archived", status, "original review", {}, "created", "updated")
    effective = effective_review_for_session(
        session=session, review=review, auto_approve_done_enabled=True,
        auto_approve_min_duration_s=0.0, has_evidence=True,
    )
    assert effective.status == status
    assert effective.source == ("PENDING" if status == "PENDING" else "MANUAL")
    if status == "PENDING":
        assert effective.auto_reason == "archived_operator_session"


def test_archived_operator_session_cannot_be_auto_approved_without_review() -> None:
    effective = effective_review_for_session(
        session=_session({"operator_present": "DONE", "roi_dwell": "DONE", "helmet": "DONE"}),
        review=None, auto_approve_done_enabled=True,
        auto_approve_min_duration_s=0.0, has_evidence=True,
    )
    assert effective.status == "PENDING"
    assert effective.source == "PENDING"
    assert effective.auto_reason == "archived_operator_session"


@pytest.mark.parametrize("checklist", [
    {"operator_present": "DONE", "roi_dwell": "DONE", "helmet": "DONE"},
    {"sop_profile": "operator_mvp_a", "cleaned": "DONE", "labeled": "DONE",
     "overall_status": "SESUAI SOP"},
])
def test_operator_payloads_and_review_writes_are_rejected(checklist: dict[str, object]) -> None:
    with pytest.raises(ReviewOverrideError, match="archived and read-only"):
        normalize_session_checklist_payload(checklist)
    with pytest.raises(ReviewOverrideError, match="archived and read-only"):
        validate_review_overrides(checklist=checklist, raw={})
    with pytest.raises(ReviewOverrideError, match="archived and read-only"):
        validate_roll_review_decision(session=_session(checklist), review_status="QUALIFIED", overrides={})

def test_roll_sop_summary_uses_explicit_roll_fields() -> None:
    status = evaluate_sop_status(
        session=_session(
            {
                "sop_profile": "roll_sop_v1",
                "cleaned": "DONE",
                "labeled": "DONE",
                "overall_status": "SESUAI SOP",
            }
        ),
        review=None,
    )
    summary = status.summary

    assert status.profile == "roll_sop_v1"
    assert summary["profile"] == "roll_sop_v1"
    assert summary["machine"]["cleaned"] == "DONE"
    assert summary["machine"]["labeled"] == "DONE"
    assert summary["machine"]["overall_status"] == "SESUAI SOP"
    assert summary["machine"]["status"] == "DONE"
    assert summary["machine"]["labels"]["cleaned"] == "Sudah dibersihkan"
    assert summary["inconsistent"] is False


def test_roll_step_override_recomputes_final_overall_status() -> None:
    summary = evaluate_sop_status(
        session=_session(
            {
                "sop_profile": "roll_sop_v1",
                "cleaned": "DONE",
                "labeled": "NOT_DONE",
                "overall_status": "TIDAK SESUAI SOP",
            }
        ),
        review=_review({"labeled": "DONE"}),
    ).summary

    assert summary["machine"]["status"] == "NOT_DONE"
    assert summary["final"]["labeled"] == "DONE"
    assert summary["final"]["overall_status"] == "SESUAI SOP"
    assert summary["final"]["status"] == "DONE"


def test_roll_overall_override_wins_over_step_derivation() -> None:
    summary = evaluate_sop_status(
        session=_session(
            {
                "sop_profile": "roll_sop_v1",
                "cleaned": "DONE",
                "labeled": "DONE",
                "overall_status": "SESUAI SOP",
            }
        ),
        review=_review({"overall_status": "TIDAK SESUAI SOP"}),
    ).summary

    assert summary["final"]["cleaned"] == "DONE"
    assert summary["final"]["labeled"] == "DONE"
    assert summary["final"]["overall_status"] == "TIDAK SESUAI SOP"
    assert summary["final"]["status"] == "NOT_DONE"


def test_roll_summary_flags_inconsistent_machine_artifact() -> None:
    summary = evaluate_sop_status(
        session=_session(
            {
                "sop_profile": "roll_sop_v1",
                "cleaned": "DONE",
                "labeled": "NOT_DONE",
                "overall_status": "SESUAI SOP",
            }
        ),
        review=None,
    ).summary

    assert summary["machine"]["status"] == "NOT_DONE"
    assert summary["machine"]["overall_status"] == "SESUAI SOP"
    assert summary["inconsistent"] is True


def test_roll_override_validation_is_profile_aware_and_strict() -> None:
    checklist = {"sop_profile": "roll_sop_v1", "cleaned": "DONE", "labeled": "DONE"}

    assert validate_review_overrides(
        checklist=checklist,
        raw={"cleaned": "UNKNOWN", "overall_status": "TIDAK SESUAI SOP"},
    ) == {"cleaned": "UNKNOWN", "overall_status": "TIDAK SESUAI SOP"}

    with pytest.raises(ReviewOverrideError):
        validate_review_overrides(checklist=checklist, raw={"helmet": "DONE"})

    with pytest.raises(ReviewOverrideError):
        validate_review_overrides(checklist=checklist, raw={"overall_status": "DONE"})


def test_roll_session_payload_validation_requires_canonical_overall_status() -> None:
    payload = normalize_session_checklist_payload(
        {
            "session_uid": "uid_roll",
            "session_id": "roll001",
            "start_date": "2026-06-10",
            "sop_profile": "roll_sop_v1",
            "cleaned": "done",
            "labeled": "NOT DONE",
            "overall_status": "TIDAK SESUAI SOP",
        }
    )

    assert payload["sop_profile"] == "roll_sop_v1"
    assert payload["cleaned"] == "DONE"
    assert payload["labeled"] == "NOT_DONE"
    assert payload["overall_status"] == "TIDAK SESUAI SOP"

    with pytest.raises(ReviewOverrideError):
        normalize_session_checklist_payload(
            {
                "sop_profile": "roll_sop_v1",
                "cleaned": "DONE",
                "labeled": "DONE",
                "overall_status": "DONE",
            }
        )


def test_roll_auto_approve_requires_only_compliant_machine_result() -> None:
    session = _session(
        {
            "sop_profile": "roll_sop_v1",
            "cleaned": "DONE",
            "labeled": "DONE",
            "overall_status": "SESUAI SOP",
        }
    )

    approved_without_evidence = effective_review_for_session(
        session=session,
        review=None,
        auto_approve_done_enabled=True,
        auto_approve_min_duration_s=8.0,
        has_evidence=False,
    )
    approved = effective_review_for_session(
        session=session,
        review=None,
        auto_approve_done_enabled=True,
        auto_approve_min_duration_s=8.0,
        has_evidence=True,
    )
    approved_with_pending_review = effective_review_for_session(
        session=session,
        review=_review({}),
        auto_approve_done_enabled=True,
        auto_approve_min_duration_s=8.0,
        has_evidence=False,
    )

    assert approved_without_evidence.status == "QUALIFIED"
    assert approved_without_evidence.source == "AUTO"
    assert approved_without_evidence.auto_reason == "roll_policy_pass"
    assert approved.status == "QUALIFIED"
    assert approved.source == "AUTO"
    assert approved.auto_reason == "roll_policy_pass"
    assert approved_with_pending_review.status == "QUALIFIED"
    assert approved_with_pending_review.source == "AUTO"
    assert approved_with_pending_review.auto_reason == "roll_policy_pass"


def _roll_with_appearance(entry: str, exit_: str, entry_fractions: dict | None = None) -> SimpleNamespace:
    return _session({
        "sop_profile": "roll_sop_v1", "cleaned": "DONE", "labeled": "DONE", "overall_status": "SESUAI SOP",
        "appearance": {
            "version": 1, "mode": "shadow",
            "entry": {"colour": entry, "fractions": entry_fractions},
            "exit": {"colour": exit_, "fractions": None},
        },
    })


def _auto_scope(session: SimpleNamespace, review: ReviewRecord | None = None, *, enabled: bool = True):
    return effective_review_for_session(
        session=session, review=review, auto_approve_done_enabled=True,
        auto_approve_min_duration_s=8.0, has_evidence=True, auto_scope_enabled=enabled,
    )


@pytest.mark.parametrize(("entry", "exit_", "fractions", "expected"), [
    ("white", "white", None, ("OUT_OF_SCOPE", "AUTO", "auto_scope_base_paper")),
    ("blue", "blue", None, ("OUT_OF_SCOPE", "AUTO", "auto_scope_blue_prewrapped")),
    ("white", "blue", None, ("OUT_OF_SCOPE", "AUTO", "auto_scope_blue_prewrapped")),
    ("brown", "blue", None, ("OUT_OF_SCOPE", "AUTO", "auto_scope_blue_prewrapped")),
    ("unclear", "blue", {"white": 0.11, "brown": 0.0, "blue": 0.25},
     ("OUT_OF_SCOPE", "AUTO", "auto_scope_blue_prewrapped")),
    # Machine says Sesuai, but a wrapped roll leaving white goes to a person.
    ("brown", "white", None, ("PENDING", "PENDING", "auto_scope_unwrapped_needs_review")),
    ("blue", "white", None, ("PENDING", "PENDING", "auto_scope_unwrapped_needs_review")),
    # Everything else keeps today's auto-approval.
    ("white", "brown", None, ("QUALIFIED", "AUTO", "roll_policy_pass")),
    ("brown", "brown", None, ("QUALIFIED", "AUTO", "roll_policy_pass")),
    ("unclear", "unclear", None, ("QUALIFIED", "AUTO", "roll_policy_pass")),
])
def test_auto_scope_on(entry: str, exit_: str, fractions: dict | None, expected: tuple[str, str, str]) -> None:
    eff = _auto_scope(_roll_with_appearance(entry, exit_, fractions))
    assert (eff.status, eff.source, eff.auto_reason) == expected


@pytest.mark.parametrize(("entry", "exit_"), [("white", "white"), ("blue", "blue"), ("brown", "white")])
def test_auto_scope_off_keeps_todays_behaviour(entry: str, exit_: str) -> None:
    eff = _auto_scope(_roll_with_appearance(entry, exit_), enabled=False)
    assert (eff.status, eff.source, eff.auto_reason) == ("QUALIFIED", "AUTO", "roll_policy_pass")
    # The default (argument omitted) is off.
    default = effective_review_for_session(
        session=_roll_with_appearance(entry, exit_), review=None, auto_approve_done_enabled=True,
        auto_approve_min_duration_s=8.0, has_evidence=True,
    )
    assert default == eff


@pytest.mark.parametrize("status", ["QUALIFIED", "NOT_QUALIFIED", "OUT_OF_SCOPE"])
def test_manual_review_wins_over_auto_scope(status: str) -> None:
    review = ReviewRecord("uid", status, "", {}, "created", "updated")
    eff = _auto_scope(_roll_with_appearance("white", "white"), review)
    assert (eff.status, eff.source, eff.auto_reason) == (status, "MANUAL", None)


def test_pending_placeholder_review_does_not_block_auto_scope() -> None:
    eff = _auto_scope(_roll_with_appearance("white", "white"), _review({}))
    assert (eff.status, eff.source) == ("OUT_OF_SCOPE", "AUTO")


def test_auto_scope_applies_when_auto_approve_is_disabled() -> None:
    session = _roll_with_appearance("white", "white")
    eff = effective_review_for_session(
        session=session, review=None, auto_approve_done_enabled=False,
        auto_approve_min_duration_s=8.0, has_evidence=True, auto_scope_enabled=True,
    )
    assert (eff.status, eff.auto_reason) == ("OUT_OF_SCOPE", "auto_scope_base_paper")
    in_scope = effective_review_for_session(
        session=_roll_with_appearance("white", "brown"), review=None, auto_approve_done_enabled=False,
        auto_approve_min_duration_s=8.0, has_evidence=True, auto_scope_enabled=True,
    )
    assert (in_scope.status, in_scope.auto_reason) == ("PENDING", "auto_approve_disabled")


def test_auto_scope_ignores_missing_appearance_and_archived_sessions() -> None:
    roll = _session({"sop_profile": "roll_sop_v1", "cleaned": "DONE", "labeled": "DONE",
                     "overall_status": "SESUAI SOP"})
    assert _auto_scope(roll).status == "QUALIFIED"
    archived = _session({"operator_present": "DONE", "roi_dwell": "DONE", "helmet": "DONE",
                         "appearance": {"entry": {"colour": "white"}, "exit": {"colour": "white"}}})
    assert _auto_scope(archived).auto_reason == "archived_operator_session"
