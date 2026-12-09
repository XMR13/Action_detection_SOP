"""Roll scope rule from entry/exit colour (pure module shared by runner and website)."""

from __future__ import annotations

from typing import Any, Optional

import pytest

from Action_Detection_SOP.roll_scope import (
    BLUE,
    BROWN,
    SCOPE_EXCLUDE_BASE_PAPER,
    SCOPE_EXCLUDE_BLUE_PREWRAPPED,
    SCOPE_NEEDS_REVIEW_UNWRAPPED,
    SCOPE_SOP,
    SCOPE_UNDECIDED,
    UNCLEAR,
    WHITE,
    propose_scope,
    scope_from_appearance,
)


def _appearance(entry: str, exit_: str, entry_fractions: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    return {
        "version": 1,
        "entry": {"colour": entry, "fractions": entry_fractions},
        "exit": {"colour": exit_, "fractions": None},
    }


@pytest.mark.parametrize(
    ("entry", "exit_", "scope"),
    [
        (WHITE, WHITE, SCOPE_EXCLUDE_BASE_PAPER),
        (WHITE, BROWN, SCOPE_SOP),
        (WHITE, BLUE, SCOPE_SOP),  # blue wrapping done at this station stays in SOP
        (BLUE, BLUE, SCOPE_EXCLUDE_BLUE_PREWRAPPED),
        (BROWN, WHITE, SCOPE_NEEDS_REVIEW_UNWRAPPED),
        (BLUE, WHITE, SCOPE_NEEDS_REVIEW_UNWRAPPED),
        (BROWN, BROWN, SCOPE_UNDECIDED),
        (BROWN, BLUE, SCOPE_UNDECIDED),
        (UNCLEAR, WHITE, SCOPE_UNDECIDED),
        (WHITE, UNCLEAR, SCOPE_UNDECIDED),
        (UNCLEAR, BLUE, SCOPE_UNDECIDED),  # no fractions -> no blue lean
    ],
)
def test_scope_from_colours(entry: str, exit_: str, scope: str) -> None:
    assert propose_scope(entry, exit_) == scope


@pytest.mark.parametrize(
    ("fractions", "scope"),
    [
        # Blue rolls leaking past the 0.30 dominant threshold (7-9 Dec shadow data).
        ({"white": 0.11, "brown": 0.02, "blue": 0.23}, SCOPE_EXCLUDE_BLUE_PREWRAPPED),
        ({"white": 0.05, "brown": 0.0, "blue": 0.29}, SCOPE_EXCLUDE_BLUE_PREWRAPPED),
        ({"white": 0.2, "brown": 0.1, "blue": 0.2}, SCOPE_UNDECIDED),  # tie is not "blue > white"
        ({"white": 0.25, "brown": 0.1, "blue": 0.05}, SCOPE_UNDECIDED),
        ({"white": "x", "blue": 0.2}, SCOPE_UNDECIDED),
        ({"white": -1, "blue": 0.2}, SCOPE_UNDECIDED),
    ],
)
def test_unclear_entry_leaning_blue_with_blue_exit(fractions: dict[str, Any], scope: str) -> None:
    assert propose_scope(UNCLEAR, BLUE, fractions) == scope
    assert scope_from_appearance(_appearance(UNCLEAR, BLUE, fractions)) == scope


def test_blue_lean_only_matters_for_blue_exit() -> None:
    leaning_blue = {"white": 0.05, "brown": 0.1, "blue": 0.25}
    assert propose_scope(UNCLEAR, BROWN, leaning_blue) == SCOPE_UNDECIDED
    assert propose_scope(UNCLEAR, WHITE, leaning_blue) == SCOPE_UNDECIDED


def test_blue_wrapped_here_stays_in_sop() -> None:
    # Measured: entry white 0.61-0.89, blue 0 -> blue exit.
    assert propose_scope(WHITE, BLUE, {"white": 0.61, "brown": 0.0, "blue": 0.0}) == SCOPE_SOP


@pytest.mark.parametrize(
    "appearance",
    [
        None,
        "white",
        {},
        {"entry": {"colour": WHITE}},
        {"entry": {"colour": WHITE}, "exit": "white"},
        {"entry": {"colour": "WHITE"}, "exit": {"colour": WHITE}},
        {"entry": {"colour": "purple"}, "exit": {"colour": WHITE}},
    ],
)
def test_unusable_appearance_is_undecided(appearance: Any) -> None:
    assert scope_from_appearance(appearance) == SCOPE_UNDECIDED


def test_stored_appearance_is_recomputed() -> None:
    assert scope_from_appearance(_appearance(WHITE, WHITE)) == SCOPE_EXCLUDE_BASE_PAPER
    assert scope_from_appearance(_appearance(BROWN, WHITE)) == SCOPE_NEEDS_REVIEW_UNWRAPPED
    assert scope_from_appearance(_appearance(WHITE, BROWN)) == SCOPE_SOP
