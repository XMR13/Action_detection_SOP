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
    visible_colour,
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
        (WHITE, BLUE, SCOPE_EXCLUDE_BLUE_PREWRAPPED),  # blue is never wrapped at this station
        (BLUE, BLUE, SCOPE_EXCLUDE_BLUE_PREWRAPPED),
        (BROWN, WHITE, SCOPE_NEEDS_REVIEW_UNWRAPPED),
        (BLUE, WHITE, SCOPE_NEEDS_REVIEW_UNWRAPPED),
        (BROWN, BROWN, SCOPE_UNDECIDED),
        (BROWN, BLUE, SCOPE_EXCLUDE_BLUE_PREWRAPPED),
        (UNCLEAR, WHITE, SCOPE_UNDECIDED),
        (WHITE, UNCLEAR, SCOPE_UNDECIDED),
        (UNCLEAR, BLUE, SCOPE_EXCLUDE_BLUE_PREWRAPPED),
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
        ({"white": 0.2, "brown": 0.1, "blue": 0.2}, SCOPE_EXCLUDE_BLUE_PREWRAPPED),
        ({"white": 0.25, "brown": 0.1, "blue": 0.05}, SCOPE_EXCLUDE_BLUE_PREWRAPPED),
        ({"white": "x", "blue": 0.2}, SCOPE_EXCLUDE_BLUE_PREWRAPPED),
        ({"white": -1, "blue": 0.2}, SCOPE_EXCLUDE_BLUE_PREWRAPPED),
    ],
)
def test_unclear_entry_with_blue_exit_is_prewrapped(fractions: dict[str, Any], scope: str) -> None:
    assert propose_scope(UNCLEAR, BLUE, fractions) == scope
    assert scope_from_appearance(_appearance(UNCLEAR, BLUE, fractions)) == scope


def test_blue_lean_only_matters_for_blue_exit() -> None:
    leaning_blue = {"white": 0.05, "brown": 0.1, "blue": 0.25}
    assert propose_scope(UNCLEAR, BROWN, leaning_blue) == SCOPE_UNDECIDED
    assert propose_scope(UNCLEAR, WHITE, leaning_blue) == SCOPE_UNDECIDED


def test_white_in_blue_out_is_prewrapped() -> None:
    # User, 11 Dec: blue rolls are wrapped before the area, so a blue exit is never SOP work.
    assert propose_scope(WHITE, BLUE, {"white": 0.61, "brown": 0.0, "blue": 0.0}) == SCOPE_EXCLUDE_BLUE_PREWRAPPED
    assert propose_scope(WHITE, BROWN, {"white": 0.61, "brown": 0.0, "blue": 0.0}) == SCOPE_SOP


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


# Real readings from the Jetson, 9 Dec 2026.
WRAPPED_EXITS_READ_WHITE = [
    ("032181", {"white": 0.893, "brown": 0.002, "blue": 0.0}, {"white": 0.462, "brown": 0.46, "blue": 0.0}),
    ("032183", {"white": 0.862, "brown": 0.051, "blue": 0.0}, {"white": 0.486, "brown": 0.437, "blue": 0.0}),
    ("032187", {"white": 0.849, "brown": 0.005, "blue": 0.0}, {"white": 0.487, "brown": 0.428, "blue": 0.0}),
]
BASE_PAPER_EXITS = [
    ("032089", {"white": 0.866, "brown": 0.017, "blue": 0.0}, {"white": 0.796, "brown": 0.007, "blue": 0.0}),
    ("032145", {"white": 0.844, "brown": 0.001, "blue": 0.0}, {"white": 0.605, "brown": 0.0, "blue": 0.089}),
    ("032178", {"white": 0.95, "brown": 0.0, "blue": 0.0}, {"white": 0.919, "brown": 0.0, "blue": 0.0}),
]


def _stored(entry_fractions: dict, exit_fractions: dict) -> dict:
    return {"entry": {"colour": WHITE, "fractions": entry_fractions},
            "exit": {"colour": WHITE, "fractions": exit_fractions}}


@pytest.mark.parametrize(("session", "entry", "exit_"), WRAPPED_EXITS_READ_WHITE)
def test_visible_brown_on_white_exit_is_wrapped(session: str, entry: dict, exit_: dict) -> None:
    assert scope_from_appearance(_stored(entry, exit_)) == SCOPE_SOP, session


@pytest.mark.parametrize(("session", "entry", "exit_"), BASE_PAPER_EXITS)
def test_clean_white_exit_stays_base_paper(session: str, entry: dict, exit_: dict) -> None:
    assert scope_from_appearance(_stored(entry, exit_)) == SCOPE_EXCLUDE_BASE_PAPER, session


@pytest.mark.parametrize(("fractions", "expected"), [
    ({"white": 0.5, "brown": 0.30, "blue": 0.0}, BROWN),
    ({"white": 0.5, "brown": 0.29, "blue": 0.0}, WHITE),
    ({"white": 0.4, "brown": 0.1, "blue": 0.35}, BLUE),
    ({"white": 0.5, "brown": "x", "blue": None}, WHITE),
    (None, WHITE),
])
def test_visible_colour(fractions: dict | None, expected: str) -> None:
    assert visible_colour(WHITE, fractions) == expected


def test_visible_colour_only_rewrites_white() -> None:
    assert visible_colour(BROWN, {"white": 0.9, "brown": 0.0, "blue": 0.0}) == BROWN
    assert visible_colour(UNCLEAR, {"white": 0.1, "brown": 0.29, "blue": 0.0}) == UNCLEAR


def test_wrapped_entry_leaving_white_needs_review() -> None:
    entry = {"white": 0.45, "brown": 0.40, "blue": 0.0}
    assert scope_from_appearance(_stored(entry, {"white": 0.9, "brown": 0.0, "blue": 0.0})) == SCOPE_NEEDS_REVIEW_UNWRAPPED


# Real readings from the Jetson, 10 Dec 2026: blue rolls the reviewer excluded as
# already wrapped (032345 corrected on 11 Dec) whose blue sat under the 0.30 labels.
WEAK_BLUE_ROLLS = [
    ("032345", BLUE, UNCLEAR, {"white": 0.006, "brown": 0.0, "blue": 0.5}, {"white": 0.092, "brown": 0.009, "blue": 0.294}),
    ("032390", UNCLEAR, UNCLEAR, {"white": 0.041, "brown": 0.096, "blue": 0.276}, {"white": 0.159, "brown": 0.012, "blue": 0.228}),
    ("032449", BROWN, BLUE, {"white": 0.032, "brown": 0.321, "blue": 0.214}, {"white": 0.033, "brown": 0.0, "blue": 0.454}),
    ("032451", UNCLEAR, UNCLEAR, {"white": 0.029, "brown": 0.266, "blue": 0.244}, {"white": 0.034, "brown": 0.205, "blue": 0.246}),
    ("032489", UNCLEAR, UNCLEAR, {"white": 0.027, "brown": 0.082, "blue": 0.259}, {"white": 0.12, "brown": 0.012, "blue": 0.27}),
    ("032500", BLUE, UNCLEAR, {"white": 0.019, "brown": 0.025, "blue": 0.516}, {"white": 0.112, "brown": 0.014, "blue": 0.293}),
]


@pytest.mark.parametrize(("session", "entry", "exit_", "entry_fr", "exit_fr"), WEAK_BLUE_ROLLS)
def test_weak_blue_at_both_ends_is_prewrapped(session: str, entry: str, exit_: str, entry_fr: dict, exit_fr: dict) -> None:
    appearance = {"entry": {"colour": entry, "fractions": entry_fr}, "exit": {"colour": exit_, "fractions": exit_fr}}
    assert scope_from_appearance(appearance) == SCOPE_EXCLUDE_BLUE_PREWRAPPED, session


@pytest.mark.parametrize(("entry_fr", "exit_fr"), [
    # enters as base paper, leaves unclear with weak blue
    ({"white": 0.61, "brown": 0.0, "blue": 0.0}, {"white": 0.05, "brown": 0.0, "blue": 0.25}),
    # blue under 0.20 at one end
    ({"white": 0.02, "brown": 0.1, "blue": 0.19}, {"white": 0.05, "brown": 0.0, "blue": 0.28}),
    # blue does not lead white at exit
    ({"white": 0.02, "brown": 0.1, "blue": 0.25}, {"white": 0.25, "brown": 0.0, "blue": 0.25}),
    # brown leads blue at exit (kraft with a blue cast)
    ({"white": 0.02, "brown": 0.1, "blue": 0.25}, {"white": 0.05, "brown": 0.26, "blue": 0.25}),
    # missing / bad fractions
    ({"white": 0.02, "blue": 0.25}, None),
    ({"white": "x", "blue": 0.25}, {"white": 0.05, "blue": 0.25}),
])
def test_weak_blue_rule_does_not_fire(entry_fr: Any, exit_fr: Any) -> None:
    assert propose_scope(UNCLEAR, UNCLEAR, entry_fr, exit_fr) == SCOPE_UNDECIDED
