"""Roll entry/exit colour and the proposed scope (shadow mode)."""

import numpy as np
import pytest

from Action_Detection_SOP.roll_appearance import (
    BLUE,
    BROWN,
    SCOPE_EXCLUDE_BASE_PAPER,
    SCOPE_EXCLUDE_BLUE_PREWRAPPED,
    SCOPE_NEEDS_REVIEW_UNWRAPPED,
    SCOPE_SOP,
    SCOPE_UNDECIDED,
    UNCLEAR,
    WHITE,
    AppearanceConfig,
    RollAppearanceTracker,
    dominant_colour,
    propose_scope,
    roll_colour_fractions,
)
from yolo_kit.types import Detection

# BGR values converted from HSV measured on RW3 evidence frames.
KRAFT = (96, 111, 120)        # H18 S50 V120
DIM_KRAFT = (89, 95, 102)     # H14 S32 V102
BASE_PAPER = (161, 165, 159)  # S10 V165
BLUE_WRAP = (150, 79, 44)

ROLL = Detection(x1=20, y1=20, x2=120, y2=120, score=0.9, class_id=2)


def _frame(colour: tuple[int, int, int]) -> np.ndarray:
    frame = np.zeros((160, 160, 3), dtype=np.uint8)
    frame[20:120, 20:120] = colour
    return frame


@pytest.mark.parametrize(
    ("colour", "expected"),
    [(KRAFT, BROWN), (DIM_KRAFT, BROWN), (BASE_PAPER, WHITE), (BLUE_WRAP, BLUE), ((0, 0, 0), UNCLEAR)],
)
def test_calibrated_colours_classify(colour: tuple[int, int, int], expected: str) -> None:
    fractions = roll_colour_fractions(_frame(colour), ROLL)
    assert dominant_colour(fractions, 0.30) == expected


def test_person_in_front_is_ignored() -> None:
    frame = _frame(KRAFT)
    frame[20:120, 20:80] = BASE_PAPER  # white shirt covering the left half of the roll
    person = Detection(x1=20, y1=20, x2=80, y2=120, score=0.9, class_id=0)
    assert dominant_colour(roll_colour_fractions(frame, ROLL), 0.30) == WHITE
    assert dominant_colour(roll_colour_fractions(frame, ROLL, [person]), 0.30) == BROWN


def test_mostly_hidden_or_tiny_roll_gives_no_reading() -> None:
    person = Detection(x1=0, y1=0, x2=160, y2=110, score=0.9, class_id=0)
    assert roll_colour_fractions(_frame(KRAFT), ROLL, [person]) is None
    tiny = Detection(x1=20, y1=20, x2=35, y2=35, score=0.9, class_id=2)
    assert roll_colour_fractions(_frame(KRAFT), tiny) is None


def test_rejects_non_bgr_frame() -> None:
    with pytest.raises(ValueError):
        roll_colour_fractions(np.zeros((160, 160), dtype=np.uint8), ROLL)


@pytest.mark.parametrize(
    ("entry", "exit_", "scope"),
    [
        (WHITE, WHITE, SCOPE_EXCLUDE_BASE_PAPER),
        (WHITE, BROWN, SCOPE_SOP),
        (WHITE, BLUE, SCOPE_EXCLUDE_BLUE_PREWRAPPED),
        (BLUE, BLUE, SCOPE_EXCLUDE_BLUE_PREWRAPPED),
        (BROWN, BLUE, SCOPE_EXCLUDE_BLUE_PREWRAPPED),
        (BROWN, WHITE, SCOPE_NEEDS_REVIEW_UNWRAPPED),
        (BLUE, WHITE, SCOPE_NEEDS_REVIEW_UNWRAPPED),
        (BROWN, BROWN, SCOPE_UNDECIDED),
        (UNCLEAR, WHITE, SCOPE_UNDECIDED),
        (WHITE, UNCLEAR, SCOPE_UNDECIDED),
    ],
)
def test_proposed_scope(entry: str, exit_: str, scope: str) -> None:
    assert propose_scope(entry, exit_) == scope


def test_tracker_uses_first_frames_for_entry_and_last_frames_for_exit() -> None:
    tracker = RollAppearanceTracker(AppearanceConfig(entry_samples=3, exit_samples=3))
    for colour in [BASE_PAPER] * 6 + [KRAFT] * 4:
        tracker.update(_frame(colour), [ROLL])
    tracker.update(_frame(KRAFT), [])  # roll gone: counted as seen, not measured
    summary = tracker.summary()
    assert summary["entry"]["colour"] == WHITE
    assert summary["exit"]["colour"] == BROWN
    assert summary["proposed_scope"] == SCOPE_SOP
    assert (summary["frames_seen"], summary["frames_measured"]) == (11, 10)
    assert summary["mode"] == "shadow"


def test_tracker_measures_largest_roll_and_resets() -> None:
    frame = _frame(BASE_PAPER)
    frame[125:150, 125:150] = KRAFT
    small_brown = Detection(x1=125, y1=125, x2=150, y2=150, score=0.99, class_id=2)
    tracker = RollAppearanceTracker()
    tracker.update(frame, [small_brown, ROLL])
    assert tracker.summary()["exit"]["colour"] == WHITE
    tracker.reset()
    empty = tracker.summary()
    assert empty["entry"] == {"colour": UNCLEAR, "fractions": None}
    assert empty["proposed_scope"] == SCOPE_UNDECIDED
    assert empty["frames_seen"] == 0


def test_tracker_applies_blue_rule_to_weak_blue_entry() -> None:
    weak_blue = _frame((0, 0, 0))
    weak_blue[20:45, 20:120] = BLUE_WRAP  # ~0.2 blue inside the inset crop, rest dark
    tracker = RollAppearanceTracker(AppearanceConfig(entry_samples=2, exit_samples=2))
    for frame in [weak_blue, weak_blue, _frame(BLUE_WRAP), _frame(BLUE_WRAP)]:
        tracker.update(frame, [ROLL])
    summary = tracker.summary()
    assert summary["entry"]["colour"] == UNCLEAR
    assert summary["entry"]["fractions"]["blue"] > summary["entry"]["fractions"]["white"]
    assert summary["exit"]["colour"] == BLUE
    assert summary["proposed_scope"] == SCOPE_EXCLUDE_BLUE_PREWRAPPED
    assert summary["version"] == 3
