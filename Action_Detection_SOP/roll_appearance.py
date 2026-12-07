"""
Session-level roll appearance (colour on entry vs. on exit) for scope decisions.

Shadow mode: the runner records the summary in checklist.json under ``appearance``;
nothing here changes a session's SOP verdict yet.

Why session level and not per frame: at RW3 a roll is cleaned while it is still white
base paper and wrapped afterwards (kraft brown), so a white roll mid-session says
nothing. Only the colour it leaves with tells whether it was wrapped here.

Proposed scope (decided with the user on 7 Dec 2026):
- white in  -> white out          : EXCLUDE_BASE_PAPER   (base paper never wrapped; label or not)
- white in  -> brown/blue out     : SOP                  (wrapped at this station)
- blue in   -> blue out           : EXCLUDE_BLUE_PREWRAPPED
- brown/blue in -> white out      : NEEDS_REVIEW_UNWRAPPED (rare: wrapped roll unwrapped and re-checked)
- anything else (brown->brown, unclear) : UNDECIDED (keep today's machine verdict)

Colour ranges were calibrated on RW3 evidence frames (4 Dec 2026): kraft wrap
H 14-22, S median 32-63, V 100-125; white base paper S median 8-19, V 150-165.
"""

from __future__ import annotations

import math
import statistics
from collections import deque
from dataclasses import dataclass
from typing import Any, Deque, Dict, List, Optional, Sequence

import cv2
import numpy as np

from Action_Detection_SOP.roll_color_gate import BLUE_HSV_LOWER, BLUE_HSV_UPPER
from yolo_kit.types import Detection

APPEARANCE_VERSION = 1

BROWN_HSV_LOWER = (8, 25, 50)
BROWN_HSV_UPPER = (30, 255, 230)
WHITE_MAX_SATURATION = 25
WHITE_MIN_VALUE = 110

WHITE, BROWN, BLUE, UNCLEAR = "white", "brown", "blue", "unclear"

SCOPE_SOP = "SOP"
SCOPE_EXCLUDE_BASE_PAPER = "EXCLUDE_BASE_PAPER"
SCOPE_EXCLUDE_BLUE_PREWRAPPED = "EXCLUDE_BLUE_PREWRAPPED"
SCOPE_NEEDS_REVIEW_UNWRAPPED = "NEEDS_REVIEW_UNWRAPPED"
SCOPE_UNDECIDED = "UNDECIDED"


@dataclass(frozen=True)
class AppearanceConfig:
    entry_samples: int = 5          # first N readable frames of the session
    exit_samples: int = 10          # last N readable frames while the roll was in the ROI
    inset_fraction: float = 0.12    # skip the box border, drawn overlays and background
    min_visible_fraction: float = 0.25  # skip frames where people hide most of the roll
    dominant_min_fraction: float = 0.30
    min_box_px: int = 20

    def __post_init__(self) -> None:
        if self.entry_samples < 1 or self.exit_samples < 1:
            raise ValueError("entry_samples and exit_samples must be >= 1")
        if not 0.0 <= self.inset_fraction < 0.5:
            raise ValueError("inset_fraction must be within [0, 0.5)")
        if not 0.0 < self.min_visible_fraction <= 1.0:
            raise ValueError("min_visible_fraction must be within (0, 1]")
        if not 0.0 < self.dominant_min_fraction <= 1.0:
            raise ValueError("dominant_min_fraction must be within (0, 1]")


@dataclass(frozen=True)
class ColourFractions:
    white: float
    brown: float
    blue: float

    def as_dict(self) -> Dict[str, float]:
        return {"white": round(self.white, 3), "brown": round(self.brown, 3), "blue": round(self.blue, 3)}


def roll_colour_fractions(
    frame_bgr: np.ndarray,
    roll: Detection,
    occluders: Sequence[Detection] = (),
    cfg: AppearanceConfig = AppearanceConfig(),
) -> Optional[ColourFractions]:
    """White / brown / blue pixel fractions inside the roll box, ignoring occluder boxes.

    Returns None when the box is too small or mostly hidden.
    """
    if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
        raise ValueError("frame_bgr must be an HxWx3 BGR image")
    coords = (roll.x1, roll.y1, roll.x2, roll.y2)
    if not all(math.isfinite(v) for v in coords):
        return None
    height, width = frame_bgr.shape[:2]
    x1, y1 = max(0, math.ceil(roll.x1)), max(0, math.ceil(roll.y1))
    x2, y2 = min(width, math.floor(roll.x2)), min(height, math.floor(roll.y2))
    bw, bh = x2 - x1, y2 - y1
    if bw < cfg.min_box_px or bh < cfg.min_box_px:
        return None
    ix, iy = max(1, round(bw * cfg.inset_fraction)), max(1, round(bh * cfg.inset_fraction))
    ox, oy = x1 + ix, y1 + iy
    crop = frame_bgr[oy:y2 - iy, ox:x2 - ix]
    if crop.size == 0:
        return None

    keep = np.ones(crop.shape[:2], dtype=bool)
    for o in occluders:
        a, b = max(0, int(o.x1) - ox), max(0, int(o.y1) - oy)
        c, d = max(0, int(o.x2) - ox), max(0, int(o.y2) - oy)
        keep[b:d, a:c] = False
    visible = int(np.count_nonzero(keep))
    if visible < cfg.min_visible_fraction * keep.size:
        return None

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    blue = (cv2.inRange(hsv, BLUE_HSV_LOWER, BLUE_HSV_UPPER) > 0) & keep
    brown = (cv2.inRange(hsv, BROWN_HSV_LOWER, BROWN_HSV_UPPER) > 0) & keep
    white = (hsv[..., 1] <= WHITE_MAX_SATURATION) & (hsv[..., 2] >= WHITE_MIN_VALUE) & keep
    n = float(visible)
    return ColourFractions(
        white=float(np.count_nonzero(white)) / n,
        brown=float(np.count_nonzero(brown)) / n,
        blue=float(np.count_nonzero(blue)) / n,
    )


def dominant_colour(fractions: Optional[ColourFractions], min_fraction: float) -> str:
    if fractions is None:
        return UNCLEAR
    best = max((fractions.white, WHITE), (fractions.brown, BROWN), (fractions.blue, BLUE))
    return best[1] if best[0] >= min_fraction else UNCLEAR


def propose_scope(entry: str, exit_: str) -> str:
    """Map entry/exit colours to a proposed scope (see module docstring)."""
    if exit_ == WHITE:
        if entry == WHITE:
            return SCOPE_EXCLUDE_BASE_PAPER
        if entry in (BROWN, BLUE):
            return SCOPE_NEEDS_REVIEW_UNWRAPPED
        return SCOPE_UNDECIDED
    if entry == WHITE and exit_ in (BROWN, BLUE):
        return SCOPE_SOP
    if entry == BLUE and exit_ == BLUE:
        return SCOPE_EXCLUDE_BLUE_PREWRAPPED
    return SCOPE_UNDECIDED


def _median(samples: Sequence[ColourFractions]) -> Optional[ColourFractions]:
    if not samples:
        return None
    return ColourFractions(
        white=statistics.median(s.white for s in samples),
        brown=statistics.median(s.brown for s in samples),
        blue=statistics.median(s.blue for s in samples),
    )


class RollAppearanceTracker:
    """Collect roll colour for one session at a time; call reset() between sessions."""

    def __init__(self, cfg: AppearanceConfig = AppearanceConfig()) -> None:
        self.cfg = cfg
        self._entry: List[ColourFractions] = []
        self._exit: Deque[ColourFractions] = deque(maxlen=cfg.exit_samples)
        self._frames_seen = 0
        self._frames_measured = 0

    def reset(self) -> None:
        self._entry = []
        self._exit.clear()
        self._frames_seen = 0
        self._frames_measured = 0

    def update(self, frame_bgr: np.ndarray, rolls: Sequence[Detection], occluders: Sequence[Detection] = ()) -> None:
        """Measure the largest roll (callers pass rolls already filtered to the SOP ROI)."""
        self._frames_seen += 1
        if not rolls:
            return
        roll = max(rolls, key=lambda d: (d.x2 - d.x1) * (d.y2 - d.y1))
        fractions = roll_colour_fractions(frame_bgr, roll, occluders, self.cfg)
        if fractions is None:
            return
        self._frames_measured += 1
        if len(self._entry) < self.cfg.entry_samples:
            self._entry.append(fractions)
        self._exit.append(fractions)

    def summary(self) -> Dict[str, Any]:
        entry, exit_ = _median(self._entry), _median(list(self._exit))
        entry_colour = dominant_colour(entry, self.cfg.dominant_min_fraction)
        exit_colour = dominant_colour(exit_, self.cfg.dominant_min_fraction)
        return {
            "version": APPEARANCE_VERSION,
            "mode": "shadow",
            "entry": {"colour": entry_colour, "fractions": entry.as_dict() if entry else None},
            "exit": {"colour": exit_colour, "fractions": exit_.as_dict() if exit_ else None},
            "frames_seen": self._frames_seen,
            "frames_measured": self._frames_measured,
            "proposed_scope": propose_scope(entry_colour, exit_colour),
        }
