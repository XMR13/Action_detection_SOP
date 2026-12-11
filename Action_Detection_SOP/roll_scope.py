"""
Roll scope rule: decide from the roll's entry and exit colour whether a session belongs
to the wrapping SOP. Pure Python (no cv2/numpy) so the website can import it.

The runner measures colour (``roll_appearance``) and stores ``appearance`` in
checklist.json. The website recomputes the scope from those stored colours and
fractions with ``scope_from_appearance``, so older sessions get the current rule too.

Rules (decided with the user, 7-11 Dec 2026):
- white in  -> white out          : EXCLUDE_BASE_PAPER (base paper never wrapped here,
                                     cleaned/labelled or not; no exceptions)
- white in  -> brown out          : SOP (kraft-wrapped at this station)
- white in  -> blue out           : EXCLUDE_BLUE_PREWRAPPED (user, 11 Dec: blue rolls are
                                     wrapped before the area, never at this station)
- blue in   -> blue out           : EXCLUDE_BLUE_PREWRAPPED
- unclear in (blue > white) -> blue out : EXCLUDE_BLUE_PREWRAPPED (blue rolls read
                                     blue 0.23-0.30 on entry, just under the 0.30
                                     dominant threshold)
- weak blue at both ends          : EXCLUDE_BLUE_PREWRAPPED (blue >= WEAK_BLUE_MIN_FRACTION
                                     and blue > white at entry and exit, blue >= brown at
                                     exit; 10 Dec: six blue rolls read blue 0.21-0.29 at
                                     one end and were missed by the 0.30 colour labels)
- brown/blue in -> white out      : NEEDS_REVIEW_UNWRAPPED (a person decides)
- anything else (brown->brown, unclear) : UNDECIDED (keep the machine verdict)

"White" means no wrap is visible: a reading stored as white whose brown or blue
fraction is at least WRAP_VISIBLE_MIN_FRACTION counts as that wrap colour. On
9 Dec three wrapped rolls (032181/032183/032187) left with brown 0.43-0.46 and
white 0.46-0.49 and were stored as white; real base-paper exits read brown <= 0.01.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

WHITE, BROWN, BLUE, UNCLEAR = "white", "brown", "blue", "unclear"
COLOURS = frozenset({WHITE, BROWN, BLUE, UNCLEAR})

SCOPE_SOP = "SOP"
SCOPE_EXCLUDE_BASE_PAPER = "EXCLUDE_BASE_PAPER"
SCOPE_EXCLUDE_BLUE_PREWRAPPED = "EXCLUDE_BLUE_PREWRAPPED"
SCOPE_NEEDS_REVIEW_UNWRAPPED = "NEEDS_REVIEW_UNWRAPPED"
SCOPE_UNDECIDED = "UNDECIDED"

# Same value as AppearanceConfig.dominant_min_fraction.
WRAP_VISIBLE_MIN_FRACTION = 0.30

# Weakest blue seen on a pre-wrapped blue roll (032449 entry, 10 Dec: 0.214).
# 0.22 would miss it; 0.18 catches nothing more on 9-10 Dec.
WEAK_BLUE_MIN_FRACTION = 0.20


def _entry_leans_blue(entry_fractions: Mapping[str, Any] | None) -> bool:
    if not isinstance(entry_fractions, Mapping):
        return False
    blue = _as_fraction(entry_fractions.get("blue"))
    white = _as_fraction(entry_fractions.get("white"))
    return blue is not None and white is not None and blue > white


def _weak_blue_both_ends(
    entry_fractions: Mapping[str, Any] | None, exit_fractions: Mapping[str, Any] | None
) -> bool:
    """Blue is weak but leads white at both ends (and leads brown at exit).

    A white entry (white >> blue) never matches; white -> blue is handled by propose_scope.
    """
    if not isinstance(entry_fractions, Mapping) or not isinstance(
        exit_fractions, Mapping
    ):
        return False
    ends = []
    for fractions in (entry_fractions, exit_fractions):
        blue = _as_fraction(fractions.get("blue"))
        white = _as_fraction(fractions.get("white"))
        brown = _as_fraction(fractions.get("brown"))
        if (
            blue is None
            or white is None
            or blue < WEAK_BLUE_MIN_FRACTION
            or blue <= white
        ):
            return False
        ends.append((blue, brown or 0.0))
    exit_blue, exit_brown = ends[1]
    return exit_blue >= exit_brown


def visible_colour(colour: str, fractions: Mapping[str, Any] | None) -> str:
    """A white reading with a visible wrap (brown/blue >= threshold) counts as that wrap."""
    if colour != WHITE or not isinstance(fractions, Mapping):
        return colour
    brown = _as_fraction(fractions.get("brown")) or 0.0
    blue = _as_fraction(fractions.get("blue")) or 0.0
    if max(brown, blue) < WRAP_VISIBLE_MIN_FRACTION:
        return colour
    return BROWN if brown >= blue else BLUE


def propose_scope(
    entry: str,
    exit_: str,
    entry_fractions: Mapping[str, Any] | None = None,
    exit_fractions: Mapping[str, Any] | None = None,
) -> str:
    """Map entry/exit colours (plus their fractions) to a scope."""
    entry = visible_colour(entry, entry_fractions)
    exit_ = visible_colour(exit_, exit_fractions)

    # a couple of conditions that will check
    # based on the afromentioned SOP by the opeartor

    if exit_ == WHITE:
        if entry == WHITE:
            return SCOPE_EXCLUDE_BASE_PAPER
        if entry in (BROWN, BLUE):
            return SCOPE_NEEDS_REVIEW_UNWRAPPED

        return SCOPE_UNDECIDED

    if exit_ == BLUE and (
        entry in (WHITE, BLUE)
        or (entry == UNCLEAR and _entry_leans_blue(entry_fractions))
    ):
        return SCOPE_EXCLUDE_BLUE_PREWRAPPED

    if _weak_blue_both_ends(entry_fractions, exit_fractions):
        return SCOPE_EXCLUDE_BLUE_PREWRAPPED

    if entry == WHITE and exit_ == BROWN:
        return SCOPE_SOP

    return SCOPE_UNDECIDED


def scope_from_appearance(appearance: Any) -> str:
    """Recompute the scope from a stored ``appearance`` summary; UNDECIDED if unusable."""
    if not isinstance(appearance, Mapping):
        return SCOPE_UNDECIDED
    entry, exit_ = appearance.get("entry"), appearance.get("exit")
    if not isinstance(entry, Mapping) or not isinstance(exit_, Mapping):
        return SCOPE_UNDECIDED
    entry_colour, exit_colour = entry.get("colour"), exit_.get("colour")
    if entry_colour not in COLOURS or exit_colour not in COLOURS:
        return SCOPE_UNDECIDED
    return propose_scope(
        entry_colour, exit_colour, entry.get("fractions"), exit_.get("fractions")
    )


def _as_fraction(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if 0.0 <= number <= 1.0 else None
