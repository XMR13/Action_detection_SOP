"""
Roll scope rule: decide from the roll's entry and exit colour whether a session belongs
to the wrapping SOP. Pure Python (no cv2/numpy) so the website can import it.

The runner measures colour (``roll_appearance``) and stores ``appearance`` in
checklist.json. The website recomputes the scope from those stored colours and
fractions with ``scope_from_appearance``, so older sessions get the current rule too.

Rules (decided with the user, 7-9 Dec 2026):
- white in  -> white out          : EXCLUDE_BASE_PAPER (base paper never wrapped here,
                                     cleaned/labelled or not; no exceptions)
- white in  -> brown/blue out     : SOP (wrapped at this station, blue included)
- blue in   -> blue out           : EXCLUDE_BLUE_PREWRAPPED
- unclear in (blue > white) -> blue out : EXCLUDE_BLUE_PREWRAPPED (blue rolls read
                                     blue 0.23-0.30 on entry, just under the 0.30
                                     dominant threshold; blue wrapped here enters white)
- brown/blue in -> white out      : NEEDS_REVIEW_UNWRAPPED (a person decides)
- anything else (brown->brown, unclear) : UNDECIDED (keep the machine verdict)
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

WHITE, BROWN, BLUE, UNCLEAR = "white", "brown", "blue", "unclear"
COLOURS = frozenset({WHITE, BROWN, BLUE, UNCLEAR})

SCOPE_SOP = "SOP"
SCOPE_EXCLUDE_BASE_PAPER = "EXCLUDE_BASE_PAPER"
SCOPE_EXCLUDE_BLUE_PREWRAPPED = "EXCLUDE_BLUE_PREWRAPPED"
SCOPE_NEEDS_REVIEW_UNWRAPPED = "NEEDS_REVIEW_UNWRAPPED"
SCOPE_UNDECIDED = "UNDECIDED"


def _entry_leans_blue(entry_fractions: Optional[Mapping[str, Any]]) -> bool:
    if not isinstance(entry_fractions, Mapping):
        return False
    blue = _as_fraction(entry_fractions.get("blue"))
    white = _as_fraction(entry_fractions.get("white"))
    return blue is not None and white is not None and blue > white


def propose_scope(entry: str, exit_: str, entry_fractions: Optional[Mapping[str, Any]] = None) -> str:
    """Map entry/exit colours (plus entry fractions for the blue rule) to a scope."""
    if exit_ == WHITE:
        if entry == WHITE:
            return SCOPE_EXCLUDE_BASE_PAPER
        if entry in (BROWN, BLUE):
            return SCOPE_NEEDS_REVIEW_UNWRAPPED
        return SCOPE_UNDECIDED
    if exit_ == BLUE and (entry == BLUE or (entry == UNCLEAR and _entry_leans_blue(entry_fractions))):
        return SCOPE_EXCLUDE_BLUE_PREWRAPPED
    if entry == WHITE and exit_ in (BROWN, BLUE):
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
    return propose_scope(entry_colour, exit_colour, entry.get("fractions"))


def _as_fraction(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if 0.0 <= number <= 1.0 else None
