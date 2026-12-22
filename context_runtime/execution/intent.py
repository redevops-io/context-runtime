"""Domain-neutral reconciliation of time quantities and edits before tool execution."""

import re
from collections.abc import Mapping, Sequence
from typing import Literal

from .composition import Unresolved


def year_role(masked: str, slot: str, value: float) -> Literal["duration", "calendar", "unknown"]:
    """Use an explicit unit on the value, never a planner field name alone."""
    parts = re.split(r"\b" + re.escape(slot) + r"\b", masked.casefold())
    if len(parts) != 2 or type(value) not in (int, float):
        raise Unresolved("expected one numeric slot")
    left, right = parts
    elapsed = bool(re.match(r"[\s‐‑–-]+years?\b(?![\s-]+old\b)", right))
    calendar = bool(re.search(r"\byear\s*$", left))
    if elapsed and (calendar or value <= 0 or value >= 1000):
        raise Unresolved("conflicting duration and calendar evidence")
    if elapsed:
        return "duration"
    if 1000 <= value <= 9999 and int(value) == value:
        return "calendar"
    return "unknown"


def edit_target(
    existing: Sequence[Mapping[str, object]],
    changes: Mapping[str, object],
    *,
    preserve: bool,
    additional_outcome: bool,
) -> int | None:
    """Only route a continuity request back to a unique existing input owner."""
    if not preserve or additional_outcome or not changes:
        return None
    owners = [i for i, inputs in enumerate(existing) if changes.keys() <= inputs.keys()]
    if len(owners) > 1:
        raise Unresolved("more than one step owns the requested edit")
    return owners[0] if owners else None
