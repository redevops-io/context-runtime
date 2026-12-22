from decimal import Decimal

import pytest

from context_runtime.execution.quantities import Quantity as Q
from context_runtime.execution.quantities import resolve_quantity as resolve


def test_recurring():
    assert resolve(Q(1200, "flow", "annual"), Q(0, "flow", "monthly")) == 100
    assert resolve(Q(-2, "flow", "monthly"), Q(50, "flow", "annual"), "add") == 26


def test_changes():
    assert resolve(Q(10, "percent"), Q(5, "percent"), "relative") == Decimal("5.5")
    assert resolve(Q(10, "percent"), Q(5, "percent"), "add") == 15
    assert resolve(Q(-10, "percent"), Q(500, "balance"), "relative") == 450
    assert resolve(Q("2024-02-29", "date"), Q("2025-02-28", "date")) == "2024-02-29"


@pytest.mark.parametrize(
    ("x", "y"),
    [
        (Q(2026, "tax_year"), Q(10, "age")),
        (Q(30, "balance"), Q(30, "flow", "once")),
        (Q(10, "flow", "once"), Q(1, "flow", "monthly")),
        (Q(10, "balance", currency="EUR"), Q(1, "balance")),
        (Q(3, "percent", basis="real"), Q(4, "percent", basis="nominal")),
        (Q("2026-02-29", "date"), Q(2026, "tax_year")),
        (Q(False, "number"), Q(1, "number")),
        (Q(float("inf"), "percent"), Q(1, "percent")),
    ],
)
def test_invalid(x, y):
    with pytest.raises(ValueError):
        resolve(x, y)
