"""Resolve structured semantic bindings against caller-owned values.

Values are in whole currency units or percentage points. Frequency conversion
assumes uniform recurring cash flows. The caller controls rounding and limits.
"""

from dataclasses import dataclass
from datetime import date
from decimal import Decimal


@dataclass(frozen=True)
class Quantity:
    value: int | float | Decimal | str
    kind: str
    period: str = "none"
    basis: str = "none"
    currency: str = "USD"

    def checked(self) -> Decimal | str:
        if self.kind not in ("balance", "flow", "percent", "age", "tax_year", "date", "number"):
            raise ValueError("Unknown semantic kind")
        periods = ("monthly", "annual", "once") if self.kind == "flow" else ("none",)
        if self.period not in periods or self.basis not in ("none", "real", "nominal"):
            raise ValueError("Invalid period or basis")
        if self.kind in ("flow", "balance"):
            c = self.currency
            if (
                not isinstance(c, str)
                or len(c) != 3
                or not c.isascii()
                or not c.isalpha()
                or not c.isupper()
            ):
                raise ValueError("Expected three-letter currency")
        if self.kind == "date":
            if (
                not isinstance(self.value, str)
                or date.fromisoformat(self.value).isoformat() != self.value
            ):
                raise ValueError("Expected ISO calendar date")
            return self.value
        if type(self.value) not in (int, float, Decimal):
            raise ValueError("Expected numeric value")
        n = Decimal(str(self.value))
        if not n.is_finite():
            raise ValueError("Expected finite value")
        if self.kind in ("age", "tax_year") and (
            n != n.to_integral_value() or not 0 <= n <= 9999 or self.kind == "tax_year" and n < 1
        ):
            raise ValueError("Invalid age or tax year")
        return n


def resolve_quantity(source: Quantity, target: Quantity, change: str = "set") -> Decimal | str:
    """Apply a replacement, signed absolute offset or signed relative percent."""
    x, base = source.checked(), target.checked()
    if change == "relative":
        if (
            source.kind != "percent"
            or source.basis != "none"
            or target.kind in ("age", "tax_year", "date")
        ):
            raise ValueError("Expected a relative percentage on a measured value")
        return base * (1 + x / 100)
    if source.kind != target.kind or source.basis != target.basis:
        raise ValueError("Incompatible role or price basis")
    if source.kind in ("flow", "balance") and source.currency != target.currency:
        raise ValueError("Currency conversion requires an explicit rate")
    if source.period != target.period:
        if "once" in (source.period, target.period):
            raise ValueError("One-time and recurring amounts are distinct")
        x = x * 12 if source.period == "monthly" else x / 12
    if change == "set":
        return x
    if change == "add" and target.kind not in ("age", "tax_year", "date"):
        return base + x
    raise ValueError("Unsupported change for this quantity")
