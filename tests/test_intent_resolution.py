import pytest

from context_runtime.execution.composition import Unresolved
from context_runtime.execution.intent import edit_target, year_role


@pytest.mark.parametrize("text,n,expected", [
    ("contract v1-year term", 6, "duration"),
    ("for v1 years", 11, "duration"),
    ("calendar year v1", 2026, "calendar"),
    ("v1 years old", 69, "unknown"),
    ("v1 units", 4, "unknown"),
])
def test_role(text,n,expected):
    assert year_role(text, "v1", n) == expected


@pytest.mark.parametrize("text", ["v1 years", "v1 and v1", "v10 years"])
def test_conflicting_or_missing(text):
    with pytest.raises(Unresolved):
        year_role(text, "v1", 2027)


def test_edit():
    steps = [{"units": 3}, {"term": 4, "limit": 100}]
    def target(**kw):
        return edit_target(steps, {"term": 7}, **kw)
    assert target(preserve=True, additional_outcome=False)==1
    assert target(preserve=True, additional_outcome=True) is None
    assert target(preserve=False, additional_outcome=False) is None
    steps.append({"term": 2})
    with pytest.raises(Unresolved):
        target(preserve=True, additional_outcome=False)
