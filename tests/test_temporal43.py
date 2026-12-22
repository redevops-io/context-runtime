import json

import pytest

from context_runtime.constraints.temporal import extract_wait


def evidence(**kwargs):
    data = dict(
        tenant="a",
        action="case:1",
        source_id="ref",
        trigger="2026-12-28T12:00:00+00:00",
        elapsed_days=5,
    )
    return json.dumps(data | kwargs, sort_keys=True, separators=(",", ":")).encode()


def test_source_binding():
    src = evidence()
    assert extract_wait(src, src.__eq__)["not_before"] == "2027-01-02T12:00:00+00:00"
    with pytest.raises(ValueError):
        extract_wait(evidence(elapsed_days=1), src.__eq__)


@pytest.mark.parametrize(
    "edit",
    [
        dict(tenant=" "),
        dict(trigger="2026-12-20"),
        dict(elapsed_days=True),
        dict(elapsed_days=0),
        dict(unit="business"),
        dict(elapsed_days=1.5),
    ],
)
def test_refuse(edit):
    src = evidence(**edit)
    with pytest.raises(ValueError):
        extract_wait(src, src.__eq__)


def test_business_days_require_verified_complete_calendar():
    data = json.loads(evidence())
    del data["elapsed_days"]
    calendar = {
        "id": "demo",
        "zone": "America/New_York",
        "from": "2026-01-01",
        "through": "2027-03-31",
        "closures": ["2027-01-01"],
    }

    def run(trigger, days):
        raw = json.dumps(
            dict(data, trigger=trigger, business_days=days, calendar=calendar),
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
        return extract_wait(raw, raw.__eq__)["not_before"]

    assert run("2026-12-28T12:00:00+00:00", 5) == "2027-01-05T12:00:00+00:00"
    assert run("2026-03-06T15:00:00+00:00", 1) == "2026-03-09T14:00:00+00:00"
    with pytest.raises(ValueError):
        run("2027-03-31T15:00:00+00:00", 1)
    data["elapsed_days"] = 1
    with pytest.raises(ValueError):
        run("2026-12-28T12:00:00+00:00", 5)
