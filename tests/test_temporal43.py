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
