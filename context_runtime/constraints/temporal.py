"""Extract an elapsed or business-day floor from authenticated, structured source evidence."""

import json
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo


def extract_wait(source: bytes, verify: Callable[[bytes], bool]) -> dict[str, str]:
    """Verify canonical bytes using the application's independent evidence verifier.

    The verifier authenticates source, tenant, action and trigger instant. A model
    cannot supply this verifier. Business days require a verified calendar and local zone. Preserve original evidence for Mission revalidation.
    """
    if type(source) is not bytes or verify(source) is not True:
        raise ValueError("unverified evidence")
    data = json.loads(source.decode("utf-8"))
    common = {
        "tenant",
        "action",
        "trigger",
        "source_id",
    }
    if not isinstance(data, dict) or set(data) not in (
        common | {"elapsed_days"},
        common | {"business_days", "calendar"},
    ):
        raise ValueError("unsupported evidence schema")
    if json.dumps(data, sort_keys=True, separators=(",", ":")).encode() != source:
        raise ValueError("canonical source required")
    for field in ("tenant", "action", "source_id", "trigger"):
        value = data[field]
        if not isinstance(value, str) or not value.strip() or value.strip() != value:
            raise ValueError(field)
    days = data.get("elapsed_days", data.get("business_days"))
    if type(days) is not int or not 1 <= days <= 36500:
        raise ValueError("positive whole days required")
    start = datetime.fromisoformat(data["trigger"])
    if start.tzinfo is None or start.astimezone(UTC).isoformat() != data["trigger"]:
        raise ValueError("canonical UTC trigger required")
    deadline = start + timedelta(days=days)
    if "business_days" in data:
        deadline = _business_deadline(start, days, data["calendar"])
    return {
        "tenant": data["tenant"],
        "action": data["action"],
        "source_id": data["source_id"],
        "not_before": deadline.isoformat(),
    }


def _business_deadline(start, days, calendar):
    """Exclude the trigger date. Count Mon-Fri except explicit closures.
    Preserve local time across DST. Fail closed on unknown coverage or ambiguous wall times.
    The evidence verifier authenticates the named calendar and its completeness.
    """
    if not isinstance(calendar, dict) or set(calendar) != {
        "id",
        "zone",
        "from",
        "through",
        "closures",
    }:
        raise ValueError("complete business calendar required")
    if (
        not isinstance(calendar["id"], str)
        or not calendar["id"].strip()
        or not isinstance(calendar["closures"], list)
    ):
        raise ValueError("invalid calendar")
    zone = ZoneInfo(calendar["zone"])
    local = start.astimezone(zone)
    current = local.date()
    end = date.fromisoformat(calendar["through"])
    if current < date.fromisoformat(calendar["from"]):
        raise ValueError("calendar starts too late")
    closed = {date.fromisoformat(d) for d in calendar["closures"]}
    while days:
        current += timedelta(days=1)
        if current > end:
            raise ValueError("insufficient calendar coverage")
        if current.weekday() < 5 and current not in closed:
            days -= 1
    wall = datetime.combine(current, local.time(), tzinfo=zone)
    if wall.replace(fold=0).utcoffset() != wall.replace(fold=1).utcoffset():
        raise ValueError("ambiguous or nonexistent business time")
    return wall.astimezone(UTC)
