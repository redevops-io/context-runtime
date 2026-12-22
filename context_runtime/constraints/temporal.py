"""Extract an elapsed-time floor from authenticated, structured source evidence."""

import json
from collections.abc import Callable
from datetime import UTC, datetime, timedelta


def extract_wait(source: bytes, verify: Callable[[bytes], bool]) -> dict[str, str]:
    """Verify canonical bytes using the application's independent evidence verifier.

    The verifier authenticates source, tenant, action and trigger instant. A model
    cannot supply this verifier. Business days and calendar rules require separate
    semantics and are rejected. Preserve original evidence for Mission revalidation.
    """
    if type(source) is not bytes or verify(source) is not True:
        raise ValueError("unverified evidence")
    data = json.loads(source.decode("utf-8"))
    if not isinstance(data, dict) or set(data) != {
        "tenant",
        "action",
        "trigger",
        "elapsed_days",
        "source_id",
    }:
        raise ValueError("unsupported evidence schema")
    if json.dumps(data, sort_keys=True, separators=(",", ":")).encode() != source:
        raise ValueError("canonical source required")
    for field in ("tenant", "action", "source_id", "trigger"):
        value = data[field]
        if not isinstance(value, str) or not value.strip() or value.strip() != value:
            raise ValueError(field)
    days = data["elapsed_days"]
    if type(days) is not int or not 1 <= days <= 36500:
        raise ValueError("elapsed_days")
    start = datetime.fromisoformat(data["trigger"])
    if start.tzinfo is None or start.astimezone(UTC).isoformat() != data["trigger"]:
        raise ValueError("canonical UTC trigger required")
    return {
        "tenant": data["tenant"],
        "action": data["action"],
        "source_id": data["source_id"],
        "not_before": (start + timedelta(days=days)).isoformat(),
    }
