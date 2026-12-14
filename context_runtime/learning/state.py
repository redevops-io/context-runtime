"""Versioned learned-state files, and quarantine of every file that is not one.

A learned-state file (a bandit policy, a quality ledger, a calibration map) is written as::

    {"cr_learned_state": {"format": "context-runtime.learned-state", "schema_version": 1, "kind": "bandit-policy",
                          "created_by": "context-runtime 0.7.3", "scope": {...}, "approval": {"status": "unapproved"}},
     "state": {...}}

``scope`` says what the state was learned for (the learner, the tenant, and model or strategy versions where the writer
knows them). ``approval`` says whether an operator approved it to drive selection: a learner writes ``unapproved``, and only
``approve`` (``python -m context_runtime.learning.admin approve``) changes that.

``read`` is how a learner loads one. A file without the header (every file written before it existed), one that cannot be
parsed, one of another kind, schema or scope, and, where the caller requires approval, one that is not approved, is
QUARANTINED: it is not loaded, it is left in place byte for byte (never renamed, rewritten or deleted), the learner that owns
the path does not write over it, and it is reported: one warning in the log and a count in ``quarantined()``, which the
control plane shows in ``/health``.
"""
from __future__ import annotations

import json
import logging
import threading
from datetime import UTC, datetime

_log = logging.getLogger("context_runtime.learning")

FORMAT = "context-runtime.learned-state"
SCHEMA_VERSION = 1
HEADER = "cr_learned_state"
APPROVED, UNAPPROVED = "approved", "unapproved"

_lock = threading.Lock()
_quarantined: dict[str, str] = {}          # path -> reason, for this process
_unpersisted: set[str] = set()             # quarantined paths a learner has already been told it cannot write


class Quarantined(Exception):
    """The file is not loaded. ``reason`` says why (it names no content of the file)."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def created_by() -> str:
    try:
        from importlib.metadata import version
        return f"context-runtime {version('context-runtime')}"
    except Exception:                                                # noqa: BLE001 — a source checkout without metadata
        return "context-runtime (unknown version)"


def header(kind: str, scope: dict | None = None) -> dict:
    """The header a learner writes for new state: unapproved, scoped to what it was learned for."""
    return {"format": FORMAT, "schema_version": SCHEMA_VERSION, "kind": kind, "created_by": created_by(),
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "scope": dict(scope or {}), "approval": {"status": UNAPPROVED}}


def dumps(head: dict, state_json: str) -> str:
    """The file text for already-serialized state under ``head``."""
    return f'{{"{HEADER}": {json.dumps(head, sort_keys=True)}, "state": {state_json}}}'


def check(raw, *, kind: str, scope: dict | None = None, require_approved: bool = False) -> tuple[dict, dict]:
    """(state, header) of a parsed file, or ``Quarantined``. ``scope``: what the loader is, key by key; a key whose value is
    None is not checked. A header that lacks a key the loader checks is a different scope."""
    if not isinstance(raw, dict) or HEADER not in raw:
        raise Quarantined("legacy: no versioned header")
    head, state = raw.get(HEADER), raw.get("state")
    if not isinstance(head, dict) or head.get("format") != FORMAT:
        raise Quarantined("incompatible: not a learned-state header")
    if head.get("schema_version") != SCHEMA_VERSION:
        raise Quarantined(f"incompatible: schema version {head.get('schema_version')!r}, this version reads {SCHEMA_VERSION}")
    if head.get("kind") != kind:
        raise Quarantined(f"incompatible: {head.get('kind')!r} state, expected {kind!r}")
    have = head.get("scope") if isinstance(head.get("scope"), dict) else {}
    for key, want in (scope or {}).items():
        if want is not None and have.get(key) != want:
            raise Quarantined(f"incompatible scope: {key}")
    approval = head.get("approval") if isinstance(head.get("approval"), dict) else {}
    if require_approved and approval.get("status") != APPROVED:
        raise Quarantined("unapproved: no operator approved this state to drive selection")
    if not isinstance(state, dict):
        raise Quarantined("incompatible: no state object")
    return state, head


def read(path, *, kind: str, scope: dict | None = None, require_approved: bool = False) -> tuple[dict, dict] | None:
    """Load a learned-state file: (state, header), None when there is no file, or ``Quarantined`` (already recorded and
    logged) when it may not be used. Reading never changes the file."""
    import os
    path = str(path)
    if not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as fh:
            raw = json.load(fh)
    except Exception as exc:                                         # noqa: BLE001
        raise _record(path, f"unreadable: {type(exc).__name__}") from None
    try:
        got = check(raw, kind=kind, scope=scope, require_approved=require_approved)
    except Quarantined as q:
        raise _record(path, q.reason) from None
    with _lock:                       # loaded now (approved since, say): it is no longer reported as quarantined
        _quarantined.pop(path, None)
    return got


def _record(path: str, reason: str) -> Quarantined:
    with _lock:
        first = _quarantined.get(path) != reason
        _quarantined[path] = reason
    if first:
        _log.warning("learned state %s is quarantined (%s): it is not loaded, it is left in place unchanged, and nothing "
                     "will be written over it", path, reason)
    return Quarantined(reason)


def warn_not_persisted(path, reason: str, *, learner: str) -> None:
    """Say, once per file and loudly, that a learner is learning but cannot keep what it learns: the file it would write
    is quarantined, so nothing is written over it and what is learned now is lost at the next restart."""
    path = str(path)
    if path in _unpersisted:
        return
    _unpersisted.add(path)
    _log.error("%s is LEARNING IN MEMORY ONLY: its learned-state file %s is quarantined (%s), so nothing it learns is "
               "persisted and all of it is lost at restart. Approve or move the file, or point the state directory at a "
               "new one, then restart.", learner, path, reason)


def quarantine(path, reason: str) -> Quarantined:
    """Record (and log once) a file its learner found unusable after reading it, e.g. a header with a damaged body."""
    return _record(str(path), reason)


def quarantined() -> list[dict]:
    """Every learned-state file this process found and did not load: [{"path", "reason"}]."""
    with _lock:
        return [{"path": p, "reason": r} for p, r in sorted(_quarantined.items())]


def approve(path, *, by: str, kind: str | None = None) -> dict:
    """Mark a versioned learned-state file as approved to drive selection; returns its new header. ``by`` names who
    approved it; ``kind``, when given, must match the header's. A file without the header cannot be approved: it stays
    quarantined (it is never adopted or rewritten). Stop the service that uses the file first: a running learner writes
    its state back as unapproved."""
    from ..platform_services import atomic_write
    if not by or not str(by).strip():
        raise ValueError("an approval names who approved it")
    with open(path, encoding="utf-8") as fh:
        raw = json.load(fh)
    own = (raw.get(HEADER) or {}).get("kind") if isinstance(raw, dict) and isinstance(raw.get(HEADER), dict) else None
    state, head = check(raw, kind=kind or own or "")                 # legacy or incompatible: Quarantined, file untouched
    head = {**head, "approval": {"status": APPROVED, "by": str(by)[:200],
                                 "at": datetime.now(UTC).isoformat(timespec="seconds")}}
    atomic_write(path, dumps(head, json.dumps(state)))
    return head


__all__ = ["APPROVED", "UNAPPROVED", "FORMAT", "SCHEMA_VERSION", "Quarantined", "approve", "check", "dumps", "header",
           "quarantine", "quarantined", "read"]
