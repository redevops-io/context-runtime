"""Helpers of the contract-resolver tests: index document sets as registrations, link a reader scope, resolve, compare."""
from __future__ import annotations

import json
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from runtime_contracts.graph import ScopeKind, ScopeRef, compute_snapshot_id
from runtime_contracts.graph import x_contracts as X

from context_runtime.contracts import Document, build
from context_runtime.contracts.context import PassageRef, resolve_context
from context_runtime.contracts.scope import RegistrationFacts, ScopeSnapshot, link_scope

TENANT = "t1"
AT = "2026-12-06T00:00:00Z"


def scope_of(reg: str) -> ScopeRef:
    return ScopeRef(TENANT, ScopeKind.SESSION_DOCUMENT, reg)


def registration(reg: str, docs: Dict[str, str], **build_options) -> RegistrationFacts:
    """Index one registration as the indexer would and take its real snapshot id."""
    g = build(reg, [Document(p, t) for p, t in docs.items()], **build_options)
    s = scope_of(reg)
    nodes, edges, cov = g.items(s, recorded_at=AT)
    return RegistrationFacts.from_graph(g, s, compute_snapshot_id(s, edges, cov, nodes))


def link(regs: Dict[str, Dict[str, str]], readable: Optional[Sequence[str]] = None, **options) -> Tuple[X.ReaderScope, ScopeSnapshot]:
    names = sorted(readable if readable is not None else regs)
    reader = X.ReaderScope(tuple(scope_of(r) for r in names))
    return reader, link_scope(reader, [registration(r, regs[r]) for r in names], **options)


def family_key(snap: ScopeSnapshot, base_path: str) -> Optional[str]:
    """The family whose base document is ``base_path`` (a whole path, or its last components)."""
    return next((k for k in sorted(snap.families) if snap.instruments[k][1] == base_path
                 or snap.instruments[k][1].endswith("/" + base_path)), None)


def fact(snap: ScopeSnapshot, reader: X.ReaderScope, fam: Optional[str], key: str, as_of: str):
    sd = snap.slots.get((fam or "", key))
    if sd is None:
        return None
    return resolve_context([X.slot_ref(sd.family_ref, sd.key)], reader, as_of, snap).facts[0]


def whole_passages(snap: ScopeSnapshot, regs: Iterable[str]) -> List[PassageRef]:
    out = []
    for (reg, path), (_sha, text) in sorted(snap.documents.items()):
        if reg in regs and text:
            out.append(PassageRef(f"{reg}:{path}", reg, path, 0, len(text)))
    return out


def essence(f) -> tuple:
    """A fact without its snapshot and reader scope: what it says."""
    d = f.to_dict()
    d.pop("snapshot_id")
    d.pop("reader_scope")
    if "analysis" in d:
        d["analysis"].pop("analysed_at", None)                  # the time of the analysis, not what it says
    return json.dumps(d, sort_keys=True)


def outcome(f) -> tuple:
    """Status and value only (for comparisons across document names and registrations)."""
    if f is None:
        return ("no_slot", None)
    v = f.value
    return (f.status.value, json.dumps(v.value_key(), sort_keys=True) if v is not None else None)
