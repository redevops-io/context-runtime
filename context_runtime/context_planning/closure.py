"""Dependency closure: "a kept item's dependency is kept whole, or reported missing". See docs/dependency-closure.md.

Three pieces, deliberately separate:

* :func:`verify_dependencies` is a pure function that needs no provider: given what was kept and who depends on whom it
  reports the dependencies that are missing. It is the guarantee ("every dependency of a kept item is kept or listed as
  missing"); nothing else is allowed to weaken it.
* :func:`all_dependencies` and :class:`ExplicitEdgeClosure` compute what a seed needs over caller-supplied edges,
  deterministically. No extractor, no model, no store.
* :func:`dependencies_from_edges` turns ``aos.graph/v1`` edges (``runtime_contracts.graph.Edge``) of one scope into the
  dependency map the other three read, orienting each relation type explicitly. It reads the edges by attribute and never
  imports the contracts.

Orientation of the map: an entry ``depends_on[a] = (b, ...)`` means "a depends on b". ``dependencies(seed)`` returns what
``seed`` needs, nearest first, as many as fit the token budget; it never returns the seed or a ref without a token count.
"""
from __future__ import annotations

import enum
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from types import MappingProxyType
from typing import Any, Iterable, Mapping, Protocol, Sequence, runtime_checkable

#: Breadth-first hop limit used when the caller names none. ``hops=None`` means unbounded.
DEFAULT_HOPS = 64

#: The relation type that is never part of a closure (``core.unknown`` and its legacy alias), whatever a caller lists.
NEVER_IN_CLOSURE = frozenset({"core.unknown", "UNKNOWN"})

DependencyMap = Mapping[str, Sequence[str]]


class Orientation(str, enum.Enum):
    """Which endpoint of an edge ``src -> dst`` needs the other to be read correctly."""

    FORWARD = "forward"        # src needs dst
    REVERSE = "reverse"        # dst needs src
    SYMMETRIC = "symmetric"    # each needs the other


_F, _R, _S = Orientation.FORWARD, Orientation.REVERSE, Orientation.SYMMETRIC

#: Orientation of every closure type of the runtime-contracts v0.3.18 core vocabulary, read from its documented meaning.
#: A qualifier (condition, exception, survival) and a definition are needed BY what they qualify or define, so those edges
#: run from the dependency to the dependent and are REVERSE. ``covered_by_test`` is SYMMETRIC: a change to the subject
#: needs its tests, and a test is read against the code it covers.
CORE_ORIENTATION: Mapping[str, Orientation] = MappingProxyType({
    "core.depends_on": _F,          # subject cannot proceed until the object is satisfied
    "core.derived_from": _F,        # subject was produced from the object
    "core.calls": _F,               # subject calls the object
    "core.instantiates": _F,        # subject instantiates the object
    "core.implements": _F,          # subject implements the object
    "core.type_of": _F,             # subject has the object as its type
    "core.covered_by_test": _S,     # subject is covered by the object (a test)
    "core.defines": _R,             # subject defines the object (a term): the term needs its definition
    "core.uses_defined_term": _F,   # subject uses a term the object defines
    "core.cross_references": _F,    # subject refers to the object
    "core.exception_to": _R,        # subject is an exception to the object: the object needs its exceptions
    "core.condition_of": _R,        # subject is a condition of the object: the object needs its conditions
    "core.survives": _R,            # subject survives termination of the object: the object needs its survival terms
    "core.semantic_effect": _F,     # a change to the object alters the meaning or effect of the subject
})


@runtime_checkable
class ClosureProvider(Protocol):
    """Chooses the dependencies of ``seed`` to keep under ``budget`` tokens. ``namespace`` is the caller's tenant or scope
    key, passed through so a provider backed by shared state can refuse a mismatch; it never widens what is read."""

    name: str

    def dependencies(self, seed: str, depends_on: DependencyMap, tokens: Mapping[str, int], budget: int,
                     hops: int | None = DEFAULT_HOPS, *, namespace: str | None = None) -> list[str]: ...


def _check_hops(hops: Any) -> int | None:
    if hops is None:
        return None
    if isinstance(hops, bool) or not isinstance(hops, int):
        raise TypeError(f"hops must be an int >= 0 or None (unbounded), got {type(hops).__name__}")
    if hops < 0:
        raise ValueError(f"hops must be >= 0 or None (unbounded), got {hops}")
    return hops


def all_dependencies(seed: str, depends_on: DependencyMap, hops: int | None = DEFAULT_HOPS) -> list[str]:
    """Every transitive dependency of ``seed`` within ``hops`` edges, known or not, breadth-first, nearest first.

    Pure and cycle-safe (each ref is visited once); the seed is never in the result. ``hops=None`` follows every edge
    (unbounded); ``hops=0`` follows none. Within one hop the order is the order of each ref's entry in ``depends_on``.
    A closure cut by ``hops`` is not reported here: :func:`verify_dependencies` reports the edges it left open."""
    limit = _check_hops(hops)
    out: list[str] = []
    seen = {seed}
    frontier = [seed]
    depth = 0
    while frontier and (limit is None or depth < limit):
        nxt: list[str] = []
        for n in frontier:
            for d in depends_on.get(n, ()):
                if d not in seen:
                    seen.add(d)
                    out.append(d)
                    nxt.append(d)
        frontier = nxt
        depth += 1
    return out


def verify_dependencies(kept: Sequence[str], depends_on: DependencyMap,
                        partial: Sequence[str] = ()) -> tuple[tuple[str, str], ...]:
    """The ``(item, dependency)`` pairs where ``item`` is kept but its direct dependency is not kept whole. Empty = closed.

    ``partial`` names the kept items that were kept only in part (an excerpt). It must be a subset of ``kept``
    (``ValueError`` otherwise), so an excerpted item is always checked as a dependent too. A dependency that was kept only
    in part does NOT satisfy the edge: an excerpt can omit exactly what the dependent item needs. Only direct edges are
    checked: if every kept item's direct dependencies are kept whole, the kept set is closed under the relation.
    Each pair is reported once, in the order of ``kept`` and then of the map entry."""
    keep, part = set(kept), set(partial)
    stray = part - keep
    if stray:
        raise ValueError(f"partial must be a subset of kept; not kept: {sorted(stray)}")
    out: dict[tuple[str, str], None] = {}
    for a in dict.fromkeys(kept):
        for d in depends_on.get(a, ()):
            if d not in keep or d in part:
                out[(a, d)] = None
    return tuple(out)


class ExplicitEdgeClosure:
    """The built-in provider: breadth-first over the supplied map, nearest first, filled into the token budget.

    A dependency is whole or absent: one with no token count (never supplied) or one too large for what is left is
    skipped, and a smaller later one may still fit. What is skipped is reported by :func:`verify_dependencies`."""

    name = "explicit-edges"

    def dependencies(self, seed: str, depends_on: DependencyMap, tokens: Mapping[str, int], budget: int,
                     hops: int | None = DEFAULT_HOPS, *, namespace: str | None = None) -> list[str]:
        out: list[str] = []
        spent = 0
        for d in all_dependencies(seed, depends_on, hops):
            if d not in tokens:
                continue
            t = tokens[d]
            if t < 0:
                raise ValueError(f"token count for {d!r} is negative ({t})")
            if spent + t > budget:
                continue
            out.append(d)
            spent += t
        return out


# ─────────────────────────────────────────── aos.graph/v1 edges ───────────────────────────────────────────

@dataclass(frozen=True)
class ExcludedEdge:
    """A closure-type edge of the scope that did not enter the map, and the dependency pairs it would have added."""

    relation_type: str
    src: str
    dst: str
    reason: str                                   # "pending_review" | "outside_valid_time"
    needs: tuple[tuple[str, str], ...]            # (dependent, dependency) pairs, oriented


@dataclass(frozen=True)
class EdgeDependencies:
    """What :func:`dependencies_from_edges` built, and what it left out on purpose.

    ``pending`` (edges awaiting review) and ``outside_valid_time`` (edges whose validity window excludes ``as_of``) are
    reported, never invisible: a resolver can mark what they touch as unresolved instead of closed. ``other_scopes`` counts
    the edges of other scopes that were ignored."""

    depends_on: Mapping[str, tuple[str, ...]]
    pending: tuple[ExcludedEdge, ...] = ()
    outside_valid_time: tuple[ExcludedEdge, ...] = ()
    other_scopes: int = 0
    as_of: str | None = None
    orientation: Mapping[str, Orientation] = field(default_factory=dict)


def _scope_key(scope: Any, what: str) -> tuple[str, str, str]:
    """(tenant, kind, subject) of a ``GraphScope`` (via its ``ref``) or a ``ScopeRef``; anything else is refused."""
    ref = getattr(scope, "ref", scope)
    if ref is None or isinstance(ref, (str, bytes, Mapping)):
        raise TypeError(f"{what} must be a GraphScope or ScopeRef (tenant, kind, subject), got {type(scope).__name__}")
    try:
        tenant, kind, subject = ref.tenant, ref.kind, ref.subject
    except AttributeError:
        raise TypeError(f"{what} must be a GraphScope or ScopeRef (tenant, kind, subject), "
                        f"got {type(scope).__name__}") from None
    kind = getattr(kind, "value", kind)
    if not all(isinstance(x, str) and x for x in (tenant, kind, subject)):
        raise ValueError(f"{what} needs a non-empty tenant, kind and subject")
    return tenant, kind, subject


_TS = re.compile(r"^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})(?:\.(\d{1,9}))?Z$")


def _instant(value: str, what: str) -> datetime:
    m = _TS.match(value) if isinstance(value, str) else None
    if not m:
        raise ValueError(f"{what} must be a UTC instant like 2026-01-31T12:00:00Z, got {value!r}")
    y, mo, d, h, mi, s = (int(g) for g in m.groups()[:6])
    micro = int((m.group(7) or "0")[:6].ljust(6, "0"))
    return datetime(y, mo, d, h, mi, s, micro, tzinfo=timezone.utc)


def _orientations(closure_types: Iterable[str], orientation: Mapping[str, Any] | None) -> dict[str, Orientation]:
    types = list(dict.fromkeys(closure_types))
    bad = sorted(set(types) & NEVER_IN_CLOSURE)
    if bad:
        raise ValueError(f"{bad} is never part of a closure")
    table = {**CORE_ORIENTATION, **{k: Orientation(v) for k, v in (orientation or {}).items()}}
    unknown = [t for t in types if t not in table]
    if unknown:
        raise ValueError(f"no known orientation for closure type(s) {unknown}; pass orientation={{type: 'forward' | "
                         "'reverse' | 'symmetric'}} (an x-<domain> vocabulary must supply its own)")
    return {t: table[t] for t in types}


def _pairs(o: Orientation, src: str, dst: str) -> tuple[tuple[str, str], ...]:
    if o is Orientation.FORWARD:
        return ((src, dst),)
    if o is Orientation.REVERSE:
        return ((dst, src),)
    return ((src, dst), (dst, src))


def dependencies_from_edges(edges: Iterable[Any], *, closure_types: Iterable[str], scope: Any,
                            orientation: Mapping[str, Any] | None = None, as_of: str | None = None) -> EdgeDependencies:
    """The dependency map of the ``aos.graph/v1`` edges of ``scope`` whose relation type is in ``closure_types``.

    * ``edges``: objects with ``relation_type``, ``src``, ``dst``, ``status`` and ``provenance.scope`` (and optionally
      ``id`` and ``provenance.valid_from``/``valid_to``), as ``runtime_contracts.graph.Edge`` has. Pass them normalized
      (``Vocabulary.normalize_edge``): relation types are compared by exact name.
    * ``closure_types``: the relation types that participate in closure, normally ``Vocabulary.closure_types()``. Listing
      ``core.unknown`` is refused.
    * ``orientation``: ``{relation_type: "forward" | "reverse" | "symmetric"}``, merged over :data:`CORE_ORIENTATION`.
      A closure type with no known orientation raises ``ValueError``: an ``x-<domain>`` vocabulary must supply it.
    * ``scope``: a ``GraphScope`` or ``ScopeRef``; anything else raises. Edges of any other scope are ignored and counted.
    * ``as_of``: a UTC instant. When given, an edge counts only if ``valid_from <= as_of < valid_to`` (an empty bound is
      open); the others are reported in ``outside_valid_time``. When ``None`` validity windows are not applied.

    Edges whose ``status`` is not active (a claim awaiting review) are reported in ``pending`` and add nothing to the map.
    Order: edges are taken by edge id (a content hash, the same in every provider), so the result does not depend on the
    order of ``edges``; a repeated pair is kept once.
    """
    # SEAM (runtime-contracts x-contracts vocabulary): its closure types arrive through ``closure_types`` and their
    # orientation through ``orientation``; nothing here depends on that vocabulary being released.
    table = _orientations(closure_types, orientation)
    want = _scope_key(scope, "scope")
    when = None if as_of is None else _instant(as_of, "as_of")

    def order(e: Any) -> tuple[str, str, str, str]:
        return (str(getattr(e, "id", "")), e.relation_type, e.src, e.dst)

    out: dict[str, dict[str, None]] = {}
    pending: list[ExcludedEdge] = []
    expired: list[ExcludedEdge] = []
    others = 0
    for e in sorted(edges, key=order):
        o = table.get(e.relation_type)
        if o is None:
            continue
        if _scope_key(e.provenance.scope, "edge scope") != want:
            others += 1
            continue
        pairs = _pairs(o, e.src, e.dst)
        status = getattr(e, "status", "active")
        if getattr(status, "value", status) != "active":
            pending.append(ExcludedEdge(e.relation_type, e.src, e.dst, "pending_review", pairs))
            continue
        if when is not None:
            lo = getattr(e.provenance, "valid_from", "") or ""
            hi = getattr(e.provenance, "valid_to", "") or ""
            if (lo and _instant(lo, "valid_from") > when) or (hi and when >= _instant(hi, "valid_to")):
                expired.append(ExcludedEdge(e.relation_type, e.src, e.dst, "outside_valid_time", pairs))
                continue
        for a, b in pairs:
            if a != b:
                out.setdefault(a, {})[b] = None
    return EdgeDependencies({k: tuple(v) for k, v in out.items()}, tuple(pending), tuple(expired), others, as_of,
                            MappingProxyType(table))
