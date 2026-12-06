"""Dependency closure: "a kept item's dependency is kept whole, or reported missing". See docs/dependency-closure.md.

Three pieces, deliberately separate:

* :func:`verify_dependencies` is a pure function that needs no provider: given what was kept and who depends on whom it
  reports the dependencies that are missing. It is the guarantee ("every dependency of a kept item is kept or listed as
  missing"); nothing else is allowed to weaken it.
* :func:`all_dependencies` and :class:`ExplicitEdgeClosure` compute what a seed needs over caller-supplied edges,
  deterministically. No extractor, no model, no store.
* :func:`depends_on_from_edges` turns ``aos.graph/v1`` edges (``runtime_contracts.graph.Edge``) of one scope into the
  dependency map the other three read. It reads the edges by attribute and never imports the contracts.

Orientation: an entry ``depends_on[a] = (b, ...)`` means "a depends on b". ``dependencies(seed)`` returns what ``seed``
needs, nearest first, as many as fit the token budget; it never returns the seed or a ref without a token count.
"""
from __future__ import annotations

from typing import Any, Iterable, Mapping, Protocol, Sequence, runtime_checkable

#: Breadth-first hop limit used when the caller names none.
DEFAULT_HOPS = 64

#: The relation type that is never part of a closure (``core.unknown`` and its legacy alias), whatever a caller lists.
NEVER_IN_CLOSURE = frozenset({"core.unknown", "UNKNOWN"})

DependencyMap = Mapping[str, Sequence[str]]


@runtime_checkable
class ClosureProvider(Protocol):
    """Chooses the dependencies of ``seed`` to keep under ``budget`` tokens. ``namespace`` is the caller's tenant or scope
    key, passed through so a provider backed by shared state can refuse a mismatch; it never widens what is read."""

    name: str

    def dependencies(self, seed: str, depends_on: DependencyMap, tokens: Mapping[str, int], budget: int,
                     hops: int = DEFAULT_HOPS, *, namespace: str | None = None) -> list[str]: ...


def all_dependencies(seed: str, depends_on: DependencyMap, hops: int = DEFAULT_HOPS) -> list[str]:
    """Every transitive dependency of ``seed`` within ``hops`` edges, known or not, breadth-first in declaration order.

    Pure. Cycles terminate; the seed is never in the result. A negative ``hops`` is treated as 0 (nothing is followed).
    A closure cut by ``hops`` is not reported here: :func:`verify_dependencies` reports the edges it left open."""
    out: list[str] = []
    seen = {seed}
    frontier = [seed]
    for _ in range(max(0, hops)):
        nxt: list[str] = []
        for n in frontier:
            for d in depends_on.get(n, ()):
                if d not in seen:
                    seen.add(d)
                    out.append(d)
                    nxt.append(d)
        frontier = nxt
        if not frontier:
            break
    return out


def verify_dependencies(kept: Sequence[str], depends_on: DependencyMap,
                        partial: Sequence[str] = ()) -> tuple[tuple[str, str], ...]:
    """The ``(item, dependency)`` pairs where ``item`` is kept but its direct dependency is not. Empty = closed.

    A dependency that was kept only in part (``partial``) does NOT satisfy the edge: an excerpt can omit exactly what the
    dependent item needs. Only direct edges are checked: if every kept item's direct dependencies are kept whole, the
    kept set is closed under the relation (transitivity follows because the dependencies are themselves kept items)."""
    keep, part = set(kept), set(partial)
    return tuple((a, d) for a in kept for d in depends_on.get(a, ()) if d not in keep or d in part)


class ExplicitEdgeClosure:
    """The built-in provider: breadth-first over the supplied map, nearest first, filled into the token budget.

    A dependency is whole or absent: one with no token count (never supplied) or one too large for what is left is
    skipped, and a smaller later one may still fit. What is skipped is reported by :func:`verify_dependencies`."""

    name = "explicit-edges"

    def dependencies(self, seed: str, depends_on: DependencyMap, tokens: Mapping[str, int], budget: int,
                     hops: int = DEFAULT_HOPS, *, namespace: str | None = None) -> list[str]:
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


def _scope_key(scope: Any) -> Any:
    """A ``GraphScope`` is compared by its ``ScopeRef``; a ``ScopeRef`` (or anything else) as given."""
    return getattr(scope, "ref", scope)


def depends_on_from_edges(edges: Iterable[Any], *, closure_types: Iterable[str], scope: Any) -> dict[str, tuple[str, ...]]:
    """The dependency map of the ``aos.graph/v1`` edges of ``scope`` whose relation type is in ``closure_types``.

    * ``edges``: objects with ``relation_type``, ``src``, ``dst``, ``status`` and ``provenance.scope``, as
      ``runtime_contracts.graph.Edge`` has (e.g. ``TraversalResult.edges``). Pass them normalized
      (``Vocabulary.normalize_edge``): relation types are compared by exact name.
    * ``closure_types``: the relation types that participate in closure, normally ``Vocabulary.closure_types()``. Listing
      ``core.unknown`` is refused; it is never part of a closure.
    * ``scope``: a ``GraphScope`` or ``ScopeRef``. Required: an edge of any other scope is ignored, so a map is never built
      across scopes by accident.

    An edge ``src -> dst`` becomes "src depends on dst". Edges whose ``status`` is not active (an imported claim awaiting
    review) are ignored. Order: first appearance in ``edges``; a repeated edge is kept once.
    """
    # SEAM (P1, runtime-contracts): the x-contracts vocabulary document extends Vocabulary; its closure types arrive here
    # through ``closure_types`` (``Vocabulary.extended(doc).closure_types()``) with no change to this function. Per-type
    # orientation other than src -> dst, and valid-time (``as_of``) filtering, are decided there and are not applied here.
    types = frozenset(closure_types)
    bad = types & NEVER_IN_CLOSURE
    if bad:
        raise ValueError(f"{sorted(bad)} is never part of a closure")
    want = _scope_key(scope)
    out: dict[str, list[str]] = {}
    for e in edges:
        if e.relation_type not in types:
            continue
        status = getattr(e, "status", "active")
        if getattr(status, "value", status) != "active":
            continue
        if _scope_key(e.provenance.scope) != want:
            continue
        ds = out.setdefault(e.src, [])
        if e.dst not in ds:
            ds.append(e.dst)
    return {k: tuple(v) for k, v in out.items()}
