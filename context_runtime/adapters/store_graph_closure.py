"""``GraphClosureRetriever`` — any ``aos.graph/v1`` ``GraphProvider`` as a ``RetrieverPlugin``.

The planner's retrieval seam is ``search(query, k, method) -> list[Hit]``. This adapter exposes a graph provider through it
without changing the seam: the seeds are the graph nodes the question names, the traversal is one bounded, named,
parameterized query (or a bounded ``traverse`` over the closure relation types), and every hit carries the edge chain that
reached it (``meta["path"]``), the snapshot it was read from (``meta["snapshot_id"]``), the traversal's completeness
(``meta["completeness"]``) and the provenance of the edge (``version`` / ``content_hash`` / ``observed_at``), so a graph hit
is checkable exactly like a vector or BM25 hit.

What it claims and what it does not (the words are the contract's):

* ``exact``   - the traversal was exhaustive within its bounds over the edges STORED. A result cut by ``k`` is not exact.
* ``complete``- additionally every contributing source reports complete extraction for every requested relation type.
* ``semantic_verification`` is ``"not_claimed"`` in every receipt: exactness is not truth.
* It declares the ``exact`` capability only for a named query that declares ``declares_exact`` (or when told so explicitly),
  and the ``coverage`` capability always (completeness is derived from the provider's coverage records). It does not
  declare, and its providers do not implement, ``cypher`` or ``gremlin``.

The ``GraphScope`` is who the graph belongs to. ``scope`` may be one scope, a mapping tenant -> scope, or a function
tenant -> scope (None = this tenant has no graph). The planner never sees a principal: the Community port is scope-only.
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from typing import Any, Callable, Mapping, Sequence

from ..graphcontracts import graph_contracts
from ..planner.graph_strategy import GraphSnapshotMoved
from ..types import Hit, PluginInfo

GRAPH_CLOSURE = "graph.closure"
NOT_CLAIMED = "not_claimed"
MAX_RESOLVED_SEEDS = 8
_TOKEN = re.compile(r"[A-Za-z0-9_.#:/@-]+")
_TRAIL = ".,:;)(]['\"?!"


class GraphScopeUnavailable(LookupError):
    """The tenant has no graph bound (``scope`` resolved to nothing)."""


def default_seed_resolver(known: Callable[[str], bool]) -> Callable[[str], list[str]]:
    """Seeds = the tokens of the question that are nodes of the graph, in order of appearance (exact, case-sensitive match).
    A deployment with its own entity linker passes ``seed_resolver=`` instead."""
    def resolve(question: str) -> list[str]:
        seen: dict[str, None] = {}
        for raw in _TOKEN.findall(question or ""):
            tok = raw.strip(_TRAIL)
            if tok and tok not in seen and known(tok):
                seen[tok] = None
            if len(seen) >= MAX_RESOLVED_SEEDS:
                break
        return list(seen)
    return resolve


def _digest(obj: Any) -> str:
    return "sha256:" + hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class GraphClosureRetriever:
    """Expose a ``GraphProvider`` through ``RetrieverPlugin.search`` (see the module docstring)."""

    #: The router asks for the user's own words for these methods (seed resolution needs identifiers, not a sorted token set).
    natural_query_methods = frozenset({GRAPH_CLOSURE})

    def __init__(self, provider: Any, scope: Any, *, query: str | None = None,
                 relation_types: Sequence[str] | None = None, direction: str = "both", max_depth: int = 4,
                 max_nodes: int = 200, timeout_ms: int = 2_000, token_budget: int | None = None,
                 declare_exact: bool = False, seed_resolver: Callable[[str], Sequence[str]] | None = None,
                 provider_id: str | None = None, clock: Callable[[], float] = time.perf_counter):
        self._g = graph_contracts()
        self.provider = provider
        self.provider_id = provider_id or getattr(provider, "provider_id", type(provider).__name__)
        self._scope = scope
        self._query = query
        self._direction = direction
        self._max_depth, self._max_nodes, self._timeout_ms, self._token_budget = max_depth, max_nodes, timeout_ms, token_budget
        self._relation_types = tuple(relation_types) if relation_types else None
        self._seed_resolver = seed_resolver
        self._clock = clock
        self._lock = threading.Lock()
        self._size_cache: dict[str, int] = {}
        self._spec = None
        if query is not None:
            specs = {q.name: q for q in provider.named_queries()}
            if query not in specs:
                raise ValueError(f"the provider has no named query {query!r}; it offers {sorted(specs)}")
            self._spec = specs[query]
        self._exact_declared = bool(declare_exact or (self._spec is not None and self._spec.declares_exact))

    # ------------------------------------------------------------------ scope
    def _scope_for(self, tenant: str | None) -> Any | None:
        s = self._scope
        if isinstance(s, self._g.GraphScope):
            return s
        if isinstance(s, Mapping):
            return s.get(tenant)
        return s(tenant)

    @property
    def query_label(self) -> str:
        return self._query or "closure"

    # ------------------------------------------------------------------ what the planner may ask
    def info(self) -> PluginInfo:
        caps = {GRAPH_CLOSURE, "coverage"} | ({"exact"} if self._exact_declared else set())
        return PluginInfo(name=f"graph_closure[{self.provider_id}]", kind="retriever", capabilities=frozenset(caps))

    def graph_state(self, tenant: str | None = None) -> dict[str, Any] | None:
        """Identity of the graph this tenant would be answered from: provider, snapshot id, size, query. None = no graph."""
        scope = self._scope_for(tenant)
        if scope is None:
            return None
        try:
            snap = self.provider.snapshot_id(scope)
            size = self._size_cache.get(snap)
            if size is None:
                size = int(self.provider.stats(scope).edges)
                with self._lock:
                    self._size_cache = {snap: size}
        except self._g.ScopeNotFound:
            return None
        depth = self._spec.max_depth if self._spec is not None else self._max_depth
        return {"provider": self.provider_id, "snapshot_id": snap, "edges": size, "query": self.query_label,
                "max_depth": depth, "scope_kind": scope.kind.value}

    # ------------------------------------------------------------------ retrieval
    def search(self, query: str, k: int, method: str = GRAPH_CLOSURE) -> list[Hit]:
        return self.search_with_receipt(query, k, method)[0]

    def search_with_receipt(self, query: str, k: int, method: str = GRAPH_CLOSURE, *,
                            tenant: str | None = None) -> tuple[list[Hit], dict[str, Any]]:
        """Hits plus a receipt (provider, snapshot, query, parameters digest, exact, complete, truncation, gaps, timing).
        A provider error is not caught here: the planner demotes the candidate and says why."""
        if method != GRAPH_CLOSURE:
            raise ValueError(f"GraphClosureRetriever serves only {GRAPH_CLOSURE!r}, not {method!r}")
        scope = self._scope_for(tenant)
        if scope is None:
            raise GraphScopeUnavailable(f"no graph is bound for tenant {tenant!r}")
        t0 = self._clock()
        resolver = self._seed_resolver or default_seed_resolver(lambda ref: self.provider.get_node(scope, ref) is not None)
        seeds = list(dict.fromkeys(resolver(query)))[: self._g.MAX_SEEDS]
        receipt: dict[str, Any] = {
            "provider": self.provider_id, "query": self.query_label, "scope_kind": scope.kind.value,
            "semantic_verification": NOT_CLAIMED, "seeds": len(seeds), "unresolved_seeds": 0,
        }
        if not seeds:
            receipt.update(snapshot_id=self.provider.snapshot_id(scope), parameters_digest=_digest({"seeds": 0}),
                           exact=False, complete=False, truncation_reasons=["no_seed"], hits=0,
                           gaps=["no node named in the question is in the graph"], depth=self._effective_depth(),
                           edges=None, elapsed_seconds=round(self._clock() - t0, 6))
            return [], receipt
        result, digest = self._run(scope, seeds)
        hits, cut = self._to_hits(result, k)
        reasons = [r.value for r in result.truncation_reasons] + (["top_k"] if cut else [])
        receipt.update(
            snapshot_id=result.snapshot_id, parameters_digest=digest, exact=result.exact and not cut,
            complete=result.complete and not cut, truncation_reasons=reasons,
            gaps=list(result.completeness.gaps)[:10] + (["result cut at top_k"] if cut else []),
            unresolved_seeds=len(result.completeness.unresolved_seeds), hits=len(hits),
            depth=result.effective.max_depth, edges=len(result.edges), elapsed_seconds=round(self._clock() - t0, 6))
        return hits, receipt

    def _effective_depth(self) -> int:
        return self._spec.max_depth if self._spec is not None else self._max_depth

    def _run(self, scope: Any, seeds: list[str]) -> tuple[Any, str]:
        g = self._g
        if self._spec is None:
            req = g.TraversalRequest(
                seeds=tuple(seeds), relation_types=self._relation_types or self.provider.vocabulary().closure_types(),
                direction=g.Direction(self._direction), max_depth=self._max_depth, max_nodes=self._max_nodes,
                timeout_ms=self._timeout_ms, token_budget=self._token_budget)
            return self.provider.traverse(scope, req), _digest(
                {"seeds": len(seeds), "types": list(req.relation_types), "direction": self._direction,
                 "bounds": [self._max_depth, self._max_nodes, self._timeout_ms]})
        spec = self._spec
        seed_param = next(p for p in spec.parameters if p.name == spec.seeds_param)
        if seed_param.type is g.ParamType.STRING_LIST:
            result = self.provider.run_named_query(scope, spec.name, self._params(spec, seeds))
            return result, result.parameters_digest
        parts = [self.provider.run_named_query(scope, spec.name, self._params(spec, [s])) for s in seeds]
        return self._merge(parts), _digest([p.parameters_digest for p in parts])

    @staticmethod
    def _params(spec: Any, seeds: list[str]) -> dict[str, Any]:
        params: dict[str, Any] = {}
        for p in spec.parameters:
            if p.name == spec.seeds_param:
                params[p.name] = seeds if p.type.value == "string_list" else seeds[0]
            elif p.required and p.type.value == "timestamp":
                params[p.name] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        return params

    def _merge(self, parts: Sequence[Any]) -> Any:
        """One result from the per-seed results of a single-seed named query. Exact/complete only if every part is."""
        g = self._g
        first = parts[0]
        if len({p.snapshot_id for p in parts}) != 1:      # per-seed queries read the graph separately: never serve a mix of two snapshots
            raise GraphSnapshotMoved("the graph changed while one answer was being read (per-seed results come from different snapshots)")
        by_ref: dict[str, Any] = {}
        for part in parts:
            for h in part.hits:
                if h.node_ref not in by_ref or (h.depth, h.node_ref) < (by_ref[h.node_ref].depth, h.node_ref):
                    by_ref[h.node_ref] = h
        hits = tuple(sorted(by_ref.values(), key=lambda h: (h.depth, h.node_ref)))
        nodes = {n.ref: n for part in parts for n in part.nodes}
        edges = {e.id: e for part in parts for e in part.edges}
        reasons = tuple({r for part in parts for r in part.truncation_reasons})
        cov = {c.key: c for part in parts for c in part.completeness.coverage}
        unresolved = tuple(sorted({s for part in parts for s in part.completeness.unresolved_seeds}))
        completeness = g.Completeness(tuple(cov.values()), not reasons, unresolved)
        return g.TraversalResult(
            scope=first.scope, snapshot_id=first.snapshot_id, hits=hits, nodes=tuple(nodes[h.node_ref] for h in hits),
            edges=tuple(edges[i] for i in sorted(edges)), truncation_reasons=reasons, completeness=completeness,
            effective=first.effective, clamped=first.clamped, query_name=first.query_name)

    # ------------------------------------------------------------------ result -> hits
    def _to_hits(self, result: Any, k: int) -> tuple[list[Hit], bool]:
        edges = {e.id: e for e in result.edges}
        nodes = {n.ref: n for n in result.nodes}
        comp = {"complete": result.complete, "exact": result.exact, "gaps": list(result.completeness.gaps)[:10]}
        seed_edge: dict[str, Any] = {}
        for e in result.edges:
            seed_edge.setdefault(e.src, e)
            seed_edge.setdefault(e.dst, e)
        ordered = list(result.hits)
        cut = len(ordered) > k > 0
        out: list[Hit] = []
        for h in (ordered[:k] if k > 0 else ordered):
            chain, here = [], h.seed
            for eid in h.path:
                e = edges.get(eid)
                if e is None:                                  # the edge was cut off: the path cannot be rendered
                    chain = []
                    break
                nxt = e.dst if e.src == here else e.src
                chain.append({"edge_id": e.id, "from": here, "relation": e.relation_type, "to": nxt,
                              "forward": e.src == here, "source_id": e.provenance.source_id,
                              "source_version": e.provenance.source_version, "locator": e.provenance.evidence_span.locator})
                here = nxt
            last = edges.get(h.path[-1]) if h.path else seed_edge.get(h.node_ref)
            prov = last.provenance if last is not None else None
            node = nodes.get(h.node_ref)
            out.append(Hit(
                chunk_id=f"graph::{h.node_ref}", filename=h.node_ref, text=self._render(h, node, chain),
                score=round(1.0 / (1 + h.depth), 6), source=self.provider_id,
                created_at=prov.recorded_at if prov else None,
                meta={"method": GRAPH_CLOSURE, "path": list(h.path), "chain": chain, "depth": h.depth, "seed": h.seed,
                      "snapshot_id": result.snapshot_id, "completeness": comp, "provider": self.provider_id,
                      "semantic_verification": NOT_CLAIMED, **({"at_row_cap": True} if cut else {})},
                version=prov.source_version if prov else None, content_hash=prov.content_hash if prov else None,
                observed_at=prov.recorded_at if prov else None))
        return out, cut

    @staticmethod
    def _render(hit: Any, node: Any, chain: list[dict[str, Any]]) -> str:
        label = f"{node.label or hit.node_ref} [{node.node_type}]" if node is not None else hit.node_ref
        if not chain:
            return f"{label}: named in the question (a seed of the graph traversal)"
        steps = "; ".join(
            f"{c['from']} {'-' if c['forward'] else '<-'}[{c['relation']}]{'->' if c['forward'] else '-'} {c['to']} "
            f"(source {c['source_id']}@{c['source_version']} at {c['locator']})" for c in chain)
        return f"{label}: reached from {hit.seed} in {hit.depth} hop(s): {steps}"
