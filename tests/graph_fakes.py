"""A graph binding with no graph contracts behind it, for tests of the planner, the plan cache and the cost model.

It offers what the runtime asks of a binding (``graph_state``, ``search_with_receipt``, ``info``) and returns scripted receipts, so
those tests run wherever Context Runtime does - the contracts are an optional extra.
"""
from __future__ import annotations

from dataclasses import replace

from context_runtime.adapters.store_hipporag import SimGraphRetriever
from context_runtime.adapters.store_inmemory import InMemoryStore
from context_runtime.adapters.store_router import HopRouterRetriever
from context_runtime.planner.candidates_registry import RegistryCandidateGenerator
from context_runtime.planner.graph_strategy import register_graph_closure
from context_runtime.registry import CapabilityRegistry
from context_runtime.runtime.runtime import ContextRuntime
from context_runtime.types import Hit, PluginInfo

DOCS = [{"chunk_id": "ops.md::0", "filename": "ops.md",
         "text": "svc-a is the checkout service. svc-b calls svc-a. svc-c calls svc-b.", "created_at": None}]
Q = "what is the blast radius if svc-a fails"


def receipt(*, exact=True, complete=True, seeds=1, provider="fake-sql", snapshot="snap-1", query="dependents_of",
            reasons=(), gaps=(), hits=3, elapsed=0.002):
    return {"provider": provider, "snapshot_id": snapshot, "query": query, "parameters_digest": "sha256:" + "ab" * 32,
            "exact": exact, "complete": complete, "truncation_reasons": list(reasons), "gaps": list(gaps),
            "semantic_verification": "not_claimed", "seeds": seeds, "unresolved_seeds": 0, "hits": hits, "depth": 8,
            "edges": 2, "elapsed_seconds": elapsed, "scope_kind": "session_document"}


class FakeGraph:
    natural_query_methods = frozenset({"graph.closure"})

    def __init__(self, tenants=(None,), *, provider="fake-sql", declare_exact=True, query="dependents_of", edges=2):
        self.provider, self.query, self.declare_exact = provider, query, declare_exact
        self.snapshots = {t: "snap-1" for t in tenants}
        self.edges = edges
        self.complete = True
        self.exact = True
        self.fail: Exception | None = None
        self.calls: list[tuple[str, str | None]] = []
        self.elapsed = 0.002
        self.drift = False        # the graph changes underneath EVERY read (a writer that never stops)
        self.mixed = False        # the hits of one answer come from two snapshots

    def info(self):
        caps = {"graph.closure", "coverage"} | ({"exact"} if self.declare_exact else set())
        return PluginInfo(name="fake_graph", kind="retriever", capabilities=frozenset(caps))

    def graph_state(self, tenant=None):
        if tenant not in self.snapshots:
            return None
        return {"provider": self.provider, "snapshot_id": self.snapshots[tenant], "edges": self.edges,
                "query": self.query, "max_depth": 8, "scope_kind": "session_document"}

    def add_edge(self, tenant=None):
        """The graph of ``tenant`` changed: a new snapshot id (the real providers derive it from the edge set)."""
        self.edges += 1
        self.snapshots[tenant] = f"snap-{self.edges}"

    def search_with_receipt(self, query, k, method="graph.closure", *, tenant=None):
        self.calls.append((query, tenant))
        if self.fail is not None:
            raise self.fail
        if self.drift:
            self.add_edge(tenant)
        rc = receipt(exact=self.exact, complete=self.complete, provider=self.provider, query=self.query,
                     snapshot=self.snapshots[tenant], elapsed=self.elapsed,
                     reasons=() if self.exact else ("max_nodes",), gaps=() if self.complete else ("core.depends_on unknown for doc1@v1",))
        hit = Hit(chunk_id="graph::svc-b", filename="svc-b", text="svc-b: reached from svc-a", score=0.5, source=self.provider,
                  meta={"method": "graph.closure", "path": ["e1"], "snapshot_id": rc["snapshot_id"],
                        "completeness": {"complete": self.complete, "exact": self.exact, "gaps": rc["gaps"]}},
                  version="v1", content_hash="rcv1:" + "a" * 64)
        if self.mixed:
            hit = replace(hit, meta={**hit.meta, "snapshot_id": "some-other-snapshot"})
        return [hit], rc

    def search(self, query, k, method="graph.closure"):
        return self.search_with_receipt(query, k, method)[0]


def runtime(graph, *, register=True, tenants=None, extra_retrievers=None, **kw):
    """A runtime over a router with ``graph`` bound as graph_closure and the registry candidate generator."""
    reg = CapabilityRegistry.from_rules()
    if register:
        register_graph_closure(reg, graph)
    router = HopRouterRetriever(single_hop=InMemoryStore(list(DOCS)), graph=SimGraphRetriever(list(DOCS)), graph_closure=graph,
                                **(extra_retrievers or {}))
    from context_runtime.adapters.model_stub import StubModel
    models = {t: StubModel(tier=t) for t in ("local", "cheap", "premium")}
    return ContextRuntime(models=models, retriever=router, candidates=RegistryCandidateGenerator(reg), **kw)


def retrieval_method(plan):
    return next(s.params["method"] for s in plan.chosen.steps if s.type == "retrieve")
