"""The graph family of retrieval methods in the router: a method with nothing bound to it fails loudly.

``_GRAPH_METHODS = {"graph"}`` used to leave ``cypher`` and ``gremlin`` falling through to the document retriever, so a graph
backend bound to either was silently bypassed and a ``cypher`` plan was answered by BM25. The same pattern as
``test_router_failloud.py``: an unbound method raises (or abstains when asked), never BM25. No graph contracts needed.
"""
import pytest

from context_runtime.adapters.store_hipporag import SimGraphRetriever
from context_runtime.adapters.store_inmemory import InMemoryStore
from context_runtime.adapters.store_router import HopRouterRetriever, UnboundRepresentationError
from context_runtime.types import Hit, PluginInfo

CORPUS = [{"chunk_id": "d1", "filename": "d1", "text": "svc-a depends on svc-b", "created_at": None}]


class Declares:
    """A retriever that declares some capabilities and answers every search with one marker hit."""

    def __init__(self, *caps, tag="x"):
        self.caps, self.tag, self.calls = frozenset(caps), tag, []

    def search(self, query, k, method):
        self.calls.append(method)
        return [Hit(chunk_id=f"{self.tag}:1", filename=self.tag, text="from the bound backend", score=1.0, meta={"method": method})]

    def info(self):
        return PluginInfo(name=self.tag, kind="retriever", capabilities=self.caps)


def router(**kw):
    return HopRouterRetriever(single_hop=InMemoryStore(list(CORPUS)), graph=SimGraphRetriever(list(CORPUS)), **kw)


@pytest.mark.parametrize("method", ["cypher", "gremlin", "graph.closure"])
def test_an_unbound_graph_method_raises_and_never_falls_to_bm25(method):
    with pytest.raises(UnboundRepresentationError, match=method.replace(".", r"\.")):
        router().search("who depends on svc-a", k=5, method=method)


@pytest.mark.parametrize("method", ["cypher", "gremlin", "graph.closure"])
def test_abstain_mode_returns_nothing_for_an_unbound_graph_method(method):
    assert router(on_unbound="abstain").search("who depends on svc-a", k=5, method=method) == []


def test_the_reasoning_graph_slot_unbound_is_loud_too():
    r = HopRouterRetriever(single_hop=InMemoryStore(list(CORPUS)), graph=None)
    with pytest.raises(UnboundRepresentationError):
        r.search("who depends on svc-a", k=5, method="graph")
    assert HopRouterRetriever(single_hop=InMemoryStore(list(CORPUS)), graph=None, on_unbound="abstain").search("q", 5, "graph") == []


def test_a_property_graph_backend_is_used_only_for_the_methods_it_declares():
    pg = Declares("cypher", tag="neo")
    r = router(property_graph=pg)
    assert r.search("owners of acme", 5, "cypher")[0].chunk_id == "neo:1" and pg.calls == ["cypher"]
    with pytest.raises(UnboundRepresentationError):                  # it declared cypher, not gremlin
        r.search("owners of acme", 5, "gremlin")
    assert r.is_bound("cypher") and not r.is_bound("gremlin")
    assert pg.calls == ["cypher"]


def test_a_graph_closure_backend_is_routed_and_declares_what_it_declares():
    gc_ = Declares("graph.closure", "exact", "coverage", tag="closure")
    r = router(graph_closure=gc_)
    assert r.search("q", 5, "graph.closure")[0].chunk_id == "closure:1"
    assert r.method_capabilities("graph.closure") == frozenset({"exact", "coverage"})   # the method name is not a capability
    assert r.method_capabilities("cypher") == frozenset()


def test_the_reasoning_graph_still_serves_graph_and_documents_still_fall_through():
    r = router()
    assert isinstance(r.search("svc", 3, "graph"), list)
    for method in ("hybrid", "bm25", "file", "code"):
        assert isinstance(r.search("svc", k=3, method=method), list)


def test_a_router_says_which_graph_methods_it_can_serve():
    r = router(graph_closure=Declares("graph.closure", tag="c"))
    assert r.is_bound("hybrid") and r.is_bound("graph") and not r.is_bound("cypher") and not r.is_bound("gremlin")
    assert not r.is_bound("graph.closure"), "a closure retriever with no graph_state cannot be planned"


def test_no_graph_method_is_ever_advertised_as_cypher_or_gremlin_by_the_closure_binding():
    gc_ = Declares("graph.closure", "exact", "coverage", tag="closure")
    caps = router(graph_closure=gc_).info().capabilities
    assert "cypher" not in caps and "gremlin" not in caps


# ── the planner no longer plans a graph-family method that has nothing bound to it ──

def _runtime(**kw):
    from context_runtime.adapters.model_stub import StubModel
    from context_runtime.runtime.runtime import ContextRuntime
    return ContextRuntime(models={t: StubModel(tier=t) for t in ("local", "cheap", "premium")}, retriever=router(**kw))


def _method(plan):
    return next(s.params["method"] for s in plan.chosen.steps if s.type == "retrieve")


def test_the_planner_does_not_choose_cypher_when_nothing_is_bound_to_it():
    """'who owns acme' is graph-shaped; the estimator prefers cypher/gremlin for it. With no property-graph backend the plan used to be
    cypher and was answered by BM25 under that label; now such a candidate is not planned, and the request still runs."""
    rt = _runtime()
    plan = rt.plan("who owns acme holdings")
    assert _method(plan) not in ("cypher", "gremlin", "graph.closure")
    assert rt.run("who owns acme holdings").answer


def test_the_planner_chooses_cypher_when_a_backend_declares_it_and_routes_to_it():
    pg = Declares("cypher", tag="neo")
    rt = _runtime(property_graph=pg)
    assert _method(rt.plan("who owns acme holdings")) == "cypher"
    res = rt.run("who owns acme holdings")
    assert pg.calls == ["cypher"] and res.answer
    assert not any(c in ("gremlin",) for c in pg.calls)


def test_a_graph_trace_survives_saving(tmp_path):
    """Trace.extra carries the graph record; the trace writer merges ``extra`` into the saved JSON and must be able to save it."""
    import json

    from context_runtime.observability import traces
    tb = traces.TraceBuilder("p1", "q")
    tb.set_extra("graph", {"used": {"provider": "sqlite", "exact": True}, "demotions": [], "semantic_verification": "not_claimed"})
    path = traces.save_trace(tb.finalize(), str(tmp_path))
    saved = json.loads(open(path, encoding="utf-8").read())
    assert saved["graph"]["semantic_verification"] == "not_claimed" and saved["graph"]["used"]["provider"] == "sqlite"


@pytest.mark.parametrize("method", ["bogus", "SQL", "hybrid ", "cipher", "graphs"])
def test_a_method_nothing_serves_fails_explicitly_and_never_goes_to_bm25(method):
    from context_runtime.adapters.store_router import UnknownRetrievalMethodError
    with pytest.raises(UnknownRetrievalMethodError):
        router().search("svc-a", k=5, method=method)
    assert router(on_unbound="abstain").search("svc-a", k=5, method=method) == []
    assert issubclass(UnknownRetrievalMethodError, UnboundRepresentationError)


def test_every_document_method_and_the_graceful_slots_are_still_served():
    r = router()
    for method in ("vector", "bm25", "hybrid", "file", "code", "community", "temporal"):
        assert isinstance(r.search("svc", k=3, method=method), list)
