"""``GraphClosureRetriever``: any aos.graph/v1 provider as a ``RetrieverPlugin``, and the strategy end to end over a REAL provider.

Runs against the reference (memory), SQLite (runtime-contracts) and DuckDB (this repository) providers. Skipped without the optional
``graph`` extra (runtime_contracts.graph); CI skips these until a runtime-contracts release carries the graph contracts.
"""
from __future__ import annotations

import json

import pytest
from graph_require import require

require("runtime_contracts.graph")

from runtime_contracts.graph import (GraphScope, InMemoryGraphProvider, ScopeKind)
from runtime_contracts.graph.sqlite_provider import SqliteGraphProvider  # noqa: E402
from runtime_contracts.testing.graph_conformance import commit, complete, edge, node  # noqa: E402

from context_runtime.adapters.store_graph_closure import GraphClosureRetriever, GraphScopeUnavailable  # noqa: E402
from context_runtime.adapters.store_hipporag import SimGraphRetriever  # noqa: E402
from context_runtime.adapters.store_inmemory import InMemoryStore  # noqa: E402
from context_runtime.adapters.store_router import HopRouterRetriever  # noqa: E402
from context_runtime.plugins.base import RetrieverPlugin  # noqa: E402
from context_runtime.planner.candidates_registry import RegistryCandidateGenerator  # noqa: E402
from context_runtime.planner.graph_strategy import GRAPH_CLOSURE, register_graph_closure  # noqa: E402
from context_runtime.registry import CapabilityRegistry  # noqa: E402
from context_runtime.runtime.runtime import ContextRuntime  # noqa: E402
from context_runtime.types import Constraints  # noqa: E402

Q = "what is the blast radius if svc-a fails"
DOCS = [{"chunk_id": "ops.md::0", "filename": "ops.md", "text": "svc-b calls svc-a. svc-c calls svc-b.", "created_at": None}]
REFS = ["svc-a", "svc-b", "svc-c", "svc-d"]


def _memory(tmp_path):
    return InMemoryGraphProvider()


def _sqlite(tmp_path):
    return SqliteGraphProvider(tmp_path / "sqlite")


def _duckdb(tmp_path):
    require("duckdb")
    from context_runtime.adapters.store_graph_duckdb import DuckDBGraphProvider
    return DuckDBGraphProvider(tmp_path / "duck")


@pytest.fixture(params=[_memory, _sqlite, _duckdb], ids=["memory", "sqlite", "duckdb"])
def provider(request, tmp_path):
    p = request.param(tmp_path)
    yield p
    close = getattr(p, "close", None)
    if close:
        close()


def scope(tenant="acme", reg="r1"):
    return GraphScope(tenant, ScopeKind.SESSION_DOCUMENT, registration_id=reg)


def load(p, s, *, covered=True, extra_edges=()):
    p.open_scope(s)
    es = [edge(s, "core.depends_on", "svc-b", "svc-a", locator="calls.md#1", source="calls.md", version="v7"),
          edge(s, "core.depends_on", "svc-c", "svc-b", locator="calls.md#2", source="calls.md", version="v7"), *extra_edges]
    commit(p, s, [node(s, r) for r in REFS], es, complete("calls.md", "v7", "core.depends_on") if covered else ())
    return es


def runtime(retr, *, tenant_scoped=False):
    reg = CapabilityRegistry.from_rules()
    register_graph_closure(reg, retr)
    router = HopRouterRetriever(single_hop=InMemoryStore(list(DOCS)), graph=SimGraphRetriever(list(DOCS)), graph_closure=retr)
    from context_runtime.adapters.model_stub import StubModel
    return ContextRuntime(models={t: StubModel(tier=t) for t in ("local", "cheap", "premium")}, retriever=router,
                          candidates=RegistryCandidateGenerator(reg))


# ───────────────────────────── the retriever seam ─────────────────────────────

def test_it_is_a_retriever_plugin_and_never_declares_cypher_or_gremlin(provider):
    s = scope()
    load(provider, s)
    r = GraphClosureRetriever(provider, s, query="dependents_of")
    assert isinstance(r, RetrieverPlugin)
    caps = r.info().capabilities
    assert caps == frozenset({"graph.closure", "coverage", "exact"}) and not {"cypher", "gremlin", "sql"} & caps
    assert GraphClosureRetriever(provider, s).info().capabilities == frozenset({"graph.closure", "coverage"}), "exact is declared, not assumed"
    assert GraphClosureRetriever(provider, s, declare_exact=True).info().capabilities >= {"exact"}
    cap = register_graph_closure(CapabilityRegistry.from_rules(), r)
    assert not {"cypher", "gremlin"} & set(cap.meta["declares"])
    assert not any("cypher" in q.name or "gremlin" in q.name for q in provider.named_queries())


def test_hits_carry_the_path_snapshot_completeness_and_the_provenance_of_the_edge(provider):
    s = scope()
    es = load(provider, s)
    r = GraphClosureRetriever(provider, s, query="dependents_of")
    hits = r.search(Q, 10, "graph.closure")
    assert [h.filename for h in hits] == ["svc-a", "svc-b", "svc-c"]
    by = {h.filename: h for h in hits}
    snap = provider.snapshot_id(s)
    assert all(h.meta["snapshot_id"] == snap and h.meta["semantic_verification"] == "not_claimed" for h in hits)
    assert all(h.meta["completeness"] == {"complete": True, "exact": True, "gaps": []} for h in hits)
    c = by["svc-c"]
    assert len(c.meta["path"]) == 2 and c.meta["seed"] == "svc-a" and c.meta["depth"] == 2
    assert [step["to"] for step in c.meta["chain"]] == ["svc-b", "svc-c"] and c.meta["chain"][0]["source_id"] == "calls.md"
    last = {e.id: e for e in es}[c.meta["path"][-1]]
    assert (c.version, c.content_hash, c.observed_at) == ("v7", last.provenance.content_hash, last.provenance.recorded_at)
    assert by["svc-a"].meta["path"] == [] and by["svc-a"].version == "v7", "a seed takes the provenance of an incident edge"
    assert "calls.md#2" in c.text and "svc-c" in c.text
    # explain() agrees with the path the hit reports
    hit = next(h for h in provider.traverse(s, __import__("runtime_contracts.graph", fromlist=["x"]).TraversalRequest(
        seeds=("svc-a",), relation_types=("core.depends_on",), direction="in", max_depth=4, max_nodes=10, timeout_ms=500)).hits
        if h.node_ref == "svc-c")
    assert list(hit.path) == c.meta["path"]


def test_a_receipt_names_provider_snapshot_query_and_a_digest_not_the_parameters(provider):
    s = scope()
    load(provider, s)
    hits, rc = GraphClosureRetriever(provider, s, query="dependents_of").search_with_receipt(Q, 10, "graph.closure")
    assert rc["provider"] == getattr(provider, "provider_id", "memory") and rc["snapshot_id"] == provider.snapshot_id(s)
    assert rc["query"] == "dependents_of" and rc["parameters_digest"] and "svc-a" not in json.dumps(rc)
    assert (rc["exact"], rc["complete"], rc["semantic_verification"], rc["seeds"]) == (True, True, "not_claimed", 1)
    assert rc["truncation_reasons"] == [] and rc["elapsed_seconds"] >= 0


def test_ad_hoc_traversal_mode_uses_the_closure_relation_types_and_declares_exact_only_when_told(provider):
    s = scope()
    load(provider, s)
    r = GraphClosureRetriever(provider, s, relation_types=("core.depends_on",), direction="in", max_depth=3, declare_exact=True)
    hits, rc = r.search_with_receipt(Q, 10, "graph.closure")
    assert {h.filename for h in hits} == {"svc-a", "svc-b", "svc-c"} and rc["query"] == "closure" and rc["exact"] and rc["complete"]
    assert r.graph_state()["query"] == "closure" and r.graph_state()["max_depth"] == 3
    # by default it follows EVERY closure relation type, and coverage is per type: nobody recorded the others, so it is not complete
    wide = GraphClosureRetriever(provider, s, direction="in", max_depth=3).search_with_receipt(Q, 10, "graph.closure")[1]
    assert wide["exact"] is True and wide["complete"] is False and any("unknown" in g for g in wide["gaps"])


def test_no_node_of_the_question_in_the_graph_is_reported_not_guessed(provider):
    s = scope()
    load(provider, s)
    hits, rc = GraphClosureRetriever(provider, s, query="dependents_of").search_with_receipt("nothing here is a node", 10, "graph.closure")
    assert hits == [] and (rc["exact"], rc["complete"], rc["seeds"]) == (False, False, 0) and rc["truncation_reasons"] == ["no_seed"]


def test_a_result_cut_by_k_is_neither_exact_nor_complete(provider):
    s = scope()
    load(provider, s)
    hits, rc = GraphClosureRetriever(provider, s, query="dependents_of").search_with_receipt(Q, 2, "graph.closure")
    assert len(hits) == 2 and rc["exact"] is False and rc["complete"] is False and "top_k" in rc["truncation_reasons"]
    assert all(h.meta["at_row_cap"] for h in hits)


def test_incomplete_extraction_is_visible_in_every_hit_and_the_receipt(provider):
    s = scope()
    load(provider, s, covered=False)
    hits, rc = GraphClosureRetriever(provider, s, query="dependents_of").search_with_receipt(Q, 10, "graph.closure")
    assert rc["exact"] is True and rc["complete"] is False and any("unknown" in g for g in rc["gaps"])
    assert all(h.meta["completeness"]["complete"] is False and h.meta["completeness"]["exact"] is True for h in hits)


def test_the_snapshot_moves_when_the_graph_does(provider):
    s = scope()
    load(provider, s)
    r = GraphClosureRetriever(provider, s, query="dependents_of")
    before = r.graph_state()
    commit(provider, s, edges=[edge(s, "core.depends_on", "svc-d", "svc-c", locator="calls.md#3", source="calls.md", version="v7")])
    after = r.graph_state()
    assert after["snapshot_id"] != before["snapshot_id"] and after["edges"] == before["edges"] + 1
    assert len(r.search(Q, 10, "graph.closure")) == 4


def test_scope_per_tenant_and_no_graph_for_the_others(provider):
    a, b = scope("acme"), scope("globex")
    load(provider, a)
    load(provider, b, covered=False, extra_edges=[edge(b, "core.depends_on", "svc-d", "svc-c", locator="x", source="calls.md", version="v7")])
    r = GraphClosureRetriever(provider, {"acme": a, "globex": b}, query="dependents_of")
    assert r.graph_state("acme")["snapshot_id"] != r.graph_state("globex")["snapshot_id"]
    assert r.graph_state("initech") is None
    with pytest.raises(GraphScopeUnavailable):
        r.search_with_receipt(Q, 10, "graph.closure", tenant="initech")
    assert len(r.search_with_receipt(Q, 10, "graph.closure", tenant="acme")[0]) == 3
    assert len(r.search_with_receipt(Q, 10, "graph.closure", tenant="globex")[0]) == 4


def test_it_serves_only_graph_closure_and_rejects_an_unknown_query_name(provider):
    s = scope()
    load(provider, s)
    with pytest.raises(ValueError):
        GraphClosureRetriever(provider, s, query="dependents_of").search(Q, 3, "cypher")
    with pytest.raises(ValueError):
        GraphClosureRetriever(provider, s, query="run_cypher")


def test_hostile_text_in_the_question_is_only_ever_a_name(provider):
    s = scope()
    load(provider, s)
    r = GraphClosureRetriever(provider, s, query="dependents_of")
    hostile = "svc-a'; DROP TABLE edges; -- MATCH (n) DETACH DELETE n \" OR 1=1"
    hits, rc = r.search_with_receipt(hostile, 10, "graph.closure")
    assert {h.filename for h in hits} == {"svc-a", "svc-b", "svc-c"}
    assert provider.stats(s).edges == 2 and len(r.search(Q, 10, "graph.closure")) == 3


# ───────────────────────────── the strategy over a real provider ─────────────────────────────

def test_end_to_end_a_complete_graph_serves_a_require_complete_request(provider):
    s = scope()
    load(provider, s)
    res = runtime(GraphClosureRetriever(provider, s, query="dependents_of")).run(
        Q, constraints=Constraints(tenant="acme", require_exact=True, require_complete=True))
    assert res.limitation is None and res.answer and res.plan.chosen.steps[0].params["method"] == GRAPH_CLOSURE
    used = next(sp.attrs for sp in res.trace.spans if sp.name == "graph")
    assert used["snapshot_id"] == provider.snapshot_id(s) and used["query"] == "dependents_of"
    assert (used["exact"], used["complete"], used["semantic_verification"]) == (True, True, "not_claimed")
    assert set(res.citations) == {"graph::svc-a", "graph::svc-b", "graph::svc-c"}


def test_end_to_end_an_incompletely_extracted_graph_is_refused_not_presented_as_complete(provider):
    s = scope()
    load(provider, s, covered=False)
    rt = runtime(GraphClosureRetriever(provider, s, query="dependents_of"))
    res = rt.run(Q, constraints=Constraints(tenant="acme", require_exact=True, require_complete=True))
    assert res.limitation.kind == "incomplete_evidence" and not res.answer
    d = next(sp.attrs for sp in res.trace.spans if sp.name == "graph")
    assert d["outcome"] == "demoted" and d["reason"] == "incomplete" and d["exact"] is True and d["complete"] is False
    # the same graph satisfies a request that asks for exactness only, and says it is incomplete
    ok = rt.run(Q, constraints=Constraints(tenant="acme", require_exact=True))
    assert ok.limitation is None and ok.answer
    used = next(sp.attrs for sp in ok.trace.spans if sp.name == "graph")
    assert used["exact"] is True and used["complete"] is False and used["semantic_verification"] == "not_claimed"


def test_end_to_end_adding_an_edge_invalidates_the_cached_plan(provider):
    s = scope()
    load(provider, s)
    rt = runtime(GraphClosureRetriever(provider, s, query="dependents_of"))
    c = Constraints(tenant="acme")
    p1 = rt.decide(Q, constraints=c)
    assert p1.extra["graph"]["snapshot_id"] == provider.snapshot_id(s) and rt.decide(Q, constraints=c).cache == "hit"
    commit(provider, s, edges=[edge(s, "core.depends_on", "svc-d", "svc-c", locator="calls.md#3", source="calls.md", version="v7")])
    p2 = rt.decide(Q, constraints=c)
    assert p2.cache != "hit" and p2.id != p1.id and p2.extra["graph"]["snapshot_id"] == provider.snapshot_id(s)


def test_end_to_end_a_revoked_graph_demotes_the_plan_with_the_reason_and_the_cache_does_not_replay_it(provider):
    s = scope()
    load(provider, s)
    r = GraphClosureRetriever(provider, s, query="dependents_of")
    rt = runtime(r)
    c = Constraints(tenant="acme", allow_approximation=True)
    plan = rt.decide(Q, constraints=c)
    assert plan.chosen.steps[0].params["method"] == GRAPH_CLOSURE
    provider.drop(s)                                                 # revocation after planning, before execution
    ctx = rt.build_context(plan, rt._coerce_goal(Q, None, c))
    d = ctx.extra["graph_demotions"][0]
    assert d["reason"] == "provider_error" and "ScopeNotFound" in d["error"]
    assert ctx.plan.chosen.steps[0].params["method"] != GRAPH_CLOSURE
    assert rt.decide(Q, constraints=c).cache != "hit"                  # and the dropped graph is not replayed from the cache


def test_the_measured_cost_of_a_real_provider_is_recorded(provider):
    s = scope()
    load(provider, s)
    rt = runtime(GraphClosureRetriever(provider, s, query="dependents_of"))
    rt.run(Q, constraints=Constraints(tenant="acme"))
    from context_runtime.costmodel import graph_stats
    pid = getattr(provider, "provider_id", "InMemoryGraphProvider")
    pred = rt.estimator.graph_obs.predict(graph_stats.key_for(pid, "dependents_of", 8, 2))
    assert pred.source == "measured" and pred.latency_seconds > 0
