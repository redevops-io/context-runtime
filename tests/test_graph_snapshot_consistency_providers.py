"""Snapshot consistency on REAL providers (reference, SQLite, DuckDB): mutation, deletion, expiry and an edit during the run, between
plan and execute. Skipped without the optional ``graph`` extra (the CI job installs it and a guard test fails if this module is skipped).
"""
from __future__ import annotations

import threading

import pytest
from graph_require import require

require("runtime_contracts.graph")
require("duckdb")

from runtime_contracts.graph import GraphScope, InMemoryGraphProvider, Retention, ScopeKind  # noqa: E402
from runtime_contracts.graph.sqlite_provider import SqliteGraphProvider  # noqa: E402
from runtime_contracts.testing.graph_conformance import FakeClock, commit, complete, edge, node  # noqa: E402

from context_runtime.adapters.store_graph_closure import GraphClosureRetriever  # noqa: E402
from context_runtime.adapters.store_graph_duckdb import DuckDBGraphProvider  # noqa: E402
from context_runtime.adapters.store_hipporag import SimGraphRetriever  # noqa: E402
from context_runtime.adapters.store_inmemory import InMemoryStore  # noqa: E402
from context_runtime.adapters.store_router import HopRouterRetriever  # noqa: E402
from context_runtime.planner.candidates_registry import RegistryCandidateGenerator  # noqa: E402
from context_runtime.planner.graph_strategy import GRAPH_CLOSURE, register_graph_closure  # noqa: E402
from context_runtime.registry import CapabilityRegistry  # noqa: E402
from context_runtime.runtime.runtime import ContextRuntime  # noqa: E402
from context_runtime.types import Constraints  # noqa: E402

Q = "what is the blast radius if svc-a fails"
DOCS = [{"chunk_id": "ops.md::0", "filename": "ops.md", "text": "svc-b calls svc-a. svc-c calls svc-b.", "created_at": None}]
REFS = ["svc-a", "svc-b", "svc-c", "svc-d"]
FACTORIES = {
    "memory": lambda root, **kw: InMemoryGraphProvider(**kw),
    "sqlite": lambda root, **kw: SqliteGraphProvider(root / "sqlite", **kw),
    "duckdb": lambda root, **kw: DuckDBGraphProvider(root / "duck", **kw),
}


@pytest.fixture(params=list(FACTORIES))
def env(request, tmp_path):
    clock = FakeClock()
    box = {"mono": lambda: 0.0}
    p = FACTORIES[request.param](tmp_path, clock=clock.now, monotonic=lambda: box["mono"]())
    yield request.param, p, clock, box
    getattr(p, "close", lambda: None)()


def memory_scope(days=1):
    return GraphScope("acme", ScopeKind.USER_MEMORY, owner="alice", retention=Retention.days(days))


def session_scope():
    return GraphScope("acme", ScopeKind.SESSION_DOCUMENT, registration_id="r1")


def load(p, s, clock):
    p.open_scope(s)
    at = clock.iso()
    es = [edge(s, "core.depends_on", "svc-b", "svc-a", locator="L1", source="calls.md", version="v7", at=at),
          edge(s, "core.depends_on", "svc-c", "svc-b", locator="L2", source="calls.md", version="v7", at=at)]
    commit(p, s, [node(s, r, at) for r in REFS], es, complete("calls.md", "v7", "core.depends_on"))


def runtime(retr):
    reg = CapabilityRegistry.from_rules()
    register_graph_closure(reg, retr)
    router = HopRouterRetriever(single_hop=InMemoryStore(list(DOCS)), graph=SimGraphRetriever(list(DOCS)), graph_closure=retr)
    from context_runtime.adapters.model_stub import StubModel
    return ContextRuntime(models={t: StubModel(tier=t) for t in ("local", "cheap", "premium")}, retriever=router,
                          candidates=RegistryCandidateGenerator(reg))


def cites(res):
    return set(res.citations)


def test_a_commit_between_plan_and_execute_is_planned_again_and_the_answer_is_from_the_new_snapshot(env):
    _, p, clock, _ = env
    s = session_scope()
    load(p, s, clock)
    rt = runtime(GraphClosureRetriever(p, s, query="dependents_of"))
    c = Constraints(tenant="acme", require_exact=True, require_complete=True)
    goal = rt._coerce_goal(Q, None, c)
    plan = rt.decide(goal)
    old = p.snapshot_id(s)
    assert plan.extra["graph"]["snapshot_id"] == old
    commit(p, s, edges=[edge(s, "core.depends_on", "svc-d", "svc-c", locator="L3", source="calls.md", version="v7")])
    new = p.snapshot_id(s)
    assert new != old
    res = rt.execute(rt.build_context(plan, goal), goal)
    assert res.limitation is None and "graph::svc-d" in cites(res), "the answer must contain the edge committed before it was read"
    used = [sp.attrs for sp in res.trace.spans if sp.name == "graph"]
    assert used[0]["outcome"] == "replanned" and used[0]["planned_snapshot_id"] == old and used[0]["read_snapshot_id"] == new
    assert used[-1]["outcome"] == "used" and used[-1]["snapshot_id"] == new == used[-1]["plan_snapshot_id"]
    fresh = rt.decide(goal)                                         # the old plan is not replayed; the new snapshot is a new entry
    assert fresh.cache != "hit" and fresh.extra["graph"]["snapshot_id"] == new and rt.decide(goal).cache == "hit"


def test_deletion_between_plan_and_execute_is_a_typed_refusal_never_a_stale_answer(env):
    _, p, clock, _ = env
    s = session_scope()
    load(p, s, clock)
    rt = runtime(GraphClosureRetriever(p, s, query="dependents_of"))
    c = Constraints(tenant="acme")
    goal = rt._coerce_goal(Q, None, c)
    plan = rt.decide(goal)
    p.drop(s)
    ctx = rt.build_context(plan, goal)
    assert ctx.limitation is not None and ctx.limitation.kind == "no_eligible_plan" and not ctx.hits
    assert ctx.extra["graph_demotions"][0]["reason"] == "provider_error"
    # and with approximation allowed the substitute is named, and it is the document retrieval - not the dropped graph
    c2 = Constraints(tenant="acme", allow_approximation=True)
    goal2 = rt._coerce_goal(Q, None, c2)
    res = rt.execute(rt.build_context(plan, goal2), goal2)
    assert res.limitation is None and res.trace.extra["graph"]["approximation"]["substitutes"] == GRAPH_CLOSURE
    assert not any(cid.startswith("graph::") for cid in res.citations)


def test_expiry_between_plan_and_execute_never_serves_expired_content(env):
    name, p, clock, _ = env
    s = memory_scope(days=1)
    load(p, s, clock)                                            # everything recorded at T0, kept for one day
    rt = runtime(GraphClosureRetriever(p, s, query="dependents_of"))
    c = Constraints(tenant="acme", require_exact=True)
    goal = rt._coerce_goal(Q, None, c)
    plan = rt.decide(goal)
    before = plan.extra["graph"]["snapshot_id"]
    assert rt.decide(goal).cache == "hit"
    clock.advance(2 * 86_400)                                    # the retention window passes: the edges are invisible, expire() has not run
    assert p.snapshot_id(s) != before, "expiry must move the snapshot"
    assert rt.decide(goal).cache != "hit", "the cached plan was made against evidence that no longer exists"
    res = rt.execute(rt.build_context(plan, goal), goal)
    assert res.limitation is not None and not res.answer and not any(cid.startswith("graph::") for cid in res.citations)
    reasons = [d["reason"] for d in res.trace.extra["graph"]["demotions"]]
    assert reasons[0] == "snapshot_changed" and reasons[-1] in ("no_seed", "snapshot_changed")
    p.expire(s)                                                  # physical removal changes nothing about what is served
    assert rt.run(Q, constraints=c).limitation is not None


@pytest.mark.parametrize("env", ["sqlite", "duckdb"], indirect=True)    # the reference provider holds one lock for a whole read: no concurrent edit exists
def test_an_edit_during_the_run_does_not_leak_into_a_read_that_has_begun(env):
    name, p, clock, box = env
    s = session_scope()
    load(p, s, clock)
    r = GraphClosureRetriever(p, s, query="dependents_of")
    old = p.snapshot_id(s)
    fired = {"n": 0, "calls": 0}

    def writer_commits_mid_read():
        fired["calls"] += 1
        if fired["calls"] == 2 and fired["n"] == 0:       # call 1 is the start of the traversal; call 2 is inside the row loop
            fired["n"] = 1
            t = threading.Thread(target=lambda: commit(p, s, edges=[edge(s, "core.depends_on", "svc-d", "svc-c", locator="L3",
                                                                      source="calls.md", version="v7")]))
            t.start()
            t.join(10)
        return 0.0

    box["mono"] = writer_commits_mid_read                       # the provider's clock is read while the traversal is running
    hits, rc = r.search_with_receipt(Q, 10, "graph.closure")
    box["mono"] = lambda: 0.0
    assert fired["n"] == 1 and p.snapshot_id(s) != old, "the edit really happened during the read"
    assert [h.filename for h in hits] == ["svc-a", "svc-b", "svc-c"], "a read that began on the old snapshot finishes on it"
    assert rc["snapshot_id"] == old and all(h.meta["snapshot_id"] == old for h in hits)
    again = r.search_with_receipt(Q, 10, "graph.closure")
    assert [h.filename for h in again[0]] == ["svc-a", "svc-b", "svc-c", "svc-d"] and again[1]["snapshot_id"] == p.snapshot_id(s)


def test_per_seed_queries_that_read_different_snapshots_are_refused(env):
    name, p, clock, box = env
    s = session_scope()
    load(p, s, clock)
    r = GraphClosureRetriever(p, s, query="dependents_of")      # a single-seed named query: one traversal per seed
    from context_runtime.planner.graph_strategy import GraphSnapshotMoved
    real = p.run_named_query
    calls = {"n": 0}

    def moving(scope, qname, params):
        calls["n"] += 1
        if calls["n"] == 2:
            commit(p, s, edges=[edge(s, "core.depends_on", "svc-d", "svc-c", locator="L9", source="calls.md", version="v7")])
        return real(scope, qname, params)
    p.run_named_query = moving
    with pytest.raises(GraphSnapshotMoved):
        r.search_with_receipt("svc-a svc-b are both mentioned", 10, "graph.closure")
    assert calls["n"] == 2
