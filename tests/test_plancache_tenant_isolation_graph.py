"""Graph variant of ``test_plancache_tenant_isolation.py``: two tenants, the same intent, different graph snapshots - never a shared plan.

Two layers, because the second is the one that would fail if the graph component were dropped from the key:

1. one runtime, two tenants: the tenant is in the policy fingerprint, and each tenant is planned against ITS graph's snapshot;
2. one plan cache shared by two runtimes whose requests are otherwise IDENTICAL (same tenant label, sources, constraints): the only
   difference is the snapshot of the graph each reads, and tenant B must not be served the plan made against A's graph.
"""
from __future__ import annotations

from graph_fakes import Q, FakeGraph, retrieval_method, runtime

from context_runtime.plancache.cache import SnapshotPlanCache
from context_runtime.planner.graph_strategy import GRAPH_CLOSURE
from context_runtime.types import Constraints, SourceRef

SRC = [SourceRef(name="kb", version="v1")]


def _c(tenant):
    return Constraints(tenant=tenant)


def test_two_tenants_with_different_snapshots_never_share_a_plan_in_one_runtime():
    g = FakeGraph(tenants=("acme", "globex"))
    g.snapshots = {"acme": "snap-acme", "globex": "snap-globex"}
    rt = runtime(g)
    a1 = rt.decide(Q, sources=SRC, constraints=_c("acme"))
    assert retrieval_method(a1) == GRAPH_CLOSURE and a1.extra["graph"]["snapshot_id"] == "snap-acme"
    assert rt.decide(Q, sources=SRC, constraints=_c("acme")).cache == "hit"
    b1 = rt.decide(Q, sources=SRC, constraints=_c("globex"))
    assert b1.cache != "hit" and b1.id != a1.id and b1.extra["graph"]["snapshot_id"] == "snap-globex"
    g.add_edge("acme")                                               # only acme's graph changes
    assert rt.decide(Q, sources=SRC, constraints=_c("globex")).id == b1.id, "globex's plan must not be invalidated by acme's graph"
    assert rt.decide(Q, sources=SRC, constraints=_c("acme")).id != a1.id


def test_a_tenant_without_a_graph_is_never_given_a_graph_plan_made_for_another():
    g = FakeGraph(tenants=("acme",))
    rt = runtime(g)
    assert retrieval_method(rt.decide(Q, sources=SRC, constraints=_c("acme"))) == GRAPH_CLOSURE
    other = rt.decide(Q, sources=SRC, constraints=_c("globex"))
    assert retrieval_method(other) != GRAPH_CLOSURE and "graph" not in other.extra


def test_the_graph_snapshot_alone_separates_two_otherwise_identical_requests_sharing_one_cache():
    shared = SnapshotPlanCache()
    ga, gb = FakeGraph(), FakeGraph()
    ga.snapshots[None], gb.snapshots[None] = "snap-A", "snap-B"
    rt_a, rt_b = runtime(ga, plan_cache=shared), runtime(gb, plan_cache=shared)
    pa = rt_a.decide(Q, sources=SRC)
    assert pa.extra["graph"]["snapshot_id"] == "snap-A" and pa.cache == "miss"
    assert rt_a.decide(Q, sources=SRC).cache == "hit"
    pb = rt_b.decide(Q, sources=SRC)                                   # identical request, other tenant's graph
    assert pb.cache != "hit" and pb.extra["graph"]["snapshot_id"] == "snap-B" and pb.id != pa.id
    assert len(shared._store) == 2
    keys = list(shared._store)
    assert keys[0].policy_fingerprint == keys[1].policy_fingerprint and keys[0].source_fingerprint != keys[1].source_fingerprint
    assert rt_a.decide(Q, sources=SRC).id == pa.id and rt_b.decide(Q, sources=SRC).id == pb.id
