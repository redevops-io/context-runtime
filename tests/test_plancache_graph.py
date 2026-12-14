"""Plan-cache correctness for plans that read a graph: the snapshot of the graph is part of the key and of replay.

A plan that used a graph provider was made against ONE snapshot of it. A different snapshot is different evidence, so it is a
different key (``KEY_SCHEMA = "v3-graph"``: the provider id and the snapshot id join the plan's sources), and ``_may_replay`` asks
for the snapshot again rather than trusting the key. A plan that does not read a graph is unaffected by what happens to one.
"""
from __future__ import annotations


from graph_fakes import Q, FakeGraph, retrieval_method, runtime

from context_runtime.plancache.cache import KEY_SCHEMA, build_key
from context_runtime.planner.graph_strategy import GRAPH_CLOSURE
from context_runtime.runtime.runtime import ContextRuntime
from context_runtime.types import Constraints, SourceRef

SRC = [SourceRef(name="kb", version="v1")]


def _keys(rt, goal_text, graph=""):
    g = rt._coerce_goal(goal_text, SRC, None)
    _, _, intent = rt._make_plan(g)
    return build_key(intent, g, graph=graph)


def test_the_key_schema_names_the_graph_component():
    assert KEY_SCHEMA == "v3-graph" and build_key.__defaults__ == ("",)
    rt = runtime(FakeGraph())
    assert _keys(rt, Q).key_schema == "v3-graph"


def test_a_graph_component_changes_the_key_and_nothing_else_does():
    rt = runtime(FakeGraph())
    plain, a, b = _keys(rt, Q), _keys(rt, Q, "sqlite:snap-1"), _keys(rt, Q, "sqlite:snap-2")
    assert plain != a and a != b and plain != b
    assert plain == _keys(rt, Q, ""), "an empty component is the key of every non-graph plan"
    assert (a.intent_normalized, a.policy_fingerprint, a.constraint_envelope) == (plain.intent_normalized, plain.policy_fingerprint,
                                                                                    plain.constraint_envelope)
    assert _keys(rt, Q, "sqlite:snap-1") != _keys(rt, Q, "duckdb:snap-1"), "the provider id is part of it"


def test_adding_an_edge_is_a_new_key_and_the_old_plan_is_not_replayed():
    g = FakeGraph()
    rt = runtime(g)
    p1 = rt.decide(Q)
    assert retrieval_method(p1) == GRAPH_CLOSURE and p1.cache == "miss" and p1.extra["graph"]["snapshot_id"] == "snap-1"
    p2 = rt.decide(Q)
    assert p2.cache == "hit" and p2.id == p1.id                      # same snapshot: deterministic replay
    g.add_edge()                                                      # the graph changed
    p3 = rt.decide(Q)
    assert p3.cache != "hit" and p3.id != p1.id, "a plan made against the old graph was replayed"
    assert p3.extra["graph"]["snapshot_id"] == "snap-3" and p3.extra["graph"]["snapshot_id"] != p1.extra["graph"]["snapshot_id"]
    assert rt.decide(Q).cache == "hit" and rt.decide(Q).id == p3.id       # and the new snapshot replays
    assert len(rt.plan_cache._store) == 2, "both snapshots keep their own entry; neither answers for the other"


def test_replay_asks_for_the_snapshot_again_even_if_the_key_would_have_matched():
    """Defence in depth: the graph can change between computing the key and replaying, so the cached plan's recorded snapshot is
    compared with the graph as it is NOW. Here the key component is neutralised so only the replay check can refuse."""
    g = FakeGraph()

    class KeyBlind(ContextRuntime):
        @staticmethod
        def _graph_key(plan):
            return ""

    rt = runtime(g)
    rt.__class__ = KeyBlind
    first = rt.decide(Q)
    assert rt.decide(Q).cache == "hit"
    g.add_edge()
    again = rt.decide(Q)
    assert again.cache != "hit" and again.id != first.id and again.extra["graph"]["snapshot_id"] == "snap-3"


def test_a_plan_that_does_not_read_a_graph_ignores_graph_changes():
    g = FakeGraph()
    rt = runtime(g)
    q = "how do I rotate the signing key"
    p1 = rt.decide(q)
    assert retrieval_method(p1) != GRAPH_CLOSURE and "graph" not in p1.extra
    g.add_edge()
    assert rt.decide(q).cache == "hit"


def test_a_replayed_graph_plan_is_refused_when_the_graph_has_gone():
    g = FakeGraph(tenants=("acme",))
    rt = runtime(g)
    c = Constraints(tenant="acme")
    rt.decide(Q, constraints=c)
    assert rt.decide(Q, constraints=c).cache == "hit"
    del g.snapshots["acme"]                                          # the tenant's graph was dropped (revoked)
    p = rt.decide(Q, constraints=c)
    assert p.cache != "hit" and retrieval_method(p) != GRAPH_CLOSURE
