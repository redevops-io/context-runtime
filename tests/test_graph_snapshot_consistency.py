"""One answer, one snapshot. The graph can change between planning and execution; an answer is never assembled from two snapshots.

Guarantees tested (contract-free, with a scripted graph): a snapshot that moved between plan and execute is planned again ONCE against the
graph as it is; if it moves again the candidate is demoted (typed Limitation, or an approximation only if the request allows one); hits that
name different snapshots are refused. ``test_graph_snapshot_consistency_providers.py`` repeats the cases on the SQLite and DuckDB providers.
"""
from __future__ import annotations

from graph_fakes import Q, FakeGraph, retrieval_method, runtime

from context_runtime.planner.graph_strategy import GRAPH_CLOSURE
from context_runtime.types import Constraints


def graph_spans(res):
    return [s.attrs for s in res.trace.spans if s.name == "graph"]


def test_a_graph_that_changed_between_plan_and_execute_is_planned_again_never_answered_from_the_old_plan():
    g = FakeGraph()
    rt = runtime(g)
    goal = rt._coerce_goal(Q, None, None)
    plan = rt.decide(Q)
    assert plan.extra["graph"]["snapshot_id"] == "snap-1"
    g.add_edge()                                                # a writer commits after planning
    ctx = rt.build_context(plan, goal)
    assert ctx.limitation is None and ctx.plan.chosen.steps[0].params["method"] == GRAPH_CLOSURE
    assert ctx.plan.extra["graph"]["snapshot_id"] == "snap-3", "the plan that executed was made against the graph that was read"
    assert ctx.extra["graph"]["snapshot_id"] == "snap-3" and ctx.extra["graph"]["plan_snapshot_id"] == "snap-3"
    first = ctx.extra["graph_demotions"][0]
    assert (first["reason"], first["outcome"], first["planned_snapshot_id"], first["read_snapshot_id"]) == ("snapshot_changed", "replanned", "snap-1", "snap-3")


def test_through_run_the_trace_says_the_plan_was_replanned_and_which_snapshots_were_involved():
    g = FakeGraph()
    rt = runtime(g)
    plan = rt.decide(Q)
    g.add_edge()
    res = rt.execute(rt.build_context(plan, rt._coerce_goal(Q, None, None)), rt._coerce_goal(Q, None, None))
    spans = graph_spans(res)
    assert spans[0]["outcome"] == "replanned" and spans[-1]["outcome"] == "used" and spans[-1]["snapshot_id"] == "snap-3"


def test_a_graph_that_keeps_changing_is_demoted_after_one_replan_and_never_served():
    g = FakeGraph()
    g.drift = True                                               # the snapshot moves under every read
    res = runtime(g).run(Q)
    assert res.limitation is not None and res.limitation.kind == "no_eligible_plan" and not res.answer
    reasons = [d["reason"] for d in res.trace.extra["graph"]["demotions"]]
    assert reasons == ["snapshot_changed", "snapshot_changed"] and len(g.calls) == 2, "exactly one re-plan, then demotion"
    assert res.trace.extra["graph"]["used"] is None


def test_a_graph_that_keeps_changing_may_be_approximated_only_when_the_request_allows_it():
    g = FakeGraph()
    g.drift = True
    res = runtime(g).run(Q, constraints=Constraints(allow_approximation=True))
    assert res.limitation is None and retrieval_method(res.plan) != GRAPH_CLOSURE
    assert res.trace.extra["graph"]["approximation"]["reason"] == "snapshot_changed"


def test_a_required_exact_answer_from_a_graph_that_keeps_changing_is_refused():
    g = FakeGraph()
    g.drift = True
    res = runtime(g).run(Q, constraints=Constraints(require_exact=True))
    assert res.limitation is not None and not res.answer


def test_hits_of_one_answer_that_name_different_snapshots_are_refused():
    g = FakeGraph()
    g.mixed = True
    res = runtime(g).run(Q)
    assert res.limitation is not None and not res.answer
    d = res.trace.extra["graph"]["demotions"][0]
    assert d["reason"] == "snapshot_changed" and "different snapshots" in d["error"]


def test_the_plan_cache_never_serves_a_plan_across_a_snapshot_change_and_replays_within_one():
    g = FakeGraph()
    rt = runtime(g)
    a = rt.decide(Q)
    assert rt.decide(Q).id == a.id
    g.add_edge()
    b = rt.decide(Q)
    assert b.id != a.id and b.extra["graph"]["snapshot_id"] != a.extra["graph"]["snapshot_id"]
