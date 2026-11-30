"""Measured cost for LOCAL graph providers (``graph.closure``); the HippoRAG-like prior for the ``graph`` method is untouched.

The old model priced every graph method as a Personalized-PageRank build (recall 0.92-0.93, +$0.03, +5 s). A bounded traversal over a
local edge table costs latency, not dollars, and it is measurable: observations keyed (provider, query kind, depth bucket, graph size
bucket), folded in by ``HeuristicEstimator.observe`` from the ``graph`` span of every executed trace. Cold start is a documented,
conservative prior, never a claim about recall.
"""
from __future__ import annotations

from dataclasses import replace

import pytest
from graph_fakes import Q, FakeGraph, runtime

from context_runtime.costmodel import graph_stats
from context_runtime.costmodel.estimators import HeuristicEstimator
from context_runtime.costmodel.profile import CostProfile
from context_runtime.types import Candidate, Goal, Plan, Span, StepSpec, Trace


def cand(method, tier="cheap", **params):
    return Candidate(steps=(StepSpec("retrieve", {"method": method, "top_k": 50, **params}), StepSpec("compress", {"target_tokens": 3000}),
                            StepSpec("route", {"tier": tier}), StepSpec("reason", {"strategy": "single_shot"})), model_tier=tier)


def used_trace(plan, *, seconds, provider="sqlite", query="dependents_of", depth=8, edges=500, verified=None, exact=True, complete=True):
    span = Span(name="graph", kind="retrieve", start="t", end="t", attrs={
        "outcome": "used", "provider": provider, "query": query, "depth": depth, "edges_in_graph": edges,
        "elapsed_seconds": seconds, "exact": exact, "complete": complete, "hits": 3})
    return Trace(plan_id=plan.id, goal_text=Q, spans=(span,), verification_passed=verified)


def plan_of(est, c, goal):
    from context_runtime.types import Intent
    return Plan(intent=Intent(bucket="conceptual"), chosen=c, score=est.estimate(c, goal))


GOAL = Goal(text=Q)                                         # graph-shaped, not a multi-hop bucket
HOP = Goal(text="how is the checkout outage related to the cert expiry across services")   # multi_hop bucket


def test_the_hipporag_prior_for_the_remote_graph_method_is_unchanged():
    est = HeuristicEstimator()
    hybrid, graph = est.estimate(cand("hybrid"), HOP), est.estimate(cand("graph"), HOP)
    assert graph.cost_usd == pytest.approx(hybrid.cost_usd + 0.03) and graph.latency_seconds == pytest.approx(hybrid.latency_seconds + 5.0)
    assert est.estimate(cand("graph"), HOP).expected_accuracy == pytest.approx(0.78 * (0.7 + 0.3 * 0.93), abs=1e-4)
    cy = est.estimate(cand("cypher"), GOAL)
    assert cy.expected_accuracy == pytest.approx(0.78 * (0.7 + 0.3 * 0.92), abs=1e-4)


def test_cold_start_is_the_documented_conservative_prior_and_not_a_recall_claim():
    est = HeuristicEstimator()
    c = cand("graph.closure", provider="sqlite", query="dependents_of", max_depth=8, edges=500)
    s = est.estimate(c, GOAL)
    base = est.estimate(cand("hybrid"), Goal(text="how do I rotate the signing key"))
    assert graph_stats.COLD_START == {"latency_seconds": 1.0, "cost_usd": 0.0, "recall": 0.70}
    assert s.cost_usd == pytest.approx(0.05) and s.latency_seconds == pytest.approx(8.0 + 1.0)
    assert s.expected_accuracy == pytest.approx(0.78 * (0.7 + 0.3 * 0.70), abs=1e-4), "recall is the neutral default, not 0.92/0.93"
    pred = est.graph_obs.predict(graph_stats.key_for("sqlite", "dependents_of", 8, 500))
    assert (pred.source, pred.samples, pred.recall) == ("cold_start", 0, 0.70) and base is not None


def test_observed_latency_replaces_the_cold_start_for_its_own_key_only():
    est = HeuristicEstimator()
    c = cand("graph.closure", provider="sqlite", query="dependents_of", max_depth=8, edges=500)
    p = plan_of(est, c, GOAL)
    for s in (0.010, 0.020, 0.030):
        est.observe(p, used_trace(p, seconds=s))
    pred = est.graph_obs.predict(graph_stats.key_for("sqlite", "dependents_of", 8, 500))
    assert pred.source == "measured" and pred.samples == 3 and pred.latency_seconds == pytest.approx(0.02, abs=1e-3)
    assert est.estimate(c, GOAL).latency_seconds == pytest.approx(8.0 + 0.02, abs=0.01)
    # a different provider, query kind, depth bucket or graph size bucket is a different cell
    for other in (dict(provider="duckdb"), dict(query="derivation_chain"), dict(max_depth=2), dict(edges=500_000)):
        c2 = cand("graph.closure", **{**dict(provider="sqlite", query="dependents_of", max_depth=8, edges=500), **other})
        assert est.estimate(c2, GOAL).latency_seconds == pytest.approx(9.0), other


def test_the_key_is_provider_query_kind_depth_bucket_and_size_bucket():
    k = graph_stats.key_for
    assert k("sqlite", "dependents_of", 8, 500) == "graph.closure|sqlite|dependents_of|d8|sxs"
    assert (graph_stats.depth_bucket(1), graph_stats.depth_bucket(2), graph_stats.depth_bucket(3), graph_stats.depth_bucket(5)) == (1, 2, 4, 8)
    assert [graph_stats.size_bucket(n) for n in (0, 999, 1_000, 99_999, 100_000, None)] == ["xs", "xs", "s", "m", "l", "unknown"]
    assert k("sqlite", "a", 8, 5) != k("duckdb", "a", 8, 5) != k("duckdb", "b", 8, 5) != k("duckdb", "b", 2, 5) != k("duckdb", "b", 2, 50_000)


def test_the_only_quality_signal_learned_is_the_verified_rate_blended_with_the_neutral_prior():
    est = HeuristicEstimator()
    c = cand("graph.closure", provider="sqlite", query="q", max_depth=4, edges=10)
    p = plan_of(est, c, GOAL)
    key = graph_stats.key_for("sqlite", "q", 4, 10)
    for _ in range(3):                                   # no verification step ran: nothing about quality is learned
        est.observe(p, used_trace(p, seconds=0.01, provider="sqlite", query="q", depth=4, edges=10, verified=None))
    assert est.graph_obs.predict(key).recall == 0.70
    for _ in range(10):
        est.observe(p, used_trace(p, seconds=0.01, provider="sqlite", query="q", depth=4, edges=10, verified=True))
    good = est.graph_obs.predict(key).recall
    assert 0.70 < good < 1.0 and good == pytest.approx((10 * 1.0 + 5 * 0.70) / 15)
    bad_est = HeuristicEstimator()
    for _ in range(10):
        bad_est.observe(p, used_trace(p, seconds=0.01, provider="sqlite", query="q", depth=4, edges=10, verified=False))
    assert bad_est.graph_obs.predict(key).recall < 0.70
    assert est.graph_obs.rate(key, "exact") == 1.0 and est.graph_obs.rate(key, "complete") == 1.0


def test_a_demoted_graph_span_teaches_the_cost_model_nothing():
    est = HeuristicEstimator()
    c = cand("graph.closure", provider="sqlite", query="q", max_depth=4, edges=10)
    p = plan_of(est, c, GOAL)
    t = used_trace(p, seconds=9.0, provider="sqlite", query="q", depth=4, edges=10)
    demoted = replace(t, spans=(replace(t.spans[0], attrs={**t.spans[0].attrs, "outcome": "demoted"}),))
    est.observe(p, demoted)
    assert est.graph_obs.predict(graph_stats.key_for("sqlite", "q", 4, 10)).samples == 0


def test_a_different_plan_is_never_folded_into_the_graph_observations():
    est = HeuristicEstimator()
    c = cand("hybrid")
    p = plan_of(est, c, GOAL)
    est.observe(p, used_trace(p, seconds=5.0))
    assert est.graph_obs.profile._cells == {}


def test_observations_persist_with_the_profile_they_live_in(tmp_path):
    path = tmp_path / "profile.json"
    est = HeuristicEstimator(profile=CostProfile(path))
    c = cand("graph.closure", provider="sqlite", query="q", max_depth=4, edges=10)
    p = plan_of(est, c, GOAL)
    est.observe(p, used_trace(p, seconds=0.5, provider="sqlite", query="q", depth=4, edges=10))
    again = HeuristicEstimator(profile=CostProfile(path))
    pred = again.graph_obs.predict(graph_stats.key_for("sqlite", "q", 4, 10))
    assert pred.source == "measured" and pred.latency_seconds == pytest.approx(0.5)


def test_executing_through_the_runtime_feeds_the_estimator():
    g = FakeGraph()
    g.elapsed = 0.25
    rt = runtime(g)
    key = graph_stats.key_for("fake-sql", "dependents_of", 8, 2)
    assert rt.estimator.graph_obs.predict(key).source == "cold_start"
    for _ in range(2):
        rt.run(Q)
    pred = rt.estimator.graph_obs.predict(key)
    assert pred.source == "measured" and pred.samples == 2 and pred.latency_seconds == pytest.approx(0.25)
    # and the next plan is costed from the measurement, not from the cold start
    ex = rt.explain(Q)
    chosen_cand, chosen_score = next((c, sc) for c, sc in ex.candidates
                                     if c.steps[0].params["method"] == "graph.closure" and c.model_tier == ex.chosen.chosen.model_tier)
    cold = HeuristicEstimator().estimate(chosen_cand, Goal(text=Q))
    assert chosen_score.latency_seconds == pytest.approx(cold.latency_seconds - graph_stats.COLD_START["latency_seconds"] + 0.25, abs=0.01)
