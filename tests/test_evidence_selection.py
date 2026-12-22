import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from context_runtime.learning.scope import LearningScope
from context_runtime.optimizer.evidence import EvidenceReview
from context_runtime.optimizer.knapsack import KnapsackOptimizer
from context_runtime.types import Candidate, Constraints, Goal, PlanScore

A = Candidate((), "local")
B = Candidate((), "remote")
scope = LearningScope("m", "p", "s", "w", "c", "tenant", "r")
data = dict(schema="discovery.learning.v1", evidence_id="123", scope=scope.ref,
            candidate="remote", baseline="local", objectives=dict(speed=.1, quality=.2),
            support=20, pending=0, violations=0, as_of=100, status="qualified", reviewer="judge")


def envelope(**fields):
    raw = json.dumps(dict(data, **fields), sort_keys=True, separators=(",", ":")).encode()
    return EvidenceReview(raw, lambda b: "judge" if b == raw else None,
                          lambda c: c.model_tier,
                          lambda g, ctx: replace(scope, authz=g.constraints.tenant, workload=ctx),
                          frozenset({"judge"}), frozenset(data["objectives"]), 20, 5, 101)


def choose(review, score=PlanScore(), tenant="tenant", ctx="w", policy=None, trust=None, **limits):
    goal = Goal("test", constraints=Constraints(tenant=tenant, **limits))
    return KnapsackOptimizer(None, policy, trust).select(
        [(A, PlanScore()), (B, score)], goal, ctx, evidence=review)


def test_tie():
    assert choose(None).chosen is A
    result = choose(envelope())
    assert result.chosen is B
    assert "123" in result.rejected[0][1]


@pytest.mark.parametrize("change", [
    dict(status="rejected"), dict(status="experimental"), dict(reviewer="self"),
    dict(pending=1), dict(violations=1), dict(support=19), dict(as_of=95), dict(as_of=102),
    dict(baseline="other"), dict(candidate="other"), dict(schema="new"),
    dict(objectives=dict(speed=1)), dict(objectives=dict(speed=1, quality=0)),
    dict(objectives=dict(speed=1, quality=-1)), dict(objectives=dict(speed=True, quality=1)),
    dict(objectives=dict(speed=1, quality=float("nan"))),
])
def test_reject(change):
    assert choose(envelope(**change)).chosen is A


def test_authority_and_scope():
    e = envelope()
    assert choose(replace(e, payload=envelope(support=40).payload)).chosen is A
    assert choose(replace(e, verify=lambda _: "stranger")).chosen is A
    assert choose(replace(e, identify=lambda _: "collision")).chosen is A
    assert choose(e, tenant="other").chosen is A
    assert choose(e, ctx="different").chosen is A
    assert choose(e, PlanScore(total=-.1)).chosen is A
    assert choose(e, PlanScore(feasible=False)).chosen is A
    assert choose(e, PlanScore(cost_usd=2), max_cost_usd=1).chosen is A
    assert choose(e, sensitivity="restricted").chosen is A
    assert choose(e, trust=SimpleNamespace(score=lambda c,g: int(c is A))).chosen is A
    assert choose(e, policy=SimpleNamespace(feasible=lambda c,g,s: "denied" if c is B else None)).chosen is A
    result = choose(e, require_verification=True)
    assert result.chosen is A and not result.score.feasible
