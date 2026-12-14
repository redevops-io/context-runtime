"""BanditOptimizer: priors and rewards are never compared on one axis, untried plans are tried first while learning, and
the logged probabilities stay exact.

The cost model's ``PlanScore.total`` is a utility on its own scale (roughly -3.4 to 1.7), a learned value is a mean
reward in [0, 1]. Ranking an unseen plan by its total against a learned mean let the first plan observed beat every unseen
one, so greedy locked onto it. These simulations are seeded (``random.Random``, and the optimizer's own seeded generator),
so every run makes the same draws; the tolerances say how far from the expected behaviour a correct implementation may
land, not how lucky a run was.
"""
from __future__ import annotations

import random

import pytest

from context_runtime.optimizer.online import P_BASIS, BanditOptimizer, offpolicy_estimate, plan_key
from context_runtime.types import Candidate, Goal, PlanScore, StepSpec

GOAL = Goal(text="q")


class _Est:
    def estimate(self, c, g): return PlanScore(total=0.0, feasible=True)


def _cand(i: int) -> Candidate:
    return Candidate(steps=(StepSpec(type="retrieve", params={"method": f"m{i}"}),), model_tier="cheap")


CANDS = tuple(_cand(i) for i in range(4))
KEYS = tuple(plan_key(c) for c in CANDS)


def _scored(priors, cands=CANDS):
    return [(c, PlanScore(total=p, feasible=True)) for c, p in zip(cands, priors, strict=True)]


# The worst arm has the best cost-model score, and the priors are on the cost model's own (wider) scale.
MEANS = (0.3, 0.5, 0.8, 0.6)
MISLEADING = (1.7, 0.2, -3.4, 0.4)


@pytest.fixture(autouse=True)
def _learning_on(monkeypatch):
    monkeypatch.delenv("CR_LEARNING_FROZEN", raising=False)


def _bernoulli(rng: random.Random, mean: float) -> float:
    return 1.0 if rng.random() < mean else 0.0


def _run(opt, rounds, means, priors=MISLEADING, *, seed=1, ctx="c", served=None, log=None):
    rng = random.Random(seed)
    scored = _scored(priors)
    for _ in range(rounds):
        plan = opt.select(scored, GOAL, context=ctx)
        b = plan.extra["bandit"]
        r = _bernoulli(rng, means[KEYS.index(b["arm"])])
        opt.learn_from_plan(plan, r)
        if served is not None:
            served.append(b["arm"])
        if log is not None:
            log.append({**b, "reward": r})


def _greedy(opt, priors=MISLEADING, ctx="c"):
    eps, opt.bandit.epsilon = opt.bandit.epsilon, 0.0
    try:
        return opt.select(_scored(priors), GOAL, context=ctx).extra["bandit"]["arm"]
    finally:
        opt.bandit.epsilon = eps


# ── initialisation ────────────────────────────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("priors", [MISLEADING, (100.0, 50.0, -7.0, 0.0), (0.49, 0.48, 0.47, 0.46)])
def test_every_plan_is_tried_once_in_cost_model_order_whatever_the_prior_scale(priors):
    opt = BanditOptimizer(_Est(), epsilon=0.0)
    tried = []
    for r in (0.99, 0.01, 0.5, 0.7):                 # even a near-perfect first reward does not stop the others being tried
        plan = opt.select(_scored(priors), GOAL, context="c")
        tried.append(plan.extra["bandit"]["arm"])
        opt.learn_from_plan(plan, r)
    assert tried == [KEYS[i] for i in sorted(range(4), key=lambda i: -priors[i])]
    assert _greedy(opt, priors) == tried[0]          # then rewards alone decide: the 0.99 arm


def test_the_lock_in_case_a_first_reward_no_longer_beats_untried_priors():
    """One arm observed at 0.9 then 0.05 (mean 0.475) and two untried arms whose cost-model totals (0.31, 0.34) are
    below that mean: greedy used to stay on the observed arm. Now the untried arms are tried."""
    opt = BanditOptimizer(_Est(), epsilon=0.0)
    priors = (0.46, 0.31, 0.34)
    cands = CANDS[:3]
    for r in (0.9, 0.05):
        opt.learn("c", cands[0], r)
    served = [opt.select(_scored(priors, cands), GOAL, context="c").extra["bandit"]["arm"]]
    opt.learn("c", cands[2], 0.6)
    served.append(opt.select(_scored(priors, cands), GOAL, context="c").extra["bandit"]["arm"])
    assert served == [KEYS[2], KEYS[1]]


# ── unseen actions ────────────────────────────────────────────────────────────────────────────────────────────────────

def test_a_newly_eligible_plan_is_tried_even_with_a_poor_prior():
    opt = BanditOptimizer(_Est(), epsilon=0.0)
    for c in CANDS[:3]:
        opt.learn("c", c, 0.95)
    plan = opt.select(_scored((0.4, 0.4, 0.4, -3.4)), GOAL, context="c")
    assert plan.chosen is CANDS[3] and plan.extra["bandit"]["mode"] == "exploit"


def test_frozen_ranks_evidence_above_no_evidence_and_otherwise_keeps_the_cost_model(monkeypatch):
    opt = BanditOptimizer(_Est(), epsilon=0.5)
    monkeypatch.setenv("CR_LEARNING_FROZEN", "1")
    # nothing learned: the cost model decides, exactly as before this change
    assert opt.select(_scored(MISLEADING), GOAL, context="c").chosen is CANDS[0]
    monkeypatch.delenv("CR_LEARNING_FROZEN")
    opt.learn("c", CANDS[1], 0.2)
    opt.learn("c", CANDS[3], 0.7)
    monkeypatch.setenv("CR_LEARNING_FROZEN", "1")
    # frozen: nothing more will be learned, so an untried plan is not served; the best learned one is
    for _ in range(20):
        b = opt.select(_scored(MISLEADING), GOAL, context="c").extra["bandit"]
        assert (b["arm"], b["mode"], b["p"]) == (KEYS[3], "exploit", 1.0)


# ── convergence on stationary rewards, with exact logged probabilities ────────────────────────────────────────────────

@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_converges_to_the_best_arm_on_stationary_rewards(seed):
    opt = BanditOptimizer(_Est(), epsilon=0.1, seed=seed)
    served, log = [], []
    _run(opt, 3000, MEANS, seed=seed, served=served, log=log)
    best = KEYS[MEANS.index(max(MEANS))]
    assert _greedy(opt) == best
    tail = served[-1000:]
    assert tail.count(best) / len(tail) == pytest.approx(0.9, abs=0.04)       # 1-ε, the greedy arm's probability
    # every logged probability is the rule's: 1-ε for the greedy plan, ε/(m-1) for each other
    for row in log:
        expected = 0.9 if row["mode"] == "exploit" else 0.1 / 3
        assert row["p"] == pytest.approx(expected, abs=1e-6) and row["p_basis"] == P_BASIS   # logged to 6 places
    exploit_share = sum(r["mode"] == "exploit" for r in log) / len(log)
    assert exploit_share == pytest.approx(0.9, abs=0.02)
    # and those probabilities support an off-policy estimate of each arm's value
    est = offpolicy_estimate(log)
    assert est.used == len(log) and not any(est.skipped.values())
    for key, mean in zip(KEYS, MEANS, strict=True):
        n = sum(r["arm"] == key for r in log)                                  # within 4 standard errors of the truth
        assert est.values["c"][key][1] == pytest.approx(mean, abs=4 * (mean * (1 - mean) / n) ** 0.5)


# ── changing rewards ──────────────────────────────────────────────────────────────────────────────────────────────────

def _share_after_switch(discount, seed):
    opt = BanditOptimizer(_Est(), epsilon=0.1, discount=discount, seed=seed)
    _run(opt, 1500, (0.2, 0.3, 0.8, 0.4), seed=seed)                          # arm 2 is best
    served = []
    _run(opt, 600, (0.2, 0.9, 0.1, 0.4), seed=seed + 100, served=served)       # then arm 1 is
    return opt, served


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_a_discounted_bandit_tracks_a_change_in_the_best_arm(seed):
    opt, served = _share_after_switch(0.1, seed)
    assert _greedy(opt) == KEYS[1]
    assert served[-300:].count(KEYS[1]) / 300 == pytest.approx(0.9, abs=0.06)
    _, slow = _share_after_switch(0.0, seed)                                   # sample averages adapt far more slowly
    assert served[:300].count(KEYS[1]) > slow[:300].count(KEYS[1])


# ── delayed and out-of-order feedback ─────────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("seed", [1, 2, 3])
def test_late_and_out_of_order_rewards_converge_and_count_once(seed):
    rng = random.Random(seed)
    opt = BanditOptimizer(_Est(), epsilon=0.1, seed=seed)
    scored = _scored(MISLEADING)
    pending: list[tuple[int, object, float]] = []      # (due round, plan, reward)
    delivered: list[tuple[str, float]] = []
    served = []
    for t in range(4000):
        plan = opt.select(scored, GOAL, context="c")
        arm = plan.extra["bandit"]["arm"]
        served.append(arm)
        pending.append((t + rng.randint(0, 50), plan, _bernoulli(rng, MEANS[KEYS.index(arm)])))
        due = [x for x in pending if x[0] <= t]
        rng.shuffle(due)                                # arrivals in any order
        for x in due:
            pending.remove(x)
            opt.learn_from_plan(x[1], x[2])
            delivered.append((x[1].extra["bandit"]["arm"], x[2]))
    # a pending outcome is not a zero: only what arrived was counted, each exactly once
    counted = sum(n for n, _ in (opt.bandit.value("c", k) for k in KEYS))
    assert counted == len(delivered) == 4000 - len(pending)
    best = KEYS[MEANS.index(max(MEANS))]
    assert _greedy(opt) == best
    assert served[-1000:].count(best) / 1000 == pytest.approx(0.9, abs=0.05)
    # sample averages do not depend on arrival order: replaying the same outcomes in another order gives the same means
    replay = BanditOptimizer(_Est(), epsilon=0.1)
    for arm, r in sorted(delivered, key=lambda x: x[0]):
        replay.learn("c", arm, r)
    for k in KEYS:
        n1, m1 = opt.bandit.value("c", k)
        n2, m2 = replay.bandit.value("c", k)
        assert n1 == n2 and m1 == pytest.approx(m2, abs=1e-9)


def test_before_any_outcome_arrives_the_untried_order_is_kept():
    """While the first outcome is pending nothing has been observed, so greedy stays on the cost model's first plan
    (exploration aside) rather than treating the pending plan as a zero."""
    opt = BanditOptimizer(_Est(), epsilon=0.0)
    arms = {opt.select(_scored(MISLEADING), GOAL, context="c").extra["bandit"]["arm"] for _ in range(5)}
    assert arms == {KEYS[0]}


# ── negative transfer ─────────────────────────────────────────────────────────────────────────────────────────────────

def test_evidence_in_one_context_does_not_move_another():
    trained = BanditOptimizer(_Est(), epsilon=0.1, seed=7)
    _run(trained, 1500, (0.9, 0.1, 0.1, 0.1), ctx="a")                         # context a learns that arm 0 is great
    fresh = BanditOptimizer(_Est(), epsilon=0.1, seed=7)
    assert all(trained.bandit.value("b", k)[0] == 0 for k in KEYS)
    for priors in (MISLEADING, (0.1, 0.2, 0.3, 0.4)):
        assert _greedy(trained, priors, ctx="b") == _greedy(fresh, priors, ctx="b")
    # context b learns from its own outcomes only, and ends on its own best arm
    _run(trained, 2000, (0.1, 0.1, 0.1, 0.8), ctx="b", seed=3)
    assert _greedy(trained, ctx="b") == KEYS[3] and _greedy(trained, ctx="a") == KEYS[0]
