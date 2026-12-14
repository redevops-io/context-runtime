"""BanditOptimizer: priors and rewards are never compared on one axis, untried plans are tried first while learning, a
plan that yields no reward is not served greedily forever, and the logged probabilities stay exact.

The cost model's ``PlanScore.total`` is a utility on its own scale (roughly -3.4 to 1.7), a learned value is a mean
reward in [0, 1]. Ranking an unseen plan by its total against a learned mean let the first plan observed beat every unseen
one, so greedy locked onto it. These simulations are seeded (``random.Random``, and the optimizer's own seeded generator),
so every run makes the same draws; the tolerances say how far from the expected behaviour a correct implementation may
land, not how lucky a run was.

Each behaviour test asserts something the fixed rule guarantees and the old rule (an unseen plan ranked by its cost-model
total against learned means) violates. Where the old rule already behaved correctly, the test is a guard and its
docstring says so.
"""
from __future__ import annotations

import copy
import random

import pytest

from context_runtime.optimizer.online import FORCED_ATTEMPTS, P_BASIS, BanditOptimizer, offpolicy_estimate, plan_key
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
    """The plan the next exploit would serve, without changing anything: no attempt counted, no random draw used."""
    saved = (opt.bandit.epsilon, opt._rng, copy.deepcopy(getattr(opt, "_attempts", None)))
    opt.bandit.epsilon = 0.0
    try:
        return opt.select(_scored(priors, CANDS[:len(priors)]), GOAL, context=ctx).extra["bandit"]["arm"]
    finally:
        opt.bandit.epsilon, opt._rng = saved[0], saved[1]
        if saved[2] is not None:
            opt._attempts = saved[2]


def _noisy(rng: random.Random, mean: float) -> float:
    """A low-noise reward: one sample tells 0.8 from 0.6."""
    return min(1.0, max(0.0, rng.gauss(mean, 0.05)))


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


# ── a plan that never yields a reward ─────────────────────────────────────────────────────────────────────────────────

def test_a_plan_whose_reward_never_arrives_is_not_served_greedily_forever():
    """Regression: priors (0.5, 0.2, 0.1); plan a never gets a reward (its execution raises, or the data-use guard skips
    learning), b and c are rewarded 0.9. Counting rewards alone kept a in the forced-exploration tier, so it was the
    greedy plan for good (about 1,775 of 2,000 rounds). FORCED_ATTEMPTS unrewarded attempts end its forced
    exploration."""
    cands = CANDS[:3]
    scored = _scored((0.5, 0.2, 0.1), cands)
    opt = BanditOptimizer(_Est(), epsilon=0.1, seed=1)
    served, exploited_a = [], 0
    for _ in range(2000):
        plan = opt.select(scored, GOAL, context="c")
        arm = plan.extra["bandit"]["arm"]
        served.append(arm)
        if arm == KEYS[0]:
            exploited_a += plan.extra["bandit"]["mode"] == "exploit"
            continue                                     # no reward for a, ever
        opt.learn_from_plan(plan, 0.9)
    assert exploited_a == FORCED_ATTEMPTS                # its forced attempts; after that only exploration serves it
    assert served.count(KEYS[0]) == pytest.approx(FORCED_ATTEMPTS + 2000 * 0.05, abs=40)   # then ε/(m-1)
    assert served.count(KEYS[1]) == pytest.approx(2000 * 0.9, abs=60)           # 1-ε: b, the first of the 0.9 plans
    assert _greedy(opt, (0.5, 0.2, 0.1)) == KEYS[1]


@pytest.mark.parametrize("k", [1, 2, 5])
def test_forced_attempts_bounds_how_often_an_unrewarded_plan_is_forced(k):
    opt = BanditOptimizer(_Est(), epsilon=0.0, forced_attempts=k)
    scored = _scored((0.5, 0.2, 0.1), CANDS[:3])
    served = [opt.select(scored, GOAL, context="c").extra["bandit"]["arm"] for _ in range(3 * k + 2)]
    assert served[:3 * k] == [KEYS[0]] * k + [KEYS[1]] * k + [KEYS[2]] * k            # nothing rewarded: each in turn
    assert served[3 * k:] == [KEYS[0]] * 2                                             # then the cost model decides


@pytest.mark.parametrize("bad", [0, -1, 1.5, True, "3"])
def test_forced_attempts_must_be_a_whole_number_of_at_least_one(bad):
    with pytest.raises(ValueError):
        BanditOptimizer(_Est(), forced_attempts=bad)


def test_frozen_counts_no_attempts(monkeypatch):
    opt = BanditOptimizer(_Est(), epsilon=0.0)
    monkeypatch.setenv("CR_LEARNING_FROZEN", "1")
    for _ in range(3):
        assert opt.select(_scored(MISLEADING), GOAL, context="c").chosen is CANDS[0]
    assert opt._attempts == {}
    monkeypatch.delenv("CR_LEARNING_FROZEN")
    assert opt.select(_scored(MISLEADING), GOAL, context="c").chosen is CANDS[0]   # still untried once learning resumes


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



def test_frozen_a_fractional_count_is_not_evidence(monkeypatch):
    """The plan optimizer's frozen tier uses the one rule for an observation (a count of at least 1): a plan whose count
    is below 1 (a loaded or edited file) is ranked with the plans never observed, not above an observed one. A guard:
    ``value()`` already reported such a count as 0."""
    opt = BanditOptimizer(_Est(), epsilon=0.0)
    opt.learn("c", CANDS[1], 0.99)
    opt.learn("c", CANDS[3], 0.6)
    opt.bandit.stats["c"][KEYS[1]][0] = 0.5
    monkeypatch.setenv("CR_LEARNING_FROZEN", "1")
    assert opt.select(_scored(MISLEADING), GOAL, context="c").extra["bandit"]["arm"] == KEYS[3]

# ── convergence on stationary rewards, with exact logged probabilities ────────────────────────────────────────────────

@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_with_little_exploration_the_best_plan_is_found_at_once(seed):
    """ε = 0.01 and a misleading cost model (the best plan has the worst total). Trying every plan once finds the best
    one in the first four rounds. The old rule served the first plan, moved to the next prior only when that one's mean
    fell below it, and then stayed on any plan whose mean beat the remaining priors, so the best plan was found only by
    exploration (about one round in 300 per plan)."""
    rng = random.Random(seed)
    opt = BanditOptimizer(_Est(), epsilon=0.01, seed=seed)
    scored = _scored(MISLEADING)
    served = []
    for _ in range(300):
        plan = opt.select(scored, GOAL, context="c")
        arm = plan.extra["bandit"]["arm"]
        served.append(arm)
        opt.learn_from_plan(plan, _noisy(rng, MEANS[KEYS.index(arm)]))
    best = KEYS[MEANS.index(max(MEANS))]
    assert set(served[:4]) == set(KEYS)
    assert served.count(best) / len(served) >= 0.95


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_converges_to_the_best_arm_on_stationary_rewards(seed):
    """Guard: with ε = 0.1 and 3,000 rounds the old rule converged as well (exploration finds every plan eventually).
    This keeps the long-run behaviour and the logged probabilities exact under the new rank key."""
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
    """Guard: once every plan has evidence the rank key is the learned value alone, as it was before, so a discounted
    bandit tracked a change under the old rule too. This keeps that true."""
    opt, served = _share_after_switch(0.1, seed)
    assert _greedy(opt) == KEYS[1]
    assert served[-300:].count(KEYS[1]) / 300 == pytest.approx(0.9, abs=0.06)
    _, slow = _share_after_switch(0.0, seed)                                   # sample averages adapt far more slowly
    assert served[:300].count(KEYS[1]) > slow[:300].count(KEYS[1])


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_when_rewards_change_with_new_plans_the_new_best_plan_is_tried_at_once(seed):
    """Rewards change and two plans become eligible at the same time (a new plan shape), with cost-model totals (0.3,
    0.2) below the old plans' decayed values. The new plans are tried at once, and the better one takes over. Under the
    old rule their totals were compared with the old plans' rewards, so they waited for exploration."""
    rng = random.Random(seed)
    opt = BanditOptimizer(_Est(), epsilon=0.02, discount=0.1, seed=seed)
    before = _scored((0.5, 0.4), CANDS[:2])
    for _ in range(300):
        plan = opt.select(before, GOAL, context="c")
        opt.learn_from_plan(plan, _noisy(rng, 0.6))
    after = _scored((0.5, 0.4, 0.3, 0.2))
    means = (0.4, 0.4, 0.9, 0.1)
    served = []
    for _ in range(200):
        plan = opt.select(after, GOAL, context="c")
        arm = plan.extra["bandit"]["arm"]
        served.append(arm)
        opt.learn_from_plan(plan, _noisy(rng, means[KEYS.index(arm)]))
    assert KEYS[2] in served[:5]
    assert served.count(KEYS[2]) / len(served) >= 0.9


# ── delayed and out-of-order feedback ─────────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("seed", [1, 2, 3])
def test_while_outcomes_are_pending_the_other_plans_are_tried(seed):
    """Every reward arrives 50 rounds late. FORCED_ATTEMPTS attempts without a reward end a plan's forced exploration,
    so the first rounds try all four plans, and once their rewards arrive the best one is served. The old rule served
    the first plan for the whole delay, then the next by prior, and stayed on any plan whose mean beat the remaining
    priors, so the best plan (worst total) waited for exploration."""
    rng = random.Random(seed)
    opt = BanditOptimizer(_Est(), epsilon=0.01, seed=seed)
    scored = _scored(MISLEADING)
    pending, served = [], []
    for t in range(400):
        plan = opt.select(scored, GOAL, context="c")
        arm = plan.extra["bandit"]["arm"]
        served.append(arm)
        pending.append((t + 50, plan, _noisy(rng, MEANS[KEYS.index(arm)])))
        for x in [x for x in pending if x[0] <= t]:
            pending.remove(x)
            opt.learn_from_plan(x[1], x[2])
    best = KEYS[MEANS.index(max(MEANS))]
    assert set(served[:4 * FORCED_ATTEMPTS]) == set(KEYS)
    assert served[100:].count(best) / len(served[100:]) >= 0.95
    counted = sum(n for n, _ in (opt.bandit.value("c", k) for k in KEYS))
    assert counted == 400 - len(pending)                 # a pending outcome is not a zero: only arrivals counted


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_late_and_out_of_order_rewards_converge_and_count_once(seed):
    """Guard: sample averages do not depend on arrival order, and each arrival counts once. The old rule did this too."""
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
    counted = sum(n for n, _ in (opt.bandit.value("c", k) for k in KEYS))
    assert counted == len(delivered) == 4000 - len(pending)
    best = KEYS[MEANS.index(max(MEANS))]
    assert _greedy(opt) == best
    assert served[-1000:].count(best) / 1000 == pytest.approx(0.9, abs=0.05)
    replay = BanditOptimizer(_Est(), epsilon=0.1)
    for arm, r in sorted(delivered, key=lambda x: x[0]):
        replay.learn("c", arm, r)
    for k in KEYS:
        n1, m1 = opt.bandit.value("c", k)
        n2, m2 = replay.bandit.value("c", k)
        assert n1 == n2 and m1 == pytest.approx(m2, abs=1e-9)


# ── negative transfer ─────────────────────────────────────────────────────────────────────────────────────────────────

def test_a_plan_learned_in_one_context_does_not_change_another_contexts_choices():
    """Context a learns that plan 0 is excellent, and has served every plan. Context b has served nothing, so it still
    tries every plan once in its own cost-model order (a's evidence and a's attempts are not b's), and then serves its
    own best plan, which is not a's. Under the old rule b served its first prior, then stayed on whichever plan's
    mean first beat the remaining priors."""
    opt = BanditOptimizer(_Est(), epsilon=0.0, seed=7)
    a_priors, b_priors = MISLEADING, (0.1, 0.2, 0.3, 0.4)
    rng = random.Random(7)
    for _ in range(200):
        plan = opt.select(_scored(a_priors), GOAL, context="a")
        opt.learn_from_plan(plan, _noisy(rng, (0.95, 0.1, 0.1, 0.1)[KEYS.index(plan.extra["bandit"]["arm"])]))
    assert _greedy(opt, a_priors, ctx="a") == KEYS[0]
    b_means = (0.2, 0.85, 0.3, 0.45)
    served = []
    for _ in range(20):
        plan = opt.select(_scored(b_priors), GOAL, context="b")
        arm = plan.extra["bandit"]["arm"]
        served.append(arm)
        opt.learn_from_plan(plan, _noisy(rng, b_means[KEYS.index(arm)]))
    assert served[:4] == [KEYS[3], KEYS[2], KEYS[1], KEYS[0]]               # b's own cost-model order
    assert served[4:] == [KEYS[1]] * 16                                        # then b's own best
    assert _greedy(opt, a_priors, ctx="a") == KEYS[0]                          # and a is unchanged


@pytest.mark.parametrize("frozen", [False, True])
def test_preview_shows_the_plan_select_exploits_under_the_tiered_key(monkeypatch, frozen):
    """EXPLAIN (``preview``) ranks with the same tiered key and frozen flag as ``select``. With ε = 0 every select is
    greedy, so what preview showed is what select then serves: through the forced tries of untried plans, the move to
    learned means, and while frozen."""
    if frozen:
        monkeypatch.setenv("CR_LEARNING_FROZEN", "1")
    opt = BanditOptimizer(_Est(), epsilon=0.0)
    rng = random.Random(3)
    scored = _scored(MISLEADING)
    for _ in range(3 * len(CANDS)):
        shown = opt.preview(scored, GOAL, context="c").extra["bandit"]["arm"]
        served = opt.select(scored, GOAL, context="c")
        assert served.extra["bandit"]["arm"] == shown
        opt.learn_from_plan(served, _bernoulli(rng, MEANS[KEYS.index(shown)]))
