"""Generation-4 online-learning optimizer: contextual-bandit selection with exploration, learning
from reward, off-policy evaluation, and composition with the Phase-0 governance seam.
"""
from __future__ import annotations

from context_runtime.optimizer.online import BanditOptimizer, offpolicy_values, plan_key
from context_runtime.types import Candidate, Goal, PlanScore, StepSpec


def _cand(tier: str, method: str = "bm25") -> Candidate:
    return Candidate(steps=(StepSpec(type="retrieve", params={"method": method}),), model_tier=tier)


def _score(total: float) -> PlanScore:
    return PlanScore(total=total, feasible=True)


class _Est:  # unused by select(); present so BanditOptimizer(estimator=...) is realistic
    def estimate(self, c, g): return _score(0.5)
    def statistics(self, bucket=None): raise NotImplementedError
    def observe(self, p, t): raise NotImplementedError


def test_exploit_picks_highest_prior_when_epsilon_zero():
    opt = BanditOptimizer(_Est(), epsilon=0.0)
    goal = Goal(text="q")
    hi, lo = _cand("premium", "hybrid"), _cand("local", "bm25")
    plan = opt.select([(lo, _score(0.4)), (hi, _score(0.9))], goal, context="synthesis")
    assert plan.chosen is hi
    assert plan.extra["bandit"]["mode"] == "exploit"
    assert plan.extra["bandit"]["p"] == 1.0          # greedy under ε=0 has propensity 1


def test_exploration_serves_a_non_greedy_arm():
    opt = BanditOptimizer(_Est(), epsilon=1.0)        # always explore
    goal = Goal(text="q")
    hi, lo = _cand("premium", "hybrid"), _cand("local", "bm25")
    plan = opt.select([(hi, _score(0.9)), (lo, _score(0.4))], goal, context="synthesis")
    assert plan.chosen is lo                          # the non-greedy arm
    assert plan.extra["bandit"]["mode"] == "explore"
    assert plan.extra["bandit"]["p"] == 1.0           # ε=1, m=2: the one non-greedy arm is certain


def test_logged_propensity_matches_the_selection_rule():
    """The logged p is the probability with which select() actually chooses the served arm: greedy 1 - ε, each
    other arm ε / (m - 1). Checked against empirical choice frequencies, and the probabilities sum to 1."""
    eps, n = 0.3, 20000
    opt = BanditOptimizer(_Est(), epsilon=eps)
    goal = Goal(text="q")
    cands = [_cand("premium", "hybrid"), _cand("local", "bm25"), _cand("local", "graph"), _cand("mid", "dense")]
    scored = [(cands[0], _score(0.9))] + [(c, _score(0.4)) for c in cands[1:]]
    m = len(scored)
    counts, logged = {}, {}
    for _ in range(n):
        plan = opt.select(scored, goal, context="c")
        k = plan_key(plan.chosen)
        counts[k] = counts.get(k, 0) + 1
        logged.setdefault(k, set()).add(plan.extra["bandit"]["p"])
    greedy = plan_key(cands[0])
    assert logged[greedy] == {round(1 - eps, 6)}
    for c in cands[1:]:
        assert logged[plan_key(c)] == {round(eps / (m - 1), 6)}
    for k, c in counts.items():
        assert abs(c / n - next(iter(logged[k]))) < 0.015, k
    assert abs(sum(next(iter(v)) for v in logged.values()) - 1.0) < 1e-6


def test_single_feasible_arm_has_propensity_one():
    opt = BanditOptimizer(_Est(), epsilon=0.5)
    plan = opt.select([(_cand("local", "bm25"), _score(0.4))], Goal(text="q"), context="c")
    assert plan.extra["bandit"]["p"] == 1.0


def test_learning_shifts_the_exploit_choice():
    opt = BanditOptimizer(_Est(), epsilon=0.0)
    goal = Goal(text="q")
    a, b = _cand("premium", "hybrid"), _cand("local", "graph")   # a prior 0.9 > b prior 0.4
    scored = [(a, _score(0.9)), (b, _score(0.4))]
    assert opt.select(scored, goal, context="multi_hop").chosen is a   # prior wins first

    for _ in range(3):                                # b turns out to be worth 1.0 in practice
        opt.learn("multi_hop", b, 1.0)
    assert opt.select(scored, goal, context="multi_hop").chosen is b   # learned value beats a's prior


def test_learn_from_plan_uses_recorded_context_and_arm():
    opt = BanditOptimizer(_Est(), epsilon=0.0)
    goal = Goal(text="q")
    b = _cand("local", "graph")
    plan = opt.select([(_cand("premium", "hybrid"), _score(0.9)), (b, _score(0.4))], goal, context="mh")
    # feed reward back for the *served* arm via the plan's recorded (context, arm)
    for _ in range(3):
        opt.learn_from_plan(
            opt.select([(b, _score(0.4))], goal, context="mh"), 1.0
        )
    n, mean = opt.bandit.value("mh", plan_key(b))
    assert n == 3 and mean == 1.0


class _LocalOnly:
    def feasible(self, cand, goal, score):
        return None if cand.model_tier == "local" else "local models only"


def test_policy_filters_before_any_exploration():
    """Even with ε=1 (always explore), a policy-infeasible arm is never in the pool → never served."""
    opt = BanditOptimizer(_Est(), epsilon=1.0, policy=_LocalOnly())
    goal = Goal(text="q")
    ext, loc = _cand("premium", "hybrid"), _cand("local", "bm25")
    plan = opt.select([(ext, _score(0.9)), (loc, _score(0.4))], goal, context="synthesis")
    assert plan.chosen is loc
    assert any(c is ext and r.startswith("policy:") for c, r in plan.rejected)


def test_offpolicy_evaluation_surfaces_a_rare_but_better_arm():
    """Tier 1: a high-reward arm that was rarely served (low p) still scores highest, because IPS
    up-weights it — so the planner can prefer it without ever running it on the live path."""
    logs = [
        {"context": "mh", "arm": "hybrid:cheap", "reward": 0.2, "p": 0.9},   # served often, mediocre
        {"context": "mh", "arm": "hybrid:cheap", "reward": 0.3, "p": 0.9},
        {"context": "mh", "arm": "graph:cheap", "reward": 0.9, "p": 0.1},    # served rarely, great
    ]
    vals = offpolicy_values(logs)["mh"]
    assert vals["graph:cheap"][1] > vals["hybrid:cheap"][1]
    assert abs(vals["hybrid:cheap"][1] - 0.25) < 1e-9   # self-normalized IPS = mean reward here


def _frequencies(opt, scored, n=20000):
    counts, logged = {}, {}
    for _ in range(n):
        plan = opt.select(scored, Goal(text="q"), context="c")
        k = plan_key(plan.chosen)
        counts[k] = counts.get(k, 0) + 1
        logged.setdefault(k, set()).add(plan.extra["bandit"]["p"])
    return {k: c / n for k, c in counts.items()}, logged


def test_tied_values_break_to_the_first_and_log_that():
    """Equal values: the first maximum is greedy (deterministic tie-break), so it is served with 1 - ε and the tied
    others with ε / (m - 1) — the logged p is the marginal probability of the served plan, not of a branch."""
    eps = 0.2
    a, b, c = _cand("premium", "hybrid"), _cand("local", "bm25"), _cand("local", "graph")
    freq, logged = _frequencies(BanditOptimizer(_Est(), epsilon=eps), [(a, _score(0.7)), (b, _score(0.7)), (c, _score(0.7))])
    assert logged[plan_key(a)] == {round(1 - eps, 6)}
    assert logged[plan_key(b)] == logged[plan_key(c)] == {round(eps / 2, 6)}
    for k, f in freq.items():
        assert abs(f - next(iter(logged[k]))) < 0.015


def test_policy_filtered_plans_are_not_counted():
    """m is the number of FEASIBLE plans after the policy filter: an infeasible plan is never served and does not
    dilute the others' probabilities."""
    eps = 0.3
    ext, loc1, loc2 = _cand("premium", "hybrid"), _cand("local", "bm25"), _cand("local", "graph")
    opt = BanditOptimizer(_Est(), epsilon=eps, policy=_LocalOnly())
    freq, logged = _frequencies(opt, [(ext, _score(0.9)), (loc1, _score(0.6)), (loc2, _score(0.4))])
    assert plan_key(ext) not in freq
    assert logged[plan_key(loc1)] == {round(1 - eps, 6)} and logged[plan_key(loc2)] == {round(eps, 6)}
    assert abs(sum(next(iter(v)) for v in logged.values()) - 1.0) < 1e-6
