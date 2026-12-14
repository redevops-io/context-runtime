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
    assert plan.extra["bandit"]["p"] == 1.0           # ε/(m-1): with ε=1 and 2 arms exploration always serves this one


def test_learning_shifts_the_exploit_choice():
    opt = BanditOptimizer(_Est(), epsilon=0.0)
    goal = Goal(text="q")
    a, b = _cand("premium", "hybrid"), _cand("local", "graph")   # a prior 0.9 > b prior 0.4
    scored = [(a, _score(0.9)), (b, _score(0.4))]
    assert opt.select(scored, goal, context="multi_hop").chosen is a   # nothing tried yet: the cost model orders them

    for _ in range(3):                                # b turns out to be worth 1.0 in practice
        opt.learn("multi_hop", b, 1.0)
    # a has never been tried: it is tried before any learned value decides (its prior is never compared with b's mean)
    assert opt.select(scored, goal, context="multi_hop").chosen is a
    opt.learn("multi_hop", a, 0.3)                    # a turns out worse
    assert opt.select(scored, goal, context="multi_hop").chosen is b   # learned values decide once both are known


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
        {"context": "mh", "arm": "hybrid:cheap", "reward": 0.2, "p": 0.9, "p_basis": "arm-marginal/1"},  # served often
        {"context": "mh", "arm": "hybrid:cheap", "reward": 0.3, "p": 0.9, "p_basis": "arm-marginal/1"},  # mediocre
        {"context": "mh", "arm": "graph:cheap", "reward": 0.9, "p": 0.1, "p_basis": "arm-marginal/1"},   # rarely, great
    ]
    vals = offpolicy_values(logs)["mh"]
    assert vals["graph:cheap"][1] > vals["hybrid:cheap"][1]
    assert abs(vals["hybrid:cheap"][1] - 0.25) < 1e-9   # self-normalized IPS = mean reward here


# ── selection probabilities: what is logged is how often each plan is actually served ─────────────────────────────────────
from collections import Counter  # noqa: E402

import pytest  # noqa: E402

from context_runtime.integrations.bandit import EpsilonGreedyBandit  # noqa: E402
from context_runtime.learning.events import OutcomeEvent  # noqa: E402
from context_runtime.optimizer.online import P_BASIS, propensity_status  # noqa: E402

N = 20_000
# Serving a plan counts an attempt, and forced_attempts unrewarded attempts end its forced exploration (a state change).
# These tests measure the draw from ONE fixed state, so the attempts never run out here.
FIXED = 10**9


def _cand_k(tier: str, method: str, top_k: int) -> Candidate:
    return Candidate(steps=(StepSpec(type="retrieve", params={"method": method, "top_k": top_k}),), model_tier=tier)


def _draws(opt, scored, n=N):
    """Serve n decisions from one fixed state (nothing is learned in between). Returns how often each candidate was served
    and the probabilities logged with it."""
    goal, seen, logged = Goal(text="q"), Counter(), {}
    for _ in range(n):
        b = opt.select(scored, goal, context="c")
        i = next(j for j, (c, _) in enumerate(scored) if c is b.chosen)
        seen[i] += 1
        rec = b.extra["bandit"]
        assert logged.setdefault(i, (rec["p_candidate"], rec["p"], rec["arm"])) == (rec["p_candidate"], rec["p"], rec["arm"])
    return seen, logged


def _close(freq: float, p: float, n=N) -> bool:
    return abs(freq - p) <= 4 * (p * (1 - p) / n) ** 0.5 + 1e-9


def test_exploit_is_one_minus_epsilon_and_each_explored_plan_epsilon_over_m_minus_one():
    opt = BanditOptimizer(_Est(), epsilon=0.3, forced_attempts=FIXED)
    scored = [(_cand("premium", "hybrid"), _score(0.9)), (_cand("local", "bm25"), _score(0.4)),
              (_cand("local", "graph"), _score(0.3)), (_cand("cheap", "bm25"), _score(0.2))]
    seen, logged = _draws(opt, scored)
    assert logged[0][0] == pytest.approx(0.7) and all(logged[i][0] == pytest.approx(0.1) for i in (1, 2, 3))
    assert sum(logged[i][0] for i in range(4)) == pytest.approx(1.0)
    assert all(_close(seen[i] / N, logged[i][0]) for i in range(4)), (seen, logged)


def test_a_tie_goes_to_the_first_plan_and_the_tied_one_is_only_explored():
    opt = BanditOptimizer(_Est(), epsilon=0.2, forced_attempts=FIXED)
    scored = [(_cand("local", "bm25"), _score(0.5)), (_cand("local", "graph"), _score(0.5)), (_cand("cheap", "hybrid"), _score(0.1))]
    seen, logged = _draws(opt, scored)
    assert logged[0][0] == pytest.approx(0.8) and logged[1][0] == pytest.approx(0.1) and logged[2][0] == pytest.approx(0.1)
    assert all(_close(seen[i] / N, logged[i][0]) for i in range(3)), (seen, logged)


def test_one_eligible_plan_is_certain_whatever_epsilon_is():
    plan = BanditOptimizer(_Est(), epsilon=1.0).select([(_cand("local"), _score(0.4))], Goal(text="q"), context="c")
    b = plan.extra["bandit"]
    assert (b["mode"], b["p"], b["p_candidate"], b["eligible"]) == ("exploit", 1.0, 1.0, 1)


def test_a_plan_the_policy_filters_out_does_not_count_as_eligible():
    opt = BanditOptimizer(_Est(), epsilon=0.4, policy=_LocalOnly(), forced_attempts=FIXED)
    scored = [(_cand("premium", "hybrid"), _score(0.9)), (_cand("local", "bm25"), _score(0.6)), (_cand("local", "graph"), _score(0.3))]
    seen, logged = _draws(opt, scored)
    assert 0 not in seen                                           # never served, not even when exploring
    assert logged[1][0] == pytest.approx(0.6) and logged[2][0] == pytest.approx(0.4)   # m = 2 eligible, not 3
    assert all(_close(seen[i] / N, logged[i][0]) for i in (1, 2)), (seen, logged)


def test_two_candidates_with_the_same_arm_log_the_arms_probability():
    opt = BanditOptimizer(_Est(), epsilon=0.3, forced_attempts=FIXED)
    a, b, c = _cand_k("local", "bm25", 5), _cand_k("local", "bm25", 10), _cand_k("cheap", "graph", 5)
    assert plan_key(a) == plan_key(b) != plan_key(c)
    seen, logged = _draws(opt, [(a, _score(0.9)), (b, _score(0.5)), (c, _score(0.4))])
    assert [logged[i][0] for i in range(3)] == pytest.approx([0.7, 0.15, 0.15])          # per candidate
    assert [logged[i][1] for i in range(3)] == pytest.approx([0.85, 0.85, 0.15])         # per arm: the sum over its candidates
    assert _close((seen[0] + seen[1]) / N, 0.85) and _close(seen[2] / N, 0.15), seen


@pytest.mark.parametrize("how", ["instance", "environment"])
def test_a_frozen_bandit_stops_exploration_too(how, monkeypatch):
    bandit = EpsilonGreedyBandit(arms=(), epsilon=1.0)
    if how == "instance":
        bandit.frozen = True
    else:
        monkeypatch.setenv("CR_LEARNING_FROZEN", "1")
    opt = BanditOptimizer(_Est(), bandit=bandit)
    hi, lo = _cand("premium", "hybrid"), _cand("local", "bm25")
    for _ in range(50):
        plan = opt.select([(lo, _score(0.4)), (hi, _score(0.9))], Goal(text="q"), context="c")
        b = plan.extra["bandit"]
        assert plan.chosen is hi and (b["mode"], b["p"], b["frozen"]) == ("exploit", 1.0, True)


@pytest.mark.parametrize("decision_log", [False, True], ids=["no-log", "decision-log"])
def test_a_seeded_run_that_is_not_frozen_makes_the_same_choices_as_before(decision_log):
    """The random draw is still taken on every decision, so fixing the logged probability changed no choice. Decision
    logging (with a shadow candidate) draws nothing from the optimizer's stream, so it changes none either."""
    from context_runtime.optimizer.decision_log import DecisionLog, MemoryDecisionStore
    log = DecisionLog(MemoryDecisionStore(), shadow=[{"name": "eps-0.05", "epsilon": 0.05}]) if decision_log else None
    opt = BanditOptimizer(_Est(), epsilon=0.3, decision_log=log, forced_attempts=FIXED)   # nothing is ever rewarded here
    scored = [(_cand("premium", "hybrid"), _score(0.9)), (_cand("local", "bm25"), _score(0.4)), (_cand("local", "graph"), _score(0.3))]
    got = ""
    for _ in range(40):
        chosen = opt.select(scored, Goal(text="q"), context="c").chosen
        got += str(next(j for j, (c, _) in enumerate(scored) if c is chosen))
    assert got == SEEDED_CHOICES


# The first 40 choices of BanditOptimizer(epsilon=0.3) with the default seed on the fixture above, recorded with the code
# before this change (main 904318f).
SEEDED_CHOICES = "0020220002020002020010110001000010001012"


def test_propensity_status_trusts_only_marked_records_and_certain_old_ones():
    assert propensity_status({"p": 0.85, "p_basis": P_BASIS}) == "valid"
    assert propensity_status({"p": 1.0}) == "valid"                 # one eligible plan, or no exploration: right before too
    assert propensity_status({"p": 0.9}) == "invalid"               # the old formula: never repaired
    assert propensity_status({"p": 0.05, "mode": "explore", "epsilon": 0.15}) == "invalid"
    assert propensity_status({"arm": "x"}) == "missing"


def test_the_outcome_event_carries_what_p_means_and_old_events_still_load():
    plan = BanditOptimizer(_Est(), epsilon=0.0).select([(_cand("local"), _score(0.4))], Goal(text="q"), context="c")
    ev = OutcomeEvent.from_plan(plan, 0.7)
    assert ev.p_basis == P_BASIS and OutcomeEvent.from_dict(ev.to_dict()) == ev
    old = OutcomeEvent.from_dict({"context": "c", "arm": "bm25:local", "reward": 0.5, "p": 0.9, "mode": "exploit"})
    assert old.p_basis == "" and propensity_status(old.to_dict()) == "invalid"


# ── off-policy estimates use only the rows whose propensity can be trusted ───────────────────────────────────────────────
import math  # noqa: E402
import random  # noqa: E402

from context_runtime.optimizer.online import offpolicy_estimate  # noqa: E402

# A fixed log mixing every kind of row; FIXED_LOG_OLD_VALUES is what offpolicy_values returned for it before rows were
# checked (main 1207526), recorded by running that code.
FIXED_LOG = [
    {"context": "a", "arm": "x", "reward": 0.2, "p": 0.85},                            # legacy, p != 1: invalid
    {"context": "a", "arm": "x", "reward": 0.6, "p": 0.85, "p_basis": P_BASIS},
    {"context": "a", "arm": "y", "reward": 0.9, "p": 0.15, "p_basis": P_BASIS},
    {"context": "a", "arm": "y", "reward": 0.4},                                       # no p: missing
    {"context": "a", "arm": "z", "reward": 0.7, "p": 1.0},                             # legacy, p == 1: valid
    {"context": "b", "arm": "x", "reward": 0.5, "p": 0.05, "mode": "explore", "epsilon": 0.15},   # legacy: invalid
]
FIXED_LOG_OLD_VALUES = {"a": {"x": (2.3529411764705883, 0.4), "y": (7.666666666666667, 0.8347826086956522),
                              "z": (1.0, 0.7)}, "b": {"x": (20.0, 0.5)}}


def test_the_estimate_leaves_out_an_old_row_whose_p_cannot_be_trusted_and_says_so():
    est = offpolicy_estimate([{"context": "a", "arm": "x", "reward": 0.9, "p": 0.85},
                              {"context": "a", "arm": "y", "reward": 0.1, "p": 0.85, "p_basis": P_BASIS}])
    assert "x" not in est.values["a"] and est.values["a"]["y"] == (1 / 0.85, 0.1)
    assert est.used == 1 and est.skipped == {"invalid": 1, "missing": 0}


def test_the_estimate_leaves_out_a_row_without_p_and_counts_it_as_missing():
    for row in ({"context": "a", "arm": "x", "reward": 0.9}, {"context": "a", "arm": "x", "reward": 0.9, "p": None}):
        est = offpolicy_estimate([row])
        assert est.values == {} and est.used == 0 and est.skipped == {"invalid": 0, "missing": 1}


def test_the_estimate_keeps_a_marked_row_and_an_old_row_whose_p_is_one():
    est = offpolicy_estimate(FIXED_LOG)
    want = {"x": (1 / 0.85, 0.6), "y": (1 / 0.15, 0.9), "z": (1.0, 0.7)}
    assert set(est.values) == {"a"} and est.values["a"].keys() == want.keys()
    assert all(est.values["a"][k] == pytest.approx(v) for k, v in want.items())
    assert est.used == 3 and est.skipped == {"invalid": 2, "missing": 1}
    assert offpolicy_values(FIXED_LOG) == est.values


def test_include_all_reproduces_the_numbers_from_before_rows_were_checked():
    assert offpolicy_values(FIXED_LOG, include="all") == FIXED_LOG_OLD_VALUES
    est = offpolicy_estimate(FIXED_LOG, include="all")
    assert est.used == len(FIXED_LOG) and est.skipped == {"invalid": 0, "missing": 0}
    with pytest.raises(ValueError):
        offpolicy_estimate(FIXED_LOG, include="trusted")


def test_on_the_optimizers_own_log_the_estimate_recovers_each_arms_true_mean():
    """Rows logged by BanditOptimizer.select (ε varies from row to row, so weights differ within an arm) with Bernoulli
    rewards from known means: each arm's self-normalised estimate lies within 4 standard errors of its mean."""
    rng = random.Random(20261212)
    cands = [_cand("local", "bm25"), _cand("cheap", "hybrid"), _cand("premium", "graph")]
    true_mean = {plan_key(c): m for c, m in zip(cands, (0.3, 0.5, 0.8), strict=True)}
    opts = {eps: BanditOptimizer(_Est(), epsilon=eps, seed=7 + i) for i, eps in enumerate((0.1, 0.4))}
    scored = [(c, _score(s)) for c, s in zip(cands, (0.9, 0.5, 0.2), strict=True)]
    logs = []
    for _ in range(5000):
        b = opts[rng.choice((0.1, 0.4))].select(scored, Goal(text="q"), context="c").extra["bandit"]
        logs.append({**b, "reward": 1.0 if rng.random() < true_mean[b["arm"]] else 0.0})
    est = offpolicy_estimate(logs)
    assert est.used == 5000 and est.skipped == {"invalid": 0, "missing": 0}
    for arm, mu in true_mean.items():
        ws = [1 / r["p"] for r in logs if r["arm"] == arm]
        n_eff = sum(ws) ** 2 / sum(w * w for w in ws)
        se = math.sqrt(mu * (1 - mu) / n_eff)
        assert abs(est.values["c"][arm][1] - mu) < 4 * se, (arm, est.values["c"][arm], mu, se)


def test_an_event_from_a_plan_without_bandit_metadata_does_not_claim_a_propensity():
    from dataclasses import replace
    served = BanditOptimizer(_Est(), epsilon=0.0).select([(_cand("local"), _score(0.4))], Goal(text="q"), context="c")
    plan = replace(served, extra={})                     # e.g. a plan from a planner that is not the bandit
    ev = OutcomeEvent.from_plan(plan, 0.5)
    assert ev.p is None and propensity_status(ev.to_dict()) == "missing"
    assert OutcomeEvent.from_dict(ev.to_dict()) == ev
    assert OutcomeEvent(context="c", arm="x", reward=0.5).p is None
    assert offpolicy_estimate([ev.to_dict()]).skipped["missing"] == 1
