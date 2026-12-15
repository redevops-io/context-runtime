"""Decision logging (optimizer.decision_log): default off, written before any outcome, never changes a choice, carries
no raw context, and a failing sink never reaches serving."""
from __future__ import annotations

import json
import logging
import os
import sys
from types import SimpleNamespace

import pytest

from context_runtime.optimizer.decision_log import (
    CENSORED,
    PENDING,
    SCHEMA,
    UNVERIFIED,
    VERIFIED_FAILURE,
    VERIFIED_SUCCESS,
    DecisionLog,
    JsonlDecisionStore,
    MemoryDecisionStore,
    context_digest,
    outcome_status,
)
from context_runtime.optimizer.online import P_BASIS, BanditOptimizer, plan_key, propensity_status
from context_runtime.types import Candidate, Goal, PlanScore, StepSpec


def _cand(tier: str, method: str = "bm25") -> Candidate:
    return Candidate(steps=(StepSpec(type="retrieve", params={"method": method}),), model_tier=tier)


def _score(total: float) -> PlanScore:
    return PlanScore(total=total, feasible=True)


class _Est:
    def estimate(self, c, g): return _score(0.5)
    def statistics(self, bucket=None): raise NotImplementedError
    def observe(self, p, t): raise NotImplementedError


class _Clock:
    def __init__(self, t: float = 1_000_000.0):
        self.t = t

    def __call__(self) -> float:
        return self.t


# Five candidates; the two bm25:local ones share an arm (plan key), so arm-level and candidate-level p differ.
POOL = [(_cand("premium", "hybrid"), 0.9), (_cand("local", "bm25"), 0.4), (_cand("local", "bm25"), 0.35),
        (_cand("local", "graph"), 0.3), (_cand("cheap", "hybrid"), 0.2)]
ARM_REWARD = {"hybrid:premium": 0.55, "bm25:local": 0.6, "graph:local": 0.8, "hybrid:cheap": 0.5}


def _eligible(i: int):
    """A changing eligible set: never empty, sometimes a single plan, sometimes the shared-arm pair alone."""
    mask = [(i * 7 + j * 3) % (j + 2) != 0 for j in range(len(POOL))]
    if i % 11 == 0:
        mask = [j == 1 for j in range(len(POOL))]
    elif i % 13 == 0:
        mask = [j in (1, 2) for j in range(len(POOL))]
    chosen = [(c, _score(s)) for (c, s), keep in zip(POOL, mask, strict=True) if keep]
    return chosen or [(POOL[0][0], _score(POOL[0][1]))]


def _run(n: int, decision_log=None):
    opt = BanditOptimizer(_Est(), epsilon=0.15, decision_log=decision_log)
    out = []
    for i in range(n):
        plan = opt.select(_eligible(i), Goal(text="q"), context=f"ctx{i % 3}")
        b = plan.extra["bandit"]
        out.append((b["arm"], b["mode"], b["p"], b["p_candidate"], b["eligible"]))
        reward = ARM_REWARD[b["arm"]] + ((i * 2654435761) % 1000) / 4000.0
        opt.learn_from_plan(plan, reward)
    return out


def test_default_is_off_and_the_plan_record_is_unchanged():
    opt = BanditOptimizer(_Est())
    assert opt.decision_log is None
    plan = opt.select(_eligible(1), Goal(text="q"), context="c")
    assert "decision_id" not in plan.extra["bandit"]


class _Raising:
    def __call__(self, record):
        raise OSError("disk full")


def test_logging_on_off_and_with_shadow_candidates_serves_identical_plans_with_identical_p():
    """10,000 seeded decisions over a changing eligible set, learning as it goes: the log draws nothing from the
    optimizer's random stream and writes nothing into what is served."""
    n = 10_000
    off = _run(n)
    store = MemoryDecisionStore()
    on = _run(n, DecisionLog(store))
    shadow = _run(n, DecisionLog(MemoryDecisionStore(), shadow=[{"name": "eps-0.05", "epsilon": 0.05},
                                                               {"name": "eps-0.5", "epsilon": 0.5}], shadow_seed=7))
    failing = _run(n, DecisionLog(_Raising()))
    assert on == off and shadow == off and failing == off
    assert len({mode for _, mode, *_ in off}) == 2          # the run did explore as well as exploit
    assert sum(r["kind"] == "decision" for r in store.records()) == n


def test_the_decision_record_exists_before_any_outcome_and_a_missing_outcome_reads_pending():
    store = MemoryDecisionStore()
    opt = BanditOptimizer(_Est(), epsilon=0.15, decision_log=DecisionLog(store))
    plan = opt.select(_eligible(2), Goal(text="q"), context="c")
    did = plan.extra["bandit"]["decision_id"]
    recs = store.records()
    assert [r["kind"] for r in recs] == ["decision"] and recs[0]["decision_id"] == did
    assert outcome_status(recs, did) == PENDING                 # no outcome yet: pending, not a zero reward
    opt.learn_from_plan(plan, 0.7)
    recs = store.records()
    assert [r["kind"] for r in recs] == ["decision", "outcome"]
    assert outcome_status(recs, did) == UNVERIFIED and recs[1]["reward"] == 0.7


def test_the_decision_record_carries_the_state_it_was_made_on():
    store = MemoryDecisionStore()
    opt = BanditOptimizer(_Est(), epsilon=0.3, discount=0.1, decision_log=DecisionLog(store, tenant="t-1"))
    scored = [(c, _score(s)) for c, s in POOL]
    opt.learn("c", plan_key(POOL[3][0]), 0.8)
    plan = opt.select(scored, Goal(text="q"), context="c")
    rec = store.records()[0]
    b = plan.extra["bandit"]
    assert rec["schema"] == SCHEMA and rec["tenant"] == "t-1" and rec["m"] == 5
    assert [e["arm"] for e in rec["eligible"]] == [plan_key(c) for c, _ in POOL]
    assert [e["prior"] for e in rec["eligible"]] == [s for _, s in POOL]
    graph = rec["eligible"][3]
    assert (graph["n"], graph["mean"]) == (1, 0.98)       # constant step 0.1 from the optimistic 1.0: as learned
    assert rec["eligible"][0]["n"] == 0 and rec["eligible"][0]["mean"] is None   # unseen: no invented mean
    for k in ("arm", "mode", "p", "p_candidate", "p_basis"):
        assert rec[k] == b[k]
    assert (rec["epsilon"], rec["discount"], rec["frozen"]) == (0.3, 0.1, False)
    assert rec["context_digest"] == context_digest("c")
    assert rec["policy_version"].startswith("sha256:")


def test_two_identical_decisions_get_different_random_ids():
    store = MemoryDecisionStore()
    opt = BanditOptimizer(_Est(), epsilon=0.0, decision_log=DecisionLog(store))
    a = opt.select(_eligible(1), Goal(text="q"), context="c").extra["bandit"]["decision_id"]
    b = opt.select(_eligible(1), Goal(text="q"), context="c").extra["bandit"]["decision_id"]
    assert a != b


def test_the_policy_version_changes_with_the_parameters():
    def version(**kw):
        store = MemoryDecisionStore()
        BanditOptimizer(_Est(), decision_log=DecisionLog(store), **kw).select(_eligible(1), Goal(text="q"), context="c")
        return store.records()[0]["policy_version"]
    assert version() == version()
    assert version(epsilon=0.05) != version() and version(discount=0.2) != version()


@pytest.mark.parametrize("salt", ["", "s3cret"])
def test_no_raw_context_or_goal_text_reaches_any_record(salt):
    store = MemoryDecisionStore()
    log = DecisionLog(store, salt=salt, shadow=[{"name": "eps-0.5", "epsilon": 0.5}])
    opt = BanditOptimizer(_Est(), epsilon=0.3, decision_log=log, context_of=lambda g: g.text)
    markers = []
    for i in range(200):
        ctx_marker, goal_marker = f"ZQX-CTX-{i:04d}-alice@example.com", f"ZQX-GOAL-{i:04d}-ssn-078-05-1120"
        markers += [ctx_marker, goal_marker]
        plan = opt.select(_eligible(i), Goal(text=goal_marker), context=ctx_marker if i % 2 else "")
        opt.learn_from_plan(plan, 0.5)
        log.outcome(plan.extra["bandit"]["decision_id"], CENSORED, reason="user left")
    blob = json.dumps(store.records())
    assert "ZQX" not in blob and "example.com" not in blob and "078-05" not in blob
    assert all(m not in blob for m in markers)


def test_a_failing_sink_never_reaches_serving_is_counted_and_warns_once(caplog):
    log = DecisionLog(_Raising())
    opt = BanditOptimizer(_Est(), epsilon=0.3, decision_log=log)
    with caplog.at_level(logging.WARNING, logger="context_runtime.decision_log"):
        for i in range(5):
            plan = opt.select(_eligible(i), Goal(text="q"), context="c")
            assert "decision_id" not in plan.extra["bandit"]       # nothing was written, so nothing to join
            opt.learn_from_plan(plan, 0.5)
    assert log.errors == 5
    assert sum("decision log failed" in r.getMessage() for r in caplog.records) == 1


def test_an_outcome_whose_sink_fails_does_not_raise_from_learn_from_plan():
    store = MemoryDecisionStore()
    log = DecisionLog(store)
    opt = BanditOptimizer(_Est(), decision_log=log)
    plan = opt.select(_eligible(1), Goal(text="q"), context="c")
    log.sink = _Raising()
    opt.learn_from_plan(plan, 0.5)                             # the path Runtime.execute takes after serving
    assert log.errors == 1 and opt.bandit.value("c", plan.extra["bandit"]["arm"])[0] == 1


def test_pending_and_censored_never_carry_a_reward_and_censored_needs_a_reason():
    store = MemoryDecisionStore()
    log = DecisionLog(store)
    with pytest.raises(ValueError):
        log.outcome("d-1", PENDING, reward=0.0)
    with pytest.raises(ValueError):
        log.outcome("d-1", CENSORED, reward=0.0, reason="timeout")
    with pytest.raises(ValueError):
        log.outcome("d-1", CENSORED)
    with pytest.raises(ValueError):
        log.outcome("d-1", VERIFIED_SUCCESS, reward=1.0, abstained=True)
    with pytest.raises(ValueError):
        log.outcome("d-1", "DONE")
    assert store.records() == []                               # refused before anything was written
    log.outcome("d-1", CENSORED, reason="timeout")
    log.outcome("d-2", VERIFIED_FAILURE, reward=0.0)
    recs = store.records()
    assert recs[0]["reward"] is None and recs[0]["reason"] == "timeout"
    assert recs[1]["reward"] == 0.0


def test_an_abstained_decision_logs_no_served_arm_reward():
    gate = SimpleNamespace(evaluate=lambda sc, goal: SimpleNamespace(action="abstain", confidence=0.1, reason="low"))
    store = MemoryDecisionStore()
    opt = BanditOptimizer(_Est(), decision_log=DecisionLog(store), abstain_gate=gate)
    plan = opt.select(_eligible(1), Goal(text="q"), context="c")
    opt.learn_from_plan(plan, 0.9)
    out = store.records()[-1]
    assert out["kind"] == "outcome" and out["abstained"] is True and out["reward"] is None


def test_shadow_candidates_probabilities_sum_to_one_and_are_their_own():
    store = MemoryDecisionStore()
    log = DecisionLog(store, shadow=[{"name": "eps-0.15", "epsilon": 0.15}, {"name": "eps-0.6", "epsilon": 0.6}])
    opt = BanditOptimizer(_Est(), epsilon=0.15, decision_log=log)
    scored = [(c, _score(s)) for c, s in POOL]
    for _ in range(50):
        opt.select(scored, Goal(text="q"), context="c")
    for rec in store.records():
        same, other = rec["shadow"]
        for cand in (same, other):
            assert abs(sum(cand["probs"].values()) - 1.0) < 1e-9
            assert set(cand["probs"]) == {e["arm"] for e in rec["eligible"]}
            assert cand["p"] == cand["probs"][cand["arm"]] and cand["p_candidate"] <= cand["p"]
        # the same ε gives the served arm the same probability; a different ε a different one
        assert same["probs"][rec["arm"]] == pytest.approx(rec["p"], abs=1e-6)
        assert other["probs"][rec["arm"]] != pytest.approx(rec["p"], abs=1e-6)


def test_a_shadow_candidate_must_be_well_formed():
    with pytest.raises(ValueError):
        DecisionLog(MemoryDecisionStore(), shadow=[{"epsilon": 0.1}])
    with pytest.raises(ValueError):
        DecisionLog(MemoryDecisionStore(), shadow=[{"name": "x", "epsilon": 1.5}])
    with pytest.raises(ValueError):
        DecisionLog(MemoryDecisionStore(), shadow=[{"name": "x", "epsilon": 0.1, "discount": 0.2}])


def test_the_kill_switch_keeps_logging_and_marks_the_record_frozen(monkeypatch):
    monkeypatch.setenv("CR_LEARNING_FROZEN", "1")
    store = MemoryDecisionStore()
    opt = BanditOptimizer(_Est(), epsilon=1.0, decision_log=DecisionLog(store, shadow=[{"name": "e", "epsilon": 1.0}]))
    plan = opt.select([(c, _score(s)) for c, s in POOL], Goal(text="q"), context="c")
    rec = store.records()[0]
    assert rec["frozen"] is True and rec["mode"] == "exploit" and rec["p"] == 1.0
    assert rec["shadow"][0]["mode"] == "exploit"                # the kill switch stops every policy's exploration
    opt.learn_from_plan(plan, 0.5)                             # learning refused, outcome still logged
    assert opt.bandit.refused_while_frozen == 1 and store.records()[-1]["kind"] == "outcome"


def test_learning_does_not_turn_logging_on():
    from context_runtime.runtime.runtime import ContextRuntime
    rt = ContextRuntime(models=SimpleNamespace(), retriever=SimpleNamespace(), learning=True)
    assert isinstance(rt.optimizer, BanditOptimizer) and rt.optimizer.decision_log is None


def test_a_record_round_trips_and_its_propensity_is_valid(tmp_path):
    store = JsonlDecisionStore(str(tmp_path / "decisions.jsonl"))
    opt = BanditOptimizer(_Est(), epsilon=0.3, decision_log=DecisionLog(store))
    for i in range(20):
        opt.select(_eligible(i), Goal(text="q"), context="c")
    recs = store.records()
    assert len(recs) == 20
    for rec in recs:
        assert json.loads(json.dumps(rec)) == rec
        assert rec["p_basis"] == P_BASIS and propensity_status(rec) == "valid"


@pytest.mark.parametrize("kind", ["memory", "jsonl"])
def test_retention_and_deletion_by_tenant_and_by_decision(kind, tmp_path):
    clock = _Clock()

    def make(**kw):
        if kind == "memory":
            return MemoryDecisionStore(clock=clock, **kw)
        return JsonlDecisionStore(str(tmp_path / "d.jsonl"), clock=clock, **kw)

    store = make(max_age_s=3600)
    a = DecisionLog(store, tenant="tenant-a", clock=clock)
    b = DecisionLog(store, tenant="tenant-b", clock=clock)
    opt_a = BanditOptimizer(_Est(), decision_log=a)
    opt_b = BanditOptimizer(_Est(), decision_log=b)
    old = opt_a.select(_eligible(1), Goal(text="q"), context="c").extra["bandit"]["decision_id"]
    clock.t += 7200
    a.outcome(old, VERIFIED_SUCCESS, reward=1.0)               # a late outcome goes with its expired decision
    keep = opt_a.select(_eligible(1), Goal(text="q"), context="c").extra["bandit"]["decision_id"]
    other = opt_b.select(_eligible(1), Goal(text="q"), context="c").extra["bandit"]["decision_id"]
    b.outcome(other, CENSORED, reason="no signal")
    store.purge_expired()
    ids = {r["decision_id"] for r in store.records()}
    assert old not in ids and {keep, other} <= ids

    assert store.delete_by_tenant("tenant-b") == 2
    assert {r["tenant"] for r in store.records()} == {"tenant-a"}
    assert store.delete_by_decision_id(keep) == 1
    assert store.records() == []


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX file modes")
def test_the_jsonl_store_is_private_to_its_owner(tmp_path):
    path = tmp_path / "d.jsonl"
    store = JsonlDecisionStore(str(path))
    DecisionLog(store).outcome("d-1", PENDING)
    assert (os.stat(path).st_mode & 0o777) == 0o600
    store.delete_by_decision_id("d-1")
    assert (os.stat(path).st_mode & 0o777) == 0o600
