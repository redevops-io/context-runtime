"""Learned evidence is scoped, and outcomes have one meaning per decision.

* Scope: what a chat tenant learns is keyed by its learning scope (model, prompt, strategies, workload, corpus,
  authorization boundary, reward definition). Evidence in one scope never updates or informs another.
* Outcomes join by decision id. One reward per decision, from its highest-precedence outcome kind (judge < implicit <
  explicit): a repeat changes nothing, a new value of a kind replaces the old one, a revocation takes it back out. Pending
  is not zero, and outcomes may arrive late and out of order within the decision's window.
* Retention: a learned context not changed for ``max_age_s`` is forgotten and never decides.
"""
from __future__ import annotations

import json

import pytest

from context_runtime.integrations.bandit import RETRACTED, STALE, EpsilonGreedyBandit, RetractUnsupported
from context_runtime.integrations.librechat import (
    DEFAULT_STRATEGIES,
    SIGNAL_REWARDS,
    LibreChatTenant,
    reward_components,
)
from context_runtime.learning.ledger import read, rebuild, same_learning
from context_runtime.learning.scope import (
    LearningScope,
    authorization_boundary,
    corpus_manifest_digest,
    scope_ref_of,
    scoped_context,
)
from context_runtime.optimizer.decision_log import (
    CENSORED,
    PENDING,
    UNVERIFIED,
    DecisionLog,
    MemoryDecisionStore,
    PendingOutcomes,
)
from context_runtime.quality import QualityLedger

BASE = dict(model="model:m1@2026-12", prompt="sha256:p1", strategy="librechat", workload="tenant:t", corpus="v1",
            authz="tenant:t", reward="librechat-reward/1")
Q = "steroid profile testosterone results"


@pytest.fixture(autouse=True)
def _learning_on(monkeypatch):
    monkeypatch.delenv("CR_LEARNING_FROZEN", raising=False)


def _versioned_policy(stats: dict) -> str:
    """A bandit policy file as this version writes it (learning/state.py): an unversioned one is quarantined, not read."""
    from context_runtime.learning import state as learned_state
    return learned_state.dumps(learned_state.header("bandit-policy", {"learner": "EpsilonGreedyBandit"}), json.dumps(stats))


def _corpus(tmp_path, name="corpus", text="Steroid profile: testosterone and cortisol measured by LC-MS/MS."):
    d = tmp_path / name
    d.mkdir(exist_ok=True)
    (d / "doc.txt").write_text(text, encoding="utf-8")
    return str(d)


def _tenant(tmp_path, *, scope=BASE, bandit=None, log=False, **kw):
    store = MemoryDecisionStore()
    t = LibreChatTenant(corpus_dir=_corpus(tmp_path), learning_scope=LearningScope(**scope) if scope else None,
                        bandit=bandit or EpsilonGreedyBandit(DEFAULT_STRATEGIES, epsilon=0.0),
                        decision_log=DecisionLog(store, tenant="t", salt="s") if log else None, **kw)
    return t, store


def _reward(t, served, score):
    return reward_components(score, served, t.strategies)[2]


def _n(t, ctx):
    return sum(int(v[0]) for v in t.bandit.stats.get(ctx, {}).values())


def _served_ctx(t, did):
    with t.outcomes.hold(did) as e:
        return e.payload.ctx_key, e.payload.strategy


# ── the scope itself ──────────────────────────────────────────────────────────────────────────────────────────────────

def test_every_component_is_required_and_changes_the_ref():
    s = LearningScope(**BASE)
    assert s.ref == LearningScope(**BASE).ref and s.ref.startswith("scope:") and len(s.ref) == 6 + 16
    for name in BASE:
        assert LearningScope(**{**BASE, name: BASE[name] + "x"}).ref != s.ref, name
        with pytest.raises(ValueError):
            LearningScope(**{**BASE, name: ""})
    with pytest.raises(ValueError):
        LearningScope(**{**BASE, "model": "a\nb"})
    key = scoped_context(s, "temporal")
    assert key == f"{s.ref}|temporal" and scope_ref_of(key) == s.ref and scope_ref_of("temporal") is None
    assert scoped_context(None, "temporal") == "temporal"


def test_an_authorization_boundary_narrows_the_scope_only_inside_it():
    s = LearningScope(**BASE)
    with authorization_boundary("credential:research-a"):
        inner = s.narrowed()
    assert inner.ref != s.ref and inner.authz == "tenant:t/credential:research-a" and s.narrowed() == s


def test_the_corpus_digest_follows_content(tmp_path):
    d = _corpus(tmp_path)
    before = corpus_manifest_digest(d)
    assert corpus_manifest_digest(d) == before
    (tmp_path / "corpus" / "doc.txt").write_text("something else entirely, of another size", encoding="utf-8")
    assert corpus_manifest_digest(d) != before


# ── negative transfer: one scope never moves another ──────────────────────────────────────────────────────────────────

def test_evidence_under_one_model_does_not_move_another_model_sharing_the_bandit(tmp_path):
    shared = EpsilonGreedyBandit(DEFAULT_STRATEGIES, epsilon=0.0)
    a, _ = _tenant(tmp_path, bandit=shared)
    b, _ = _tenant(tmp_path, bandit=shared, scope={**BASE, "model": "model:m2@2027-01"})
    first_b = b.retrieve(Q).strategy.key
    for _ in range(20):
        ctx = a.retrieve(Q)
        a.record_outcome(ctx.decision_id, "explicit", 0.0 if ctx.strategy.key == first_b else 1.0)
    ctx_b, _ = _served_ctx(b, b.retrieve(Q).decision_id)
    assert _n(b, ctx_b) == 0 and b.retrieve(Q).strategy.key == first_b      # b reads nothing a learned
    assert all(scope_ref_of(c) in (a.learning_scope().ref, None) for c in shared.stats)
    assert a.learning_scope().ref != b.learning_scope().ref


@pytest.mark.parametrize("change", ["corpus", "judge", "beta", "authz"])
def test_a_new_corpus_judge_reward_or_boundary_starts_from_no_evidence(tmp_path, change):
    t, _ = _tenant(tmp_path)
    ctx = t.retrieve(Q)
    t.record_outcome(ctx.decision_id, "judge", 0.9)
    before = t.learning_scope().ref
    if change == "corpus":
        t.ingest(_corpus(tmp_path, "more", "Lipid profile: cholesterol."))
    elif change == "judge":
        t.judge = lambda request, context, hits: 0.5
    elif change == "beta":
        t.reward_beta = 0.3
    if change == "authz":
        with authorization_boundary("credential:other"):
            assert t.learning_scope().ref != before
            again = t.retrieve(Q)
    else:
        assert t.learning_scope().ref != before
        again = t.retrieve(Q)
    new_ctx, _ = _served_ctx(t, again.decision_id)
    assert _n(t, new_ctx) == 0 and scope_ref_of(new_ctx) != before


def test_a_scoped_tenant_never_reads_unscoped_state_and_keeps_it(tmp_path):
    path = tmp_path / "policy.json"
    legacy = {"conceptual": {s.key: [40, 0.99 if i == 3 else 0.1] for i, s in enumerate(DEFAULT_STRATEGIES)},
              "temporal": {s.key: [40, 0.99 if i == 3 else 0.1] for i, s in enumerate(DEFAULT_STRATEGIES)},
              "unknown": {s.key: [40, 0.99 if i == 3 else 0.1] for i, s in enumerate(DEFAULT_STRATEGIES)}}
    path.write_text(_versioned_policy(legacy), encoding="utf-8")       # unscoped contexts in a valid, loaded file
    t, _ = _tenant(tmp_path, bandit=EpsilonGreedyBandit(DEFAULT_STRATEGIES, epsilon=0.0, persist_path=str(path)))
    assert t.bandit.loaded
    ctx = t.retrieve(Q)
    assert ctx.strategy.key == DEFAULT_STRATEGIES[0].key          # not the legacy favourite: nothing scoped is known
    t.record_outcome(ctx.decision_id, "judge", 0.8)
    saved = json.loads(path.read_text(encoding="utf-8"))["state"]
    assert {k: saved[k] for k in legacy} == legacy                  # kept as it was, never used
    entries = read(f"{path}.ledger.jsonl")
    (note,) = [e for e in entries if e["op"] == "scope"]
    assert note["ref"] == t.learning_scope().ref and note["scope"]["model"] == BASE["model"]


# ── outcomes: one reward per decision ─────────────────────────────────────────────────────────────────────────────────

def test_a_judgment_and_repeated_kept_signals_count_once(tmp_path):
    """The judge's score, then 'kept' twice for the same decision: one observation, worth the kept signal."""
    t, _ = _tenant(tmp_path)
    ctx = t.retrieve(Q)
    t.record_judgment(Q, 0.7)
    t.record_feedback(Q, "kept")
    out = t.record_feedback(Q, "kept")
    c, s = _served_ctx(t, ctx.decision_id)
    n, mean = t.bandit.value(c, s.key)
    assert (n, mean) == (1, pytest.approx(_reward(t, s, SIGNAL_REWARDS["kept"])))
    assert out == pytest.approx(_reward(t, s, SIGNAL_REWARDS["kept"]))


def test_a_lower_kind_after_a_higher_one_changes_nothing(tmp_path):
    t, store = _tenant(tmp_path, log=True)
    ctx = t.retrieve(Q)
    t.record_outcome(ctx.decision_id, "implicit", 0.9)
    out = t.record_outcome(ctx.decision_id, "judge", 0.1)
    c, s = _served_ctx(t, ctx.decision_id)
    assert out.event == "observed" and not out.learned
    assert t.bandit.value(c, s.key) == (1, pytest.approx(_reward(t, s, 0.9)))
    last = [r for r in store.records() if r["kind"] == "outcome"][-1]
    assert (last["status"], last["outcome_kind"], last["event_kind"]) == (UNVERIFIED, "implicit", "judge")
    assert last["reward"] == pytest.approx(_reward(t, s, 0.9))       # the latest record is the decision's outcome


def test_a_duplicate_is_idempotent(tmp_path):
    t, _ = _tenant(tmp_path)
    ctx = t.retrieve(Q)
    assert t.record_outcome(ctx.decision_id, "judge", 0.6).learned
    dup = t.record_outcome(ctx.decision_id, "judge", 0.6)
    assert dup.event == "duplicate" and not dup.learned
    c, s = _served_ctx(t, ctx.decision_id)
    assert t.bandit.value(c, s.key)[0] == 1


def test_correction_replaces_and_revocation_withdraws(tmp_path):
    t, store = _tenant(tmp_path, log=True, quality_ledger=QualityLedger())
    ctx = t.retrieve(Q)
    did = ctx.decision_id
    c, s = _served_ctx(t, did)
    with pytest.raises(ValueError):
        t.correct_outcome(did, "judge", 0.2)                         # nothing of that kind to correct yet
    t.record_outcome(did, "judge", 0.7)
    assert t.correct_outcome(did, "judge", 0.2).event == "corrected"
    assert t.bandit.value(c, s.key) == (1, pytest.approx(_reward(t, s, 0.2)))
    t.record_outcome(did, "implicit", 0.9)
    assert t.bandit.value(c, s.key) == (1, pytest.approx(_reward(t, s, 0.9)))
    assert t.quality_ledger.stat(c, s.key).n == 1
    assert t.revoke_outcome(did, "implicit").learned                 # back to the judge's (corrected) value
    assert t.bandit.value(c, s.key) == (1, pytest.approx(_reward(t, s, 0.2)))
    assert t.revoke_outcome(did).learned                             # everything withdrawn: the arm is unseen again
    assert t.bandit.value(c, s.key) == (0, t.bandit.optimistic) and t.quality_ledger.stat(c, s.key) is None
    last = [r for r in store.records() if r["kind"] == "outcome"][-1]
    assert (last["status"], last["reward"], last["event"]) == (PENDING, None, "revoked")


def test_revocation_and_correction_keep_the_ledger_exact(tmp_path):
    path = str(tmp_path / "p.json")
    t, _ = _tenant(tmp_path, bandit=EpsilonGreedyBandit(DEFAULT_STRATEGIES, epsilon=0.0, persist_path=path))
    ids = [t.retrieve(Q).decision_id for _ in range(3)]
    for i, did in enumerate(ids):
        t.record_outcome(did, "judge", 0.3 + 0.2 * i)
    t.correct_outcome(ids[0], "judge", 0.95)
    t.revoke_outcome(ids[1])
    assert same_learning(rebuild(read(f"{path}.ledger.jsonl")), t.bandit.stats)
    assert t.bandit.rollback(lambda e: e["op"] == "update" and e["reward"] == pytest.approx(_reward(t, _served_ctx(t, ids[2])[1], 0.7)),
                             by="test") == 1                          # rollback still works on top of retractions


def test_a_recency_weighted_bandit_retracts_through_its_ledger_or_refuses(tmp_path):
    t, _ = _tenant(tmp_path, bandit=EpsilonGreedyBandit(DEFAULT_STRATEGIES, epsilon=0.0, discount=0.3,
                                                        persist_path=str(tmp_path / "p.json")))
    did = t.retrieve(Q).decision_id
    t.record_outcome(did, "judge", 0.8)
    assert t.revoke_outcome(did).learned
    c, s = _served_ctx(t, did)
    assert t.bandit.value(c, s.key)[0] == 0
    mem = EpsilonGreedyBandit(DEFAULT_STRATEGIES, epsilon=0.0, discount=0.3)
    seq = mem.update("c", DEFAULT_STRATEGIES[0], 0.5)
    with pytest.raises(RetractUnsupported):
        mem.retract("c", DEFAULT_STRATEGIES[0], 0.5, of=seq)
    t2, _ = _tenant(tmp_path, bandit=EpsilonGreedyBandit(DEFAULT_STRATEGIES, epsilon=0.0, discount=0.3))
    d2 = t2.retrieve(Q).decision_id
    t2.record_outcome(d2, "judge", 0.8)
    assert not t2.revoke_outcome(d2).learned                         # refused, never double counted
    c2, s2 = _served_ctx(t2, d2)
    assert t2.bandit.value(c2, s2.key)[0] == 1


# ── joins by decision id; delayed and out-of-order outcomes ───────────────────────────────────────────────────────────

def test_outcomes_join_by_decision_id_not_by_text(tmp_path):
    t, _ = _tenant(tmp_path, bandit=EpsilonGreedyBandit(DEFAULT_STRATEGIES, epsilon=1.0, seed=4))
    first = t.retrieve(Q)
    second = t.retrieve(Q)                                           # same text, another decision
    assert first.decision_id != second.decision_id
    assert t.decision_for(Q) == second.decision_id and t.decision_for(Q, before=second.decision_id) == first.decision_id
    t.record_outcome(first.decision_id, "explicit", 1.0)
    c1, s1 = _served_ctx(t, first.decision_id)
    with t.outcomes.hold(second.decision_id) as e2:
        assert not e2.outcomes and e2.applied is None              # the later decision for that text is untouched
    with t.outcomes.hold(first.decision_id) as e1:
        assert e1.applied is not None and e1.applied.kind == "explicit"
    assert t.bandit.value(c1, s1.key)[0] >= 1


def test_late_out_of_order_outcomes_reach_their_own_decision_and_pending_is_not_zero(tmp_path):
    t, _ = _tenant(tmp_path, bandit=EpsilonGreedyBandit(DEFAULT_STRATEGIES, epsilon=1.0, seed=11))
    served = [t.retrieve(Q) for _ in range(30)]
    ctx = _served_ctx(t, served[0].decision_id)[0]
    assert _n(t, ctx) == 0                                           # nothing arrived: nothing learned, nothing zeroed
    scores = {c.decision_id: (0.1 + 0.03 * i) for i, c in enumerate(served)}
    for c in reversed(served[::2]):                                  # half of them, latest first
        t.record_outcome(c.decision_id, "judge", scores[c.decision_id])
    expected: dict[str, list[float]] = {}
    for c in served[::2]:
        expected.setdefault(c.strategy.key, []).append(_reward(t, c.strategy, scores[c.decision_id]))
    for key, rewards in expected.items():
        n, mean = t.bandit.value(ctx, key)
        assert n == len(rewards) and mean == pytest.approx(sum(rewards) / len(rewards))
    assert _n(t, ctx) == 15


def test_outcomes_after_the_window_are_refused_and_silent_decisions_are_censored(tmp_path):
    now = [1000.0]
    t, store = _tenant(tmp_path, log=True, outcome_window_s=60.0)
    t.outcomes.clock = lambda: now[0]
    quiet = t.retrieve(Q)
    answered = t.retrieve(Q)
    t.record_outcome(answered.decision_id, "judge", 0.5)
    now[0] += 61
    late = t.record_outcome(quiet.decision_id, "judge", 0.9)
    assert late.event == "unknown" and not late.learned
    outcomes = [r for r in store.records() if r["kind"] == "outcome"]
    censored = [r for r in outcomes if r["status"] == CENSORED]
    assert [r["decision_id"] for r in censored] == [quiet.decision_id]
    assert censored[0]["reason"] == "outcome window expired" and censored[0]["reward"] is None


def test_the_open_decisions_are_bounded(tmp_path):
    t, store = _tenant(tmp_path, log=True, max_open_decisions=2)
    a, b, c = (t.retrieve(Q) for _ in range(3))
    assert len(t.outcomes) == 2 and t.outcomes.evicted == 1
    assert t.record_outcome(a.decision_id, "judge", 0.5).event == "unknown"
    assert [r["reason"] for r in store.records() if r["kind"] == "outcome"] == ["evicted"]


def test_the_join_table_refuses_bad_configuration():
    with pytest.raises(ValueError):
        PendingOutcomes(kinds=())
    with pytest.raises(ValueError):
        PendingOutcomes(kinds=("a", "a"))
    with pytest.raises(ValueError):
        PendingOutcomes(kinds=("a",), window_s=0)


def test_bad_outcomes_are_refused_before_anything_changes(tmp_path):
    t, _ = _tenant(tmp_path)
    did = t.retrieve(Q).decision_id
    for kind, score in (("vibes", 0.5), ("judge", 1.5), ("judge", -0.1), ("judge", True)):
        with pytest.raises(ValueError):
            t.record_outcome(did, kind, score)
    c, _ = _served_ctx(t, did)
    assert _n(t, c) == 0


# ── frozen: what the learners refuse stays exactly as before ──────────────────────────────────────────────────────────

def test_frozen_refuses_every_attempt_and_changes_nothing(tmp_path, monkeypatch):
    t, _ = _tenant(tmp_path, quality_ledger=QualityLedger())
    monkeypatch.setenv("CR_LEARNING_FROZEN", "1")
    ctx = t.retrieve(Q)
    rewards = [t.record_judgment(Q, 0.7), t.record_feedback(Q, "kept"), t.record_feedback(Q, "kept")]
    s = ctx.strategy
    assert rewards == [pytest.approx(_reward(t, s, 0.7))] + [pytest.approx(_reward(t, s, 0.9))] * 2   # as before
    assert t.bandit.refused_while_frozen == 3                         # one refused update per report, as before
    assert t.bandit.stats == {} and t.quality_ledger.to_dict() == {}
    assert not t.revoke_outcome(ctx.decision_id).learned


# ── retention ─────────────────────────────────────────────────────────────────────────────────────────────────────────

class _Clock:
    def __init__(self, t=1_000_000.0):
        self.t = t

    def __call__(self):
        return self.t


def test_a_context_older_than_the_retention_is_forgotten_and_recorded(tmp_path):
    clock, path = _Clock(), str(tmp_path / "p.json")
    arm = DEFAULT_STRATEGIES[0]
    b = EpsilonGreedyBandit(DEFAULT_STRATEGIES, epsilon=0.0, persist_path=path, max_age_s=100, clock=clock)
    b.update("old", arm, 0.9)
    clock.t += 50
    b.update("new", arm, 0.4)
    clock.t += 60                                                    # "old" is 110 s old, "new" 60 s
    assert b.select("old").key == arm.key and b.value("old", arm.key) == (0, b.optimistic)
    assert "old" not in b.stats and b.value("new", arm.key)[0] == 1
    resets = [e for e in read(f"{path}.ledger.jsonl") if e["op"] == "reset"]
    assert [(e["ctx"], e["provenance"]["source"]) for e in resets] == [("old", "retention")]
    assert same_learning(rebuild(read(f"{path}.ledger.jsonl")), b.stats)
    assert "old" not in json.loads(open(path, encoding="utf-8").read())


def test_retention_applies_at_start_up_from_the_ledger(tmp_path):
    clock, path = _Clock(), str(tmp_path / "p.json")
    b = EpsilonGreedyBandit(DEFAULT_STRATEGIES, epsilon=0.0, persist_path=path)
    b.update("ctx", DEFAULT_STRATEGIES[0], 0.9)
    ts = read(f"{path}.ledger.jsonl")[-1]["ts"]
    clock.t = ts + 200
    again = EpsilonGreedyBandit(DEFAULT_STRATEGIES, epsilon=0.0, persist_path=path, max_age_s=100, clock=clock)
    assert again.stats == {}


def test_retention_is_suspended_while_frozen(tmp_path, monkeypatch):
    """A frozen policy is served as it is: retention forgets nothing, in memory or on disk, while frozen. The ages keep
    running, so the first change once learning resumes forgets what is then too old."""
    clock, path = _Clock(), str(tmp_path / "p.json")
    arm = DEFAULT_STRATEGIES[1]
    q = QualityLedger(path=str(tmp_path / "q.json"))
    b = EpsilonGreedyBandit(DEFAULT_STRATEGIES, epsilon=0.0, persist_path=path, max_age_s=100, clock=clock)
    b.on_expire = q.forget
    b.update("old", arm, 0.9)
    q.observe("old", arm.key, 0.9, 0.1)
    assert b.select("old").key == DEFAULT_STRATEGIES[0].key                          # learning: an unseen arm's prior
    files = {p: open(p, "rb").read() for p in (path, f"{path}.ledger.jsonl", str(tmp_path / "q.json"))}
    clock.t += 200
    monkeypatch.setenv("CR_LEARNING_FROZEN", "1")
    # Still the learned policy: frozen, the one arm with evidence is served, never an unseen arm on its prior.
    assert b.select("old").key == arm.key and b.value("old", arm.key)[0] == 1
    assert b.expire() == [] and "old" in b.stats and q.stat("old", arm.key) is not None
    assert q.forget(["old"]) == 0
    again = EpsilonGreedyBandit(DEFAULT_STRATEGIES, epsilon=0.0, persist_path=path, max_age_s=100, clock=clock)
    assert again.value("old", arm.key)[0] == 1                                      # nor at start-up
    assert {p: open(p, "rb").read() for p in files} == files                       # nothing written
    monkeypatch.delenv("CR_LEARNING_FROZEN")
    b.update("new", arm, 0.5)
    assert "old" not in b.stats and q.stat("old", arm.key) is None
    assert same_learning(rebuild(read(f"{path}.ledger.jsonl")), b.stats)


def test_a_policy_with_no_timestamps_is_not_forgotten_at_start_up(tmp_path):
    """A policy file from before the ledger (no per-context time) is not aged by the file's modification time: its
    contexts start counting at start-up."""
    import os
    path = tmp_path / "p.json"
    path.write_text(_versioned_policy({"ctx": {DEFAULT_STRATEGIES[0].key: [3, 0.7]}}), encoding="utf-8")
    os.utime(path, (1, 1))                                                           # a very old file
    clock = _Clock()
    b = EpsilonGreedyBandit(DEFAULT_STRATEGIES, epsilon=0.0, persist_path=str(path), max_age_s=100, clock=clock)
    assert b.value("ctx", DEFAULT_STRATEGIES[0].key)[0] == 3
    clock.t += 101
    assert b.expire() == ["ctx"]


def test_a_rotated_ledger_keeps_each_contexts_own_time(tmp_path):
    clock, path = _Clock(), str(tmp_path / "p.json")
    arm = DEFAULT_STRATEGIES[0]
    b = EpsilonGreedyBandit(DEFAULT_STRATEGIES, epsilon=0.0, persist_path=path, max_age_s=1000, clock=clock,
                            ledger_max_bytes=1)
    b.update("old", arm, 0.9)
    clock.t += 600
    b.update("new", arm, 0.4)                                                        # rotates: a baseline
    b.update("new", arm, 0.4)
    base = [e for e in read(f"{path}.ledger.jsonl") if e["op"] == "baseline"][-1]
    assert base["touched"]["old"] == pytest.approx(clock.t - 600, abs=1e-3)
    clock.t += 500                                                                   # old is 1,100 s old, new 500 s
    again = EpsilonGreedyBandit(DEFAULT_STRATEGIES, epsilon=0.0, persist_path=path, max_age_s=1000, clock=clock)
    assert "old" not in again.stats and again.value("new", arm.key)[0] == 2


# ── a retraction takes out only what is still there ──────────────────────────────────────────────────────────────────

def _same_arm_tenant(tmp_path, **kw):
    path = str(tmp_path / "p.json")
    t, _ = _tenant(tmp_path, bandit=EpsilonGreedyBandit(DEFAULT_STRATEGIES, epsilon=0.0, persist_path=path, **kw),
                   quality_ledger=QualityLedger())
    return t, path


def _assert_ledger_reproduces(t, path):
    assert same_learning(rebuild(read(f"{path}.ledger.jsonl")), t.bandit.stats)


def test_after_an_operator_rollback_a_revocation_never_takes_out_later_evidence(tmp_path):
    """D1 judged 0.9, the operator rolls D1's observation back, D2 judged 0.2, then D1 gets a thumbs-down. D1's
    observation is already gone, so nothing is taken out for it; D1's new outcome is learned, and D2's evidence stays."""
    t, path = _same_arm_tenant(tmp_path)
    d1 = t.retrieve(Q).decision_id
    d2 = t.retrieve(Q).decision_id
    c, s = _served_ctx(t, d1)
    assert _served_ctx(t, d2) == (c, s)
    t.record_outcome(d1, "judge", 0.9)
    assert t.bandit.rollback(lambda e: e["op"] == "update", by="operator") == 1
    t.record_outcome(d2, "judge", 0.2)
    t.record_feedback(Q, "thumbs_down", decision_id=d1)
    n, mean = t.bandit.value(c, s.key)
    assert n == 2 and mean == pytest.approx((_reward(t, s, 0.2) + _reward(t, s, SIGNAL_REWARDS["thumbs_down"])) / 2)
    assert t.bandit.stale_retractions == 1
    _assert_ledger_reproduces(t, path)


def test_after_an_operator_reset_a_revocation_never_takes_out_later_evidence(tmp_path):
    t, path = _same_arm_tenant(tmp_path)
    d1, d2 = t.retrieve(Q).decision_id, t.retrieve(Q).decision_id
    c, s = _served_ctx(t, d1)
    t.record_outcome(d1, "judge", 0.9)
    t.bandit.reset(c, by="operator")
    t.record_outcome(d2, "judge", 0.2)
    assert t.revoke_outcome(d1).learned                       # the decision no longer contributes anything...
    assert t.bandit.value(c, s.key) == (1, pytest.approx(_reward(t, s, 0.2)))     # ...and D2's evidence is intact
    assert t.bandit.stale_retractions == 1
    _assert_ledger_reproduces(t, path)


def test_after_retention_and_new_data_a_correction_never_takes_out_the_new_data(tmp_path):
    clock = _Clock()
    t, path = _same_arm_tenant(tmp_path, max_age_s=100, clock=clock)
    d1 = t.retrieve(Q).decision_id
    c, s = _served_ctx(t, d1)
    t.record_outcome(d1, "judge", 0.9)
    clock.t += 150                                            # D1's context is forgotten by the next change
    d2 = t.retrieve(Q).decision_id
    t.record_outcome(d2, "judge", 0.2)
    assert [e["provenance"]["source"] for e in read(f"{path}.ledger.jsonl") if e["op"] == "reset"] == ["retention"]
    t.correct_outcome(d1, "judge", 0.4)
    n, mean = t.bandit.value(c, s.key)
    assert n == 2 and mean == pytest.approx((_reward(t, s, 0.2) + _reward(t, s, 0.4)) / 2)
    assert t.bandit.stale_retractions == 1
    assert t.quality_ledger.stale_retractions == 1            # the quality ledger forgot it too
    _assert_ledger_reproduces(t, path)


def test_a_retraction_names_a_live_observation():
    b = EpsilonGreedyBandit(DEFAULT_STRATEGIES, epsilon=0.0)
    arm = DEFAULT_STRATEGIES[0]
    seq = b.update("c", arm, 0.5)
    other = b.update("c", arm, 0.7)
    assert b.retract("c", arm, 0.5, of=seq) == RETRACTED
    assert b.retract("c", arm, 0.5, of=seq) == STALE          # not twice
    assert b.retract("elsewhere", arm, 0.7, of=other) == STALE
    assert b.value("c", arm.key) == (1, pytest.approx(0.7)) and b.stale_retractions == 2
    with pytest.raises(ValueError):
        b.retract("c", arm, 0.7, of=None)


def test_the_quality_ledger_has_its_own_frozen_flag():
    q = QualityLedger(frozen=True)
    q.observe("c", "a", 0.5, 0.1)
    assert q.to_dict() == {} and q.refused_while_frozen == 1
    q.frozen = False
    q.observe("c", "a", 0.5, 0.1)
    q.frozen = True
    assert not q.retract("c", "a", 0.5, 0.1) and q.forget(["c"]) == 0 and q.stat("c", "a").n == 1


def test_retention_must_be_positive():
    with pytest.raises(ValueError):
        EpsilonGreedyBandit(DEFAULT_STRATEGIES, max_age_s=0)


def test_past_retention_explain_compare_suggest_and_policy_agree_and_show_no_stale_arm(tmp_path):
    """A context past its retention reads as never observed everywhere a policy is shown, without forgetting anything:
    EXPLAIN, compare, suggest and policy() agree, and none of them shows the arm the stale evidence preferred."""
    clock = _Clock()
    t, _ = _tenant(tmp_path, bandit=EpsilonGreedyBandit(DEFAULT_STRATEGIES, epsilon=0.0, optimistic=0.5, max_age_s=100,
                                                         clock=clock))
    stale_favourite = DEFAULT_STRATEGIES[4]
    for _ in range(5):                                       # evidence for one arm in the context the tenant serves
        ctx_key, _ = _served_ctx(t, t.retrieve(Q).decision_id)
        t.bandit.update(ctx_key, stale_favourite, 1.0)
    assert t.suggest(Q) == stale_favourite.key and t.compare(Q)["chosen"]["key"] == stale_favourite.key
    clock.t += 101                                                                  # now past the retention
    stats_before = json.dumps(t.bandit.stats, sort_keys=True)
    shown = {t.explain(Q)["decision"]["chosen"]["key"], t.compare(Q)["chosen"]["key"]}
    assert len(shown) == 1 and stale_favourite.key not in shown
    assert t.compare(Q)["chosen"]["learned"] is False and t.suggest(Q) == "(unlearned)"
    assert t.policy() == {}
    assert json.dumps(t.bandit.stats, sort_keys=True) == stats_before               # reading forgot nothing


def test_the_policy_header_names_the_learning_scope_and_still_loads_for_its_tenant(tmp_path):
    """The learned-state header's scope says which learner and tenant the file is for (checked at load); the LearningScope
    ref the latest learning was in is written beside it for an operator, and is not checked: the file keeps the
    contexts of earlier scopes, which a scoped tenant never reads."""
    path = tmp_path / "policy.json"
    t, _ = _tenant(tmp_path, bandit=EpsilonGreedyBandit(DEFAULT_STRATEGIES, epsilon=0.0, persist_path=str(path),
                                                         scope={"tenant": "t"}))
    ctx = t.retrieve(Q)
    t.record_outcome(ctx.decision_id, "judge", 0.8)
    head = json.loads(path.read_text(encoding="utf-8"))["cr_learned_state"]
    assert head["scope"] == {"learner": "EpsilonGreedyBandit", "tenant": "t", "learning_scope": t.learning_scope().ref}
    again = EpsilonGreedyBandit(DEFAULT_STRATEGIES, epsilon=0.0, persist_path=str(path), scope={"tenant": "t"})
    assert again.loaded and not again.quarantined
