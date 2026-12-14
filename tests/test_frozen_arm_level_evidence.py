"""While learning is frozen, only arms with at least one observation decide. A context with evidence for some declared arms
serves the best observed one, never an arm that was never observed on its optimistic prior. retrieve, suggest, compare and
EXPLAIN agree on the arm and on how it was chosen, and EXPLAIN never calls an arm with no observation learned. The bandit
and the quality ledger share one rule for "observed": at least one whole observation."""
from __future__ import annotations

import itertools

import pytest

from context_runtime.integrations.bandit import EpsilonGreedyBandit, request_learning
from context_runtime.integrations.librechat import (
    DEFAULT_STRATEGIES,
    LibreChatTenant,
    RetrievalStrategy,
)
from context_runtime.learning.ledger import is_observed
from context_runtime.learning.scope import LearningScope
from context_runtime.optimizer.decision_log import DecisionLog, MemoryDecisionStore
from context_runtime.quality import QualityLedger
from context_runtime.types import Goal

BASE = dict(model="model:m1@2026-12", prompt="sha256:p1", strategy="librechat", workload="tenant:t", corpus="v1",
            authz="tenant:t", reward="librechat-reward/1")
DEFAULT = RetrievalStrategy()                     # the fixed default (hybrid:k5:norr)
FIRST = DEFAULT_STRATEGIES[0]                     # bm25:k3:norr, what the optimistic prior used to serve
B_ARM = DEFAULT_STRATEGIES[2]                     # hybrid:k8:rr, the bandit's observed arm
L_ARM = DEFAULT_STRATEGIES[3]                     # vector:k5:norr, the ledger's observed choice
UNDECLARED = "zz:k9:rr"
Q = "steroid profile testosterone results"


def _tenant(tmp_path, *, quality_routing=False, fallback=DEFAULT, log=None):
    d = tmp_path / "corpus"
    d.mkdir(exist_ok=True)
    (d / "doc.txt").write_text("Steroid profile: testosterone and cortisol measured by LC-MS/MS.", encoding="utf-8")
    return LibreChatTenant(corpus_dir=str(d), learning_scope=LearningScope(**BASE),
                           bandit=EpsilonGreedyBandit(DEFAULT_STRATEGIES, epsilon=0.0, frozen=True),
                           quality_ledger=QualityLedger(frozen=True), quality_routing=quality_routing,
                           unscoped_fallback=fallback, decision_log=log)


def _ctx(t):
    return t._select_ctx(t.runtime.plan(Goal(text=Q)), Q)


def _bandit_state(kind, opt):
    """none: no context; declared: every declared arm observed; partial: one arm observed, the others stored unseen
    ([0, optimistic], as a learning bandit writes them); undeclared: an observation only for an arm not declared now."""
    if kind == "none":
        return None
    if kind == "declared":
        return {s.key: [20, 0.9 if s == B_ARM else 0.1] for s in DEFAULT_STRATEGIES}
    if kind == "partial":
        return {s.key: ([20, 0.9] if s == B_ARM else [0.0, opt]) for s in DEFAULT_STRATEGIES}
    return {UNDECLARED: [50, 0.9]}


def _ledger_state(kind):
    if kind == "none":
        return None
    if kind == "declared":
        return {L_ARM.key: [20, 0.95, 0.0], FIRST.key: [20, 0.2, 0.0]}
    return {UNDECLARED: [50, 0.99, 0.0]}


def _views(t):
    """The arm each view names, and EXPLAIN's chosen candidate and selection."""
    explain = t.explain(Q)
    chosen = next(c for c in explain["decision"]["candidates"] if c["chosen"])
    return {"retrieve": t.retrieve(Q).strategy.key, "suggest": t.suggest(Q), "compare": t.compare(Q)["chosen"]["key"],
            "explain": chosen["key"]}, chosen, explain["decision"]["selection"], t.compare(Q)["chosen"]["learned"]


MATRIX = list(itertools.product(["none", "declared", "partial", "undeclared"], ["none", "declared", "undeclared"],
                                [False, True]))


@pytest.mark.parametrize("bandit, ledger, routing", MATRIX, ids=[f"b-{b}|l-{led}|qr-{int(q)}" for b, led, q in MATRIX])
def test_every_view_serves_the_same_arm_and_no_unobserved_arm_is_called_learned(tmp_path, bandit, ledger, routing):
    t = _tenant(tmp_path, quality_routing=routing)
    ctx = _ctx(t)
    if (b := _bandit_state(bandit, t.bandit.optimistic)) is not None:
        t.bandit.stats[ctx] = b
    if (row := _ledger_state(ledger)) is not None:
        t.quality_ledger._m[ctx] = row
    if routing and ledger == "declared":
        expected, how = L_ARM, "quality"                # the ledger decides only with quality routing
    elif bandit in ("declared", "partial"):
        expected, how = B_ARM, "greedy"                 # the best OBSERVED arm, never an unseen one on its prior
    else:
        expected, how = DEFAULT, "fixed"                # no evidence for a declared arm here: the fixed default
    views, chosen, selection, learned = _views(t)
    assert views == dict.fromkeys(views, expected.key), views
    assert selection == how
    # compare's "learned": not the fixed strategy, and the bandit has an observation for the arm served
    assert learned is (how != "fixed" and (bandit == "declared" or (bandit == "partial" and expected == B_ARM)))
    if how == "greedy":
        assert chosen["bandit"]["n"] >= 1 and "highest learned reward" in chosen["reason"]
    else:
        assert "learned reward" not in chosen["reason"]


def test_partial_evidence_never_serves_an_unseen_arm_on_its_prior(tmp_path):
    """The reviewer's case: hybrid:k8:rr=[20, 0.9] and every other declared arm [0, 1.0]. Before, the optimistic prior
    1.0 beat 0.9, so bm25:k3:norr was served and EXPLAIN called it "highest learned reward (1.0)" with n=0."""
    t = _tenant(tmp_path)
    t.bandit.stats[_ctx(t)] = _bandit_state("partial", t.bandit.optimistic)
    views, chosen, selection, learned = _views(t)
    assert set(views.values()) == {B_ARM.key} and FIRST.key not in views.values()
    assert chosen["bandit"] == {"n": 20, "value": 0.9} and chosen["reason"] == "highest learned reward (0.9)"
    assert selection == "greedy" and learned is True


def test_the_frozen_rule_is_the_bandits_own():
    """Frozen: only observed arms rank when there is one, for select and greedy alike, with probability 1. Learning, or
    no observed arm: the rule is unchanged (an unseen arm counts as the optimistic prior, so it is tried first)."""
    b = EpsilonGreedyBandit(DEFAULT_STRATEGIES, epsilon=0.0, frozen=True)
    b.stats["c"] = {s.key: ([3, 0.4] if s == B_ARM else [0.0, b.optimistic]) for s in DEFAULT_STRATEGIES}
    choice = b.choose("c")
    assert choice.arm == B_ARM == b.greedy("c") and choice.p == 1.0 and choice.mode == "exploit"
    b.frozen = False
    assert b.greedy("c") == FIRST                       # learning: the unseen arms are tried first, as before
    b.frozen = True
    b.stats["empty"] = {s.key: [0.0, b.optimistic] for s in DEFAULT_STRATEGIES}
    assert b.greedy("empty") == FIRST                   # nothing observed: as before


def test_explain_never_calls_an_unobserved_arm_learned(tmp_path):
    """Frozen without a fallback and with no evidence, the bandit serves its first arm on the prior. EXPLAIN says so."""
    t = _tenant(tmp_path, fallback=None)
    _, chosen, selection, learned = _views(t)
    assert chosen["key"] == FIRST.key and chosen["bandit"]["n"] == 0 and selection == "greedy" and learned is False
    assert chosen["reason"].startswith("not yet observed: served on the optimistic prior")


@pytest.mark.parametrize("n", [0.5, 0.999])
def test_a_fractional_count_below_one_is_not_evidence_anywhere_in_the_ledger(tmp_path, n):
    """observed() and best() share one rule: at least one whole observation. A row with n=0.5 is not evidence, so the
    fixed default is served, and the ledger neither routes to it nor shows it."""
    t = _tenant(tmp_path, quality_routing=True)
    ctx = _ctx(t)
    t.quality_ledger._m[ctx] = {L_ARM.key: [n, 0.9, 0.0]}
    keys = [s.key for s in DEFAULT_STRATEGIES]
    assert not is_observed(n)
    assert t.quality_ledger.observed(ctx, keys) is False and t.quality_ledger.best(ctx, keys) is None
    assert t.quality_ledger.stat(ctx, L_ARM.key) is None
    views, _, selection, _ = _views(t)
    assert set(views.values()) == {DEFAULT.key} and selection == "fixed"
    assert t.explain(Q)["reward"]["learned_state"]["evidence_here"] is False


def test_a_fractional_bandit_count_below_one_is_not_evidence(tmp_path):
    t = _tenant(tmp_path)
    t.bandit.stats[_ctx(t)] = {B_ARM.key: [0.5, 0.9]}
    views, _, selection, _ = _views(t)
    assert set(views.values()) == {DEFAULT.key} and selection == "fixed"


def test_with_quality_routing_and_no_ledger_row_explain_and_the_decision_log_both_say_the_bandit_decided(tmp_path):
    """Quality routing on, frozen, no ledger row for this context: the ledger names nothing and the bandit decides. EXPLAIN
    used to say "quality" (and "quality-routed") while the decision record said exploit."""
    store = MemoryDecisionStore()
    t = _tenant(tmp_path, quality_routing=True, log=DecisionLog(store, tenant="t", salt="s"))
    t.bandit.stats[_ctx(t)] = _bandit_state("declared", t.bandit.optimistic)
    explain = t.explain(Q)
    chosen = next(c for c in explain["decision"]["candidates"] if c["chosen"])
    assert explain["decision"]["selection"] == "greedy" and "quality" not in chosen["reason"]
    assert t.retrieve(Q).strategy == B_ARM
    record = [r for r in store.records() if r.get("kind", r.get("type")) != "outcome"][-1]
    served = record.get("served") or record
    assert served.get("mode") == "exploit"


def test_while_learning_a_read_only_caller_gets_the_best_observed_arm_and_a_learning_caller_explores(tmp_path,
                                                                                                    monkeypatch):
    """Research mode (learning on). A caller allowed to learn still tries an arm never observed in the context first (its
    outcome will be learned). A read-only caller (``request_learning(False)``: an anonymous or reader key) is served the
    best observed declared arm, as frozen: its outcome is never learned, so exploring for it would teach nothing. Both
    views agree for each caller, and the read-only one writes nothing."""
    monkeypatch.setenv("CR_LEARNING_FROZEN", "0")
    d = tmp_path / "corpus"
    d.mkdir()
    (d / "doc.txt").write_text("Steroid profile: testosterone and cortisol measured by LC-MS/MS.", encoding="utf-8")
    t = LibreChatTenant(corpus_dir=str(d), learning_scope=LearningScope(**BASE),
                        bandit=EpsilonGreedyBandit(DEFAULT_STRATEGIES, epsilon=0.0), quality_ledger=QualityLedger())
    assert not t.bandit.is_frozen
    t.bandit.stats[_ctx(t)] = _bandit_state("partial", t.bandit.optimistic)
    before = {k: list(v) for k, v in t.bandit.stats[_ctx(t)].items()}
    with request_learning(False):
        assert t.bandit.is_frozen
        assert t.bandit.greedy(_ctx(t)).key == B_ARM.key
        assert t.retrieve(Q).strategy.key == B_ARM.key and t.suggest(Q) == B_ARM.key
    assert t.bandit.stats[_ctx(t)] == before
    with request_learning(True):
        assert t.bandit.greedy(_ctx(t)).key == FIRST.key              # an unseen arm, on its optimistic prior
        assert t.retrieve(Q).strategy.key == FIRST.key
