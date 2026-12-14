"""While frozen with a learned policy (CR_FROZEN_POLICY=learned), a chat tenant serves the fixed default in any context that
holds no learned evidence under its learning scope: missing evidence is not a match. The check reads one context's state,
so its cost does not grow with the size of the learned policy or the quality ledger."""
from __future__ import annotations

import pytest

from context_runtime.integrations.bandit import EpsilonGreedyBandit
from context_runtime.integrations.librechat import (
    DEFAULT_STRATEGIES,
    LibreChatTenant,
    RetrievalStrategy,
)
from context_runtime.learning.scope import LearningScope
from context_runtime.quality import QualityLedger

BASE = dict(model="model:m1@2026-12", prompt="sha256:p1", strategy="librechat", workload="tenant:t", corpus="v1",
            authz="tenant:t", reward="librechat-reward/1")
DEFAULT = RetrievalStrategy()                     # the fixed default (hybrid:k5:norr)
LEARNED = DEFAULT_STRATEGIES[2]                   # what the learned state prefers where it has evidence
FIRST = DEFAULT_STRATEGIES[0]                     # the declared first arm, which an unseen context used to get
LEARNED_Q = "steroid profile testosterone results"
OTHER_Q = "how do I reset my password"


def _tenant(tmp_path, *, quality_routing=False, ledger=True, fallback=DEFAULT):
    d = tmp_path / "corpus"
    d.mkdir(exist_ok=True)
    (d / "doc.txt").write_text("Steroid profile: testosterone and cortisol measured by LC-MS/MS.", encoding="utf-8")
    return LibreChatTenant(corpus_dir=str(d), learning_scope=LearningScope(**BASE),
                           bandit=EpsilonGreedyBandit(DEFAULT_STRATEGIES, epsilon=0.0, frozen=True),
                           quality_ledger=QualityLedger(frozen=True) if ledger else None,
                           quality_routing=quality_routing, unscoped_fallback=fallback)


def _ctx(t, request):
    return t._select_ctx(t.runtime.plan(_goal(request)), request)


def _goal(text):
    from context_runtime.types import Goal
    return Goal(text=text)


def _seed_bandit(t, ctx):
    t.bandit.stats[ctx] = {s.key: [20, 0.9 if s == LEARNED else 0.1] for s in DEFAULT_STRATEGIES}


def _seed_ledger(t, ctx):
    t.quality_ledger._m[ctx] = {s.key: [20, 0.9 if s == LEARNED else 0.1, 0.0] for s in DEFAULT_STRATEGIES}


def test_a_context_without_evidence_serves_the_fixed_default_beside_one_that_has_it(tmp_path):
    t = _tenant(tmp_path)
    assert _ctx(t, LEARNED_Q) != _ctx(t, OTHER_Q)
    _seed_bandit(t, _ctx(t, LEARNED_Q))
    assert t.retrieve(LEARNED_Q).strategy == LEARNED              # evidence here: the learned arm
    assert t.retrieve(OTHER_Q).strategy == DEFAULT                # none here: the fixed default, not FIRST
    assert DEFAULT != FIRST
    assert t.suggest(OTHER_Q) == DEFAULT.key
    explain = t.explain(OTHER_Q)
    assert explain["decision"]["selection"] == "fixed" and explain["reward"]["fixed_strategy"] == DEFAULT.key
    assert explain["reward"]["learned_state"]["evidence_here"] is False
    assert t.explain(LEARNED_Q)["reward"]["learned_state"]["evidence_here"] is True


def test_evidence_under_another_scope_or_from_before_scoping_is_not_a_match(tmp_path):
    t = _tenant(tmp_path)
    label = _ctx(t, LEARNED_Q).split("|", 1)[1]
    _seed_bandit(t, label)                                         # unscoped, from before scoping
    _seed_bandit(t, f"scope:0000000000000000|{label}")             # another scope
    assert t.retrieve(LEARNED_Q).strategy == DEFAULT


@pytest.mark.parametrize("routing", [True, False])
def test_ledger_only_evidence_counts_only_with_quality_routing(tmp_path, routing):
    """The quality ledger chooses an arm only with quality routing on, so only then is its evidence a match."""
    t = _tenant(tmp_path, quality_routing=routing)
    _seed_ledger(t, _ctx(t, LEARNED_Q))
    assert t.retrieve(LEARNED_Q).strategy == (LEARNED if routing else DEFAULT)


def test_no_fallback_while_learning_or_without_one(tmp_path, monkeypatch):
    t = _tenant(tmp_path, fallback=None)
    assert t.retrieve(OTHER_Q).strategy == FIRST                   # no fallback configured: the bandit decides
    t = _tenant(tmp_path)
    t.bandit.frozen = False
    monkeypatch.setenv("CR_LEARNING_FROZEN", "0")
    assert t._fixed_for(_ctx(t, OTHER_Q)) is None                  # learning: the bandit explores and learns


def test_the_check_reads_one_context_whatever_the_size_of_the_learned_state(tmp_path, monkeypatch):
    """A 20,000-context policy and ledger: serving reads only the request's context. Whole-state reads (a copy of the
    ledger, a scan of the policy) fail the test, and the scope and the evidence are each worked out once per request."""
    t = _tenant(tmp_path, quality_routing=True)
    ref = t.learning_scope().ref
    for i in range(20_000):
        _seed_bandit(t, f"{ref}|bucket-{i}")
        _seed_ledger(t, f"{ref}|bucket-{i}")

    def whole_state(*_a, **_k):
        raise AssertionError("a whole learned state was read while serving one request")
    monkeypatch.setattr(QualityLedger, "to_dict", whole_state)
    monkeypatch.setattr(EpsilonGreedyBandit, "has_evidence", whole_state)
    monkeypatch.setattr(EpsilonGreedyBandit, "policy", whole_state)

    calls = {"scope": 0, "evidence": 0}
    real_scope, real_evidence = LibreChatTenant.learning_scope, LibreChatTenant._evidence

    def count_scope(self):
        calls["scope"] += 1
        return real_scope(self)

    def count_evidence(self, ctx):
        calls["evidence"] += 1
        return real_evidence(self, ctx)
    monkeypatch.setattr(LibreChatTenant, "learning_scope", count_scope)
    monkeypatch.setattr(LibreChatTenant, "_evidence", count_evidence)

    assert t.retrieve(OTHER_Q).strategy == DEFAULT
    assert calls == {"scope": 1, "evidence": 1}


UNDECLARED = "zz:k9:rr"                            # an arm a loaded file holds that this tenant does not declare


def test_evidence_only_for_an_undeclared_arm_is_no_evidence(tmp_path):
    """A loaded policy file whose only observation in this context is for an arm the tenant no longer declares: that arm
    can never be served, so the context has no evidence. The fixed default is served, not the first declared arm on its
    optimistic prior, and EXPLAIN says why."""
    import json

    from context_runtime.learning import state as learned_state
    t = _tenant(tmp_path)
    ctx = _ctx(t, LEARNED_Q)
    path = tmp_path / "policy.json"
    path.write_text(learned_state.dumps(learned_state.header("bandit-policy", {"learner": "EpsilonGreedyBandit"}),
                                        json.dumps({ctx: {UNDECLARED: [50, 0.9]}})), encoding="utf-8")
    t.bandit = EpsilonGreedyBandit(DEFAULT_STRATEGIES, epsilon=0.0, frozen=True, persist_path=str(path))
    assert t.bandit.loaded and t.bandit.stats[ctx][UNDECLARED] == [50, 0.9]
    assert t.retrieve(LEARNED_Q).strategy == DEFAULT
    explain = t.explain(LEARNED_Q)
    chosen = next(c for c in explain["decision"]["candidates"] if c["chosen"])
    assert explain["decision"]["selection"] == "fixed" and chosen["key"] == DEFAULT.key
    assert "no learned evidence" in chosen["reason"]
    assert t.suggest(LEARNED_Q) == DEFAULT.key
    assert not t.bandit.has_evidence(t.learning_scope().ref)


def test_a_ledger_row_only_for_an_undeclared_choice_is_no_evidence(tmp_path):
    t = _tenant(tmp_path, quality_routing=True)
    t.quality_ledger._m[_ctx(t, LEARNED_Q)] = {UNDECLARED: [50, 0.9, 0.0]}
    assert t.retrieve(LEARNED_Q).strategy == DEFAULT
    assert t.explain(LEARNED_Q)["decision"]["selection"] == "fixed"


@pytest.mark.parametrize("routing", [True, False])
def test_suggest_counts_ledger_evidence_exactly_when_retrieve_does(tmp_path, routing):
    """Without a fallback, suggest says "(unlearned)" only where retrieve has no evidence either: ledger evidence counts
    with quality routing on, and not otherwise."""
    t = _tenant(tmp_path, quality_routing=routing, fallback=None)
    _seed_ledger(t, _ctx(t, LEARNED_Q))
    served = t.retrieve(LEARNED_Q).strategy
    if routing:
        assert served == LEARNED and t.suggest(LEARNED_Q) == LEARNED.key
    else:
        assert t.suggest(LEARNED_Q) == "(unlearned)"
