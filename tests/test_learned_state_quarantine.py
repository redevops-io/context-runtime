"""Learned state carries a versioned header, and a file without one (or of another kind, schema or scope, or unapproved where
approval is required) is quarantined: not loaded, left in place byte for byte, never written over or deleted, reported."""
from __future__ import annotations

import json
import logging
import os

import pytest

from context_runtime.integrations.bandit import EpsilonGreedyBandit
from context_runtime.integrations.calibration import CalibrationMap, _MethodCal
from context_runtime.integrations.librechat import DEFAULT_STRATEGIES
from context_runtime.learning import admin
from context_runtime.learning import state as learned_state
from context_runtime.quality import QualityLedger

STATS = {"conceptual": {s.key: [7, 0.9 if i == 0 else 0.1] for i, s in enumerate(DEFAULT_STRATEGIES)}}
LEGACY = json.dumps(STATS)                                      # how every policy file was written before the header


@pytest.fixture(autouse=True)
def _fresh_registry(monkeypatch):
    monkeypatch.setattr(learned_state, "_quarantined", {})


def _tree(root) -> dict:
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def _versioned(path, stats=STATS, *, kind="bandit-policy", scope=None, approve=False) -> None:
    path.write_text(learned_state.dumps(learned_state.header(kind, scope or {"learner": "EpsilonGreedyBandit"}),
                                        json.dumps(stats)), encoding="utf-8")
    if approve:
        learned_state.approve(path, by="test operator")


@pytest.mark.parametrize("content,reason", [
    (LEGACY, "legacy"),
    ('{"cr_learned_state": {"format": "something-else"}, "state": {}}', "incompatible"),
    ('{"cr_learned_state": {"format": "context-runtime.learned-state", "schema_version": 99, "kind": "bandit-policy"}, '
     '"state": {}}', "incompatible: schema"),
    ("{broken", "unreadable"),
])
def test_a_file_that_is_not_compatible_versioned_state_is_quarantined_untouched(tmp_path, caplog, content, reason):
    path = tmp_path / "policy.json"
    path.write_text(content, encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="context_runtime.learning"):
        b = EpsilonGreedyBandit(DEFAULT_STRATEGIES, epsilon=0.0, persist_path=str(path))
    assert not b.loaded and b.stats == {} and b.quarantined.startswith(reason)
    assert any("quarantined" in r.message for r in caplog.records)
    assert learned_state.quarantined() == [{"path": str(path), "reason": b.quarantined}]
    b.update("conceptual", DEFAULT_STRATEGIES[1], 1.0)            # learning (if on) goes on in memory only
    b.save()
    b.reset(by="op")
    assert _tree(tmp_path) == {"policy.json": content.encode()}   # not renamed, rewritten or deleted; no ledger created


def test_another_kind_or_scope_is_quarantined(tmp_path):
    _versioned(tmp_path / "ledger-not-policy.json", kind="quality-ledger")
    _versioned(tmp_path / "other-tenant.json", scope={"learner": "EpsilonGreedyBandit", "tenant": "other"})
    a = EpsilonGreedyBandit(DEFAULT_STRATEGIES, persist_path=str(tmp_path / "ledger-not-policy.json"))
    b = EpsilonGreedyBandit(DEFAULT_STRATEGIES, persist_path=str(tmp_path / "other-tenant.json"), scope={"tenant": "mine"})
    assert a.quarantined.startswith("incompatible: 'quality-ledger'") and b.quarantined == "incompatible scope: tenant"
    assert len(learned_state.quarantined()) == 2


def test_unapproved_state_is_not_loaded_where_approval_is_required(tmp_path):
    path = tmp_path / "policy.json"
    _versioned(path)
    assert EpsilonGreedyBandit(DEFAULT_STRATEGIES, persist_path=str(path)).loaded       # the library default: no approval
    required = EpsilonGreedyBandit(DEFAULT_STRATEGIES, persist_path=str(path), require_approved=True)
    assert not required.loaded and required.quarantined.startswith("unapproved")
    learned_state.approve(path, by="ops review 42")
    approved = EpsilonGreedyBandit(DEFAULT_STRATEGIES, epsilon=0.0, persist_path=str(path), require_approved=True)
    assert approved.loaded and approved.stats == STATS and approved.select("conceptual") == DEFAULT_STRATEGIES[0]
    assert approved.status()["approval"] == "approved"


def test_writing_new_learning_drops_the_approval(tmp_path):
    path = tmp_path / "policy.json"
    _versioned(path, approve=True)
    b = EpsilonGreedyBandit(DEFAULT_STRATEGIES, persist_path=str(path), require_approved=True)
    b.update("conceptual", DEFAULT_STRATEGIES[2], 0.5)
    head = json.loads(path.read_text(encoding="utf-8"))["cr_learned_state"]
    assert head["approval"] == {"status": "unapproved"} and head["kind"] == "bandit-policy"
    assert not EpsilonGreedyBandit(DEFAULT_STRATEGIES, persist_path=str(path), require_approved=True).loaded


def test_a_new_policy_file_is_written_with_the_header(tmp_path):
    path = tmp_path / "policy.json"
    b = EpsilonGreedyBandit(DEFAULT_STRATEGIES, persist_path=str(path), scope={"tenant": "t"})
    b.update("conceptual", DEFAULT_STRATEGIES[0], 1.0)
    raw = json.loads(path.read_text(encoding="utf-8"))
    head = raw["cr_learned_state"]
    assert head["format"] == learned_state.FORMAT and head["schema_version"] == learned_state.SCHEMA_VERSION
    assert head["created_by"].startswith("context-runtime") and head["scope"] == {"learner": "EpsilonGreedyBandit", "tenant": "t"}
    assert head["approval"] == {"status": "unapproved"} and raw["state"]["conceptual"][DEFAULT_STRATEGIES[0].key] == [1, 1.0]


def test_a_legacy_file_cannot_be_approved_and_is_left_as_it_is(tmp_path, capsys):
    path = tmp_path / "policy.json"
    path.write_text(LEGACY, encoding="utf-8")
    with pytest.raises(learned_state.Quarantined):
        learned_state.approve(path, by="op")
    assert admin.main(["approve", str(path), "--by", "op", "--apply"]) == 1
    assert admin.main(["reset", str(path), "--by", "op", "--apply"]) == 1      # a quarantined policy is not changed
    assert "quarantined" in capsys.readouterr().err
    assert _tree(tmp_path) == {"policy.json": LEGACY.encode()}


def test_the_operator_approves_with_a_preview_first(tmp_path, capsys):
    path = tmp_path / "policy.json"
    _versioned(path)
    before = path.read_bytes()
    assert admin.main(["approve", str(path), "--by", "ops review 42"]) == 0 and path.read_bytes() == before
    assert admin.main(["approve", str(path), "--by", "ops review 42", "--apply"]) == 0
    approval = json.loads(path.read_text(encoding="utf-8"))["cr_learned_state"]["approval"]
    assert approval["status"] == "approved" and approval["by"] == "ops review 42"
    assert admin.main(["status", str(path)]) == 0 and '"approval": "approved"' in capsys.readouterr().out


def test_quality_ledger_and_calibration_map_are_versioned_and_quarantined_alike(tmp_path):
    q = tmp_path / "quality.json"
    q.write_text(json.dumps({"conceptual": {"a": [5, 0.9, 0.1]}}), encoding="utf-8")
    ledger = QualityLedger(path=q)
    assert ledger.quarantined == "legacy: no versioned header" and ledger.to_dict() == {}
    ledger.observe("conceptual", "a", 0.2, 0.0)
    assert q.read_text(encoding="utf-8") == json.dumps({"conceptual": {"a": [5, 0.9, 0.1]}})   # never written over

    fresh = QualityLedger(path=tmp_path / "new.json", scope={"tenant": "t"})
    fresh.observe("conceptual", "a", 0.8, 0.1)
    assert QualityLedger(path=tmp_path / "new.json", scope={"tenant": "t"}).loaded
    assert not QualityLedger(path=tmp_path / "new.json", scope={"tenant": "t"}, require_approved=True).loaded

    c = tmp_path / "calibration.json"
    c.write_text(json.dumps({"hybrid": {"breakpoints": [[0.0, 0.01]], "n": 50}}), encoding="utf-8")
    assert CalibrationMap.load(c) is None and os.path.exists(c)
    fitted = CalibrationMap({"hybrid": _MethodCal(breakpoints=[(0.0, 0.2)], n=30)})
    fitted.save(tmp_path / "fitted.json")
    assert CalibrationMap.load(tmp_path / "fitted.json").apply("hybrid", 0.5) == 0.2
    assert CalibrationMap.load(tmp_path / "fitted.json", require_approved=True) is None
    learned_state.approve(tmp_path / "fitted.json", by="op")
    assert CalibrationMap.load(tmp_path / "fitted.json", require_approved=True) is not None


def test_a_calibration_map_is_scoped_to_the_tenant_it_was_fit_for(tmp_path):
    fitted = CalibrationMap({"hybrid": _MethodCal(breakpoints=[(0.0, 0.2)], n=30)})
    path = tmp_path / "calibration.json"
    fitted.save(path, scope={"tenant": "finance"})
    learned_state.approve(path, by="op")
    before = path.read_bytes()
    assert CalibrationMap.load(path, require_approved=True, scope={"tenant": "finance"}) is not None
    assert CalibrationMap.load(path, require_approved=True, scope={"tenant": "medical"}) is None    # another tenant's
    assert {q["reason"] for q in learned_state.quarantined()} == {"incompatible scope: tenant"}
    unscoped = tmp_path / "unscoped.json"
    fitted.save(unscoped)                                            # fit without saying for whom
    learned_state.approve(unscoped, by="op")
    assert CalibrationMap.load(unscoped, scope={"tenant": "finance"}) is None
    assert path.read_bytes() == before


def test_learning_over_a_quarantined_file_says_loudly_that_nothing_is_kept(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(learned_state, "_unpersisted", set())
    policy, ledger = tmp_path / "policy.json", tmp_path / "quality.json"
    policy.write_text(LEGACY, encoding="utf-8")
    ledger.write_text(json.dumps({"conceptual": {"a": [5, 0.9, 0.1]}}), encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="context_runtime.learning"):
        b = EpsilonGreedyBandit(DEFAULT_STRATEGIES, persist_path=str(policy))
        q = QualityLedger(path=ledger)
        for _ in range(3):
            b.update("conceptual", DEFAULT_STRATEGIES[1], 0.9)
            q.observe("conceptual", "a", 0.2, 0.0)
    loud = [r for r in caplog.records if r.levelno == logging.ERROR and "LEARNING IN MEMORY ONLY" in r.getMessage()]
    assert [str(policy) in r.getMessage() for r in loud].count(True) == 1           # once per file, not once per update
    assert [str(ledger) in r.getMessage() for r in loud].count(True) == 1
    assert policy.read_text(encoding="utf-8") == LEGACY                             # and still nothing written over it
