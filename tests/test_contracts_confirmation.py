"""Decision D-A7, "allow, after a person confirms": a verified_model change controls a fact only once a named person
accepted exactly what was shown, and only while all of it still holds. Activation decides; every other rule still applies."""
from __future__ import annotations

import dataclasses
import json

import pytest
from graph_require import require

require("runtime_contracts.graph.resolved")

from contracts_p5_util import MSA, Scripted, am, facts, fee_for, proposer_of, state  # noqa: E402
from runtime_contracts.graph import ExtractorKind, ItemStatus, ScopeKind, ScopeRef  # noqa: E402

from context_runtime.contracts import Document, build  # noqa: E402
from context_runtime.contracts.confirm import (ConfirmationStore, JsonlConfirmationStore, binding_of, decide,  # noqa: E402
                                               pending)
from context_runtime.contracts.context import DIAGNOSTICS  # noqa: E402

LABELLED = "The Monthly Fees are USD 15,000."          # names its slot: verified_model
SCOPE = ScopeRef("t1", ScopeKind.SESSION_DOCUMENT, "reg-1")


def _docs(body=LABELLED, base=MSA):
    return {"msa.txt": base, "a1.txt": am(body)}


def _accept(store, docs=None, person="Dana Reviewer", decision="accept"):
    _got, snap = facts(docs or _docs(), proposer_of(Scripted(fee_for("USD 15,000"))), confirmations=store)
    (shown,) = pending(snap)
    return decide(store, shown, person, decision, at="2026-12-06T21:00:00Z"), shown


def test_before_confirmation_the_slot_is_withheld_with_a_candidate():
    store = ConfirmationStore()
    got, snap = facts(_docs(), proposer_of(Scripted(fee_for("USD 15,000"))), confirmations=store)
    f = got["monthly fee"]
    assert f.status.value == "unresolved" and f.analysis.pending_confirmations == 1
    (shown,) = pending(snap)
    assert (shown.op, shown.value, shown.slot_key, shown.target_evidence) == ("set", "USD 15,000", "monthly fee", "label")
    assert shown.verifier_version and shown.model_id and shown.model_version and len(shown.family_documents) == 2


def test_an_accepted_candidate_controls_the_fact_with_its_record():
    store = ConfirmationStore()
    c, shown = _accept(store)
    got, snap = facts(_docs(), proposer_of(Scripted(fee_for("USD 15,000"))), confirmations=store)
    f = got["monthly fee"]
    assert state(f) == ("in_force", "USD 15,000") and f.analysis.complete
    ctrl = [e for e in f.evidence if e.role.value == "controlling"]
    assert len(ctrl) == 1 and ctrl[0].extractor.kind is ExtractorKind.MODEL and ctrl[0].verification.value == "verified_human"
    rec = ctrl[0].confirmation
    assert (rec.person, rec.at, rec.binding) == ("Dana Reviewer", "2026-12-06T21:00:00Z", shown.binding)
    assert ctrl[0].source_version in rec.documents and rec.verifier_version == shown.verifier_version
    assert any("confirmed by Dana Reviewer" in b.detail for b in f.basis if b.detail)
    assert not pending(snap) and not DIAGNOSTICS


@pytest.mark.parametrize("change", ["base", "amendment", "verifier", "model"])
def test_a_confirmation_is_void_when_anything_it_was_shown_changes(change, monkeypatch):
    store = ConfirmationStore()
    _accept(store)
    docs, proposer = _docs(), proposer_of(Scripted(fee_for("USD 15,000")))
    if change == "base":
        docs = _docs(base=MSA.replace("USD 250,000", "USD 260,000"))
    elif change == "amendment":
        docs = {"msa.txt": MSA, "a1.txt": am(LABELLED, "This instrument is signed in two counterparts.")}
    elif change == "verifier":
        import context_runtime.contracts.confirm as C
        monkeypatch.setattr(C, "VERIFIER_VERSION", "next")
    else:
        proposer = proposer_of(Scripted(fee_for("USD 15,000")), artifact_digest="another-artifact")
    got, snap = facts(docs, proposer, confirmations=store)
    assert got["monthly fee"].status.value == "unresolved"            # withheld again, with its candidate
    assert len(pending(snap)) == 1


def test_a_rejection_keeps_the_slot_withheld_and_says_so():
    store = ConfirmationStore()
    _accept(store, decision="reject")
    got, _ = facts(_docs(), proposer_of(Scripted(fee_for("USD 15,000"))), confirmations=store)
    f = got["monthly fee"]
    assert f.status.value == "unresolved" and any("rejected" in g for g in f.gaps)


def test_confirmation_does_not_bypass_effective_dates_or_conditions():
    store = ConfirmationStore()
    _accept(store)
    before, _ = facts(_docs(), proposer_of(Scripted(fee_for("USD 15,000"))), as_of="2022-05-01", confirmations=store)
    assert state(before["monthly fee"]) == ("in_force", "USD 13,600")    # not yet effective
    cond = am(LABELLED).replace("apply from the date of signature", "apply from 30 days after the date of the Consent Notice")
    store2 = ConfirmationStore()
    _accept(store2, docs={"msa.txt": MSA, "a1.txt": cond})
    got, _ = facts({"msa.txt": MSA, "a1.txt": cond}, proposer_of(Scripted(fee_for("USD 15,000"))), confirmations=store2)
    assert got["monthly fee"].status.value == "conditional"              # the condition is still not stated as met


def test_only_a_named_person_and_a_verified_model_set_or_delete_can_be_accepted():
    store = ConfirmationStore()
    _got, snap = facts(_docs(), proposer_of(Scripted(fee_for("USD 15,000"))), confirmations=store)
    (shown,) = pending(snap)
    for person in ("", "   ", "x" * 300):
        with pytest.raises(ValueError):
            decide(store, shown, person, "accept")
    with pytest.raises(ValueError):
        decide(store, shown, "Dana", "approve")
    with pytest.raises(ValueError):
        decide(store, dataclasses.replace(shown, value="USD 99,000"), "Dana", "accept")   # altered after it was shown
    with pytest.raises(ValueError):
        decide(store, dataclasses.replace(shown, op="relative", binding=""), "Dana", "accept")
    _got, snap = facts(_docs("The recurring monthly charge is USD 15,000."), proposer_of(Scripted(fee_for("USD 15,000"))))
    assert not pending(snap)                                             # the model's word alone is never confirmable


def test_the_graph_activates_a_model_item_only_for_a_valid_confirmation():
    store = ConfirmationStore()
    _accept(store)
    p = proposer_of(Scripted(fee_for("USD 15,000")))
    docs = [Document(k, v) for k, v in _docs().items()]
    for st, expected in ((store, ItemStatus.ACTIVE), (ConfirmationStore(), ItemStatus.DISABLED), (None, ItemStatus.DISABLED)):
        g = build("reg-1", docs, proposer=p, confirmations=st)
        nodes, edges, _ = g.items(SCOPE, recorded_at="2026-12-06T00:00:00Z")
        model = [e for e in edges if e.provenance.extractor.kind is ExtractorKind.MODEL]
        assert model and all(e.status is expected for e in model)


def test_the_jsonl_store_keeps_every_decision_and_refuses_an_altered_record(tmp_path):
    path = tmp_path / "confirmations.jsonl"
    store = JsonlConfirmationStore(str(path))
    c, shown = _accept(store)
    again = JsonlConfirmationStore(str(path))
    assert again.latest(shown.binding) == c and again.version == 1
    rec = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
    rec["shown"]["value"] = "USD 1"
    path.write_text(json.dumps(rec) + "\n", encoding="utf-8")
    assert JsonlConfirmationStore(str(path)).latest(shown.binding) is None
    assert binding_of(shown) == shown.binding


def test_a_reader_scope_resolver_relinks_after_a_decision():
    from contracts_resolver_util import registration, scope_of
    from runtime_contracts.graph import x_contracts as X

    from context_runtime.contracts.context import ReaderScopeResolver
    store = ConfirmationStore()
    p = proposer_of(Scripted(fee_for("USD 15,000")))
    reg = registration("reg-1", _docs())
    reader = X.ReaderScope((scope_of("reg-1"),))
    rs = ReaderScopeResolver(reader, lambda: [reg], lambda: {reg.scope.key(): reg.snapshot_id}, proposer=p, confirmations=store)
    assert rs.context("Monthly Fee", "2022-07-01").facts[0].status.value == "unresolved"
    (shown,) = pending(rs.snapshot())
    decide(store, shown, "Dana Reviewer", "accept")
    f = rs.context("Monthly Fee", "2022-07-01").facts[0]
    assert state(f) == ("in_force", "USD 15,000") and rs.relinks == 2


def test_a_model_none_clears_a_sentence_only_once_a_person_confirms_it():
    from contracts_p5_util import DECOYS, none_for_all
    store = ConfirmationStore()
    docs = {"msa.txt": MSA, "a1.txt": am(DECOYS[0])}
    got, snap = facts(docs, proposer_of(Scripted(none_for_all)), confirmations=store)
    assert got["monthly fee"].status.value == "incomplete" and got["monthly fee"].analysis.pending_confirmations == 1
    (shown,) = pending(snap)
    assert shown.op == "no_change" and shown.slot_key == ""
    decide(store, shown, "Dana Reviewer", "accept", at="2026-12-06T21:00:00Z")
    got, snap = facts(docs, proposer_of(Scripted(none_for_all)), confirmations=store)
    assert state(got["monthly fee"]) == ("in_force", "USD 13,600") and got["monthly fee"].analysis.complete
    changed = {"msa.txt": MSA, "a1.txt": am(DECOYS[0], "This instrument is signed in two counterparts.")}
    got, _ = facts(changed, proposer_of(Scripted(none_for_all)), confirmations=store)
    assert got["monthly fee"].status.value == "incomplete"               # a changed document voids the confirmation
