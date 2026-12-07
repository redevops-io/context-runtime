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
from context_runtime.contracts import confirm as _confirm  # noqa: E402
from context_runtime.contracts.confirm import binding_of, pending  # noqa: E402

#: The approvals layer of these tests: it signs every decision it records and verifies exactly its own signatures (N6).
TEST_SIGNATURE = "approvals:test-signature"


def TEST_VERIFY(c):
    return c.signature_ref == TEST_SIGNATURE


class ConfirmationStore(_confirm.ConfirmationStore):
    def __init__(self, verify_record=TEST_VERIFY):
        super().__init__(verify_record)


class JsonlConfirmationStore(_confirm.JsonlConfirmationStore):
    def __init__(self, path, verify_record=TEST_VERIFY):
        super().__init__(path, verify_record)


def decide(*args, **kw):
    kw.setdefault("signature_ref", TEST_SIGNATURE)
    return _confirm.decide(*args, **kw)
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
    assert shown.verifier_version and shown.extractor[0] == "model" and len(shown.family_documents) == 2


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
        docs = {"msa.txt": MSA, "a1.txt": am(LABELLED, "This instrument may be executed in counterparts.")}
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
        decide(store, dataclasses.replace(shown, value_key='{"x": 1}'), "Dana", "accept")   # altered after it was shown
    with pytest.raises(ValueError):
        decide(store, dataclasses.replace(shown, value="USD 99,999"), "Dana", "accept")      # the display altered
    with pytest.raises(ValueError):                                                         # the bound value altered
        decide(store, dataclasses.replace(shown, value_wire=shown.value_wire.replace("15000", "16000")), "Dana", "accept")
    with pytest.raises(ValueError):
        decide(store, dataclasses.replace(shown, op="relative", binding=""), "Dana", "accept")
    _got, snap = facts(_docs("The recurring monthly charge is USD 15,000."), proposer_of(Scripted(fee_for("USD 15,000"))))
    assert not pending(snap)                                             # the model's word alone is never confirmable


def test_the_graph_writes_a_confirmed_relation_as_the_persons_edge():
    """D-A7 with runtime-contracts ``traversable``: the model's edge is always disabled; a valid confirmation adds the confirming
    person's edge (extractor kind human, provenance naming the record's binding and signature), active."""
    store = ConfirmationStore()
    c, _shown = _accept(store)
    p = proposer_of(Scripted(fee_for("USD 15,000")))
    docs = [Document(k, v) for k, v in _docs().items()]
    for st, confirmed in ((store, True), (ConfirmationStore(), False), (None, False)):
        g = build("reg-1", docs, proposer=p, confirmations=st)
        nodes, edges, _ = g.items(SCOPE, recorded_at="2026-12-06T00:00:00Z")
        model = [e for e in edges if e.provenance.extractor.kind is ExtractorKind.MODEL]
        human = [e for e in edges if e.provenance.extractor.kind is ExtractorKind.HUMAN]
        assert model and all(e.status is ItemStatus.DISABLED for e in model)
        assert bool(human) is confirmed and all(e.status is ItemStatus.ACTIVE for e in human)
        if confirmed:
            assert all(e.provenance.extractor.id == f"confirmation:{c.binding}" and
                       e.provenance.extractor.version == c.signature_ref for e in human)


def test_a_confirmed_family_traverses_the_same_edges_on_every_provider(tmp_path):
    """Indexing a family with a confirmed relation into the reference (in-memory), SQLite and DuckDB providers succeeds, and all
    three traverse the same edges (an active model edge is never walked; the person's edge is)."""
    from runtime_contracts.graph import GraphScope, InMemoryGraphProvider, ScopeKind, TraversalRequest
    from runtime_contracts.graph import x_contracts as X
    from runtime_contracts.graph.sqlite_provider import SqliteGraphProvider

    from context_runtime.contracts import ContractIndexer
    store = ConfirmationStore()
    _accept(store)
    p = proposer_of(Scripted(fee_for("USD 15,000")))
    docs = [Document(k, v) for k, v in _docs().items()]
    scope = GraphScope("t1", ScopeKind.SESSION_DOCUMENT, registration_id="reg-1")
    providers = [InMemoryGraphProvider(vocabulary=X.contracts_vocabulary()),
                 SqliteGraphProvider(tmp_path / "sqlite", vocabulary=X.contracts_vocabulary())]
    try:
        from context_runtime.adapters.store_graph_duckdb import DuckDBGraphProvider
        providers.append(DuckDBGraphProvider(tmp_path / "duckdb", vocabulary=X.contracts_vocabulary()))
    except ImportError:
        pass
    walked = []
    for prov in providers:
        ix = ContractIndexer("reg-1", proposer=p, confirmations=store)
        ix.index(prov, scope, docs, recorded_at="2026-12-06T00:00:00Z")
        _n, edges, _ = ix.last.items(scope.ref, recorded_at="2026-12-06T00:00:00Z")
        seeds = tuple(sorted({e.src for e in edges}))
        res = prov.traverse(scope, TraversalRequest(seeds=seeds, relation_types=("x-contracts.changes", "x-contracts.made_by"),
                                                    direction="both", max_depth=2, max_nodes=5000, timeout_ms=5000))
        ids = {e.id for e in res.edges}
        kinds = {e.provenance.extractor.kind for e in res.edges}
        assert ExtractorKind.MODEL not in kinds and ExtractorKind.HUMAN in kinds
        walked.append(ids)
        close = getattr(prov, "close", None)
        if close:
            close()
    assert all(w == walked[0] for w in walked)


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


# ------------------------------------------------------------------------------------------------ the service (P3a calls it)
import random  # noqa: E402
import threading  # noqa: E402

from contracts_resolver_util import registration, scope_of  # noqa: E402
from runtime_contracts.graph import x_contracts as X  # noqa: E402

from context_runtime.contracts.confirm import (ConfirmationService, DecisionConflict, NotAuthorised,  # noqa: E402
                                               StaleConfirmation)
from context_runtime.contracts.context import ReaderScopeResolver  # noqa: E402


def _service(docs_ref, store, authorise=lambda person, shown, ref: person != "Mallory"):
    p = proposer_of(Scripted(fee_for("USD 15,000")))
    reader = X.ReaderScope((scope_of("reg-1"),))

    def regs():
        return [registration("reg-1", docs_ref[0])]
    rs = ReaderScopeResolver(reader, regs, lambda: {r.scope.key(): r.snapshot_id for r in regs()}, proposer=p,
                             confirmations=store)
    class SignedService(ConfirmationService):
        def submit(self, *a, **kw):
            kw.setdefault("signature_ref", TEST_SIGNATURE)
            return super().submit(*a, **kw)
    return SignedService(rs, store, authorise), rs


def test_service_refuses_unauthorised_and_stale_submissions():
    docs = [_docs()]
    svc, rs = _service(docs, ConfirmationStore())
    (card,) = svc.pending()
    with pytest.raises(NotAuthorised):
        svc.submit(card.binding, "accept", person="Mallory", approval_ref="approvals:rec-alpha")
    with pytest.raises(NotAuthorised):
        svc.submit(card.binding, "accept", person="Dana", approval_ref="")
    with pytest.raises(NotAuthorised):
        ConfirmationService(rs, ConfirmationStore()).submit(card.binding, "accept", person="Dana", approval_ref="a")
    docs[0] = _docs(base=MSA.replace("USD 250,000", "USD 260,000"))       # a family document changes after the card
    with pytest.raises(StaleConfirmation):
        svc.submit(card.binding, "accept", person="Dana", approval_ref="approvals:rec-alpha")
    (fresh,) = svc.pending()
    assert fresh.binding != card.binding
    svc.submit(fresh.binding, "accept", person="Dana", approval_ref="approvals:rec-alpha")
    assert state(rs.context("Monthly Fee", "2022-07-01").facts[0]) == ("in_force", "USD 15,000")


@pytest.mark.parametrize("seed", range(20))
def test_concurrent_decisions_on_one_reading_resolve_to_the_first_commit(seed, tmp_path):
    """A confirm and a reject race on one binding (threads, and two store instances sharing one file): exactly one commits,
    the other gets DecisionConflict, and every reader sees the committed one."""
    rng = random.Random(seed)
    path = str(tmp_path / "c.jsonl")
    a, b = JsonlConfirmationStore(path), JsonlConfirmationStore(path)
    docs = [_docs()]
    svc_a, _ = _service(docs, a)
    svc_b, _ = _service(docs, b)
    (card,) = svc_a.pending()
    outcomes = {}
    order = [("accept", svc_a), ("reject", svc_b)]
    rng.shuffle(order)
    barrier = threading.Barrier(2)

    def go(decision, svc):
        barrier.wait()
        try:
            svc.submit(card.binding, decision, person=f"P-{decision}", approval_ref="approvals:rec-alpha")
            outcomes[decision] = "ok"
        except DecisionConflict:
            outcomes[decision] = "conflict"
    threads = [threading.Thread(target=go, args=x) for x in order]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(outcomes.values()) == ["conflict", "ok"]
    winner = next(k for k, v in outcomes.items() if v == "ok")
    for st in (a, b, JsonlConfirmationStore(path)):
        assert st.version >= 1 and st.latest(card.binding).decision == winner


def test_a_rejection_never_makes_the_earlier_figure_current():
    docs = [_docs()]
    svc, rs = _service(docs, ConfirmationStore())
    (card,) = svc.pending()
    svc.submit(card.binding, "reject", person="Dana", approval_ref="approvals:rec-alpha")
    f = rs.context("Monthly Fee", "2022-07-01").facts[0]
    assert f.status.value == "unresolved" and state(f) != ("in_force", "USD 13,600")
    with pytest.raises(DecisionConflict):
        svc.submit(card.binding, "accept", person="Dana", approval_ref="approvals:rec-alpha")


def test_confirmation_does_not_override_incomplete_analysis():
    """Another sentence of the same amendment that could change the slot keeps it withheld after the acceptance."""
    docs = [{"msa.txt": MSA, "a1.txt": am(LABELLED, "A charge of USD 900 applies from the next invoice.")}]
    svc, rs = _service(docs, ConfirmationStore())
    card = next(c for c in svc.pending() if c.op == "set")
    svc.submit(card.binding, "accept", person="Dana", approval_ref="approvals:rec-alpha")
    f = rs.context("Monthly Fee", "2022-07-01").facts[0]
    assert f.status.value == "incomplete" and not f.analysis.complete


def test_invalidation_reaches_every_consumer_path():
    """After a document change no path returns the confirmed figure: the reader-scope resolver, a fresh link, the graph."""
    store = ConfirmationStore()
    docs = [_docs()]
    svc, rs = _service(docs, store)
    (card,) = svc.pending()
    svc.submit(card.binding, "accept", person="Dana", approval_ref="approvals:rec-alpha")
    assert state(rs.context("Monthly Fee", "2022-07-01").facts[0]) == ("in_force", "USD 15,000")
    docs[0] = {"msa.txt": MSA, "a1.txt": am(LABELLED, "This instrument may be executed in counterparts.")}
    assert rs.context("Monthly Fee", "2022-07-01").facts[0].status.value == "unresolved"      # resolver cache
    got, _ = facts(docs[0], proposer_of(Scripted(fee_for("USD 15,000"))), confirmations=store)
    assert got["monthly fee"].status.value == "unresolved"                                     # a fresh link
    g = build("reg-1", [Document(k, v) for k, v in docs[0].items()], proposer=proposer_of(Scripted(fee_for("USD 15,000"))),
              confirmations=store)
    nodes, edges, _ = g.items(SCOPE, recorded_at="2026-12-06T00:00:00Z")
    assert not [e for e in edges if e.provenance.extractor.kind is ExtractorKind.MODEL and e.status is ItemStatus.ACTIVE]


def test_the_resolved_context_passes_the_shared_validator_with_the_confirmation():
    from runtime_contracts.graph.validate_resolved import validate_context

    from context_runtime.contracts.verify import VERIFIER_VERSION
    docs = [_docs()]
    svc, rs = _service(docs, ConfirmationStore())
    (card,) = svc.pending()
    svc.submit(card.binding, "accept", person="Dana", approval_ref="approvals:rec-alpha")
    ctx = rs.context("Monthly Fee", "2022-07-01")
    assert validate_context(ctx.to_dict(), verifier_version=VERIFIER_VERSION) == ctx
    f = ctx.facts[0]
    rec = next(e.confirmation for e in f.evidence if e.confirmation is not None)
    assert rec.approval_ref == "approvals:rec-alpha" and rec.binding == card.binding


def test_the_response_carries_one_decision_per_fact_and_present_follows_it():
    from runtime_contracts.graph.validate_resolved import present as _present

    from context_runtime.contracts.verify import VERIFIER_VERSION

    def present(x):
        return _present(x, verifier_version=VERIFIER_VERSION, confirmation_verifier=lambda c, b: c.binding == b)
    docs = [_docs()]
    svc, rs = _service(docs, ConfirmationStore())
    w = rs.response("Monthly Fee Late Fee Payment Period", "2022-07-01")
    p = present(w)
    assert p.withheld_all is None and len(w["decisions"]) == len(w["context"]["facts"]) == 3
    by_key = {ref.split("#slot:")[1]: v for ref, v in p.facts.items()}
    assert not by_key["monthly fee"].presentable                       # a proposal waits for a person
    assert by_key["payment period"].presentable and by_key["payment period"].value.raw == "45 days"
    (card,) = svc.pending()
    svc.submit(card.binding, "accept", person="Dana", approval_ref="approvals:rec-alpha")
    p2 = present(rs.response("Monthly Fee", "2022-07-01"))
    (v,) = p2.facts.values()
    assert v.presentable and v.value.raw == "USD 15,000"
    assert card.binding in v.decision.inputs.confirmations
    docs[0] = {"msa.txt": MSA, "a1.txt": am(LABELLED, "This instrument may be executed in counterparts.")}
    p3 = present(rs.response("Monthly Fee", "2022-07-01"))
    (v3,) = p3.facts.values()
    assert not v3.presentable and v3.decision.resolution_version != v.decision.resolution_version
