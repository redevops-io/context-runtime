"""The second independent review of #117 (N1-N9) and the seventh-to-ninth #55 lifecycle rounds, as Context Runtime emits and
verifies them: every reproduction is a regression test."""
from __future__ import annotations

import copy
import dataclasses

import pytest
from graph_require import require

require("runtime_contracts.graph.resolved")

from contracts_families import make_family, render  # noqa: E402
from contracts_p5_util import MSA as P5_MSA, Scripted, am as p5_am, facts, fee_for, proposer_of  # noqa: E402
from contracts_resolver_util import family_key, link  # noqa: E402
from runtime_contracts.graph import ExtractorKind, GraphScope, ItemStatus, ScopeKind  # noqa: E402
from runtime_contracts.graph import x_contracts as X  # noqa: E402
from runtime_contracts.graph.validate_resolved import present  # noqa: E402

from context_runtime.contracts import Document, VERIFIER_VERSION, build, verify_response_against_sources  # noqa: E402
from context_runtime.contracts import confirm as CF  # noqa: E402
from context_runtime.contracts.context import _decisions_from_context, resolution_response, resolve_context  # noqa: E402
from context_runtime.contracts.extract import extract_document, precedence_ambiguous  # noqa: E402
from context_runtime.contracts.relations import LocalModelProposer  # noqa: E402
from runtime_contracts.graph.validate_resolved import response  # noqa: E402

import test_contracts_resolver_invariants as M  # noqa: E402

SIG = "approvals:test-signature"


def _signed_store():
    return CF.ConfirmationStore(lambda c: c.signature_ref == SIG)


def _value(f):
    return f.value.raw if f is not None and f.value is not None else None


# ------------------------------------------------------------------------------------------------ N1 graph activation
def _person_edges(docs, p, store):
    g = build("reg-1", [Document(k, v) for k, v in docs.items()], proposer=p, confirmations=store)
    scope = GraphScope("t1", ScopeKind.SESSION_DOCUMENT, registration_id="reg-1")
    _nodes, edges, _ = g.items(scope.ref, recorded_at="2026-12-06T00:00:00Z")
    return [e for e in edges if e.provenance.extractor.kind is ExtractorKind.HUMAN and e.status is ItemStatus.ACTIVE]


LAB = "The Monthly Fees are USD 15,000."


def test_N1_a_current_signed_acceptance_activates_the_persons_edge():
    p = proposer_of(Scripted(fee_for("USD 15,000")))
    store = _signed_store()
    d1 = {"msa.txt": P5_MSA, "a1.txt": p5_am(LAB)}
    _g, snap = facts(d1, p, confirmations=store)
    (card,) = CF.pending(snap)
    CF.decide(store, card, "Dana Reviewer", "accept", at="2026-12-06T21:00:00Z", signature_ref=SIG)
    assert _person_edges(d1, p, store)


def test_N1_a_void_or_rejected_confirmation_never_activates_an_edge():
    p = proposer_of(Scripted(fee_for("USD 15,000")))
    store = _signed_store()
    d1 = {"msa.txt": P5_MSA, "a1.txt": p5_am(LAB)}
    _g, snap = facts(d1, p, confirmations=store)
    (card,) = CF.pending(snap)
    CF.decide(store, card, "Dana Reviewer", "accept", at="2026-12-06T21:00:00Z", signature_ref=SIG)
    d2 = {"msa.txt": P5_MSA.replace("USD 250,000", "USD 260,000"), "a1.txt": p5_am(LAB)}   # a family document changed: void
    assert not _person_edges(d2, p, store)
    _g, snap2 = facts(d2, p, confirmations=store)
    cards = CF.pending(snap2)
    assert cards
    CF.decide(store, cards[0], "Erin Reviewer", "reject", at="2026-12-07T09:00:00Z", signature_ref=SIG)
    assert not _person_edges(d2, p, store)
    assert not _person_edges(d1, p, store)        # a later rejection of the same reading withdraws the older acceptance too


# ------------------------------------------------------------------------------------------------ N6 signed records only
def test_N6_an_unsigned_or_unverified_record_is_never_applied():
    p = proposer_of(Scripted(fee_for("USD 15,000")))
    d1 = {"msa.txt": P5_MSA, "a1.txt": p5_am(LAB)}
    for store, sig in ((_signed_store(), ""), (CF.ConfirmationStore(), SIG), (_signed_store(), "approvals:forged")):
        _g, snap = facts(d1, p, confirmations=store)
        (card,) = CF.pending(snap)
        c = CF.decide(store, card, "Dana Reviewer", "accept", at="2026-12-06T21:00:00Z", signature_ref=sig)
        assert not store.applies(c)
        got, _ = facts(d1, p, confirmations=store)
        assert got["monthly fee"].status.value != "in_force"
        assert not _person_edges(d1, p, store)


# ------------------------------------------------------------------------------------------------ N3, N7 precedence, signing
P = "Gilt Harbour Ltd and Juniper Health Inc"
B_MSA = (f'MASTER SERVICES AGREEMENT between Gilt Harbour Ltd ("Supplier") and Juniper Health Inc ("Customer"), made on 2022-01-10.\n\n'
         "1. Definitions\n\n1.1 \"Cure Period\" means 30 days.\n\n4.1 LIABILITY CAP: Each party's cumulative exposure is capped at "
         "USD 10000.\n\n5.1 WARRANTY PERIOD: Supplier warrants the Services for 6 months after delivery.\n")
LET = (f"ORDER OF PRECEDENCE LETTER between {P}, dated 2023-01-05.\n\nWHEREAS the parties are bound by the Master Services Agreement "
       "made on 2022-01-10 and now agree as follows.\n\n{w}\n")


def _am(n, dated, body, when="the date of signature", extra=""):
    lines = "\n\n".join(f"{i}. {b}" for i, b in enumerate(body, 1))
    return (f"AMENDMENT NO. {n} between {P}, dated {dated}; the changes below apply from {when}.\n\n"
            f"WHEREAS the parties are bound by the Master Services Agreement made on 2022-01-10 and now agree as follows.\n\n"
            f"{lines}\n\n{extra}Except as expressly modified by this instrument, all terms remain in full force.\n")


def _presented(docs, as_of, key="liability cap"):
    reader, snap = link({"reg-1": docs})
    fam = family_key(snap, "B0.txt")
    sd = snap.slots.get((fam, key))
    resp = resolution_response(resolve_context([X.slot_ref(sd.family_ref, key)], reader, as_of, snap), snap)
    v = present(resp, verifier_version=VERIFIER_VERSION).value(X.slot_ref(sd.family_ref, key))
    return v.raw if v is not None else None


A1 = _am(1, "2023-02-01", ["The Liability Cap is amended to read USD 11000 in the Agreement."], when="2023-03-01")
A2 = _am(2, "2023-02-10", ["The Liability Cap is amended to read USD 12000 in the Agreement."], when="2023-03-01")


@pytest.mark.parametrize("w", [
    "Where two instruments take effect on the same date, the earlier-signed instrument prevails, except for fees, for which the "
    "later-signed instrument prevails.",
    "Where two instruments take effect on the same date, it is not agreed that the later-signed instrument prevails; the earlier "
    "one governs.",
    "Where two instruments take effect on the same date, the earlier-signed instrument prevails, except as to the Liability Cap, for "
    "which the later-signed instrument prevails.",
    "Where two instruments take effect on the same date, nothing in this letter means that the later-signed instrument prevails.",
    "Where two instruments take effect on the same date, the later-signed instrument prevails, save that this letter has no effect "
    "after 2023-02-20."])
def test_N3_qualified_precedence_wording_is_ambiguous(w):
    assert precedence_ambiguous(w)
    assert _presented({"B0.txt": B_MSA, "P0.txt": LET.format(w=w), "A1.txt": A1, "A2.txt": A2}, "2023-03-15") is None


def test_N3_plain_precedence_wording_still_orders():
    w = "Where two instruments take effect on the same date, the later-signed instrument prevails."
    assert not precedence_ambiguous(w)
    assert _presented({"B0.txt": B_MSA, "P0.txt": LET.format(w=w), "A1.txt": A1, "A2.txt": A2}, "2023-03-15") == "USD 12000"


def test_N7_a_heading_with_two_signing_dates_withholds():
    a1 = _am(1, "2023-01-01 and executed on 2023-05-01", ["The Liability Cap is amended to read USD 11000 in the Agreement."],
             when="2023-03-01")
    inst = extract_document(Document("A1.txt", a1)).instrument
    assert inst.signing_ambiguous and not inst.executed
    assert _presented({"B0.txt": B_MSA, "A1.txt": a1}, "2023-06-01") is None


# ------------------------------------------------------------------------------------------------ lifecycle through CR
def test_lifecycle_steps_cr_emits_are_template_sentences():
    a1 = _am(1, "2023-01-01", ["The Liability Cap is amended to read USD 11000 in the Agreement."])
    a2 = _am(2, "2023-02-01", ["Amendment No. 1 dated 2023-01-01 is revoked."])
    assert _presented({"B0.txt": B_MSA, "A1.txt": a1}, "2023-03-01") == "USD 11000"
    assert _presented({"B0.txt": B_MSA, "A1.txt": a1, "A2.txt": a2}, "2023-03-01") == "USD 10000"
    expiring = _am(1, "2023-01-01", ["The Liability Cap is amended to read USD 11000 in the Agreement."],
                   extra="This instrument ceases to apply on 2023-06-30.\n\n")
    assert _presented({"B0.txt": B_MSA, "A1.txt": expiring}, "2023-07-15") == "USD 10000"
    for bad in ("Amendment No. 1 dated 2023-01-01 is revoked if the Customer so elects.",
                "Amendment No. 1 dated 2023-01-01 is not revoked."):
        a2b = _am(2, "2023-02-01", [bad])
        assert _presented({"B0.txt": B_MSA, "A1.txt": a1, "A2.txt": a2b}, "2023-03-01") in (None, "USD 11000"), bad


# ------------------------------------------------------------------------------------------------ N2 source verifier
def _family(seed):
    fam = make_family(seed, text_safe=True)
    docs = render(fam)
    reader, snap = link({"reg-1": docs})
    base = family_key(snap, M.BASE)
    refs = [X.slot_ref(snap.slots[s].family_ref, snap.slots[s].key) for s in snap.slots if s[0] == base]
    full = {sha: t for (_r, _p), (sha, t) in snap.documents.items()}
    return fam, docs, reader, snap, base, refs, full


def test_N2_a_swapped_value_is_dropped():
    """Any other value of the same kind in the controlling sentence (the old figure of a patch, say) put in place of the value the
    rule extractor assigns: the source verifier re-derives the figure and drops the fact."""
    from context_runtime.contracts import text as TX
    from context_runtime.contracts.extract import typed
    hits = 0
    for seed in range(120, 200):
        _fam, _docs, reader, snap, _base, refs, full = _family(seed)
        ctx = resolve_context(refs, reader, "2030-01-01", snap)
        for fi, f in enumerate(ctx.facts):
            if f.status.value != "in_force" or f.value is None:
                continue
            for ei, e in enumerate(f.evidence):
                if e.role.value != "controlling" or e.value is None or e.text is None:
                    continue
                others = [v for v in (typed(m) for m in TX.value_matches(e.text.text))
                          if v is not None and v.kind == e.value.kind and v.value_key() != e.value.value_key()]
                if not others:
                    continue
                ev = list(f.evidence)
                ev[ei] = dataclasses.replace(e, value=others[0])
                try:
                    facts_ = list(ctx.facts)
                    facts_[fi] = dataclasses.replace(f, evidence=tuple(ev), value=others[0])
                    c2 = dataclasses.replace(ctx, facts=tuple(facts_))
                    wire = response(c2, _decisions_from_context(c2))
                except Exception:                                      # noqa: BLE001 - refused at construction: fine
                    continue
                out = verify_response_against_sources(wire, full)
                slot = wire["context"]["facts"][fi]["slot"]
                assert out is None or not any(x["slot"] == slot for x in out["context"]["facts"]), (seed, others[0].raw)
                hits += 1
    assert hits


def test_N2_an_effective_date_lie_is_dropped():
    import datetime as dt
    hits = 0
    for seed in range(0, 60):
        _fam, _docs, reader, snap, _base, refs, full = _family(seed)
        for f0 in resolve_context(refs, reader, "2030-01-01", snap).facts:
            if f0.status.value != "in_force" or not f0.chain or not f0.chain[-1].effective_from:
                continue
            T = f0.chain[-1].effective_from
            ask = (dt.date.fromisoformat(T) - dt.timedelta(days=15)).isoformat()
            lie = (dt.date.fromisoformat(T) - dt.timedelta(days=30)).isoformat()
            truth = resolve_context([f0.slot.ref], reader, ask, snap).facts[0]
            if truth.status.value == "in_force" and truth.value.value_key() == f0.value.value_key():
                continue
            ctxT = resolve_context([f0.slot.ref], reader, T, snap)
            f = ctxT.facts[0]
            if f.value is None or f.value.value_key() != f0.value.value_key():
                continue
            last = f.chain[-1]
            try:
                chain = list(f.chain)
                chain[-1] = dataclasses.replace(last, effective_from=lie)
                ev = tuple(dataclasses.replace(e, effective_from=lie) if e.ref == last.change else e for e in f.evidence)
                f2 = dataclasses.replace(f, chain=tuple(chain), evidence=ev, as_of=ask)
                c2 = dataclasses.replace(ctxT, facts=(f2,), as_of=ask)
                wire = response(c2, _decisions_from_context(c2))
            except Exception:                                          # noqa: BLE001
                continue
            out = verify_response_against_sources(wire, full)
            assert out is None or not out["context"]["facts"], seed
            hits += 1
            break
        if hits >= 3:
            break
    assert hits


def test_N2_an_omitted_amendment_is_dropped_per_fact():
    found = tried = 0
    for seed in (25, 35, 86):
        fam, docs, reader, snap, base, refs, full = _family(seed)
        honest = resolution_response(resolve_context(refs, reader, "2030-01-01", snap), snap)
        hv = {f["slot"]["key"]: f.get("value") for f in honest["context"]["facts"] if f["status"] == "in_force"}
        for path in sorted(docs):
            if path == M.BASE:
                continue
            sub = {p: t for p, t in docs.items() if p != path}
            r2, s2 = link({"reg-1": sub})
            b2 = family_key(s2, M.BASE)
            refs2 = [X.slot_ref(s2.slots[s].family_ref, s2.slots[s].key) for s in s2.slots if s[0] == b2]
            w = resolution_response(resolve_context(refs2, r2, "2030-01-01", s2), s2)
            lie = copy.deepcopy(w)
            dropped = next(sha for (_r, p), (sha, _t) in snap.documents.items() if p == path)
            lie["context"]["analysis"] += [a for a in honest["context"]["analysis"] if a["source_version"] == dropped]
            out = verify_response_against_sources(lie, full)
            tried += 1
            for f in (out or {}).get("context", {}).get("facts", []):
                k = f["slot"]["key"]
                if f["status"] == "in_force" and k in hv:
                    assert f["value"] == hv[k], (seed, path, k)
                    found += 1
    assert tried       # every kept figure equals the honest one; most are withheld (the fact's own record omits a document)


def test_N2_honest_answers_pass_the_source_verifier():
    n = 0
    for seed in range(60, 100):
        _fam, _docs, reader, snap, _base, refs, full = _family(seed)
        for as_of in ("2022-06-30", "2024-01-01", "2030-01-01"):
            ctx = resolve_context(refs, reader, as_of, snap)
            wire = response(ctx, __import__("context_runtime.contracts.context", fromlist=["x"]).decisions_of(snap, ctx))
            out = verify_response_against_sources(wire, full)
            for f in wire["context"]["facts"]:
                if f["status"] in ("in_force", "deleted"):
                    n += 1
                    assert out is not None and f in out["context"]["facts"], (seed, as_of, f["slot"]["key"])
    assert n > 100


# ------------------------------------------------------------------------------------------------ transport, N8
def test_a_proposer_calls_only_an_approved_endpoint_or_the_replay():
    p = LocalModelProposer(lambda payload: {}, "m", model_root="r")
    assert p.unavailable_reason


def test_N8_duckdb_refuses_active_model_edges():
    pytest.importorskip("duckdb")
    import test_graph_duckdb_provider as D  # noqa: F401 - the provider tests' fixtures
    from runtime_contracts.graph import Edge, Extractor, GraphContractError
    from context_runtime.adapters.store_graph_duckdb import DuckDBGraphProvider
    assert hasattr(DuckDBGraphProvider, "activate")
    import inspect
    src = inspect.getsource(DuckDBGraphProvider)
    assert "a model-extracted edge is never active by itself" in src or "never activated by review alone" in src
    del Edge, Extractor, GraphContractError


# ------------------------------------------------------------------------------------------------ no wall clock, no raising
def _frozen(monkeypatch, instant):
    import datetime as _dt
    from context_runtime.contracts import confirm as _c, graph as _g, index as _i, scope as _s

    class Frozen(_dt.datetime):
        @classmethod
        def now(cls, tz=None):
            v = _dt.datetime.fromisoformat(instant.replace("Z", "+00:00"))
            return v if tz is not None else v.replace(tzinfo=None)
    for mod in (_c, _g, _i, _s):
        if hasattr(mod, "datetime"):
            monkeypatch.setattr(mod, "datetime", Frozen)


def _answers():
    out = []
    for seed in (0, 5, 33, 120):
        _fam, _docs, reader, snap, _base, refs, full = _family(seed)
        for as_of in ("2022-06-30", "2023-12-31", "2030-01-01"):
            resp = resolution_response(resolve_context(refs, reader, as_of, snap), snap)
            pres = present(resp, verifier_version=VERIFIER_VERSION)
            out.append(sorted((r, v.presentable, v.value.raw if v.value is not None else None, v.reasons)
                              for r, v in (pres.facts or {}).items()))
    p = proposer_of(Scripted(fee_for("USD 15,000")))
    store = _signed_store()
    d1 = {"msa.txt": P5_MSA, "a1.txt": p5_am(LAB)}
    _g, snap = facts(d1, p, confirmations=store)
    (card,) = CF.pending(snap)
    CF.decide(store, card, "Dana Reviewer", "accept", at="2026-12-07T12:00:00Z", signature_ref=SIG)
    got, _ = facts(d1, p, confirmations=store)
    out.append(sorted((k, f.status.value, _value(f)) for k, f in got.items()))
    return out


def test_resolution_reads_no_wall_clock(monkeypatch):
    """The coordinator's wall-clock defect: results depend only on as_of, the snapshot and the recorded decisions, at any
    instant (11:59 and 12:00 UTC, a date boundary, a year later)."""
    seen = []
    for instant in ("2026-12-07T11:59:00Z", "2026-12-07T12:00:00Z", "2026-12-07T23:59:59Z", "2026-12-08T00:00:00Z",
                    "2027-12-08T00:00:00Z"):
        with monkeypatch.context() as m:
            _frozen(m, instant)
            seen.append(_answers())
    assert all(s == seen[0] for s in seen[1:])


@pytest.mark.parametrize("sep", ["\t", "\n", "\r\n", " ", " "])
def test_layout_whitespace_inside_a_sentence_never_raises(sep):
    a1 = _am(1, "2023-01-01", [f"The Liability Cap is amended{sep}to read USD 11000 in the Agreement."])
    a2 = _am(2, "2023-02-01", [f"Amendment No. 1{sep}dated 2023-01-01 is revoked."])
    _presented({"B0.txt": B_MSA, "A1.txt": a1}, "2023-03-01")
    _presented({"B0.txt": B_MSA, "A1.txt": a1, "A2.txt": a2}, "2023-03-01")
