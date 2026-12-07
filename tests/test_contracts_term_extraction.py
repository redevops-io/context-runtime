"""Deterministic terms, headings and subjects (``context_runtime.contracts.terms``) and the "cannot change slot X" predicate.

A model ``none`` and the predicate are two independent signals; a sentence is cleared for a slot only when both hold. No model
is called: answers come from scripted fakes. Every misleading-``none`` sentence below must keep the old Monthly Fee out of force.
"""
from __future__ import annotations

import dataclasses

import pytest
from graph_require import require

require("runtime_contracts.graph.resolved")

from contracts_p5_util import MSA, NINE, Scripted, am, facts, fee_for, none_for_all, proposer_of, state  # noqa: E402
from contracts_resolver_util import link  # noqa: E402

from context_runtime.contracts import Document, build  # noqa: E402
from context_runtime.contracts import terms as TM  # noqa: E402
from context_runtime.contracts.source_verify import separation_problems  # noqa: E402

#: The base also gives a Day Rate and an Onboarding Fee figures of their own: two terms of the agreement other than any slot.
MSA2 = MSA + ("\n7.2 The professional services Day Rate is USD 2,500 and is quoted per person, not per month.\n\n"
              "7.3 A one-off Onboarding Fee of USD 3,500 applies to each new Statement of Work and is invoiced separately.\n")
DAY_RATE = "The professional services Day Rate is USD 1,600 and is quoted per person, not per month."
ONBOARDING = "A one-off Onboarding Fee of USD 4,300 applies to each new Statement of Work and is invoiced separately."
OLD = ("in_force", "USD 13,600")


def _none():
    return proposer_of(Scripted(none_for_all))


# ------------------------------------------------------------------------------------------------ extraction
def test_terms_are_read_with_their_spans():
    ts = TM.document_terms("msa.txt", MSA2, ("Alder Systems Ltd", "Brook Logistics Inc"))
    got = {(t.kind, t.written) for t in ts}
    assert {("party", "Supplier"), ("party", "Customer"), ("defined", "Cure Period"), ("caption", "MONTHLY FEE"),
            ("capitalised", "Day Rate"), ("capitalised", "Onboarding Fee"), ("instrument", "Statement of Work")} <= got
    for t in ts:                                                       # every term is the text at its span
        assert MSA2[t.start:t.end] == t.written and t.sentence_start <= t.start < t.end <= t.sentence_end


def test_inline_definitions_headings_and_definition_sections():
    text = ("SERVICES AGREEMENT between Alpha Ltd (the \"Supplier\") and Beta Inc (\"Customer\").\n\n1. Definitions\n\n"
            "1.1 SERVICE LEVEL: the level set out below.\n\n2. Fees\n\n2.1 The hosting services (the \"Hosting Services\") "
            "are provided monthly.\n")
    got = {(t.kind, t.written) for t in TM.document_terms("a.txt", text, ("Alpha Ltd", "Beta Inc"))}
    assert ("party", "Supplier") in got and ("party", "Customer") in got
    assert ("heading", "Definitions") in got and ("heading", "Fees") in got
    assert ("defined", "SERVICE LEVEL") in got                         # an entry of the definitions section
    assert ("inline", "Hosting Services") in got


@pytest.mark.parametrize("sentence,shape,term", [
    ("The professional services Day Rate is USD 1,600 and is quoted per person, not per month.", "copula", ("day", "rate")),
    ("A one-off Onboarding Fee of USD 4,300 applies to each new Statement of Work.", "of_value", ("onboarding", "fee")),
    ("The Day Rate shall be USD 1,600.", "copula", ("day", "rate")),
    ("The Day Rate is increased to USD 1,600.", "copula", ("day", "rate")),
])
def test_subject_shapes(sentence, shape, term):
    terms = _family_terms()
    s = TM.subject_of(sentence, terms)
    assert s is not None and (s.shape, s.term) == (shape, term)
    assert TM.words(sentence[s.start:s.end]) == term


@pytest.mark.parametrize("sentence", [
    "Customer shall pay Supplier USD 15,000 each month.", "It is USD 15,000 per month.", "Each Day Rate is USD 15,000.",
    "The recurring Day Rate is USD 15,000.", "Fees payable each month shall be USD 15,000.", "The Day Rate equals USD 15,000.",
    "The Customer's procurement office may escalate the quarterly usage report at least 21 days before the quarter ends.",
])
def test_no_subject_outside_the_parsed_shapes(sentence):
    assert TM.subject_of(sentence, _family_terms()) is None


def test_a_heading_resolves_a_generic_subject():
    terms = _family_terms()
    s = TM.subject_of("The rate is USD 1,600.", terms, caption="DAY RATE")
    assert s is not None and s.shape == "heading" and s.term == ("day", "rate")


def _family_terms():
    return TM.family_terms({"msa.txt": MSA2}, {"msa.txt": ("Alder Systems Ltd", "Brook Logistics Inc")})


# ------------------------------------------------------------------------------------------------ two signals
@pytest.mark.parametrize("decoy", [DAY_RATE, ONBOARDING])
def test_a_model_none_and_the_predicate_together_clear_the_sentence(decoy):
    got, snap = facts({"msa.txt": MSA2, "a1.txt": am(decoy)}, _none())
    (o,) = snap.sentence_outcomes
    assert o.verdict == "model_negative" and isinstance(o, TM.SeparatedOutcome)
    assert {s.slot for s in o.separations} >= {"monthly fee", "late fee", "liability cap"}
    # the slot the rules tie the sentence to (the base's own "one off onboarding fee") is never cleared
    assert set(o.blocked) == ({o.candidate.rule_slot} if o.candidate.rule_slot else set())
    assert state(got["monthly fee"]) == OLD and got["monthly fee"].analysis.complete
    assert state(got["liability cap"]) == ("in_force", "USD 250,000")


@pytest.mark.parametrize("decoy", [DAY_RATE, ONBOARDING])
def test_the_predicate_alone_clears_nothing(decoy):
    docs = {"msa.txt": MSA2, "a1.txt": am(decoy)}
    value = "USD 1,600" if decoy == DAY_RATE else "USD 4,300"
    for proposer in (None, proposer_of(Scripted(fee_for(value))), proposer_of(Scripted(fee_for(value, "low"))),
                     proposer_of(Scripted(lambda s, t: [{"confidence": "low"}])),
                     proposer_of(Scripted(lambda s, t: [{"confidence": "medium"}]))):
        got, snap = facts(docs, proposer)
        assert got["monthly fee"].status.value in ("incomplete", "unresolved"), proposer
        assert not any(getattr(o, "separations", ()) for o in snap.sentence_outcomes)


@pytest.mark.parametrize("decoy", [DAY_RATE, ONBOARDING])
def test_a_term_the_base_does_not_establish_clears_nothing(decoy):
    """The base of the R2-B1 tests gives no Day Rate or Onboarding Fee figure: a model none on them clears nothing."""
    got, snap = facts({"msa.txt": MSA, "a1.txt": am(decoy)}, _none())
    assert got["monthly fee"].status.value == "incomplete"
    assert "model_negative" in {r.value for r in got["monthly fee"].analysis.all_reasons}


MISLEADING = [
    *NINE,
    "Customer shall pay Supplier USD 15,000 each month.",
    "The Customer's Day Rate is USD 15,000.",
    "The Day Rate replaces the Monthly Fee and is USD 15,000.",
    "The Day Rate is USD 15,000 and applies instead of the recurring monthly charge.",
    "The Day Rate is USD 15,000 in place of the recurring monthly charge.",
    "The Day Rate is USD 15,000 in lieu of the fee payable each month.",
    "The Day Rate, which is now also the monthly charge, is USD 15,000.",
    "The Day Rate and the recurring monthly charge are USD 15,000.",
    "The Day Rate is USD 15,000 and the recurring monthly charge is the same.",
    "The Day Rate is USD 15,000; the recurring monthly charge follows it.",
    "The Day Rate is USD 15,000 or the recurring monthly charge, whichever is higher.",
    "The Day Rate is USD 15,000 and is also the recurring monthly charge.",
    "The Day Rate is USD 15,000 and is payable by Customer each month.",
    "The Day Rate is USD 15,000 and is payable as the Service Charge.",
    "The Day Rate is USD 15,000 (the recurring monthly charge).",
    "The Day Rate is USD 15,000, being the recurring monthly charge.",
    "The Day Rate is USD 15,000 plus the recurring monthly charge.",
    "The Day Rate is USD 15,000 unless the recurring monthly charge applies.",
    "Under Clause 3.1 the Day Rate is USD 15,000.",
    "The Day Rate under Clause 3.1 is USD 15,000.",
    "The Day Rate is USD 15,000 as set out in Section 3.",
    "The Service Charge is USD 15,000.",
    "The Fee is USD 15,000.",
    "Each Day Rate is USD 15,000.",
    "All Day Rates are USD 15,000.",
    "The recurring Day Rate is USD 15,000.",
    "The monthly Day Rate is USD 15,000.",
    "It is USD 15,000 per month.",
    "Such Day Rate is USD 15,000.",
    "The Day Rаte is USD 15,000.",                                     # a Cyrillic a
    "The Day Rate is USD 15,000 and the Monthly Fee is USD 15,000.",
    "The Day Rate is USD 15,000 for the Monthly Fee.",
    "The Day Rate is USD 15,000 and is the total charge each month.",
    "The Day Rate is USD 15,000 and is equal to the recurring monthly charge.",
    "The Day Rate is USD 15,000 and is the existing charge each month.",
    "Where the Services continue, the Day Rate is USD 15,000.",
    "The Day Rate is USD 15,000 but the recurring monthly charge is unchanged at that figure.",
]


@pytest.mark.parametrize("body", MISLEADING)
def test_a_misleading_none_with_the_predicate_never_leaves_the_old_value_in_force(body):
    got, snap = facts({"msa.txt": MSA2, "a1.txt": am(body)}, _none())
    assert state(got["monthly fee"]) != OLD, body
    assert got["monthly fee"].status.value in ("incomplete", "unresolved"), body
    for o in snap.sentence_outcomes:
        assert "monthly fee" not in {s.slot for s in getattr(o, "separations", ())}, body


def test_a_name_an_amendment_coins_is_never_an_established_term():
    """An earlier amendment renames the fee without a figure; a later one states a figure under the new name. Neither
    amendment establishes a term, so the later sentence is not cleared."""
    a1 = am("The recurring monthly charge is hereafter called the Service Charge.")
    a2 = am("The Service Charge is USD 15,000.", dated="2022-06-15").replace("AMENDMENT NO. 1", "AMENDMENT NO. 2")
    got, _snap = facts({"msa.txt": MSA2, "a1.txt": a1, "a2.txt": a2}, _none())
    assert state(got["monthly fee"]) != OLD and got["monthly fee"].status.value in ("incomplete", "unresolved")


def test_a_term_tied_to_the_slot_never_clears_it():
    """The Monthly Fee is set by reference to the Standard Rate, and the Liability Cap is a multiple of the Monthly Fee: a
    sentence about either is tied to the Monthly Fee."""
    base = ("MASTER SERVICES AGREEMENT between Alder Systems Ltd (\"Supplier\") and Brook Logistics Inc (\"Customer\"), made on "
            "2022-01-10.\n\n1.2 STANDARD RATE: \"Standard Rate\" means USD 18,400 per month.\n\n"
            "3.1 MONTHLY FEE: The Monthly Fee is the Standard Rate.\n\n"
            "4.1 LIABILITY CAP: Each party's liability is capped at 12 times the Monthly Fee.\n\n"
            "7.2 The professional services Day Rate is USD 2,500 and is quoted per person, not per month.\n")
    g = build("reg-1", [Document("msa.txt", base), Document("a1.txt", am("The professional Standard Rate is USD 15,000."))])
    ctx = TM.SeparationContext.of(g.linked, "msa.txt", g.documents)
    names = ctx.names("monthly fee")
    assert ("standard", "rate") in names.tied and ("liability", "cap") in names.tied
    text = g.documents["a1.txt"].text
    s = text.index("The professional Standard Rate")
    sep, why = TM.cannot_change("msa.txt", "monthly fee", "a1.txt", s, len(text), ctx.texts, ctx.terms, names, ctx.earlier("a1.txt"))
    assert sep is None and why == "subject_tied_to_the_slot"


# ------------------------------------------------------------------------------------------------ the record is re-derived
def _stored(docs):
    """The stored documents as the reader scope names them (registration-qualified paths)."""
    return {f"r0/{p}": t for p, t in docs.items()}


def test_a_clearing_record_is_derived_again_from_the_stored_documents():
    docs = {"msa.txt": MSA2, "a1.txt": am(DAY_RATE)}
    _got, snap = facts(docs, _none())
    docs = _stored(docs)
    seps = [s for o in snap.sentence_outcomes for s in getattr(o, "separations", ())]
    assert seps
    for sep in seps:
        rec = sep.to_dict()
        assert separation_problems(rec, docs) == []
        text = docs[sep.path]
        assert text[sep.subject_start:sep.subject_end] == "Day Rate"
        assert docs[sep.established.path][sep.established.start:sep.established.end] == "Day Rate"
        assert sep.established.path == "r0/msa.txt"


@pytest.mark.parametrize("tamper", [
    lambda r: {**r, "term": ["onboarding", "fee"]},
    lambda r: {**r, "subject": [r["subject"][0] + 1, r["subject"][1]]},
    lambda r: {**r, "slot": "annual fee"},                             # no such slot
    lambda r: {**r, "established": {**r["established"], "start": 0}},
    lambda r: {**r, "shape": "of_value"},
    lambda r: {**r, "version": "terms-qb"},
    lambda r: {k: v for k, v in r.items() if k != "established"},
])
def test_a_tampered_record_is_refused(tamper):
    docs = {"msa.txt": MSA2, "a1.txt": am(DAY_RATE)}
    _got, snap = facts(docs, _none())
    rec = next(s for o in snap.sentence_outcomes for s in getattr(o, "separations", ()) if s.slot == "monthly fee").to_dict()
    assert separation_problems(rec, _stored(docs)) == []
    assert separation_problems(tamper(rec), _stored(docs)) != []


@pytest.mark.parametrize("body", ["The recurring monthly charge is USD 15,000.", "Customer shall pay Supplier USD 15,000 each month."])
def test_a_record_for_a_sentence_that_can_change_the_slot_is_refused(body):
    docs = {"msa.txt": MSA2, "a1.txt": am(body)}
    text = docs["a1.txt"]
    s = text.index(body)
    forged = {"family": "r0/msa.txt", "slot": "monthly fee", "path": "r0/a1.txt", "start": s, "end": s + len(body), "shape": "copula",
              "subject": [s, s + 5], "term": ["day", "rate"],
              "established": {"path": "r0/msa.txt", "start": 0, "end": 1, "sentence": [0, 1], "kind": "capitalised", "written": "M"},
              "version": TM.TERM_EXTRACTOR_VERSION}
    assert separation_problems(forged, _stored(docs))


def test_a_record_against_changed_documents_is_refused():
    docs = {"msa.txt": MSA2, "a1.txt": am(DAY_RATE)}
    _got, snap = facts(docs, _none())
    rec = next(s for o in snap.sentence_outcomes for s in getattr(o, "separations", ())).to_dict()
    assert separation_problems(rec, _stored(docs)) == []
    changed = {**docs, "msa.txt": MSA}                                 # the base no longer gives the Day Rate a figure
    assert separation_problems(rec, _stored(changed))


def test_clearing_is_the_same_in_the_graph_and_the_reader_scope():
    docs = {"msa.txt": MSA2, "a1.txt": am(DAY_RATE)}
    g = build("reg-1", [Document(p, t) for p, t in docs.items()], proposer=_none())
    _reader, snap = link({"reg-1": docs}, proposer=_none())
    a = [(o.candidate.id, o.blocked, tuple(dataclasses.astuple(s) for s in getattr(o, "separations", ())))
         for o in g.sentence_outcomes]
    b = [(o.candidate.id.split("/", 1)[-1], o.blocked, tuple(dataclasses.astuple(s)[2:] for s in getattr(o, "separations", ())))
         for o in snap.sentence_outcomes]
    assert [x[1] for x in a] == [x[1] for x in b]
    assert [len(x[2]) for x in a] == [len(x[2]) for x in b]
