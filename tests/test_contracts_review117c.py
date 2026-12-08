"""The third independent review of #117 (HIGH-1 unread references, HIGH-2 unknown members, LOW-1) and the independent corpus's
A07 case: every reproduction is a permanent test with an explicit assertion. A presented figure the documents do not give is a
failure; withholding is allowed."""
from __future__ import annotations

import pathlib

import pytest
from graph_require import require

require("runtime_contracts.graph.resolved")

from contracts_resolver_util import family_key, link  # noqa: E402
from runtime_contracts.graph import x_contracts as X  # noqa: E402
from runtime_contracts.graph.validate_resolved import present  # noqa: E402
from test_contracts_review117b import B_MSA, P, _am, _presented  # noqa: E402

from context_runtime.contracts import VERIFIER_VERSION  # noqa: E402
from context_runtime.contracts.context import resolution_response, resolve_context  # noqa: E402

A1 = _am(1, "2023-01-01", ["The Liability Cap is amended to read USD 11000 in the Agreement."])
N = "Amendment No. 1 dated 2023-01-01"
LIFE = [f"{N} is {w}." for w in ["annulled", "terminated by mutual agreement", "set aside", "nullified", "of no force",
        "of no further force or effect", "abrogated", "discontinued", "invalidated", "repealed", "suspended", "withdrawn",
        "cancelled", "canceled", "rescinded", "superseded", "terminated", "hereby revoked", "revoked in full", "null and void",
        "void", "deleted in its entirety", "reversed", "no longer in effect", "replaced in its entirety by this Amendment",
        "disregarded", "of no effect", "lapsed", "ended", "invalid"]] + [
        f"{N} shall cease to apply.", f"{N} ceases to have effect.", f"{N} no longer applies.", f"{N} shall be disregarded.",
        f"The parties revoke {N}.", f"The parties hereby terminate {N}.", f"The parties agree that {N} has no effect.",
        f"{N} shall be treated as if it had never been signed.", "Amendment No. 1 is revoked.", "The First Amendment is revoked.",
        "The amendment dated 2023-01-01 is revoked.", f"Paragraph 1 of {N} is deleted.", f"Paragraph 1 of {N} is revoked.",
        f"Paragraph 1 of {N} shall not apply.", f"{N} is revoked with effect from 2023-02-15."]
VALUE = ["The Liability Cap reverts to the amount stated in the Agreement.", "Clause 4.1 of the Agreement as originally drafted is restored.",
         "The Liability Cap is increased by USD 500.", "The Liability Cap is doubled.", "The Liability Cap is reduced to USD 9000.",
         "The Liability Cap no longer applies.", "Clause 4.1 of the Agreement is deleted.",
         "The Liability Cap shall be USD 9000 for the remainder of the term.", "The Liability Cap is USD 9000.",
         "Each party's cumulative exposure is capped at USD 9000.", "Clause 4.1 is replaced with: USD 9000.",
         "The figure in clause 4.1 is changed to USD 9000.", "The Liability Cap is amended to read USD 9000.",
         "The Liability Cap shall be reduced by half.", "The Liability Cap is waived.", "The Liability Cap is suspended until further notice.",
         "Notwithstanding the Agreement, no party's exposure shall exceed USD 9000.", "The cap on liability is USD 9000.",
         "The Liability Cap set by Amendment No. 1 is withdrawn."]


@pytest.mark.parametrize("line", LIFE + VALUE)
def test_HIGH1_a_later_sentence_about_the_change_is_never_ignored(line):
    """A2 says something about A1 or the cap: USD 11000 (A1's figure, as if A2 said nothing) is never presented."""
    got = _presented({"B0.txt": B_MSA, "A1.txt": A1, "A2.txt": _am(2, "2023-02-01", [line])}, "2023-03-01")
    assert got != "USD 11000", (line, got)


EXTRA = ["This Amendment expires on 2023-02-15.", "This Amendment shall terminate on 2023-02-15.",
         "This Amendment is valid until 2023-02-15.", "This Amendment remains in force until 2023-02-15 only.",
         "The change in paragraph 1 applies until 2023-02-15.", "This Amendment ceases to apply on 2023-02-15.",
         "This Amendment lapses on 2023-02-15.",
         "This Amendment is effective only upon written approval by the Customer's board, which has not been given.",
         "Paragraph 1 is subject to a condition precedent that has not been satisfied.", "This Amendment is a draft and is not binding.",
         "This Amendment shall have no effect unless countersigned.", "This Amendment applies to Statement of Work 7 only.",
         "This Amendment was terminated on 2023-02-15."]
BODY = ["The Liability Cap is amended to read USD 11000 in the Agreement until 2023-02-15.",
        "The Liability Cap is amended to read USD 11000 in the Agreement for the period ending 2023-02-15.",
        "The Liability Cap is amended to read USD 11000 in the Agreement, subject to Board approval.",
        "If the Customer renews, the Liability Cap is amended to read USD 11000 in the Agreement.",
        "The Liability Cap is amended to read USD 11000 in the Agreement for Statement of Work 7 only.",
        "The Liability Cap is temporarily amended to read USD 11000 in the Agreement for January 2023."]


@pytest.mark.parametrize("extra", EXTRA)
def test_HIGH1_an_instruments_own_end_condition_or_scope_is_never_ignored(extra):
    got = _presented({"B0.txt": B_MSA, "A1.txt": _am(1, "2023-01-01", [A1.split("1. ")[1].split("\n")[0], extra])}, "2023-03-01")
    assert got != "USD 11000", (extra, got)


@pytest.mark.parametrize("body", BODY)
def test_HIGH1_a_qualified_change_is_never_read_as_unqualified(body):
    got = _presented({"B0.txt": B_MSA, "A1.txt": _am(1, "2023-01-01", [body])}, "2023-03-01")
    assert got != "USD 11000", (body, got)


LINES3 = ["Clause 4.1 of the Agreement is suspended.", "Clause 4.1 of the Agreement shall not apply.",
          "The Liability Cap shall be read as USD 9000.", "The Liability Cap shall instead be USD 9000.",
          "The Liability Cap is lifted to USD 12000.", "The Liability Cap is cut to USD 9000.", "The Liability Cap is lowered to USD 9000.",
          "The Liability Cap is now nine thousand US dollars.", "The Liability Cap is fixed at USD 9000.",
          "The Liability Cap is adjusted to USD 9000.", "Clause 4.1 of the Agreement is repealed.", "Clause 4.1 of the Agreement is annulled.",
          "Clause 4.1 of the Agreement is cancelled.", "Clause 4.1 of the Agreement is disapplied.",
          "The parties agree a Liability Cap of USD 9000.", "The parties agree that the Liability Cap will be USD 9000.",
          "The Liability Cap doubles.", "The Liability Cap is halved.", "Clause 4.1 of the Agreement is of no further effect."]


@pytest.mark.parametrize("line", LINES3)
def test_HIGH1_the_base_figure_is_never_presented_past_a_change_of_it(line):
    got = _presented({"B0.txt": B_MSA, "A1.txt": _am(1, "2023-01-01", [line])}, "2023-03-01")
    assert got != "USD 10000", (line, got)


CH = "1. The Liability Cap is amended to read USD 11000 in the Agreement."


def _doc(head, recital=None, body=CH, tail="Except as expressly modified by this instrument, all terms remain in full force."):
    return "\n\n".join([head] + ([recital] if recital else []) + [body, tail]) + "\n"


DISGUISED = {
    "recital: 'the MSA'": _doc(f"AMENDMENT NO. 1 between {P}, dated 2023-03-01; the changes below apply from the date of signature.",
                               "WHEREAS the parties are bound by the MSA made on 2022-01-10 and now agree as follows."),
    "recital: no date": _doc(f"AMENDMENT NO. 1 between {P}, dated 2023-03-01; the changes below apply from the date of signature.",
                             "WHEREAS the parties are bound by the Master Services Agreement and now agree as follows."),
    "recital: wrong date": _doc(f"AMENDMENT NO. 1 between {P}, dated 2023-03-01; the changes below apply from the date of signature.",
                                "WHEREAS the parties are bound by the Master Services Agreement made on 2022-01-11 and now agree as follows."),
    "no recital": _doc(f"AMENDMENT NO. 1 between {P}, dated 2023-03-01; the changes below apply from the date of signature."),
    "title-only heading": _doc("AMENDMENT NO. 1 TO THE MASTER SERVICES AGREEMENT, dated 2023-03-01."),
    "lowercase heading": _doc(f"Amendment no. 1 between {P}, dated 2023-03-01; the changes below apply from the date of signature.",
                              "WHEREAS the parties are bound by the Master Services Agreement made on 2022-01-10 and now agree as follows."),
    "letter form": _doc(f"LETTER AGREEMENT between {P}, dated 2023-03-01.",
                        "Further to the Master Services Agreement made on 2022-01-10, the parties agree as follows."),
    "side letter": _doc("SIDE LETTER between Juniper Health Inc and Gilt Harbour Ltd, dated 2023-03-01.",
                        "WHEREAS the parties are bound by the Master Services Agreement made on 2022-01-10 and now agree as follows."),
    "synonym body": _doc(f"AMENDMENT NO. 1 between {P}, dated 2023-03-01; the changes below apply from the date of signature.",
                         "WHEREAS the parties are bound by the Master Services Agreement made on 2022-01-10 and now agree as follows.",
                         body="1. Each party's cumulative exposure is now capped at USD 11000."),
}


@pytest.mark.parametrize("name", sorted(DISGUISED))
def test_HIGH2_a_disguised_member_never_leaves_the_base_figure(name):
    """The cap changed to USD 11000 from 2023-03-01 by a document the linker may not tie to the agreement: USD 10000 is never
    presented at 2023-04-01."""
    got = _presented({"B0.txt": B_MSA, "A1.txt": DISGUISED[name]}, "2023-04-01")
    assert got in (None, "USD 11000"), (name, got)


def test_HIGH2_a_document_about_another_agreement_does_not_withhold():
    other = ("MASTER SERVICES AGREEMENT between Orchard Lane Ltd and Pebble Systems plc, made on 2021-05-05.\n\n"
             "1.1 \"Response Window\" means 4 hours.\n")
    assert _presented({"B0.txt": B_MSA, "Z9.txt": other}, "2023-03-01") == "USD 10000"


def test_A07_an_addendum_that_names_no_base_still_withholds():
    """The independent corpus's A07 (documents copied, gold not included): the Pricing Addendum names the same parties and the
    base's Article 1 but not the base itself. Its conditional step-down is not read, so the storage charge is withheld."""
    root = pathlib.Path(__file__).parent / "fixtures" / "independent_a07"
    docs = {p.name: p.read_text(encoding="utf-8") for p in sorted(root.glob("*.txt"))}
    reader, snap = link({"reg-1": docs})
    fam = family_key(snap, "Warehousing_Agreement.txt")
    refs = [X.slot_ref(snap.slots[s].family_ref, snap.slots[s].key) for s in snap.slots if s[0] == fam]
    resp = resolution_response(resolve_context(refs, reader, "2025-05-01", snap), snap)
    got = {r.split("#slot:")[-1]: v.value.raw if v.presentable else None
           for r, v in present(resp, verifier_version=VERIFIER_VERSION).facts.items()}
    assert got.get("storage") is None, got


TENTH_E2E = ["DRAFT. Amendment No. 1 dated 2023-01-01 is revoked.", "NOT. Amendment No. 1 dated 2023-01-01 is revoked.",
             "Amendment No. 1 (as defined in the event of non payment) dated 2023-01-01 is revoked.",
             "Amendment No. 1 (as defined in no way and not at all) dated 2023-01-01 is revoked.",
             "Amendment No. 1 dated 2023-01-01 is repealed.", "Amendment No. 1 dated 2023-01-01 is suspended."]


@pytest.mark.parametrize("line", TENTH_E2E)
def test_tenth_review_end_to_end_lines_never_present_the_revoked_figure(line):
    got = _presented({"B0.txt": B_MSA, "A1.txt": A1, "A2.txt": _am(2, "2023-02-01", [line])}, "2023-03-01")
    assert got != "USD 11000", (line, got)


def test_tenth_review_honest_revocation_still_presents():
    assert _presented({"B0.txt": B_MSA, "A1.txt": A1, "A2.txt": _am(2, "2023-02-01", ["Amendment No. 1 dated 2023-01-01 is revoked."])},
                      "2023-03-01") == "USD 10000"


def test_tenth_review_a_kind_word_alone_never_names_one_amendment():
    a1 = A1.replace("AMENDMENT NO. 1 between", "AMENDMENT TO THE MASTER SERVICES AGREEMENT between")
    a3 = _am(3, "2023-01-20", ["The Liability Cap is amended to read USD 12000 in the Agreement."])
    a2 = _am(2, "2023-02-01", ["The Amendment is revoked."])
    for docs in ({"B0.txt": B_MSA, "A1.txt": a1, "A2.txt": a2}, {"B0.txt": B_MSA, "A1.txt": a1, "A3.txt": a3, "A2.txt": a2}):
        assert _presented(docs, "2023-03-01") is None, sorted(docs)


def test_undated_revocation_date_is_bound_by_the_source_verifier():
    """An undated revocation whose instrument defers its effect ("the changes below apply from 2024-06-01"): the contract cannot
    read the heading, so the date is bound by the source verifier. Honest: USD 11000 until then, USD 10000 after. A lie that
    applies the revocation at once is dropped."""
    import copy
    import dataclasses
    from runtime_contracts.graph.validate_resolved import response
    from context_runtime.contracts import verify_response_against_sources
    from context_runtime.contracts.context import _decisions_from_context
    a2 = _am(2, "2023-02-01", ["Amendment No. 1 dated 2023-01-01 is revoked."], when="2024-06-01")
    docs = {"B0.txt": B_MSA, "A1.txt": A1, "A2.txt": a2}
    assert _presented(docs, "2023-06-01") == "USD 11000"
    assert _presented(docs, "2024-07-01") == "USD 10000"
    reader, snap = link({"reg-1": docs})
    fam = family_key(snap, "B0.txt")
    sd = snap.slots[(fam, "liability cap")]
    honest_late = resolve_context([X.slot_ref(sd.family_ref, "liability cap")], reader, "2024-07-01", snap)
    f = honest_late.facts[0]
    revoke = next(st for st in f.chain if st.op == "revoke")
    lie_date = "2023-02-01"
    chain = tuple(dataclasses.replace(st, effective_from=lie_date) if st.change == revoke.change else st for st in f.chain)
    ev = tuple(dataclasses.replace(e, effective_from=lie_date) if e.ref == revoke.change else e for e in f.evidence)
    try:
        f2 = dataclasses.replace(f, chain=chain, evidence=ev, as_of="2023-06-01")
        c2 = dataclasses.replace(honest_late, facts=(f2,), as_of="2023-06-01")
        wire = response(c2, _decisions_from_context(c2))
    except Exception:                                                  # noqa: BLE001 - refused at construction: withheld
        return
    full = {sha: t for (_r, _p), (sha, t) in snap.documents.items()}
    out = verify_response_against_sources(copy.deepcopy(wire), full)
    assert out is None or not out["context"]["facts"]


def test_LOW1_a_fact_the_documents_cannot_re_derive_is_withheld(monkeypatch):
    """LOW-1: only a relationship a person confirmed is exempt from re-derivation. When the stored documents cannot be
    re-derived (here: the rederivation yields nothing), an honest, rule-read fact is withheld, never presented unchecked."""
    import copy
    from context_runtime.contracts import source_verify, verify_response_against_sources
    docs = {"B0.txt": B_MSA, "A1.txt": A1}
    reader, snap = link({"reg-1": docs})
    fam = family_key(snap, "B0.txt")
    sd = snap.slots[(fam, "liability cap")]
    wire = resolution_response(resolve_context([X.slot_ref(sd.family_ref, "liability cap")], reader, "2023-06-01", snap), snap)
    full = {sha: t for (_r, _p), (sha, t) in snap.documents.items()}
    honest = verify_response_against_sources(copy.deepcopy(wire), full)
    assert honest is not None and [f["status"] for f in honest["context"]["facts"]] == ["in_force"]
    monkeypatch.setattr(source_verify, "rederive", lambda response, documents, locations=None: {})
    out = verify_response_against_sources(copy.deepcopy(wire), full)
    assert out is None or all(f["status"] not in ("in_force", "deleted") for f in out["context"]["facts"])
