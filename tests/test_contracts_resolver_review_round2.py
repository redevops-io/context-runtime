"""Round 2 of the independent review of the contract resolver (#115), pinned. R2-B2 (a clause insertion worded "is added") and
the plural subject are fixed; R2-B1 (an amendment that words the term differently, with no change wording) is the disclosed limit
of owner decision 2026-12-06 ("disclose now, P5 must close"): its cases assert that an in-force answer carries the disclosed
limit, not that the value is right."""
from __future__ import annotations

import pytest
from graph_require import require

require("runtime_contracts.graph.resolved")

from contracts_resolver_util import family_key, link  # noqa: E402
from runtime_contracts.graph import x_contracts as X  # noqa: E402

from context_runtime.contracts.context import UNRECOGNISED_WORDING, resolve_context  # noqa: E402

PA, PB = "Alder Systems Ltd", "Brook Logistics Inc"
MSA = (f"MASTER SERVICES AGREEMENT between {PA} (\"Supplier\") and {PB} (\"Customer\"), made on 2022-01-10.\n\n"
       "1.1 \"Cure Period\" means 30 days.\n\n"
       "3.1 MONTHLY FEE: Customer shall pay Supplier a Monthly Fee of USD 13,600 each month.\n\n"
       "3.2 PAYMENT PERIOD: Customer shall pay each undisputed invoice within 45 days of receipt.\n\n"
       "4.1 LIABILITY CAP: Each party's cumulative exposure is capped at USD 250,000.\n\n"
       "5.1 WARRANTY PERIOD: Supplier warrants the Services for 24 months after delivery.\n\n"
       "7.1 LATE FEE: A Late Fee of USD 100 applies to each late invoice.\n")
RECITAL = "WHEREAS the parties are bound by the Master Services Agreement made on 2022-01-10 and now agree as follows."


def am(n, dated, *body, when="the date of signature", recital=RECITAL):
    paras = [f"AMENDMENT NO. {n} between {PA} and {PB}, dated {dated}; the changes below apply from {when}.", recital]
    paras += [f"{k}. {s}" for k, s in enumerate(body, 1)]
    return "\n\n".join(paras)


def fact_of(docs, key, as_of, known_on=None):
    reader, snap = link({"reg-1": docs})
    fam = family_key(snap, "msa.txt")
    sd = snap.slots[(fam, key)]
    return resolve_context([X.slot_ref(sd.family_ref, sd.key)], reader, as_of, snap, known_on=known_on).facts[0]


def get(docs, key, as_of, known_on=None):
    f = fact_of(docs, key, as_of, known_on)
    return f.status.value, (f.value.raw if f.value is not None else None)


# ------------------------------------------------------------------------------------------------ S3 narrowing lets changes slip
PARAPHRASES = [
    "The recurring monthly charge is USD 15,000.",
    "Fees payable each month shall be USD 15,000.",
    "The monthly service charge payable by the Customer is USD 15,000.",
    "Customer shall pay Supplier USD 15,000 each month.",
    "The Customer will pay USD 15,000 per month for the Services.",
    "The Monthly Fees are USD 15,000.",
    "The Fee is USD 15,000 per month.",
    "From the date of this Amendment the Customer pays USD 15,000 a month.",
    '"Service Charge" means the monthly amount of USD 15,000.',
]


@pytest.mark.parametrize("body", PARAPHRASES)
def test_R2_B1_disclosed_limit_an_in_force_answer_says_a_differently_worded_amendment_may_not_be_recognised(body):
    f = fact_of({"msa.txt": MSA, "a1.txt": am(1, "2022-06-01", body)}, "monthly fee", "2022-07-01")
    if f.status.value in ("in_force", "deleted"):
        assert UNRECOGNISED_WORDING in f.gaps
        assert UNRECOGNISED_WORDING in f.basis[0].detail


def test_R2_B1_a_plural_subject_names_the_slot():
    assert get({"msa.txt": MSA, "a1.txt": am(1, "2022-06-01", "The Monthly Fees are USD 15,000.")}, "monthly fee", "2022-07-01") == \
        ("incomplete", None)


def test_R2_B1_the_marker_is_absent_when_the_base_stands_alone():
    f = fact_of({"msa.txt": MSA}, "monthly fee", "2022-07-01")
    assert f.status.value == "in_force" and UNRECOGNISED_WORDING not in f.gaps


@pytest.mark.parametrize("body", [
    "Monthly Fee | USD 15,000", "Monthly charges: USD 15,000.", "The amount payable monthly under Clause 3.1 is USD 15,000.",
    "The fee referred to in Clause 3.1 is USD 15,000.", "The monthly fee for all Services is USD 15,000.",
    "The Service Charge (being the Monthly Fee) is USD 15,000.",
])
def test_holds_these_paraphrases_make_the_family_incomplete(body):
    assert get({"msa.txt": MSA, "a1.txt": am(1, "2022-06-01", body)}, "monthly fee", "2022-07-01")[0] == "incomplete"


# ------------------------------------------------------------------------------------------------ B2 variants
@pytest.mark.parametrize("ren", ["A new Section 3 headed Data Protection is added to the Agreement.",
                                 "The following new Section 3 is added: Data Protection obligations apply.",
                                 "A new Clause 3.4 is hereby added.", "Section 3 is inserted after Section 2."])
def test_R2_B2_an_insertion_worded_as_added_makes_the_family_incomplete(ren):
    docs = {"msa.txt": MSA, "a1.txt": am(1, "2022-06-01", ren),
            "a2.txt": am(2, "2022-09-01", "Section 4.1 is revised so that the operative figure is USD 7,200.")}
    for key in ("liability cap", "monthly fee"):
        assert get(docs, key, "2022-10-01") == ("incomplete", None)


@pytest.mark.parametrize("ren", ["Section 3 becomes Section 4 and Section 4 becomes Section 5.",
                                 "Sections 3 and 4 are renumbered as Sections 4 and 5.", "Clause 3.1 is moved to Clause 4.1."])
def test_holds_other_renumbering_wordings_make_the_family_incomplete(ren):
    docs = {"msa.txt": MSA, "a1.txt": am(1, "2022-06-01", ren),
            "a2.txt": am(2, "2022-09-01", "Section 4.1 is revised so that the operative figure is USD 7,200.")}
    assert get(docs, "liability cap", "2022-10-01")[0] == "incomplete"


# ------------------------------------------------------------------------------------------------ B1, B4, S1 variants that hold
A1 = am(1, "2022-06-01", "The Monthly Fee is amended to read USD 15,000 in the Agreement.")
A2 = am(2, "2022-09-01", "Amendment No. 1 dated 2022-06-01 is revoked.")
A3 = am(3, "2023-01-01", "Amendment No. 2 dated 2022-09-01 is revoked.")
A4 = am(4, "2023-04-01", "Amendment No. 3 dated 2023-01-01 is revoked.")


def test_holds_revocation_chains():
    assert get({"msa.txt": MSA, "a1.txt": A1, "a2.txt": A2, "a3.txt": A3}, "monthly fee", "2023-02-01") == ("in_force", "USD 15,000")
    assert get({"msa.txt": MSA, "a1.txt": A1, "a2.txt": A2, "a3.txt": A3, "a4.txt": A4}, "monthly fee", "2023-05-01") == \
        ("in_force", "USD 13,600")
    a3x = am(3, "2023-01-01", "Amendment No. 1 dated 2022-06-01 is revoked.")
    assert get({"msa.txt": MSA, "a1.txt": A1, "a2.txt": A2, "a3.txt": a3x, "a4.txt": A4}, "monthly fee", "2023-05-01") == \
        ("in_force", "USD 13,600")


R = ("AMENDED AND RESTATED MASTER SERVICES AGREEMENT between Alder Systems Ltd and Brook Logistics Inc, dated 2023-03-01.\n\n"
     "This agreement amends, restates and supersedes the Master Services Agreement made on 2022-01-10.\n\n"
     "3.1 MONTHLY FEE: Customer shall pay Supplier a Monthly Fee of USD 18,000 each month.\n")


def test_holds_restatement_revoked_and_amended():
    rv = am(5, "2023-06-01", "Amended and Restated Master Services Agreement dated 2023-03-01 is revoked.")
    assert get({"msa.txt": MSA, "r.txt": R}, "late fee", "2023-04-01")[0] == "not_stated"
    assert get({"msa.txt": MSA, "r.txt": R, "a5.txt": rv}, "monthly fee", "2023-07-01") == ("in_force", "USD 13,600")
    assert get({"msa.txt": MSA, "r.txt": R, "a5.txt": rv}, "late fee", "2023-07-01") == ("in_force", "USD 100")
    ra = am(6, "2023-08-01", "The Monthly Fee is amended to read USD 19,000 in the Agreement.",
            recital="WHEREAS the parties are bound by the Amended and Restated Master Services Agreement dated 2023-03-01 and now agree as follows.")
    assert get({"msa.txt": MSA, "r.txt": R, "a6.txt": ra}, "monthly fee", "2023-09-01") == ("in_force", "USD 19,000")


def test_holds_retroactive_owner_rule_known_on_and_later_revocation():
    r2 = am(2, "2023-03-01", "The Monthly Fee is amended to read USD 11,000 in the Agreement.", when="2022-03-01, with retroactive effect")
    docs = {"msa.txt": MSA, "a1.txt": A1, "a2.txt": r2}
    assert get(docs, "monthly fee", "2023-06-01") == ("in_force", "USD 11,000")
    assert get(docs, "monthly fee", "2022-07-01") == ("in_force", "USD 11,000")
    assert get(docs, "monthly fee", "2022-07-01", known_on="2022-12-31") == ("in_force", "USD 15,000")
    r3 = am(3, "2023-09-01", "Amendment No. 2 dated 2023-03-01 is revoked.")
    assert get({**docs, "a3.txt": r3}, "monthly fee", "2023-10-01") == ("in_force", "USD 15,000")
