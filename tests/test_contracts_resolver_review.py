"""The independent review of the contract resolver (#115), pinned: each finding of the review is fixed here, and the properties
it confirmed still hold. B1-B4 are the blocking findings; S1, S2, S4 and S5 apply the owner and coordinator decisions."""
from __future__ import annotations

import pytest
from graph_require import require

require("runtime_contracts.graph.resolved")

from contracts_resolver_util import fact, family_key, link, registration, scope_of  # noqa: E402
from runtime_contracts.graph import x_contracts as X  # noqa: E402

from context_runtime.contracts.context import ReaderScopeResolver, resolve_context  # noqa: E402

A, B = "Alder Systems Ltd", "Brook Logistics Inc"
MSA = (f"MASTER SERVICES AGREEMENT between {A} (\"Supplier\") and {B} (\"Customer\"), made on 2022-01-10.\n\n"
       "1.1 \"Cure Period\" means 30 days.\n\n"
       "3.1 MONTHLY FEE: Customer shall pay Supplier a Monthly Fee of USD 13,600 each month.\n\n"
       "3.2 PAYMENT PERIOD: Customer shall pay each undisputed invoice within 45 days of receipt.\n\n"
       "4.1 LIABILITY CAP: Each party's cumulative exposure is capped at USD 250,000.\n\n"
       "5.1 WARRANTY PERIOD: Supplier warrants the Services for 24 months after delivery.\n")
RECITAL = "WHEREAS the parties are bound by the Master Services Agreement made on 2022-01-10 and now agree as follows."


def amendment(title, dated, *body, when="the date of signature", recital=RECITAL):
    paras = [f"{title.upper()} between {A} and {B}, dated {dated}; the changes below apply from {when}.", recital]
    paras += [f"{n}. {s}" for n, s in enumerate(body, 1)]
    return "\n\n".join(paras)


def get(docs, key, as_of, regs=None, readable=None):
    reader, snap = link(regs or {"reg-1": docs}, readable)
    f = fact(snap, reader, family_key(snap, "msa.txt"), key, as_of)
    return f.status.value, (f.value.raw if f.value is not None else None)


def fact_of(docs, key, as_of, **kw):
    reader, snap = link({"reg-1": docs})
    sd = snap.slots[(family_key(snap, "msa.txt"), key)]
    return resolve_context([X.slot_ref(sd.family_ref, sd.key)], reader, as_of, snap, **kw).facts[0]


A1 = amendment("Amendment No. 1", "2022-06-01", "The Monthly Fee is amended to read USD 15,000 in the Agreement.")
A2_REVOKES_A1 = amendment("Amendment No. 2", "2022-09-01", "Amendment No. 1 dated 2022-06-01 is revoked.")
A3_REVOKES_A2 = amendment("Amendment No. 3", "2023-01-01", "Amendment No. 2 dated 2022-09-01 is revoked.")


# ------------------------------------------------------------------------------------------------ wrong in_force values
def test_B1_a_revocation_of_a_revocation_reinstates_and_chains_of_any_depth_resolve():
    two = {"msa.txt": MSA, "a1.txt": A1, "a2.txt": A2_REVOKES_A1}
    assert get(two, "monthly fee", "2022-10-01") == ("in_force", "USD 13,600")
    three = {**two, "a3.txt": A3_REVOKES_A2}
    assert get(three, "monthly fee", "2022-12-31") == ("in_force", "USD 13,600")
    assert get(three, "monthly fee", "2023-02-01") == ("in_force", "USD 15,000")          # Amendment No. 1 applies again
    a4 = amendment("Amendment No. 4", "2023-05-01", "Amendment No. 3 dated 2023-01-01 is revoked.")
    four = {**three, "a4.txt": a4}
    assert get(four, "monthly fee", "2023-06-01") == ("in_force", "USD 13,600")           # No. 2's revocation holds again
    a5 = amendment("Amendment No. 5", "2023-08-01", "Amendment No. 4 dated 2023-05-01 is revoked.")
    assert get({**four, "a5.txt": a5}, "monthly fee", "2023-09-01") == ("in_force", "USD 15,000")


RENUMBER = amendment("Amendment No. 1", "2022-06-01",
                     "A new Section 3 (Data Protection) is inserted and existing Sections 3 and above are renumbered accordingly.")


def test_B2_a_renumbering_no_rule_reads_makes_the_family_incomplete():
    a2 = amendment("Amendment No. 2", "2022-09-01", "Section 4.1 is revised so that the operative figure is USD 7,200.")
    docs = {"msa.txt": MSA, "a1.txt": RENUMBER, "a2.txt": a2}
    for key in ("liability cap", "monthly fee", "warranty period"):
        assert get(docs, key, "2022-10-01") == ("incomplete", None)
    moved = amendment("Amendment No. 1", "2022-06-01", "Clause 4.1 is renumbered as Clause 4.2.")
    assert get({"msa.txt": MSA, "a1.txt": moved}, "liability cap", "2022-10-01") == ("incomplete", None)


def test_B3_a_stated_old_value_withholds_the_slot_it_names_too():
    a2 = amendment("Amendment No. 2", "2022-09-01", "In Section 4.1, the figure USD 13,600 is replaced by USD 5,600.")
    assert get({"msa.txt": MSA, "a1.txt": RENUMBER, "a2.txt": a2}, "monthly fee", "2022-10-01") == ("incomplete", None)
    alone = {"msa.txt": MSA, "a2.txt": a2}
    assert get(alone, "liability cap", "2022-10-01") == ("unresolved", None)
    assert get(alone, "monthly fee", "2022-10-01") == ("unresolved", None)                  # USD 13,600 is the Monthly Fee's
    assert get(alone, "warranty period", "2022-10-01") == ("in_force", "24 months")


def test_S1_the_later_signed_change_wins_and_a_retroactive_answer_says_so():
    a2 = amendment("Amendment No. 2", "2023-03-01", "The Monthly Fee is amended to read USD 11,000 in the Agreement.",
                   when="2022-03-01, with retroactive effect")
    docs = {"msa.txt": MSA, "a1.txt": A1, "a2.txt": a2}
    assert get(docs, "monthly fee", "2023-06-01") == ("in_force", "USD 11,000")      # signed after Amendment No. 1: it supersedes
    early = fact_of(docs, "monthly fee", "2022-04-01")
    assert (early.status.value, early.value.raw) == ("in_force", "USD 11,000")
    assert any("set retroactively" in b.detail for b in early.basis)        # dates are not free text on the wire
    known = fact_of(docs, "monthly fee", "2022-04-01", known_on="2022-04-01")         # the documents as they stood then
    assert (known.status.value, known.value.raw) == ("in_force", "USD 13,600")
    assert not any("set retroactively" in b.detail for b in fact_of(docs, "monthly fee", "2023-06-01").basis)


def test_S2_a_title_only_amendment_counts_only_in_the_base_folder():
    inj = ("AMENDMENT NO. 7 dated 2023-05-01.\n\nThis amendment is made under the Master Services Agreement.\n\n"
           "1. The Monthly Fee is amended to read USD 2 in the Agreement.")
    # S2 still keeps the title-only amendment out of the family in another folder; the third #117 review's unknown-member rule
    # then withholds: a document of the reader scope that names the agreement could belong to it (never its USD 2)
    assert get(None, "monthly fee", "2023-06-01", regs={"reg-1": {"msa.txt": MSA}, "reg-2": {"x.txt": inj}})[1] is None
    assert get({"msa.txt": MSA, "x.txt": inj}, "monthly fee", "2023-06-01")[1] is None


def test_S4_a_change_to_a_value_of_another_kind_is_unresolved():
    a1 = amendment("Amendment No. 1", "2022-06-01", "Section 3.1 is revised so that the operative figure is 36 months.")
    assert get({"msa.txt": MSA, "a1.txt": a1}, "monthly fee", "2022-10-01") == ("unresolved", None)
    assert get({"msa.txt": MSA, "a1.txt": a1}, "monthly fee", "2022-05-01") == ("in_force", "USD 13,600")


def test_S5_losing_access_mid_session_drops_the_folder_from_the_next_answer():
    a = {"msa.txt": MSA}
    b = {"variation.txt": A1}
    access = {"scopes": (scope_of("reg-a"), scope_of("reg-b"))}
    regs = {"reg-a": registration("reg-a", a), "reg-b": registration("reg-b", b)}
    rs = ReaderScopeResolver(lambda: X.ReaderScope(access["scopes"]), lambda: list(regs.values()),
                             lambda: {r.scope.key(): r.snapshot_id for r in regs.values()})
    ctx = rs.context("What Monthly Fee applies?", "2023-01-01")
    assert [f.value.raw for f in ctx.facts] == ["USD 15,000"]
    access["scopes"] = (scope_of("reg-a"),)
    ctx = rs.context("What Monthly Fee applies?", "2023-01-01")
    assert [f.value.raw for f in ctx.facts] == ["USD 13,600"] and "reg-b" not in str(ctx.to_dict())


# ------------------------------------------------------------------------------------------------ holds
D1 = amendment("Amendment No. 1", "2022-06-01", "The Monthly Fee is amended to read USD 15,000 in the Agreement.", when="2022-07-01")
D2 = amendment("Amendment No. 2", "2022-06-20", "The Monthly Fee is amended to read USD 16,000 in the Agreement.", when="2022-07-01")


# Owner decision (A), 2026-12-07: two documents' changes on one day are ordered only by a verified precedence clause, never by
# signing date, even when a later patch makes them agree: withheld, never wrong.
@pytest.mark.parametrize("third,want", [
    ('Paragraph 1 of Amendment No. 2 is amended by replacing "USD 16,000" with "USD 15,000".', "withheld"),
    ("Paragraph 1 of Amendment No. 2 is withdrawn.", "withheld"),
    ('Paragraph 1 of Amendment No. 2 is amended by replacing "USD 16,000" with "USD 17,000".', ("conflicted", None)),
])
def test_holds_divergence_4_answers_only_when_order_no_longer_matters(third, want):
    a3 = amendment("Amendment No. 3", "2022-09-01", third)
    docs = {"msa.txt": MSA, "a1.txt": D1, "a2.txt": D2, "a3.txt": a3}
    assert get(docs, "monthly fee", "2022-08-01")[0] == "conflicted"
    got = get(docs, "monthly fee", "2022-10-01")
    if want == "withheld":
        assert got[1] is None and got[0] in ("unresolved", "conflicted")
    else:
        assert got == want


def test_holds_shapes():
    p1 = amendment("Amendment No. 1", "2022-06-01", "The Warranty Period is amended to read 12 months in the Agreement.")
    p2 = amendment("Amendment No. 2", "2023-02-01", 'Paragraph 1 of Amendment No. 1 is amended by replacing "12 months" with "36 months".')
    p3 = amendment("Amendment No. 3", "2022-12-01", 'Paragraph 1 of Amendment No. 2 is amended by replacing "36 months" with "48 months".')
    assert get({"msa.txt": MSA, "a1.txt": p1, "a2.txt": p2, "a3.txt": p3}, "warranty period", "2023-03-01")[0] == "unresolved"
    s1 = amendment("Amendment No. 1", "2022-06-01", "The Monthly Fee is amended to read USD 9,000 in the Agreement.",
                   "This Amendment ceases to apply on 2022-12-31.")
    assert get({"msa.txt": MSA, "a1.txt": s1}, "monthly fee", "2023-01-15") == ("in_force", "USD 13,600")
    k1 = amendment("Amendment No. 1", "2022-06-01", "The Monthly Fee is amended to read USD 15,000 in the Agreement.",
                   when="45 days after the date of the Consent Notice")
    k2 = amendment("Amendment No. 2", "2022-09-01", "The Monthly Fee is increased by 10%.")
    assert get({"msa.txt": MSA, "a1.txt": k1, "a2.txt": k2}, "monthly fee", "2022-10-01")[0] == "conditional"
    x1 = amendment("Amendment No. 1", "2022-06-01", "The Monthly Fee is amended to read USD 15,000 in the Agreement.")
    regs = {"reg-a": {"msa.txt": MSA}, "reg-b": {"a1.txt": x1}}
    assert get(None, "monthly fee", "2022-07-01", regs=regs) == ("in_force", "USD 15,000")
    assert get(None, "monthly fee", "2022-07-01", regs=regs, readable=["reg-a"]) == ("in_force", "USD 13,600")


MSA_LATE = MSA + "\n7.1 LATE FEE: A Late Fee of USD 100 applies to each late invoice.\n"
RESTATED = ("AMENDED AND RESTATED MASTER SERVICES AGREEMENT between Alder Systems Ltd and Brook Logistics Inc, dated 2023-03-01.\n\n"
            "This agreement amends, restates and supersedes the Master Services Agreement made on 2022-01-10.\n\n"
            "{fee}\n\n"
            "3.2 PAYMENT PERIOD: Customer shall pay each undisputed invoice within 30 days of receipt.\n")


@pytest.mark.parametrize("fee", ["Customer shall pay Supplier a Monthly Fee of USD 15,000 each month.", "Monthly Fee | USD 15,000 | per month"])
def test_B4_a_restatement_value_no_rule_reads_withholds_every_term_it_could_change(fee):
    # owner decision 2026-12-06: an unread sentence withholds the terms it could change (here: the money terms)
    docs = {"msa.txt": MSA_LATE, "r.txt": RESTATED.format(fee=fee)}
    for key in ("monthly fee", "late fee"):
        assert get(docs, key, "2023-06-01") == ("incomplete", None)
    assert get(docs, "payment period", "2023-06-01") == ("in_force", "30 days")


def test_B4_restate_and_supersede_ends_the_terms_the_restatement_omits():
    docs = {"msa.txt": MSA_LATE, "r.txt": RESTATED.format(fee="3.1 MONTHLY FEE: Customer shall pay a Monthly Fee of USD 15,000.")}
    assert get(docs, "monthly fee", "2023-06-01") == ("in_force", "USD 15,000")
    assert get(docs, "payment period", "2023-06-01") == ("in_force", "30 days")
    assert get(docs, "late fee", "2023-06-01") == ("not_stated", None)                    # never in force from the base again
    assert get(docs, "late fee", "2023-02-01") == ("in_force", "USD 100")                 # before the restatement
