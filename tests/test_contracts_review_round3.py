"""The third independent review of #114 (R3-B1, R3-B2, R3-S1..S3): ``test_holds_*`` pinned as written, each ``test_finding_*``
pinned with the safe behaviour asserted (``test_fixed_*``). R3-B2 follows the owner's decision: a plain value statement in an
amending instrument is never read as a change; it is recorded as an unread statement (partial coverage)."""
from __future__ import annotations

import pytest
from graph_require import require

require("runtime_contracts.graph.x_contracts")

from context_runtime.contracts import Document, build, extract_document  # noqa: E402
from context_runtime.contracts import extract as EX  # noqa: E402
from context_runtime.contracts import text as T  # noqa: E402

BASE = """MASTER SERVICES AGREEMENT between Alder Systems Ltd ("Supplier") and Brook Logistics Inc ("Customer"), made on January 15, 2022.

1. Definitions

1.1 "Cure Period" means 45 days.

3.1 MONTHLY FEE: Customer shall pay Supplier a Monthly Fee of USD 13,600 each month.

3.2 PAYMENT PERIOD: Customer shall pay each undisputed invoice within 45 days of receipt.

7.1 LATE FEE: A Late Fee of USD 100 applies to each late invoice.
"""
RESTATED = ("AMENDED AND RESTATED MASTER SERVICES AGREEMENT between Alder Systems Ltd and Brook Logistics Inc, dated March 1, 2022.\n\n"
            "This agreement amends, restates and supersedes the Master Services Agreement made on January 15, 2022.\n\n"
            "3.1 MONTHLY FEE: Customer shall pay Supplier a Monthly Fee of USD 10,000 each month.\n")


def am(body, title="AMENDMENT NO. 2", when="July 1, 2022"):
    return (f"{title} between Alder Systems Ltd and Brook Logistics Inc, dated {when}; the changes below apply from the date of signature.\n\n"
            "WHEREAS the parties are bound by the Master Services Agreement made on January 15, 2022 and now agree as follows.\n\n"
            f"{body}\n")


def sets(*docs, path="a2.txt"):
    g = build("reg-1", [Document(p, t) for p, t in docs])
    return [(c.change.op, c.target_key, c.change.value.value_key().get("amount") if c.change.value else None, len(c.change.conditions))
            for c in g.verified_changes() if c.path == path], g


# ------------------------------------------------------------------------------------------------ (a) is_value / shall_be
@pytest.mark.parametrize("body,amount", [
    ("1. Background. The Monthly Fee is USD 9,000.", "9000"),                                              # recital-style
    ("1. Recitals. The Monthly Fee is USD 9,000.", "9000"),
    ("1. The following figure relates to the Cedar Corp agreement. The Monthly Fee is USD 20,000.", "20000"),  # other contract
    ("1. The following applies only once the Board approves. The Monthly Fee is USD 15,000.", "15000"),     # condition
    ("1. The parties give an example. The Monthly Fee is USD 15,000.", "15000"),                           # example
])
def test_fixed_a_plain_value_statement_is_never_a_set_and_is_recorded(body, amount):
    got, g = sets(("msa.txt", BASE), ("a2.txt", am(body)))
    assert got == [] and not [a for a in g.verified_assertions() if a.path == "a2.txt"]


@pytest.mark.parametrize("body", ["1. The Monthly Fee is USD 15,000.", "1. The Monthly Fee shall be USD 15,000."])
def test_fixed_a_plain_statement_marks_coverage_partial(body):
    from runtime_contracts.graph import GraphScope, ScopeKind
    got, g = sets(("msa.txt", BASE), ("a2.txt", am(body)))
    assert got == [] and [u[2] for u in g.linked.unread_statements] == ["monthly fee"]
    _, _, cov = g.items(GraphScope("t1", ScopeKind.SESSION_DOCUMENT, registration_id="reg-1").ref, recorded_at="2026-12-06T00:00:00Z")
    sha = Document("a2.txt", am(body)).sha256
    assert {c.status.value for c in cov if c.source_version == sha} == {"partial"}


@pytest.mark.parametrize("body,want", [
    ("1. The Monthly Fee is amended to read USD 15,000.", ("set", "monthly fee", "15000", 0)),
    ("1. The Monthly Fee is increased to USD 15,000.", ("set", "monthly fee", "15000", 0)),
    ("1. Clause 3.1 is amended to read USD 15,000 in the Agreement.", ("set", "monthly fee", "15000", 0)),
    ("1. The Monthly Fee is amended to read USD 15,000 in the Master Services Agreement.", ("set", "monthly fee", "15000", 0)),
    ("1. The Late Fee is deleted.", ("delete", "late fee", None, 0)),
])
def test_fixed_explicit_change_wording_still_verifies(body, want):
    got, _ = sets(("msa.txt", BASE), ("a2.txt", am(body)))
    assert got == [want]


@pytest.mark.parametrize("body", [
    "1. The Monthly Fee is USD 20,000 in the Cedar Supply Agreement.",
    "1. The Monthly Fee is amended to read USD 20,000 in the Cedar Supply Agreement.",
    "1. The Monthly Fee is now USD 20,000 in the Cedar Supply Agreement.",
    "1. Clause 3.1 is amended to read USD 20,000 in the Cedar Supply Agreement.",
])
def test_fixed_a_figure_stated_in_another_named_agreement_is_never_a_change(body):
    got, _ = sets(("msa.txt", BASE), ("a2.txt", am(body)))
    assert got == []


def test_fixed_two_provisions_of_one_amendment_with_two_values_are_ambiguous():
    body = "1. The Monthly Fee is amended to read USD 15,000.\n2. The Monthly Fee is amended to read USD 16,000."
    got, g = sets(("msa.txt", BASE), ("a2.txt", am(body)))
    assert got == [] and sum(u.reason == "ambiguous" for u in g.linked.unresolved if u.path == "a2.txt") == 2
    got, _ = sets(("msa.txt", BASE), ("a2.txt", am("1. The Monthly Fee is USD 15,000.\n2. The Monthly Fee is USD 16,000.")))
    assert got == []


def test_fixed_side_letter_reporting_the_current_value_is_not_a_set():
    got, _ = sets(("msa.txt", BASE), ("a2.txt", am("1. The Monthly Fee is USD 13,600.", title="SIDE LETTER")))
    assert got == []


@pytest.mark.parametrize("body", [
    "1. Background: the Monthly Fee is USD 9,000.", "1. BACKGROUND: The Monthly Fee is USD 9,000.",
    "1. RECITALS: The Monthly Fee is USD 9,000.", "1. Under the Cedar Corp agreement, the Monthly Fee is USD 20,000.",
    '1. Definitions. "Monthly Fee" means USD 13,600 per month.', "1. Subject to the Board's approval:\n(a) the Monthly Fee is USD 15,000;",
    "1. Should the Board approve:\n(a) the Monthly Fee is USD 15,000;", "1. In case the Customer renews, the Monthly Fee is USD 15,000.",
    "1. The Monthly Fee remains USD 13,600.", "1. By way of example, the Monthly Fee shall be USD 15,000.",
    "The Monthly Fee is USD 15,000.", "1. Amendment No. 1 provided that the Monthly Fee is USD 15,000.",
    "1. The Monthly Fee, as amended, is USD 15,000.", "1. The Monthly Fee is USD 15,000 should the Customer renew.",
])
def test_holds_these_are_not_verified(body):
    got, _ = sets(("msa.txt", BASE), ("a2.txt", am(body)))
    assert got == []


def test_holds_a_notice_reporting_the_value_is_not_a_set():
    got, _ = sets(("msa.txt", BASE), ("a2.txt", am("1. The Monthly Fee is USD 15,000.", title="CONSENT NOTICE")))
    assert got == []


# ------------------------------------------------------------------------------------------------ (b) relative_to
A1 = am("1. The Monthly Fee is amended to read USD 20,000.", title="AMENDMENT NO. 1", when="June 1, 2022")


def test_fixed_relative_to_is_checked_against_the_value_in_force_before_it():
    # in force before Amendment 2: USD 20,000 (Amendment 1); 5% of it is 21,000, not 14,280
    got, g = sets(("msa.txt", BASE), ("a1.txt", A1), ("a2.txt", am("1. The Monthly Fee is increased by 5% to USD 14,280.")))
    assert got == [] and any(u.reason == "inconsistent_figures" for u in g.linked.unresolved)
    got, _ = sets(("msa.txt", BASE), ("a1.txt", A1), ("a2.txt", am("1. The Monthly Fee is increased by 5% to USD 21,000.")))
    assert got == [("set", "monthly fee", "21000", 0)]
    # base and restatement disagree (13,600 / 10,000): no single prior value is established
    got, _ = sets(("msa.txt", BASE), ("r.txt", RESTATED), ("a2.txt", am("1. The Monthly Fee is increased by 5% to USD 14,280.")))
    assert got == []


@pytest.mark.parametrize("body,ok", [
    ("1. The Monthly Fee is increased by 5% to USD 14,280.00.", True),
    ("1. The Monthly Fee is reduced by 5% to USD 12,920.", True),
    ("1. The Monthly Fee is increased by 5% to USD 14,280.5.", False),
    ("1. The Monthly Fee is increased by 5% to USD 105.", False),                   # 5% over the Late Fee, another slot
    ("1. The Monthly Fee is increased by 5% to EUR 14,280.", False),
])
def test_holds_relative_to_exact_arithmetic(body, ok):
    got, g = sets(("msa.txt", BASE), ("a2.txt", am(body)))
    assert bool(got) is ok
    if not ok:
        assert any(u.reason == "inconsistent_figures" for u in g.linked.unresolved)


def test_holds_relative_to_never_uses_another_family():
    other = BASE.replace("Brook Logistics Inc", "Cedar Corp").replace("13,600", "10,000").replace("January 15, 2022", "February 2, 2022")
    got, _ = sets(("msa.txt", BASE), ("other.txt", other), ("a2.txt", am("1. The Monthly Fee is increased by 5% to USD 10,500.")))
    assert got == []


# ------------------------------------------------------------------------------------------------ work budget
def test_holds_work_budget_is_far_from_benign_documents():
    head = "MASTER SERVICES AGREEMENT between Alder Systems Ltd and Brook Logistics Inc, made on January 15, 2022.\n\n"
    body = "".join(f"{i}.1 CLAUSE {i}: " + ". ".join(
        f"The Supplier shall perform the Services described in Schedule {i} in accordance with Good Industry Practice, and the "
        f"Customer shall pay each undisputed invoice within {k + 10} days of receipt" for k in range(6)) + ".\n\n" for i in range(1, 900))
    doc = (head + body)[:T.MAX_DOCUMENT_CHARS]
    old = EX.MAX_DOCUMENT_WORK
    try:
        EX.MAX_DOCUMENT_WORK = 25_000                                   # a tenth of the real budget
        f = extract_document(Document("big.txt", doc))
        assert not [p for p in f.partial_reasons if "work budget" in p]
    finally:
        EX.MAX_DOCUMENT_WORK = old
