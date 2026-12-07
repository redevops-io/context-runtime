"""The contract resolver and ``resolve_context`` (phase P2c): resolution shapes, the scoped rule for unresolved changes, membership
doubts, coverage, reader scopes, passages and line annotations, and the snapshot binding. The invariants I1-I18 are in
``test_contracts_resolver_invariants.py``."""
from __future__ import annotations

import json

import pytest
from graph_require import require

require("runtime_contracts.graph.resolved")

from contracts_resolver_util import fact, family_key, link, registration, scope_of, whole_passages  # noqa: E402
from runtime_contracts.graph import x_contracts as X  # noqa: E402
from runtime_contracts.graph.resolved import EvidenceRole, FactStatus, ResolvedContext  # noqa: E402

from context_runtime.contracts import LinkPolicy  # noqa: E402
from context_runtime.contracts.context import DIAGNOSTICS, PassageRef, resolve_context  # noqa: E402
from context_runtime.contracts.scope import RegistrationFacts, ScopeError, link_scope  # noqa: E402

A, B = "Alder Systems Ltd", "Brook Logistics Inc"
MSA = (f"MASTER SERVICES AGREEMENT between {A} (\"Supplier\") and {B} (\"Customer\"), made on 2022-01-10.\n\n"
       "1.1 \"Cure Period\" means 30 days.\n\n"
       "3.1 MONTHLY FEE: Customer shall pay Supplier a Monthly Fee of USD 13,600 each month.\n\n"
       "3.2 PAYMENT PERIOD: Customer shall pay each undisputed invoice within 45 days of receipt.\n\n"
       "5.1 WARRANTY PERIOD: Supplier warrants the Services for 24 months after delivery.\n")
RECITAL = "WHEREAS the parties are bound by the Master Services Agreement made on 2022-01-10 and now agree as follows."


def amendment(k: int, dated: str, *body: str, when: str = "the date of signature", parties=(A, B), recital: str = RECITAL) -> str:
    paras = [f"AMENDMENT NO. {k} between {parties[0]} and {parties[1]}, dated {dated}; the changes below apply from {when}.", recital]
    paras += [f"{n}. {s}" for n, s in enumerate(body, 1)]
    return "\n\n".join(paras)


def letter(dated: str, rule: str) -> str:
    return "\n\n".join([f"ORDER OF PRECEDENCE LETTER between {A} and {B}, dated {dated}.", RECITAL,
                        f"Where two instruments take effect on the same date, the {rule}-signed instrument prevails."])


def resolve(docs, key, as_of, **kw):
    reader, snap = link({"reg-1": docs}, **kw)
    return fact(snap, reader, family_key(snap, "msa.txt"), key, as_of)


@pytest.fixture(autouse=True)
def _no_refusals():
    DIAGNOSTICS.clear()
    yield
    assert not DIAGNOSTICS, dict(DIAGNOSTICS)


# ------------------------------------------------------------------------------------------------ shapes
def test_amendment_of_an_amendment_and_the_chain_it_shows():
    docs = {"msa.txt": MSA,
            "a1.txt": amendment(1, "2022-06-01", "The Warranty Period is amended to read 12 months in the Agreement."),
            "a2.txt": amendment(2, "2023-02-01", "Paragraph 1 of Amendment No. 1 is amended by replacing \"12 months\" with \"36 months\".")}
    f = resolve(docs, "warranty period", "2026-06-30")
    assert f.status is FactStatus.IN_FORCE and f.value.raw == "36 months"
    assert [s.op for s in f.chain] == ["set", "patch"]
    assert {b.kind.value for b in f.basis} >= {"later_effective", "patch"}
    sup = [e for e in f.evidence if e.role is EvidenceRole.SUPERSEDED]
    assert {e.value.raw for e in sup} == {"24 months", "12 months"}
    assert resolve(docs, "warranty period", "2022-12-31").value.raw == "12 months"      # before the patch: the amendment's figure
    assert resolve(docs, "warranty period", "2022-05-31").value.raw == "24 months"


def test_a_verified_precedence_letter_orders_same_day_changes_and_without_it_they_conflict():
    a1 = amendment(1, "2022-06-01", "The Monthly Fee is amended to read USD 15,000 in the Agreement.", when="2022-07-01")
    a2 = amendment(2, "2022-06-20", "The Monthly Fee is amended to read USD 5,600 in the Agreement.", when="2022-07-01")
    f = resolve({"msa.txt": MSA, "a1.txt": a1, "a2.txt": a2, "l.txt": letter("2022-02-01", "later")}, "monthly fee", "2023-01-01")
    assert f.status is FactStatus.IN_FORCE and f.value.raw == "USD 5,600"
    prec = [b for b in f.basis if b.kind.value == "precedence_clause"]
    assert prec and any(e.role is EvidenceRole.PRECEDENCE and e.ref == prec[0].ref for e in f.evidence)
    f = resolve({"msa.txt": MSA, "a1.txt": a1, "a2.txt": a2, "l.txt": letter("2022-02-01", "earlier")}, "monthly fee", "2023-01-01")
    assert f.status is FactStatus.IN_FORCE and f.value.raw == "USD 15,000"
    f = resolve({"msa.txt": MSA, "a1.txt": a1, "a2.txt": a2}, "monthly fee", "2023-01-01")
    assert f.status is FactStatus.CONFLICTED and f.value is None
    assert {a.value.raw for a in f.alternatives} == {"USD 15,000", "USD 5,600"}
    assert resolve({"msa.txt": MSA, "a1.txt": a1, "a2.txt": a2}, "monthly fee", "2022-06-30").value.raw == "USD 13,600"


def _restated(dated: str, fee: str) -> str:
    return "\n\n".join([f"AMENDED AND RESTATED MASTER SERVICES AGREEMENT between {A} and {B}, dated {dated}.",
                        "This Agreement amends, restates and supersedes the Master Services Agreement made on 2022-01-10.",
                        f"3.1 MONTHLY FEE: Customer shall pay Supplier a Monthly Fee of {fee} each month."])


def test_a_restatement_is_ordered_by_its_date_even_when_it_repeats_an_old_value():
    a1 = amendment(1, "2022-06-01", "The Monthly Fee is amended to read USD 15,000 in the Agreement.")
    later = resolve({"msa.txt": MSA, "a1.txt": a1, "r.txt": _restated("2023-01-05", "USD 13,600")}, "monthly fee", "2024-01-01")
    assert later.status is FactStatus.IN_FORCE and later.value.raw == "USD 13,600"
    assert any(e.kind.value == "restatement" and e.role is EvidenceRole.CONTROLLING for e in later.evidence)
    a3 = amendment(3, "2023-06-01", "The Monthly Fee is amended to read USD 16,000 in the Agreement.")
    earlier = resolve({"msa.txt": MSA, "a1.txt": a1, "r.txt": _restated("2023-01-05", "USD 13,600"), "a3.txt": a3},
                      "monthly fee", "2024-01-01")
    assert earlier.status is FactStatus.IN_FORCE and earlier.value.raw == "USD 16,000"
    restated = next(e for e in earlier.evidence if e.kind.value == "restatement")
    assert restated.status is FactStatus.SUPERSEDED


def test_relative_delete_reinstate_sunset_scheduled_and_setref():
    docs = {"msa.txt": MSA,
            "a1.txt": amendment(1, "2022-06-01", "The Monthly Fee shall be increased by 5% over the Monthly Fee in effect immediately "
                                                 "before this instrument takes effect."),
            "a2.txt": amendment(2, "2022-09-01", "The Payment Period shall be the same as the Cure Period."),
            "a3.txt": amendment(3, "2023-01-10", "The definition of \"Cure Period\" in the Agreement is amended to mean 15 days."),
            "a4.txt": amendment(4, "2023-04-01", "The Warranty Period is deleted in its entirety."),
            "a5.txt": amendment(5, "2023-08-01", "The Warranty Period is amended to read 6 months in the Agreement.") +
            "\n\nThis instrument ceases to apply on 2024-02-01.",
            "a6.txt": amendment(6, "2023-09-01", "The Monthly Fee is amended to read USD 20,000 in the Agreement.", when="2030-01-01")}
    fee = resolve(docs, "monthly fee", "2026-06-30")
    assert fee.status is FactStatus.IN_FORCE and fee.value.raw == "USD 14280" and fee.value.amount_minor == 1428000
    assert [s.op for s in fee.chain] == ["set", "relative"]
    sched = [e for e in fee.evidence if e.role is EvidenceRole.SCHEDULED]
    assert sched and sched[0].effective_from == "2030-01-01" and sched[0].status is FactStatus.NOT_STATED
    assert resolve(docs, "monthly fee", "2030-01-01").value.raw == "USD 20,000"
    pay = resolve(docs, "payment period", "2026-06-30")
    assert pay.status is FactStatus.IN_FORCE and pay.value.amount == "15"
    assert any(e.role is EvidenceRole.REFERENCE for e in pay.evidence)
    assert resolve(docs, "payment period", "2022-12-31").value.amount == "30"
    assert resolve(docs, "warranty period", "2023-05-01").status is FactStatus.DELETED
    assert resolve(docs, "warranty period", "2023-09-01").value.raw == "6 months"
    assert resolve(docs, "warranty period", "2024-03-01").status is FactStatus.DELETED     # the sunset: the deletion applies again


def test_an_undated_amendment_is_conditional():
    undated = "\n\n".join([f"AMENDMENT NO. 1 between {A} and {B}.", RECITAL,
                           "1. The Monthly Fee is amended to read USD 15,000 in the Agreement."])
    f = resolve({"msa.txt": MSA, "a1.txt": undated}, "monthly fee", "2026-06-30")
    assert f.status not in (FactStatus.IN_FORCE, FactStatus.DELETED)


# ------------------------------------------------------------------------------------------------ the scoped rule
def test_an_unresolved_change_with_known_candidates_withholds_those_slots_only():
    msa = MSA + "\n8.1 MONTHLY FEE: The Monthly Fee for the second site is USD 2,000 each month.\n"
    docs = {"msa.txt": msa, "a1.txt": amendment(1, "2022-06-01", "The Monthly Fee is amended to read USD 15,000 in the Agreement.")}
    reader, snap = link({"reg-1": docs})
    fk = family_key(snap, "msa.txt")
    for k in [sid[1] for sid in snap.slots if sid[0] == fk and sid[1].startswith("monthly fee")]:
        assert fact(snap, reader, fk, k, "2023-01-01").status is FactStatus.UNRESOLVED
    assert fact(snap, reader, fk, "warranty period", "2023-01-01").status is FactStatus.IN_FORCE
    assert fact(snap, reader, fk, "monthly fee §3.1", "2022-05-31").status is FactStatus.IN_FORCE   # before it could apply


def test_an_unresolved_change_of_unknown_target_withholds_every_slot_of_its_value_kind():
    docs = {"msa.txt": MSA, "a1.txt": amendment(1, "2022-06-01", "The recurring service charge is amended to read USD 9,900 in the Agreement.")}
    f = resolve(docs, "monthly fee", "2023-01-01")
    assert f.status is FactStatus.UNRESOLVED and "ambiguous_target" in {u.value for u in f.uncertainty}
    assert f.gaps                                    # free text on the wire states no figure: "a1.txt" is shown as "..."
    assert resolve(docs, "warranty period", "2023-01-01").status is FactStatus.IN_FORCE      # a duration slot cannot become money
    assert resolve(docs, "monthly fee", "2022-05-31").status is FactStatus.IN_FORCE


@pytest.mark.parametrize("sentence", [
    "The recurring service charge shall be increased by 10% over the recurring service charge in effect immediately before this "
    "instrument takes effect.",
    "The service-credit provision is deleted in its entirety.",
])
def test_an_unresolved_change_of_unknown_target_without_a_new_value_withholds_every_slot(sentence):
    docs = {"msa.txt": MSA, "a1.txt": amendment(1, "2022-06-01", sentence)}
    reader, snap = link({"reg-1": docs})
    fk = family_key(snap, "msa.txt")
    for sid in [s for s in snap.slots if s[0] == fk]:
        assert fact(snap, reader, fk, sid[1], "2023-01-01").status in (FactStatus.UNRESOLVED, FactStatus.INCOMPLETE), sid


def test_an_amendment_naming_the_base_without_a_date_withholds_the_slot_it_names_and_another_date_has_no_effect():
    no_date = amendment(1, "2022-06-01", "The Monthly Fee is amended to read USD 15,000 in the Agreement.",
                        recital="This Amendment is supplemental to the Master Services Agreement.")
    f = resolve({"msa.txt": MSA, "a1.txt": no_date}, "monthly fee", "2023-01-01")
    assert f.status in (FactStatus.UNRESOLVED, FactStatus.INCOMPLETE)
    # third #117 review: a document of the scope that could belong to the agreement (it names it) and is not a member keeps
    # every slot withheld (unknown membership), not only the slot it names
    assert resolve({"msa.txt": MSA, "a1.txt": no_date}, "warranty period", "2023-01-01").status in (
        FactStatus.UNRESOLVED, FactStatus.INCOMPLETE)
    other = amendment(1, "2022-06-01", "The Monthly Fee is amended to read USD 15,000 in the Agreement.",
                      recital="WHEREAS the parties are bound by the Master Services Agreement made on 2019-03-03 and now agree as follows.")
    # third #117 review: the same parties and the base's title, another date: it could belong, so the slot is withheld (never
    # its USD 15,000); only a document of other parties that names none of the family's terms or its base is left out
    assert resolve({"msa.txt": MSA, "a1.txt": other}, "monthly fee", "2023-01-01").value is None
    strangers = amendment(1, "2022-06-01", "The Monthly Fee is amended to read USD 15,000 in the Agreement.",
                          parties=("Quill Ltd", "Rowan Inc"),
                          recital="This Amendment is supplemental to the Master Services Agreement.")
    assert resolve({"msa.txt": MSA, "a1.txt": strangers}, "monthly fee", "2023-01-01").value is None   # it names the term


def test_membership_by_a_measurement_only_policy_rule_never_sets_a_value():
    by_parties = amendment(1, "2022-06-01", "The Monthly Fee is amended to read USD 15,000 in the Agreement.",
                           recital=f"This Amendment is supplemental to the Master Services Agreement between {A} and {B}.")
    f = resolve({"msa.txt": MSA, "a1.txt": by_parties}, "monthly fee", "2023-01-01", policy=LinkPolicy(parties=True))
    assert f.status is FactStatus.UNRESOLVED and f.value is None


# ------------------------------------------------------------------------------------------------ coverage
def test_an_unindexed_or_emptied_registration_makes_every_fact_incomplete():
    docs = {"msa.txt": MSA}
    reader = X.ReaderScope((scope_of("reg-1"), scope_of("reg-2")))
    regs = [registration("reg-1", docs), RegistrationFacts.unavailable(scope_of("reg-2"), "rcv1:" + "1" * 64, "re-index failed")]
    snap = link_scope(reader, regs)
    f = fact(snap, reader, family_key(snap, "msa.txt"), "monthly fee", "2023-01-01")
    assert f.status is FactStatus.INCOMPLETE and not f.completeness.complete
    assert any(c.status.value == "unknown" and c.source_id == "reg-2" for c in f.completeness.coverage)
    ctx = resolve_context("What Monthly Fee applies?", reader, "2023-01-01", snap, whole_passages(snap, ["reg-1"]))
    assert ctx.withheld_lines() and all(a.status is FactStatus.INCOMPLETE for a in ctx.line_annotations if a.slot == f.slot.ref)


# ------------------------------------------------------------------------------------------------ reader scopes (D-A9)
def test_a_cross_folder_amendment_counts_only_for_a_reader_of_both_folders():
    a = {"msa.txt": MSA}
    b = {"variation.txt": amendment(1, "2022-06-01", "The Monthly Fee is amended to read USD 15,000 in the Agreement.")}
    reader, snap = link({"reg-a": a, "reg-b": b})
    f = fact(snap, reader, family_key(snap, "msa.txt"), "monthly fee", "2023-01-01")
    assert f.status is FactStatus.IN_FORCE and f.value.raw == "USD 15,000"
    assert {s.subject for s in f.chain[0].spans} == {"reg-a", "reg-b"}
    reader, snap = link({"reg-a": a, "reg-b": b}, readable=["reg-a"])
    f = fact(snap, reader, family_key(snap, "msa.txt"), "monthly fee", "2023-01-01")
    assert f.value.raw == "USD 13,600" and "reg-b" not in json.dumps(f.to_dict())


# ------------------------------------------------------------------------------------------------ resolve_context
def test_resolve_context_touches_the_named_and_quoted_slots_and_annotates_their_lines():
    docs = {"msa.txt": MSA,
            "a1.txt": amendment(1, "2022-06-01", "The Monthly Fee is amended to read USD 15,000 in the Agreement.")}
    reader, snap = link({"reg-1": docs})
    ctx = resolve_context("What Monthly Fee applies today?", reader, "2023-01-01", snap)
    assert [f.slot.key for f in ctx.facts] == ["monthly fee"]
    text = docs["msa.txt"]
    i = text.index("3.1 MONTHLY")
    ctx = resolve_context("", reader, "2023-01-01", snap, [PassageRef("p1", "reg-1", "msa.txt", i, text.index("\n", i))])
    assert [f.slot.key for f in ctx.facts] == ["monthly fee"]
    (ann,) = ctx.line_annotations
    assert ann.status is FactStatus.SUPERSEDED and ann.line_id == f"msa.txt:{text.count(chr(10), 0, i) + 1}"
    again = ResolvedContext.from_dict(json.loads(json.dumps(ctx.to_dict())))
    assert again.id == ctx.id


def test_resolve_context_refuses_what_lies_outside_its_reader_scope():
    reader, snap = link({"reg-1": {"msa.txt": MSA}, "reg-2": {"x.txt": "A note."}}, readable=["reg-1"])
    with pytest.raises(ScopeError):
        resolve_context("", reader, "2023-01-01", snap, [PassageRef("p", "reg-2", "x.txt", 0, 4)])
    with pytest.raises(ScopeError):
        resolve_context("", reader, "2023-01-01", snap, [PassageRef("p", "reg-1", "missing.txt", 0, 4)])
    other = X.ReaderScope((scope_of("reg-9"),))
    with pytest.raises(ScopeError):
        resolve_context("", other, "2023-01-01", snap)
    with pytest.raises(ScopeError):
        link_scope(other, [registration("reg-1", {"msa.txt": MSA})])


# ------------------------------------------------------------------------------------------------ the indexer as a source
def test_the_indexer_offers_its_facts_only_while_the_provider_holds_its_last_commit(tmp_path):
    from runtime_contracts.graph import GraphScope, InMemoryGraphProvider, ScopeKind
    from runtime_contracts.graph.sqlite_provider import SqliteGraphProvider

    from context_runtime.contracts import ContractIndexer, Document
    a1 = amendment(1, "2022-06-01", "The Monthly Fee is amended to read USD 15,000 in the Agreement.")
    docs = [Document("msa.txt", MSA), Document("a1.txt", a1)]
    for provider in (InMemoryGraphProvider(vocabulary=X.contracts_vocabulary()),
                     SqliteGraphProvider(tmp_path / "sqlite", vocabulary=X.contracts_vocabulary())):
        scope = GraphScope("t1", ScopeKind.SESSION_DOCUMENT, registration_id="reg-1")
        reader = X.ReaderScope((scope.ref,))
        ix = ContractIndexer("reg-1")
        assert not ix.registration(provider, scope).available                 # nothing indexed yet
        report = ix.index(provider, scope, docs)
        reg = ix.registration(provider, scope)
        assert reg.available and reg.snapshot_id == report.snapshot_id
        snap = link_scope(reader, [reg])
        assert fact(snap, reader, family_key(snap, "msa.txt"), "monthly fee", "2023-01-01").value.raw == "USD 15,000"
        provider.drop(scope)                                                  # emptied (a crash between drop and commit)
        reg = ix.registration(provider, scope)
        assert not reg.available
        snap = link_scope(reader, [reg])
        assert not snap.families and snap.unavailable_registrations == ["reg-1"]
        ix.index(provider, scope, docs)
        assert ix.registration(provider, scope).available
        ix.revoke(provider, scope)
        assert not ix.registration(provider, scope).available
