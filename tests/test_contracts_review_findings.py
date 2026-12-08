"""The independent review of #114 (findings B1-B4, S1-S6, N2-N3): each reproduction, pinned with the safe behaviour asserted.

The cases are the reviewer's own inputs. A finding test failing here means the flagged behaviour is back.
"""
from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import pytest
from graph_require import require

require("runtime_contracts.graph.x_contracts")

from runtime_contracts.graph import (Extractor, ExtractorKind, GraphScope, InMemoryGraphProvider, ItemStatus,  # noqa: E402
                                     ScopeKind)
from runtime_contracts.graph import x_contracts as X  # noqa: E402
from runtime_contracts.graph.sqlite_provider import SqliteGraphProvider  # noqa: E402

from context_runtime.contracts import (ContractIndexer, Document, LinkPolicy, ProposedRelation, build,  # noqa: E402
                                       extract_document)
from context_runtime.contracts import extract as EX  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
AT = "2026-12-06T00:00:00Z"
SCOPE = GraphScope("t1", ScopeKind.SESSION_DOCUMENT, registration_id="reg-1")

BASE = """MASTER SERVICES AGREEMENT between Alder Systems Ltd ("Supplier") and Brook Logistics Inc ("Customer"), made on January 15, 2022.

1. Definitions

1.1 "Cure Period" means 45 days.

3.1 MONTHLY FEE: Customer shall pay Supplier a Monthly Fee of USD 13,600 each month.

3.2 PAYMENT PERIOD: Customer shall pay each undisputed invoice within 45 days of receipt.

7.1 LATE FEE: A Late Fee of USD 100 applies to each late invoice.
"""


def amendment(title, when, body, parties="between Alder Systems Ltd and Brook Logistics Inc, "):
    return (f"{title.upper()} {parties}dated {when}; the changes below apply from the date of signature.\n\n"
            "WHEREAS the parties are bound by the Master Services Agreement made on January 15, 2022 and now agree as follows.\n\n"
            f"1. {body}\n")


def g_of(*docs, policy=None, proposer=None):
    return build("reg-1", [Document(p, t) for p, t in docs], policy=policy, proposer=proposer)


def verified_changes(g, path):
    return [c for c in g.verified_changes() if c.path == path]


def verified_assertions(g, path):
    return [(a.key, a.value.value_key()["amount"]) for a in g.verified_assertions() if a.path == path]


# ------------------------------------------------------------------------------------------------ B1
@pytest.mark.parametrize("body", [
    "Previously, the Monthly Fee of USD 9,000 applied.",
    "The Customer notes that under its contract with Cedar Corp the Monthly Fee is USD 20,000.",
    'For comparison only, clause 3.1 of the Cedar Agreement reads: "The Monthly Fee is USD 20,000."',
])
def test_b1_history_and_other_contracts_in_an_amendment_state_no_value(body):
    g = g_of(("msa.txt", BASE), ("a1.txt", amendment("Amendment No. 2", "July 1, 2022", body)))
    assert verified_assertions(g, "a1.txt") == [] and verified_changes(g, "a1.txt") == []


def test_b1_a_label_line_restating_history_states_no_value():
    g = g_of(("msa.txt", BASE), ("a1.txt", amendment("Amendment No. 2", "July 1, 2022",
                                                     "Background.\n\nMonthly Fee: USD 9,000 under the original order form, for reference only.")))
    assert verified_assertions(g, "a1.txt") == []


@pytest.mark.parametrize("line", [
    "3.3 EXAMPLE: For example, a Monthly Fee of USD 1 would be invoiced monthly.",
    "3.4 HISTORY: The Monthly Fee was USD 5,000 before this Agreement.",
    '3.5 REFERENCE: The Cedar agreement reads "Monthly Fee: USD 20,000".',
])
def test_b1_non_asserting_sentences_in_the_base_state_no_value(line):
    g = g_of(("msa.txt", BASE + "\n" + line + "\n"))
    assert all(a.value.value_key()["amount"] == "13600" for a in g.verified_assertions() if a.key == "monthly fee")


# ------------------------------------------------------------------------------------------------ B2
@pytest.mark.parametrize("body", [
    "The Late Fee no longer applies to invoices disputed in good faith.",
    "The Late Fee is deleted for the period of the Transition.",
    "The Monthly Fee is amended to read USD 15,000 in respect of the London site.",
])
def test_b2_a_partial_scope_change_is_unresolved(body):
    g = g_of(("msa.txt", BASE), ("a1.txt", amendment("Amendment No. 1", "June 1, 2022", body)))
    assert verified_changes(g, "a1.txt") == []
    assert any(u.reason == "partial_scope" for u in g.linked.facts["a1.txt"].unresolved)


@pytest.mark.parametrize("body,cond", [
    ("The Monthly Fee is now USD 15,000 unless the Customer gives notice of termination.", "unless"),
    ("The Monthly Fee is amended to read USD 15,000 subject to approval by the Customer's board.", "subject to"),
    ("The Monthly Fee is amended to read USD 15,000 if the Customer exercises the Expansion Option.", "if"),
    ("The Monthly Fee is amended to read USD 15,000 upon completion of Phase Two.", "upon"),
    ("Clause 3.1 is amended to read USD 15,000 subject to approval by the Customer's board.", "subject to"),
    ("If the Customer exercises the Expansion Option, the Monthly Fee is now USD 15,000.", "If"),
])
def test_b2_a_conditional_change_carries_its_condition(body, cond):
    g = g_of(("msa.txt", BASE), ("a1.txt", amendment("Amendment No. 1", "June 1, 2022", body)))
    ch = verified_changes(g, "a1.txt")
    assert len(ch) == 1 and ch[0].change.conditions and ch[0].change.conditions[0].quote.startswith(cond)
    nodes, edges, _ = g.items(SCOPE.ref, recorded_at=AT)
    cond_edges = [e for e in edges if e.relation_type == "core.condition_of"]
    assert cond_edges and any(n.node_type == "x-contracts.condition" for n in nodes)


def test_b2_text_after_the_value_that_no_rule_reads_leaves_the_change_unread():
    g = g_of(("msa.txt", BASE), ("a1.txt", amendment("Amendment No. 1", "June 1, 2022",
                                                     "The Monthly Fee is amended to read USD 15,000 for the first two years only.")))
    assert verified_changes(g, "a1.txt") == []
    assert g.linked.facts["a1.txt"].unresolved and g.linked.facts["a1.txt"].partial_reasons


# ------------------------------------------------------------------------------------------------ B3
RESTATED = ("AMENDED AND RESTATED MASTER SERVICES AGREEMENT between Alder Systems Ltd and Brook Logistics Inc, dated March 1, 2022.\n\n"
            "This agreement amends, restates and supersedes the Master Services Agreement made on January 15, 2022.\n\n"
            "3.1 LATE FEE: A Late Fee of USD 100 applies to each late invoice.\n\n"
            "4.1 MONTHLY FEE: Customer shall pay Supplier a Monthly Fee of USD 13,600 each month.\n")


def _am_naming(title_date):
    return ("AMENDMENT NO. 1 between Alder Systems Ltd and Brook Logistics Inc, dated June 1, 2022.\n\n"
            f"WHEREAS the parties are bound by the {title_date} and now agree as follows.\n\n1. Clause 3.1 is amended to read USD 250.\n")


def test_b3_a_bare_clause_number_resolves_in_the_instrument_the_amendment_names():
    g = g_of(("msa.txt", BASE), ("r.txt", RESTATED),
             ("a1.txt", _am_naming("Amended and Restated Master Services Agreement dated March 1, 2022")))
    assert [(c.target_key, c.change.value.amount_minor) for c in verified_changes(g, "a1.txt")] == [("late fee", 25000)]


def test_b3_an_unregistered_named_instrument_never_falls_back_to_another():
    g = g_of(("msa.txt", BASE), ("a1.txt", _am_naming("Amended and Restated Master Services Agreement dated March 1, 2022")))
    assert verified_changes(g, "a1.txt") == []


def test_b3_naming_a_restated_base_after_its_restatement_is_ambiguous():
    g = g_of(("msa.txt", BASE), ("r.txt", RESTATED), ("a1.txt", _am_naming("Master Services Agreement made on January 15, 2022")))
    assert verified_changes(g, "a1.txt") == []
    assert any(u.reason == "ambiguous" for u in g.linked.unresolved if u.path == "a1.txt")


# ------------------------------------------------------------------------------------------------ B4
RENEWAL_AM = ("SECOND AMENDMENT dated June 1, 2025.\n\n"
              "This amendment is made to the Master Services Agreement between Alder Systems Ltd and Brook Logistics Inc.\n\n"
              "1. The Monthly Fee is amended to read USD 30,000.\n")
FOREIGN_SCHEDULE = "PRICING SCHEDULE\n\nThis schedule is issued under the Master Services Agreement.\n\n1. MONTHLY FEE: USD 99,000.\n"


def test_b4_title_and_parties_do_not_establish_membership_by_default():
    g = g_of(("msa.txt", BASE), ("a1.txt", RENEWAL_AM))
    assert "a1.txt" not in g.linked.memberships and verified_changes(g, "a1.txt") == []
    assert g_of(("msa.txt", BASE), ("a1.txt", RENEWAL_AM), policy=LinkPolicy(parties=True)).linked.memberships["a1.txt"].evidence == "parties"


def test_b4_a_schedule_issued_under_the_agreement_is_a_part_that_never_sets_a_figure():
    # P5c task 2: a schedule "issued under" the agreement is a member with the role of a part of the base. It changes only the
    # slots it names, and its figures are never facts by themselves: its USD 99,000 is not the Monthly Fee, which is withheld
    base = BASE + "\n8.1 SERVICE CREDITS: Service credits are set out in the Pricing Schedule.\n"
    g = g_of(("msa.txt", base), ("sched.txt", FOREIGN_SCHEDULE))
    m = g.linked.memberships["sched.txt"]
    assert (m.evidence, m.role) == ("titled", "part") and verified_assertions(g, "sched.txt") == []
    assert LinkPolicy() == LinkPolicy(parties=False, mutual=False, title_only=False)


# ------------------------------------------------------------------------------------------------ S3
def test_s3_a_by_name_change_signed_before_the_base_is_refused():
    g = g_of(("msa.txt", BASE), ("a1.txt", amendment("Amendment No. 1", "March 1, 2021", "The Monthly Fee is amended to read USD 15,000.")))
    assert verified_changes(g, "a1.txt") == []
    assert any(u.reason == "predating" for u in g.linked.unresolved if u.path == "a1.txt")


M = Extractor(ExtractorKind.MODEL, "m", "1")


class _Proposer:
    def __init__(self, items):
        self.items = items

    def propose(self, documents, linked):
        return self.items


def test_s3_a_proposal_from_an_amender_signed_before_the_base_is_refuted():
    a1 = amendment("Amendment No. 1", "March 1, 2021", "The recurring service charge is now 15000 USD.")
    s, v = a1.index("The recurring"), a1.index("15000 USD")
    e = a1.index(".", v) + 1
    p = ProposedRelation("a1.txt", "change", s, e, a1[s:e], "Monthly Fee", M, "set", v, v + 9)
    g = g_of(("msa.txt", BASE), ("a1.txt", a1), proposer=_Proposer([p]))
    assert [o.state for o in g.proposals] == ["refuted"] and "predating" in g.proposals[0].reasons


def test_proposals_never_write_an_active_model_edge_or_node():
    # D-A7: a model proposal that passes every check is written DISABLED until a person accepts it; a failing one is not written
    a2 = amendment("Amendment No. 2", "June 1, 2022", "The Monthly Fee is amended to read USD 16,000.")
    s, v = a2.index("The Monthly Fee"), a2.index("USD 16,000")
    e = a2.index(".", v) + 1
    good = [ProposedRelation("a2.txt", "change", s, e, a2[s:e], "Monthly Fee", M, "set", v, v + 10)]
    bad_quote = ProposedRelation("a2.txt", "change", s, e, a2[s:e].replace("16,000", "61,000"), "Monthly Fee", M, "set", v, v + 10)
    rule = ProposedRelation("a2.txt", "change", s, e, a2[s:e], "Monthly Fee", Extractor(ExtractorKind.RULE, "x", "1"), "set", v, v + 10)
    in_amendment = ProposedRelation("a2.txt", "assertion", s, e, a2[s:e], "Monthly Fee", M, "set", v, v + 10)
    g = g_of(("msa.txt", BASE), ("a2.txt", a2), proposer=_Proposer([*good, bad_quote, rule, in_amendment]))
    assert [o.state for o in g.proposals] == ["verified_model", "refuted", "refuted", "refuted"]
    nodes, edges, _ = g.items(SCOPE.ref, recorded_at=AT)
    model = [x for x in edges if x.provenance.extractor.kind is ExtractorKind.MODEL]
    assert model and all(x.status is ItemStatus.DISABLED for x in model)
    assert all(n.status is ItemStatus.DISABLED for n in nodes if "#pc" in n.ref or "#pa" in n.ref)
    assert all(x.provenance.evidence_span.matches(a2[s:e]) for x in model)        # the good proposal only, at its own span


def test_n3_a_proposal_alone_creates_no_active_node():
    a2 = amendment("Amendment No. 2", "June 1, 2022", "The service tier is now Gold.")
    base = BASE + "\n9.1 SERVICE TIER: The service tier is Silver.\n"
    s = a2.index("The service tier")
    e = a2.index(".", s) + 1
    g = g_of(("msa.txt", base), ("a2.txt", a2))
    before = {n.ref for n in g.items(SCOPE.ref, recorded_at=AT)[0]}
    p = ProposedRelation("a2.txt", "change", s, e, a2[s:e], "Late Fee", M, "delete")
    g2 = g_of(("msa.txt", base), ("a2.txt", a2), proposer=_Proposer([p]))
    # P5: a deletion the sentence's own words do not state is refuted, and a refuted proposal is never written
    assert [o.state for o in g2.proposals] == ["refuted"] and "deletion_not_in_the_sentence" in g2.proposals[0].reasons
    for n in g2.items(SCOPE.ref, recorded_at=AT)[0]:
        if n.ref not in before:
            assert n.status is ItemStatus.DISABLED, n.ref


# ------------------------------------------------------------------------------------------------ S4
@pytest.mark.parametrize("text,cut", [("USD 16,000", 6), ("15%", None)])
def test_s4_a_truncated_value_span_is_refuted(text, cut):
    body = f"The Monthly Fee is amended to read {text}."
    a2 = amendment("Amendment No. 2", "June 1, 2022", body)
    s, v = a2.index("The Monthly Fee"), a2.index(text)
    e = a2.index(".", v + len(text) - 1) + 1
    a, b = (v, v + cut) if cut else (v + 1, v + len(text))          # "USD 16" of "USD 16,000"; "5%" of "15%"
    p = ProposedRelation("a2.txt", "change", s, e, a2[s:e], "Monthly Fee", M, "set", a, b)
    g = g_of(("msa.txt", BASE), ("a2.txt", a2), proposer=_Proposer([p]))
    assert g.proposals[0].state == "refuted"


# ------------------------------------------------------------------------------------------------ S5
@pytest.mark.parametrize("body,amount", [("The Monthly Fee is increased to USD 15,000.", 1500000),
                                         ("The Late Fee is reduced to USD 50.", 5000),
                                         ("The Monthly Fee becomes USD 15,000.", 1500000),
                                         ("The Late Fee is lowered to USD 50.", 5000)])
def test_s5_set_forms_are_read(body, amount):
    g = g_of(("msa.txt", BASE), ("a1.txt", amendment("Amendment No. 1", "June 1, 2022", body)))
    assert [c.change.value.amount_minor for c in verified_changes(g, "a1.txt")] == [amount]


def test_s5_a_plain_shall_be_in_an_amendment_is_recorded_not_read():
    # owner decision (review round 3): only explicit change wording makes a change; a plain statement is an unread statement
    g = g_of(("msa.txt", BASE), ("a1.txt", amendment("Amendment No. 1", "June 1, 2022", "The Monthly Fee shall be USD 15,000.")))
    assert verified_changes(g, "a1.txt") == [] and [u[2] for u in g.linked.unread_statements] == ["monthly fee"]


def test_s5_change_wording_that_yields_nothing_is_recorded_and_marks_coverage_partial():
    f = extract_document(Document("a1.txt", amendment("Amendment No. 1", "June 1, 2022",
                                                      "The Monthly Fee is increased to the figure we agreed on the phone.")))
    assert f.changes == () and f.unresolved and f.partial_reasons


# ------------------------------------------------------------------------------------------------ S1
def test_s1_title_patterns_do_not_backtrack():
    no9 = " ".join(["No"] * 9)
    clause = f"In the event of conflict between this agreement and the {no9}, {no9} x "
    doc = "AMENDMENT NO. 1 dated June 1, 2022.\n\n" + "".join(f"{i}. {clause * 10}\n\n" for i in range(2, 12))
    t = time.perf_counter()
    extract_document(Document("p.txt", doc))
    assert time.perf_counter() - t < 1.0


def test_s1_fuzzed_hostile_documents_stay_within_a_time_bound():
    rng = random.Random(1)
    words = ["No", "No.", "the", "The", "of", "Agreement", "Section", "3.1", "(", ")", "is", "amended", "USD", "1,", "000",
             "\"", "dated", "2022-01-01", "between", "and", ",", ".", "Notice", "if", "unless", "  ", "\n", "Paragraph"]
    for _ in range(25):
        doc = " ".join(rng.choice(words) for _ in range(rng.randint(500, 4000)))
        t = time.perf_counter()
        extract_document(Document("f.txt", doc))
        assert time.perf_counter() - t < 2.0


def test_s1_a_document_over_its_work_budget_is_partial_deterministically(monkeypatch):
    monkeypatch.setattr(EX, "MAX_DOCUMENT_WORK", 3)
    f1 = extract_document(Document("msa.txt", BASE))
    f2 = extract_document(Document("msa.txt", BASE))
    assert any("work budget" in r for r in f1.partial_reasons) and f1 == f2 and f1.cacheable


def test_s1_the_watchdog_marks_partial_and_is_never_cached(monkeypatch):
    from context_runtime.contracts import FactsCache
    monkeypatch.setattr(EX, "WATCHDOG_SECONDS", -1.0)
    cache = FactsCache()
    f = cache.facts([Document("msa.txt", BASE)])[0]
    assert any("watchdog" in r for r in f.partial_reasons) and not f.cacheable
    cache.facts([Document("msa.txt", BASE)])
    assert cache.extracted == ["msa.txt"]                    # read again: a watchdog result is never kept


# ------------------------------------------------------------------------------------------------ S2
class _FailingCoverage:
    def __init__(self, inner):
        self.inner = inner

    def __getattr__(self, k):
        return getattr(self.inner, k)

    def begin(self, scope):
        tx = self.inner.begin(scope)

        class Tx:
            def __getattr__(self, k):
                return getattr(tx, k)

            def record_coverage(self, cov):
                raise OSError("simulated failure before commit")
        return Tx()


def _providers(tmp_path):
    out = [SqliteGraphProvider(tmp_path / "s", vocabulary=X.contracts_vocabulary()),
           InMemoryGraphProvider(vocabulary=X.contracts_vocabulary())]
    try:
        import duckdb  # noqa: F401

        from context_runtime.adapters.store_graph_duckdb import DuckDBGraphProvider
        out.append(DuckDBGraphProvider(tmp_path / "d", vocabulary=X.contracts_vocabulary()))
    except ImportError:
        pass
    return out


def test_s2_a_failed_reindex_leaves_the_previous_facts(tmp_path):
    for p in _providers(tmp_path):
        ix = ContractIndexer("reg-1")
        first = ix.index(p, SCOPE, [Document("msa.txt", BASE)], recorded_at=AT)
        changed = [Document("msa.txt", BASE.replace("13,600", "14,000"))]
        wrapper = _FailingCoverage(p)
        if hasattr(p, "replace_scope"):
            def boom(*a, **k):
                raise OSError("simulated failure inside the replace")
            orig = p.replace_scope
            p.replace_scope = boom
            with pytest.raises(OSError):
                ix.index(p, SCOPE, changed, recorded_at=AT)
            p.replace_scope = orig
        else:
            with pytest.raises(OSError):
                ix.index(wrapper, SCOPE, changed, recorded_at=AT)
        assert p.snapshot_id(SCOPE) == first.snapshot_id
        assert p.export_pack(SCOPE).manifest["counts"]["nodes"] == first.nodes
        getattr(p, "close", lambda: None)()


def test_s2_the_duckdb_replace_is_one_transaction(tmp_path):
    pytest.importorskip("duckdb")
    from context_runtime.adapters.store_graph_duckdb import DuckDBGraphProvider
    p = DuckDBGraphProvider(tmp_path / "d", vocabulary=X.contracts_vocabulary())
    ix = ContractIndexer("reg-1")
    first = ix.index(p, SCOPE, [Document("msa.txt", BASE)], recorded_at=AT)
    nodes, edges, cov = ix.last.items(SCOPE.ref, recorded_at=AT)
    from runtime_contracts.graph import TransactionError
    with pytest.raises(TransactionError):                     # an edge to a node that is not written: refused as a whole
        p.replace_scope(SCOPE, nodes[1:], edges, cov)
    assert p.snapshot_id(SCOPE) == first.snapshot_id
    p.close()


def test_n2_an_idle_reindex_keeps_the_snapshot(tmp_path):
    p = SqliteGraphProvider(tmp_path / "s", vocabulary=X.contracts_vocabulary())
    ix = ContractIndexer("reg-1")
    a = ix.index(p, SCOPE, [Document("msa.txt", BASE)])
    b = ix.index(p, SCOPE, [Document("msa.txt", BASE)])
    assert a.snapshot_id == b.snapshot_id
    p.close()


# ------------------------------------------------------------------------------------------------ S6
EVAL = REPO / "eval" / "contract_extraction_eval.py"


def _run(*args, env=None):
    e = {k: v for k, v in os.environ.items() if k != "CONTRACT_EVAL_DEV_ROOTS"}
    e.update(env or {})
    return subprocess.run([sys.executable, str(EVAL), *args], capture_output=True, text=True, encoding="utf-8", env=e)


def test_s6_the_eval_refuses_held_out_files_blind_paths_and_unlisted_roots(tmp_path):
    held = tmp_path / "dev" / "heldout.json"
    held.parent.mkdir()
    held.write_text(json.dumps({"split": "heldout", "families": [{"family_id": "F1", "split": "dev"}]}), encoding="utf-8")
    r = _run("--er01", str(held), "--allow-root", str(tmp_path / "dev"))
    assert r.returncode != 0 and "refusing" in r.stderr
    nosplit = tmp_path / "dev" / "nosplit.json"
    nosplit.write_text(json.dumps({"families": [{"family_id": "F1"}]}), encoding="utf-8")
    r = _run("--er01", str(nosplit), "--allow-root", str(tmp_path / "dev"))
    assert r.returncode != 0 and "no split marker" in r.stderr
    blind = tmp_path / "dev" / "blind-amendments-v1" / "c1"
    (blind / "docs").mkdir(parents=True)
    (blind / "truth.json").write_text('{"amendment_edges": []}', encoding="utf-8")
    r = _run("--cases", str(blind.parent), "--allow-root", str(tmp_path / "dev"))
    assert r.returncode != 0 and "blind" in r.stderr                # a root that contains a blind set is refused too
    (tmp_path / "dev2").mkdir()
    other = tmp_path / "elsewhere" / "c1"
    (other / "docs").mkdir(parents=True)
    (other / "truth.json").write_text('{"split": "blind", "amendment_edges": []}', encoding="utf-8")
    assert "not under an allowed" in _run("--cases", str(other.parent), "--allow-root", str(tmp_path / "dev2")).stderr
    assert "refusing" in _run("--cases", str(other.parent), "--allow-root", str(tmp_path / "elsewhere")).stderr
    assert "--allow-root" in _run("--cases", str(other.parent)).stderr
