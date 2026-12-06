"""The second independent review of #114 (findings R2-B1..R2-B3, R2-S1..R2-S6): the reviewer's ``test_holds_*`` tests pinned
as written, and each ``test_finding_*`` reproduction pinned with the safe behaviour asserted (``test_fixed_*``)."""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
from graph_require import require

require("runtime_contracts.graph.x_contracts")

from runtime_contracts.graph import GraphScope, ScopeKind, ScopeNotFound, TraversalRequest  # noqa: E402
from runtime_contracts.graph import x_contracts as X  # noqa: E402
from runtime_contracts.graph.sqlite_provider import SqliteGraphProvider  # noqa: E402

from context_runtime.contracts import ContractIndexer, Document, build, extract_document  # noqa: E402

BASE = """MASTER SERVICES AGREEMENT between Alder Systems Ltd ("Supplier") and Brook Logistics Inc ("Customer"), made on January 15, 2022.

1. Definitions

1.1 "Cure Period" means 45 days.

3.1 MONTHLY FEE: Customer shall pay Supplier a Monthly Fee of USD 13,600 each month.

3.2 PAYMENT PERIOD: Customer shall pay each undisputed invoice within 45 days of receipt.

7.1 LATE FEE: A Late Fee of USD 100 applies to each late invoice.
"""
RESTATED = ("AMENDED AND RESTATED MASTER SERVICES AGREEMENT between Alder Systems Ltd and Brook Logistics Inc, dated March 1, 2022.\n\n"
            "This agreement amends, restates and supersedes the Master Services Agreement made on January 15, 2022.\n\n"
            "3.1 LATE FEE: A Late Fee of USD 100 applies to each late invoice.\n\n"
            "4.1 MONTHLY FEE: Customer shall pay Supplier a Monthly Fee of USD 13,600 each month.\n")


def amendment(body, when="June 1, 2022", recital="the Master Services Agreement made on January 15, 2022"):
    return (f"AMENDMENT NO. 1 between Alder Systems Ltd and Brook Logistics Inc, dated {when}; the changes below apply from the date of signature.\n\n"
            f"WHEREAS the parties are bound by {recital} and now agree as follows.\n\n1. {body}\n")


def changes(g, path="a1.txt"):
    out = []
    for c in g.verified_changes():
        if c.path == path:
            v = c.change.value.value_key() if c.change.value else {}
            out.append((c.change.op, c.target_key or c.target_path, v.get("amount"), len(c.change.conditions)))
    return out


def g_of(*docs):
    return build("reg-1", [Document(p, t) for p, t in docs])


# ------------------------------------------------------------------------------------------------ B2 residual: delete forms
@pytest.mark.parametrize("body", [
    "The Late Fee is deleted for Site B.",
    "The Late Fee is deleted, excluding invoices issued in 2021.",
    "The Late Fee is removed for the Warehouse services.",
    "The Late Fee no longer applies at Site B.",
    "The Late Fee no longer applies, apart from overdue amounts.",
    "The Late Fee is deleted in its entirety as regards Site B.",
])
def test_fixed_partial_scope_delete_is_never_a_full_delete(body):
    g = g_of(("msa.txt", BASE), ("a1.txt", amendment(body)))
    assert changes(g) == [] and g.linked.facts["a1.txt"].partial_reasons


@pytest.mark.parametrize("body", [
    "The Late Fee is deleted with the exception of Site B.",
    "The Late Fee is removed at the Warehouse.",
    "The Late Fee no longer applies for renewal years.",
    "Section 7.1 is deleted for Site B.",
    "Section 7.1 (Late Fee) is deleted in its entirety, excluding invoices issued in 2021.",
])
def test_fixed_delete_variants_with_a_scope_are_unresolved(body):
    assert changes(g_of(("msa.txt", BASE), ("a1.txt", amendment(body)))) == []


@pytest.mark.parametrize("body", [
    "The Late Fee is deleted.",
    "The Late Fee is deleted in its entirety.",
    "The Late Fee provision no longer applies and is removed from the Agreement.",
    "Section 7.1 (Late Fee) is deleted in its entirety and replaced with \"[Reserved]\".",
])
def test_fixed_whole_deletions_still_verify(body):
    assert changes(g_of(("msa.txt", BASE), ("a1.txt", amendment(body)))) == [("delete", "late fee", None, 0)]


@pytest.mark.parametrize("body", [
    "The Late Fee is deleted save for invoices overdue by more than 90 days.",
    "The Late Fee is deleted other than for Site B.",
    "The Late Fee is deleted only for Site B.",
    "The Monthly Fee is amended to read USD 15,000 for Site B.",
    "The Monthly Fee is amended to read USD 15,000 with effect from completion of Phase Two.",
    "The Monthly Fee is amended to read USD 15,000 pending approval by the Board.",
    "Should the Customer renew, the Monthly Fee is amended to read USD 15,000.",
])
def test_holds_scope_and_unknown_condition_wording_is_not_verified(body):
    assert changes(g_of(("msa.txt", BASE), ("a1.txt", amendment(body)))) == []


@pytest.mark.parametrize("body", [
    "The Monthly Fee is amended to read USD 15,000 conditional upon approval by the Board.",
    "The Monthly Fee is amended to read USD 15,000 in the event that the Customer renews.",
    "In the event that the Customer renews, the Monthly Fee is amended to read USD 15,000.",
    "Conditional upon approval by the Board, the Monthly Fee is amended to read USD 15,000.",   # round 3: no plain "shall be"
])
def test_holds_condition_words_are_recorded(body):
    assert changes(g_of(("msa.txt", BASE), ("a1.txt", amendment(body)))) == [("set", "monthly fee", "15000", 1)]


# ------------------------------------------------------------------------------------------------ B3 residual
def test_fixed_titled_locator_never_reaches_the_superseded_base_after_a_restatement():
    am = amendment("Clause 3.1 of the Master Services Agreement is amended to read USD 250.",
                   recital="the Amended and Restated Master Services Agreement dated March 1, 2022")
    g = g_of(("msa.txt", BASE), ("r.txt", RESTATED), ("a1.txt", am))
    assert changes(g) == [] and any(u.reason == "ambiguous" for u in g.linked.unresolved if u.path == "a1.txt")


@pytest.mark.parametrize("body", ["Section 3.1 of the Agreement is amended to read USD 250.",
                                  "Paragraph 3.1 is amended to read USD 250.",
                                  "Clause 3.1 of the Master Services Agreement is amended to read USD 250.",
                                  "§ 3.1 is amended to read USD 250."])
def test_fixed_every_clause_reference_form_gets_the_restated_before_check(body):
    g = g_of(("msa.txt", BASE), ("r.txt", RESTATED), ("a1.txt", amendment(body)))
    assert changes(g) == [] and any(u.reason == "ambiguous" for u in g.linked.unresolved if u.path == "a1.txt")


def test_fixed_without_a_restatement_titled_and_bare_references_still_verify():
    for body in ("Section 3.1 of the Agreement is amended to read USD 250.", "§ 3.1 is amended to read USD 250.",
                 "Clause 3.1 of the Master Services Agreement is amended to read USD 250."):
        assert changes(g_of(("msa.txt", BASE), ("a1.txt", amendment(body)))) == [("set", "monthly fee", "250", 0)], body


def test_holds_bare_clause_goes_to_the_named_restatement():
    am = amendment("Paragraph 3.1 is amended to read USD 250.", recital="the Amended and Restated Master Services Agreement dated March 1, 2022")
    assert changes(g_of(("msa.txt", BASE), ("r.txt", RESTATED), ("a1.txt", am))) == [("set", "late fee", "250", 0)]


# ------------------------------------------------------------------------------------------------ B1 residual: restatements and bases
@pytest.mark.parametrize("clause,key,amount", [
    ("3.2 LATE FEE: Prior to the First Amendment the Late Fee of USD 100 applied.", "late fee", "100"),
    ("3.3 PAYMENT PERIOD: The Payment Period under the Cedar Corp agreement is 30 days.", "payment period", "30"),
    ("4.2 CURE: The historic Cure Period of 10 days.", "cure", "10"),
    ("3.3 PAYMENT PERIOD: The initial Payment Period of 45 days.", "payment period", "45"),
])
def test_fixed_history_and_other_contract_paraphrases_do_not_assert_in_a_restatement(clause, key, amount):
    r = RESTATED.replace("4.1 MONTHLY FEE: Customer shall pay Supplier a Monthly Fee of USD 13,600 each month.", clause)
    g = g_of(("msa.txt", BASE), ("r.txt", r))
    got = [(a.key, a.value.value_key()["amount"], a.span.quote) for a in g.verified_assertions() if a.path == "r.txt"]
    assert not any(q in clause for k, v, q in got), got


@pytest.mark.parametrize("body", ["Formerly, the Monthly Fee of USD 9,000 applied.", "The Monthly Fee had been USD 9,000.",
                                  "The Monthly Fee was originally USD 9,000.", "The prior fee of USD 9,000 is noted."])
def test_holds_amendments_assert_nothing(body):
    g = g_of(("msa.txt", BASE), ("a1.txt", amendment(body)))
    assert not [a for a in g.verified_assertions() if a.path == "a1.txt"]


# ------------------------------------------------------------------------------------------------ silent drops with complete coverage
@pytest.mark.parametrize("body", ["The Monthly Fee is USD 15,000.", "With effect from March 1, 2024, the Monthly Fee is USD 15,000.",
                                  "MONTHLY FEE: USD 15,000 per month from the date of this Amendment."])
def test_fixed_plain_statement_of_a_new_value_in_an_amendment_is_read_or_recorded(body):
    g = g_of(("msa.txt", BASE), ("a1.txt", amendment(body)))
    read = changes(g) == [("set", "monthly fee", "15000", 0)]
    recorded = any(u[0] == "a1.txt" for u in g.linked.unread_statements) or g.linked.facts["a1.txt"].partial_reasons
    assert read or recorded
    nodes, edges, cov = g.items(GraphScope("t1", ScopeKind.SESSION_DOCUMENT, registration_id="reg-1").ref, recorded_at="2026-12-06T00:00:00Z")
    if not read:
        sha = Document("a1.txt", amendment(body)).sha256
        assert {c.status.value for c in cov if c.source_version == sha} == {"partial"}


def test_fixed_relative_change_with_a_contradicting_stated_result_is_unresolved():
    g = g_of(("msa.txt", BASE), ("a1.txt", amendment("The Monthly Fee is increased by 5% to USD 20,000.")))
    assert changes(g) == [] and any(u.reason == "inconsistent_figures" for u in g.linked.unresolved)


@pytest.mark.parametrize("body,want", [
    ("The Monthly Fee is amended to read USD 15,000 with effect from 1 March 2024.", ("set", "monthly fee", "15000", 0)),
    ("The Monthly Fee is increased by 5% to USD 14,280.", ("set", "monthly fee", "14280", 0)),   # the stated figure, corroborated
    ("The Monthly Fee is increased to USD 15,000.", ("set", "monthly fee", "15000", 0)),
    ("The Monthly Fee is lowered to USD 15,000.", ("set", "monthly fee", "15000", 0)),   # round 3: "shall be" is not a set
    ("Section 3.1 is amended to read USD 15,000.", ("set", "monthly fee", "15000", 0)),
])
def test_holds_legitimate_changes_still_verify(body, want):
    assert changes(g_of(("msa.txt", BASE), ("a1.txt", amendment(body)))) == [want]


# ------------------------------------------------------------------------------------------------ S1
def test_fixed_round1_backtracking_input_is_fast_and_a_long_precedence_sentence_is_partial():
    no9 = " ".join(["No"] * 9)
    clause = f"In the event of conflict between this agreement and the {no9}, {no9} x"
    doc = "AMENDMENT NO. 1 dated June 1, 2022.\n\n" + "".join(f"{i}. " + "; ".join([clause] * 100) + "\n\n" for i in range(2, 60))
    t = time.perf_counter()
    extract_document(Document("p.txt", doc))
    assert time.perf_counter() - t < 2.0
    long = ("In the event of conflict between this agreement and the Pricing Schedule, the Pricing Schedule controls, and "
            + "the parties agree to cooperate in good faith " * 30)
    f = extract_document(Document("q.txt", "MASTER SERVICES AGREEMENT between A Co and B Co, made on January 15, 2022.\n\n1. " + long + "\n"))
    assert f.precedences == () and f.partial_reasons                # an over-long precedence sentence marks coverage partial


# ------------------------------------------------------------------------------------------------ S2
def test_holds_kill_window_reads_as_incomplete(tmp_path):
    scope = GraphScope("t1", ScopeKind.SESSION_DOCUMENT, registration_id="reg-1")
    p = SqliteGraphProvider(tmp_path / "g", vocabulary=X.contracts_vocabulary())
    ix = ContractIndexer("reg-1")
    ix.index(p, scope, [Document("msa.txt", BASE), Document("a1.txt", amendment("The Monthly Fee is amended to read USD 15,000."))],
             recorded_at="2026-12-06T00:00:00Z")
    slot = next(n.ref for n in ix.last.items(scope.ref, recorded_at="2026-12-06T00:00:00Z")[0]
                if n.node_type == "x-contracts.slot" and n.ref.endswith("monthly fee"))
    req = TraversalRequest(seeds=(slot,), relation_types=("x-contracts.changes",), direction="both", max_depth=3, max_nodes=100,
                           timeout_ms=2000)
    assert p.traverse(scope, req).completeness.complete
    p.drop(scope)
    p.open_scope(scope)                                          # killed after the drop and before the commit
    assert not p.traverse(scope, req).completeness.complete
    p.drop(scope)
    with pytest.raises(ScopeNotFound):
        p.traverse(scope, req)
    p.close()


# ------------------------------------------------------------------------------------------------ S6
@pytest.mark.skipif(os.name == "nt", reason="symlinks need privileges on Windows")
def test_fixed_eval_refuses_a_blind_set_reached_through_a_symlink(tmp_path):
    ev = Path(__file__).resolve().parents[1] / "eval" / "contract_extraction_eval.py"
    blind = tmp_path / "blind-amendments-v1" / "c1"
    (blind / "docs").mkdir(parents=True)
    (blind / "truth.json").write_text('{"amendment_edges": []}', encoding="utf-8")
    (blind / "docs" / "msa.txt").write_text(BASE, encoding="utf-8")
    dev = tmp_path / "dev" / "cases"
    dev.mkdir(parents=True)
    os.symlink(blind, dev / "c1")
    env = {k: v for k, v in os.environ.items() if k != "CONTRACT_EVAL_DEV_ROOTS"}
    r = subprocess.run([sys.executable, str(ev), "--allow-root", str(tmp_path / "dev"), "--cases", str(dev)],
                       capture_output=True, text=True, encoding="utf-8", env=env)
    assert r.returncode != 0 and "refusing" in r.stderr
    r = subprocess.run([sys.executable, str(ev), "--allow-root", str(tmp_path), "--cases", str(blind.parent)],
                       capture_output=True, text=True, encoding="utf-8", env=env)
    assert "refusing" in (r.stderr + r.stdout)                      # the direct path is refused


@pytest.mark.skipif(os.name == "nt", reason="symlinks need privileges on Windows")
def test_fixed_eval_refuses_a_symlinked_document_and_broad_roots(tmp_path):
    ev = Path(__file__).resolve().parents[1] / "eval" / "contract_extraction_eval.py"
    env = {k: v for k, v in os.environ.items() if k != "CONTRACT_EVAL_DEV_ROOTS"}
    secret = tmp_path / "outside" / "msa.txt"
    secret.parent.mkdir()
    secret.write_text(BASE, encoding="utf-8")
    case = tmp_path / "dev" / "cases" / "c1"
    (case / "docs").mkdir(parents=True)
    (case / "truth.json").write_text('{"split": "dev", "amendment_edges": []}', encoding="utf-8")
    os.symlink(secret, case / "docs" / "msa.txt")
    run = lambda *a: subprocess.run([sys.executable, str(ev), *a], capture_output=True, text=True, encoding="utf-8", env=env)
    r = run("--allow-root", str(tmp_path / "dev"), "--cases", str(case.parent))
    assert r.returncode != 0 and "not under an allowed" in r.stderr
    (case / "docs" / "msa.txt").unlink()
    (case / "docs" / "msa.txt").write_text(BASE, encoding="utf-8")
    (case / "truth.json").write_text('{"amendment_edges": []}', encoding="utf-8")
    assert "no split marker" in run("--allow-root", str(tmp_path / "dev"), "--cases", str(case.parent)).stderr
    for root in (os.sep, str(Path.home())):
        assert "too broad" in run("--allow-root", root, "--cases", str(case.parent)).stderr


def test_fixed_the_staging_suffix_is_reserved():
    from context_runtime.contracts.index import STAGING_SUFFIX
    with pytest.raises(ValueError):
        ContractIndexer("reg-1" + STAGING_SUFFIX)


def test_fixed_a_failed_reindex_restores_disabled_proposals_and_coverage(tmp_path):
    scope = GraphScope("t1", ScopeKind.SESSION_DOCUMENT, registration_id="reg-1")
    p = SqliteGraphProvider(tmp_path / "g", vocabulary=X.contracts_vocabulary())
    ix = ContractIndexer("reg-1")
    first = ix.index(p, scope, [Document("msa.txt", BASE)], recorded_at="2026-12-06T00:00:00Z")
    real_write = ix._write
    calls = {"n": 0}

    def flaky(provider, sc, nodes, edges, cov):
        calls["n"] += 1
        if calls["n"] == 2 and sc == scope:            # the live write after the staging write
            raise OSError("simulated failure of the live write")
        return real_write(provider, sc, nodes, edges, cov)
    ix._write = flaky
    with pytest.raises(OSError):
        ix.index(p, scope, [Document("msa.txt", BASE.replace("13,600", "14,000"))], recorded_at="2026-12-06T00:00:00Z")
    assert p.snapshot_id(scope) == first.snapshot_id    # nodes, edges and coverage: the snapshot covers all three
    p.close()


def test_fixed_duckdb_replace_keeps_tombstones(tmp_path):
    pytest.importorskip("duckdb")
    from context_runtime.adapters.store_graph_duckdb import DuckDBGraphProvider
    scope = GraphScope("t1", ScopeKind.SESSION_DOCUMENT, registration_id="reg-1")
    d = DuckDBGraphProvider(tmp_path / "d", vocabulary=X.contracts_vocabulary())
    ix = ContractIndexer("reg-1")
    ix.index(d, scope, [Document("msa.txt", BASE)], recorded_at="2026-12-06T00:00:00Z")
    with d._writing(scope) as (_h, conn):
        conn.execute("INSERT INTO tombstones VALUES ('x', 'node', '2026-12-06T00:00:00Z')")
    ix.index(d, scope, [Document("msa.txt", BASE.replace("13,600", "14,000"))], recorded_at="2026-12-06T00:00:00Z")
    with d._reading(scope) as (_h, cur):
        assert cur.execute("SELECT count(*) FROM tombstones").fetchone()[0] == 1
    d.close()
