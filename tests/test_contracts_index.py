"""Index-time writing of contract facts into a registration's ``session_document`` scope, on the reference, SQLite and DuckDB
providers: one transaction per index run, values stored on nodes, updates and deletions re-derived (I9, I10), revocation drops
the scope, only changed documents are read again, partial coverage is recorded, and every item passes the x-contracts rules."""
from __future__ import annotations

import pytest
from graph_require import require

require("runtime_contracts.graph.x_contracts")

from contracts_synth import make_family  # noqa: E402
from runtime_contracts.graph import (CoverageStatus, DropStatus, GraphScope, InMemoryGraphProvider, ScopeKind,  # noqa: E402
                                     ScopeNotFound, TraversalRequest)
from runtime_contracts.graph import x_contracts as X  # noqa: E402
from runtime_contracts.graph.sqlite_provider import SqliteGraphProvider  # noqa: E402

from context_runtime.contracts import ContractIndexer, Document  # noqa: E402
from context_runtime.contracts import text as T  # noqa: E402

AT = "2026-12-06T00:00:00Z"
SCOPE = GraphScope("t1", ScopeKind.SESSION_DOCUMENT, registration_id="reg-1")


def _providers(tmp_path):
    yield "memory", InMemoryGraphProvider(vocabulary=X.contracts_vocabulary())
    yield "sqlite", SqliteGraphProvider(tmp_path / "sqlite", vocabulary=X.contracts_vocabulary())
    try:
        import duckdb  # noqa: F401
    except ImportError:
        return
    from context_runtime.adapters.store_graph_duckdb import DuckDBGraphProvider
    yield "duckdb", DuckDBGraphProvider(tmp_path / "duckdb", vocabulary=X.contracts_vocabulary())


@pytest.fixture(params=["memory", "sqlite", "duckdb"])
def provider(request, tmp_path):
    for name, p in _providers(tmp_path):
        if name == request.param:
            yield p
            close = getattr(p, "close", None)
            if close:
                close()
            return
    pytest.skip(f"{request.param} is not installed")


def _docs(fam):
    return [Document(p, t) for p, t in fam.docs.items()]


def _all(provider, refs):
    out = provider.traverse(SCOPE, TraversalRequest(seeds=tuple(refs), relation_types=("x-contracts.asserts", "x-contracts.changes", "x-contracts.made_by",
                                                                  "x-contracts.part_of", "x-contracts.instrument_of"),
                                                    direction="both", max_depth=4, max_nodes=5000, timeout_ms=5000))
    return out


def test_an_index_run_writes_valued_items_in_one_scope(provider):
    fam = make_family(7)
    ix = ContractIndexer("reg-1")
    rep = ix.index(provider, SCOPE, _docs(fam), recorded_at=AT)
    assert rep.nodes and rep.edges and rep.snapshot_id
    g = ix.last
    nodes, edges, _ = g.items(SCOPE.ref, recorded_at=AT)
    for n in nodes:
        X.check_node(n)
    valued = [n for n in nodes if n.value is not None]
    assert valued
    stored = provider.get_node(SCOPE, valued[0].ref)
    assert stored is not None and stored.value == valued[0].value
    assert provider.snapshot_id(SCOPE) == rep.snapshot_id


def test_reindexing_the_same_documents_reads_nothing_again_and_keeps_the_snapshot(provider):
    fam = make_family(11)
    ix = ContractIndexer("reg-1")
    first = ix.index(provider, SCOPE, _docs(fam), recorded_at=AT)
    assert set(first.extracted) == set(fam.docs)
    again = ix.index(provider, SCOPE, _docs(fam), recorded_at=AT)
    assert again.extracted == () and again.snapshot_id == first.snapshot_id


def test_an_edited_document_replaces_its_items(provider):
    fam = make_family(13, forms=["varied"])
    ix = ContractIndexer("reg-1")
    before = ix.index(provider, SCOPE, _docs(fam), recorded_at=AT)
    old_refs = {n.ref for n in ix.last.items(SCOPE.ref, recorded_at=AT)[0]}
    target = next(p for p in fam.docs if p.startswith("amendment_1_"))
    edited = dict(fam.docs)
    edited[target] = edited[target].replace("is varied from", "is hereby varied from")
    after = ix.index(provider, SCOPE, [Document(p, t) for p, t in edited.items()], recorded_at=AT)
    assert after.extracted == (target,) and after.snapshot_id != before.snapshot_id          # I9
    new_refs = {n.ref for n in ix.last.items(SCOPE.ref, recorded_at=AT)[0]}
    old_sha = Document(target, fam.docs[target]).sha256
    assert any(old_sha in r for r in old_refs) and not any(old_sha in r for r in new_refs)
    for r in old_refs - new_refs:
        assert provider.get_node(SCOPE, r) is None


def test_a_deleted_document_leaves_nothing_behind(provider):
    fam = make_family(17, forms=["varied"])
    ix = ContractIndexer("reg-1")
    ix.index(provider, SCOPE, _docs(fam), recorded_at=AT)
    gone = next(p for p in fam.docs if p.startswith("amendment_1_"))
    keep = [Document(p, t) for p, t in fam.docs.items() if p != gone]
    ix.index(provider, SCOPE, keep, recorded_at=AT)
    nodes, edges, cov = ix.last.items(SCOPE.ref, recorded_at=AT)
    assert not any(gone in n.ref for n in nodes)                                             # I10
    assert not any(gone in e.provenance.evidence_span.locator for e in edges)
    sha = Document(gone, fam.docs[gone]).sha256
    assert not any(c.source_version == sha for c in cov)
    inst = X.instrument_ref("reg-1", gone, sha)
    assert provider.get_node(SCOPE, inst) is None


def test_revocation_drops_the_scope(provider):
    fam = make_family(19)
    ix = ContractIndexer("reg-1")
    ix.index(provider, SCOPE, _docs(fam), recorded_at=AT)
    res = ix.revoke(provider, SCOPE)
    assert res.status is DropStatus.DROPPED
    with pytest.raises(ScopeNotFound):
        provider.snapshot_id(SCOPE)
    assert ix.cache.facts([]) == []


def test_a_document_not_read_in_full_records_partial_coverage(provider):
    fam = make_family(23)
    docs = _docs(fam) + [Document("huge.txt", "1.1 MONTHLY FEE: USD 5.\n\n" + "x" * (T.MAX_DOCUMENT_CHARS + 5))]
    ix = ContractIndexer("reg-1")
    rep = ix.index(provider, SCOPE, docs, recorded_at=AT)
    assert "huge.txt" in rep.partial
    cov = ix.last.items(SCOPE.ref, recorded_at=AT)[2]
    huge = Document("huge.txt", docs[-1].text).sha256
    assert {c.status for c in cov if c.source_version == huge} == {CoverageStatus.PARTIAL}
    unread = {u[0] for u in ix.last.linked.unread_statements}
    complete = {f.sha256 for p, f in ix.last.linked.facts.items() if not f.partial_reasons and p not in unread}
    assert complete and {c.status for c in cov if c.source_version in complete} == {CoverageStatus.COMPLETE}


def test_the_scope_must_be_the_indexers_registration(provider):
    with pytest.raises(ValueError):
        ContractIndexer("reg-2").index(provider, SCOPE, [], recorded_at=AT)


def test_a_traversal_from_a_slot_reaches_its_assertions_and_changes(provider):
    fam = make_family(29, forms=["varied", "locator_set"])
    ix = ContractIndexer("reg-1")
    ix.index(provider, SCOPE, _docs(fam), recorded_at=AT)
    g = ix.last
    slots = [n.ref for n in g.items(SCOPE.ref, recorded_at=AT)[0] if n.node_type == "x-contracts.slot"]
    res = _all(provider, slots[:3])
    types = {n.node_type for n in res.nodes}
    assert "x-contracts.assertion" in types and "x-contracts.instrument.base" in types
