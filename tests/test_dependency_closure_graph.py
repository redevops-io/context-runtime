"""Dependency closure over REAL ``aos.graph/v1`` edges (runtime_contracts.graph), against the memory, SQLite and DuckDB providers.

The conformance check: the closure computed from a provider's edges by ``dependencies_from_edges`` + ``all_dependencies``
equals what the provider's own bounded traversal reaches (direction ``out`` over the vocabulary's closure types), scope by
scope. That differential uses ``core.depends_on`` (FORWARD) only, where stored direction and dependency coincide; the
orientation of the other types is tested against hand-written dependencies here and in tests/test_dependency_closure.py.
Skipped without the optional ``graph`` extra locally; in CI (``CR_REQUIRE_GRAPH_TESTS=1``) a missing module is an error.
"""
from __future__ import annotations

import random

import pytest
from graph_require import require

require("runtime_contracts.graph")

from runtime_contracts.graph import GraphScope, InMemoryGraphProvider, ScopeKind, Vocabulary  # noqa: E402
from runtime_contracts.graph.sqlite_provider import SqliteGraphProvider  # noqa: E402
from runtime_contracts.testing.graph_conformance import commit, complete, edge, node, req  # noqa: E402

from context_runtime.context_planning import (  # noqa: E402
    CORE_ORIENTATION, Orientation, all_dependencies, dependencies_from_edges, verify_dependencies,
)

CLOSURE_TYPES = Vocabulary.core().closure_types()


def dep_map(edges, **kw):
    """The dependency map alone."""
    return dependencies_from_edges(edges, **kw).depends_on


def _memory(tmp_path):
    return InMemoryGraphProvider()


def _sqlite(tmp_path):
    return SqliteGraphProvider(tmp_path / "sqlite")


def _duckdb(tmp_path):
    require("duckdb")
    from context_runtime.adapters.store_graph_duckdb import DuckDBGraphProvider
    return DuckDBGraphProvider(tmp_path / "duck")


@pytest.fixture(params=[_memory, _sqlite, _duckdb], ids=["memory", "sqlite", "duckdb"])
def provider(request, tmp_path):
    p = request.param(tmp_path)
    yield p
    close = getattr(p, "close", None)
    if close:
        close()


def scope(reg):
    return GraphScope("acme", ScopeKind.SESSION_DOCUMENT, registration_id=reg)


def load(p, s, pairs, rel="core.depends_on"):
    p.open_scope(s)
    refs = sorted({r for pair in pairs for r in pair})
    commit(p, s, [node(s, r) for r in refs], [edge(s, rel, a, b, source="doc.md", version="v1") for a, b in pairs],
           complete("doc.md", "v1", rel))
    return refs


def all_edges(p, s, refs):
    """Every stored edge of the scope, read back through the port (one exhaustive traversal from every ref)."""
    res = p.traverse(s, req(tuple(refs), CLOSURE_TYPES, direction="out", depth=64, nodes=10_000))
    assert res.completeness.exhaustive
    return res.edges


def test_the_core_vocabulary_has_closure_types_and_unknown_is_not_one():
    assert "core.depends_on" in CLOSURE_TYPES and "core.unknown" not in CLOSURE_TYPES


def test_every_core_closure_type_has_an_orientation_and_no_other_type_does():
    assert set(CORE_ORIENTATION) == set(CLOSURE_TYPES)
    vocab = Vocabulary.core()
    for t, o in CORE_ORIENTATION.items():                 # a symmetric vocabulary type could never be one-way
        assert not (vocab.resolve(t).symmetric and o is not Orientation.SYMMETRIC), t


def test_reversed_types_close_over_real_provider_edges(provider):
    """The review's scenario over stored edges: a change pulls its condition; a clause pulls the term's definition."""
    s = scope("r1")
    p = provider
    p.open_scope(s)
    triples = [("core.condition_of", "condition-1", "change-1"), ("core.defines", "provision-defs", "term-fee"),
               ("core.uses_defined_term", "clause-7", "term-fee")]
    refs = sorted({r for _, a, b in triples for r in (a, b)})
    commit(p, s, [node(s, r) for r in refs], [edge(s, t, a, b, source="doc.md", version="v1") for t, a, b in triples],
           [c for t in sorted({t for t, _, _ in triples}) for c in complete("doc.md", "v1", t)])
    stored = p.traverse(s, req(tuple(refs), CLOSURE_TYPES, direction="both", depth=64, nodes=10_000)).edges
    deps = dep_map(stored, closure_types=CLOSURE_TYPES, scope=s)
    assert all_dependencies("change-1", deps, None) == ["condition-1"]
    assert verify_dependencies(["change-1"], deps) == (("change-1", "condition-1"),)
    assert all_dependencies("clause-7", deps, None) == ["term-fee", "provision-defs"]
    assert verify_dependencies(["clause-7", "term-fee"], deps) == (("term-fee", "provision-defs"),)


def test_as_of_agrees_with_the_provider_valid_time_filter(provider):
    s = scope("r1")
    p = provider
    p.open_scope(s)
    commit(p, s, [node(s, r) for r in ("a", "b", "c")],
           [edge(s, "core.depends_on", "a", "b", source="doc.md", version="v1",
                 valid_from="2026-01-01T00:00:00Z", valid_to="2026-02-01T00:00:00Z"),
            edge(s, "core.depends_on", "a", "c", source="doc.md", version="v1")],
           complete("doc.md", "v1", "core.depends_on"))
    when = "2026-06-01T00:00:00Z"
    stored = p.traverse(s, req("a", CLOSURE_TYPES, direction="out", depth=4)).edges
    filtered = p.traverse(s, req("a", CLOSURE_TYPES, direction="out", depth=4, as_of=when)).edges
    got = dependencies_from_edges(stored, closure_types=CLOSURE_TYPES, scope=s, as_of=when)
    assert got.depends_on == dep_map(filtered, closure_types=CLOSURE_TYPES, scope=s) == {"a": ("c",)}
    assert [(x.src, x.dst) for x in got.outside_valid_time] == [("a", "b")]


def test_closure_from_provider_edges_matches_the_provider_traversal(provider):
    s = scope("r1")
    pairs = [("a", "b"), ("b", "c"), ("c", "a"), ("a", "x"), ("x", "y"), ("q", "a")]
    refs = load(provider, s, pairs)
    deps = dep_map(all_edges(provider, s, refs), closure_types=CLOSURE_TYPES, scope=s)
    for seed in refs:
        for depth in (1, 2, 4):
            hits = provider.traverse(s, req(seed, CLOSURE_TYPES, direction="out", depth=depth, nodes=1000)).hits
            reached = {h.node_ref for h in hits} - {seed}
            assert set(all_dependencies(seed, deps, depth)) == reached, (seed, depth)
    closed = ["a", *all_dependencies("a", deps)]
    assert verify_dependencies(closed, deps) == ()


def test_scopes_never_mix(provider):
    s1, s2 = scope("r1"), scope("r2")
    refs1 = load(provider, s1, [("a", "b")])
    refs2 = load(provider, s2, [("b", "secret"), ("a", "other")])
    mixed = [*all_edges(provider, s1, refs1), *all_edges(provider, s2, refs2)]
    deps1 = dep_map(mixed, closure_types=CLOSURE_TYPES, scope=s1)
    assert deps1 == {"a": ("b",)}
    assert all_dependencies("a", deps1) == ["b"]
    assert dep_map(mixed, closure_types=CLOSURE_TYPES, scope=s2.ref) == {"b": ("secret",), "a": ("other",)}


def test_non_closure_relation_types_are_not_followed(provider):
    s = scope("r1")
    load(provider, s, [("a", "b")])
    with provider.begin(s) as tx:
        tx.upsert_nodes([node(s, "old"), node(s, "maybe")])
        tx.upsert_edges([edge(s, "core.supersedes", "a", "old", source="doc.md", version="v1"),
                         edge(s, "core.unknown", "a", "maybe", source="doc.md", version="v1")])
        tx.commit()
    res = provider.traverse(s, req("a", ("core.depends_on", "core.supersedes", "core.unknown"), direction="out", depth=4))
    assert {e.relation_type for e in res.edges} >= {"core.depends_on", "core.supersedes"}
    assert dep_map(res.edges, closure_types=CLOSURE_TYPES, scope=s) == {"a": ("b",)}


@pytest.mark.parametrize("seed", range(12))
def test_property_random_graphs_agree_with_the_provider(provider, seed):
    rng = random.Random(seed)
    n = rng.randint(2, 9)
    refs = [f"n{i}" for i in range(n)]
    pairs = sorted({(rng.choice(refs), rng.choice(refs)) for _ in range(rng.randint(1, 2 * n))} - {(r, r) for r in refs})
    if not pairs:
        pairs = [("n0", "n1")]
    s = scope(f"r{seed}")
    stored = load(provider, s, pairs)
    deps = dep_map(all_edges(provider, s, stored), closure_types=CLOSURE_TYPES, scope=s)
    for r in stored:
        depth = rng.choice((1, 2, 8))
        hits = provider.traverse(s, req(r, CLOSURE_TYPES, direction="out", depth=depth, nodes=1000)).hits
        assert set(all_dependencies(r, deps, depth)) == {h.node_ref for h in hits} - {r}, (seed, r, depth)


def test_providers_store_canonical_relation_names(provider):
    """Review F3b: an alias spelling either is refused on write or is stored under its canonical name, so edges read back
    from a provider always match the exact names the closure compares."""
    s = scope("r1")
    provider.open_scope(s)
    try:
        commit(provider, s, [node(s, "a"), node(s, "b")], [edge(s, "DEPENDS_ON", "a", "b", source="doc.md", version="v1")],
               complete("doc.md", "v1", "core.depends_on"))
    except Exception:                                      # refused at write: also acceptable
        return
    res = provider.traverse(s, req("a", CLOSURE_TYPES, direction="out", depth=4))
    assert {e.relation_type for e in res.edges} <= set(CLOSURE_TYPES)
    assert dep_map(res.edges, closure_types=CLOSURE_TYPES, scope=s) == {"a": ("b",)}
