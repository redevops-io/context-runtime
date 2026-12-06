"""Dependency closure (context_runtime.context_planning.closure): unit tests and property tests of its invariants.

Offline, deterministic, no optional dependency. The property tests draw random dependency maps from fixed seeds (stdlib
``random``), so a failure names the seed that reproduces it. The edges-from-graph seam is tested against real
``aos.graph/v1`` edges in tests/test_dependency_closure_graph.py.
"""
from __future__ import annotations

import random
from types import SimpleNamespace

import pytest

from context_runtime.context_planning import (
    DEFAULT_HOPS, ClosureProvider, ExplicitEdgeClosure, all_dependencies, depends_on_from_edges, verify_dependencies,
)

SEEDS = range(200)


def random_map(rng: random.Random, n: int | None = None, p: float | None = None) -> dict[str, tuple[str, ...]]:
    """A random directed graph over n refs (cycles and self-loops allowed) plus a few refs that are never keys."""
    n = n if n is not None else rng.randint(1, 14)
    p = p if p is not None else rng.choice((0.05, 0.15, 0.3, 0.6))
    refs = [f"r{i}" for i in range(n)] + [f"ghost{i}" for i in range(rng.randint(0, 2))]
    return {f"r{i}": tuple(d for d in refs if rng.random() < p) for i in range(n)}


def reachable(seed: str, deps, hops: int) -> set[str]:
    """Reference: the refs at shortest distance 1..hops from seed (an independent breadth-first computation)."""
    dist = {seed: 0}
    queue = [seed]
    while queue:
        n = queue.pop(0)
        for d in deps.get(n, ()):
            if d not in dist:
                dist[d] = dist[n] + 1
                queue.append(d)
    return {r for r, k in dist.items() if 1 <= k <= hops and r != seed}


# ─────────────────────────── ported from the universal-context-planning branch ───────────────────────────

def test_verify_dependencies_is_a_pure_function_that_needs_no_provider():
    deps = {"a": ("b",), "b": ("c",)}
    assert verify_dependencies(["a", "b", "c"], deps) == ()
    assert verify_dependencies(["a", "c"], deps) == (("a", "b"),)
    assert verify_dependencies(["a"], deps) == (("a", "b"),)
    assert verify_dependencies([], deps) == ()


def test_a_dependency_kept_only_in_part_does_not_satisfy_the_edge():
    deps = {"a": ("b",)}
    assert verify_dependencies(["a", "b"], deps, partial=["b"]) == (("a", "b"),)
    assert verify_dependencies(["a", "b"], deps, partial=["a"]) == ()        # the dependent itself may be an excerpt


def test_transitive_dependencies_nearest_first_in_declaration_order():
    deps = {"a": ("b", "x"), "b": ("c",), "x": ("c", "y")}
    assert all_dependencies("a", deps) == ["b", "x", "c", "y"]
    assert all_dependencies("a", deps, hops=1) == ["b", "x"]
    assert all_dependencies("a", deps, hops=0) == [] and all_dependencies("a", deps, hops=-3) == []
    assert all_dependencies("nope", deps) == []


def test_cycles_terminate_and_the_seed_is_never_its_own_dependency():
    deps = {"a": ("b",), "b": ("a",), "c": ("c",)}
    assert all_dependencies("a", deps) == ["b"]
    assert all_dependencies("c", deps) == []


def test_explicit_closure_fills_the_budget_whole_or_absent():
    deps = {"a": ("big", "b"), "b": ("c",)}
    tokens = {"a": 1, "big": 50, "b": 5, "c": 5}
    assert ExplicitEdgeClosure().dependencies("a", deps, tokens, 100) == ["big", "b", "c"]
    assert ExplicitEdgeClosure().dependencies("a", deps, tokens, 10) == ["b", "c"]     # big skipped, smaller later ones fit
    assert ExplicitEdgeClosure().dependencies("a", deps, tokens, 4) == []


def test_a_ref_that_was_never_supplied_is_not_returned_and_is_reported_by_the_verifier():
    deps = {"a": ("ghost", "b")}
    got = ExplicitEdgeClosure().dependencies("a", deps, {"a": 1, "b": 1}, 100)
    assert got == ["b"]
    assert verify_dependencies(["a", *got], deps) == (("a", "ghost"),)


def test_a_negative_token_count_is_refused():
    with pytest.raises(ValueError, match="negative"):
        ExplicitEdgeClosure().dependencies("a", {"a": ("b",)}, {"b": -1}, 10)


def test_custom_provider_satisfies_the_protocol_and_receives_the_namespace():
    calls = []

    class Recording(ExplicitEdgeClosure):
        name = "recording"

        def dependencies(self, seed, depends_on, tokens, budget, hops=DEFAULT_HOPS, *, namespace=None):
            calls.append((seed, namespace))
            return super().dependencies(seed, depends_on, tokens, budget, hops, namespace=namespace)

    prov = Recording()
    assert isinstance(prov, ClosureProvider) and isinstance(ExplicitEdgeClosure(), ClosureProvider)
    assert prov.dependencies("a", {"a": ("b",)}, {"b": 1}, 5, namespace="acme") == ["b"]
    assert calls == [("a", "acme")]


# ─────────────────────────── the edges-from-graph seam (duck-typed edges) ───────────────────────────

def _edge(rel, src, dst, scope="s1", status="active"):
    return SimpleNamespace(relation_type=rel, src=src, dst=dst, status=status, provenance=SimpleNamespace(scope=scope))


def test_map_from_edges_keeps_closure_types_of_one_scope_and_active_edges_only():
    edges = [_edge("core.depends_on", "a", "b"), _edge("core.depends_on", "a", "b"),          # repeated: kept once
             _edge("core.cross_references", "b", "c"),
             _edge("core.supersedes", "a", "z"),                                               # not a closure type
             _edge("core.depends_on", "a", "other", scope="s2"),                               # another scope
             _edge("core.depends_on", "b", "pending", status="disabled")]                      # awaiting review
    got = depends_on_from_edges(edges, closure_types={"core.depends_on", "core.cross_references"}, scope="s1")
    assert got == {"a": ("b",), "b": ("c",)}
    assert all_dependencies("a", got) == ["b", "c"]


def test_a_graph_scope_is_compared_by_its_ref():
    scope = SimpleNamespace(ref="s1")
    assert depends_on_from_edges([_edge("core.depends_on", "a", "b")], closure_types={"core.depends_on"},
                                 scope=scope) == {"a": ("b",)}


@pytest.mark.parametrize("bad", ["core.unknown", "UNKNOWN"])
def test_unknown_is_never_part_of_a_closure(bad):
    with pytest.raises(ValueError, match="never part of a closure"):
        depends_on_from_edges([], closure_types={"core.depends_on", bad}, scope="s1")


def test_scope_is_required():
    with pytest.raises(TypeError):
        depends_on_from_edges([], closure_types={"core.depends_on"})       # type: ignore[call-arg]


# ─────────────────────────── property tests: closure invariants ───────────────────────────

@pytest.mark.parametrize("seed", SEEDS)
def test_property_closure_matches_an_independent_reachability_and_is_idempotent(seed):
    rng = random.Random(seed)
    deps = random_map(rng)
    for s in list(deps)[:4]:
        hops = rng.choice((0, 1, 2, 3, DEFAULT_HOPS))
        got = all_dependencies(s, deps, hops)
        assert len(got) == len(set(got)) and s not in got
        assert set(got) == reachable(s, deps, hops), f"seed={seed}"
        closed = {s, *all_dependencies(s, deps)}
        # idempotent: the closure of anything in the closure adds nothing; the closed set verifies clean
        for m in closed:
            assert set(all_dependencies(m, deps)) <= closed, f"seed={seed}"
        assert verify_dependencies(sorted(closed), deps) == ()


@pytest.mark.parametrize("seed", SEEDS)
def test_property_closure_is_monotone_under_added_edges(seed):
    rng = random.Random(seed)
    deps = random_map(rng)
    refs = sorted({*deps, *(d for ds in deps.values() for d in ds)})
    bigger = {k: tuple(v) for k, v in deps.items()}
    for _ in range(rng.randint(1, 5)):
        a, b = rng.choice(refs), rng.choice(refs)
        bigger[a] = (*bigger.get(a, ()), b)
    for s in refs[:5]:
        for hops in (1, 2, DEFAULT_HOPS):
            assert set(all_dependencies(s, deps, hops)) <= set(all_dependencies(s, bigger, hops)), f"seed={seed}"
    # and a set that was closed can only gain violations, never lose them, when edges are added
    kept = rng.sample(refs, rng.randint(0, len(refs)))
    assert set(verify_dependencies(kept, deps)) <= set(verify_dependencies(kept, bigger))


@pytest.mark.parametrize("seed", SEEDS)
def test_property_bounded_traversal_respects_hops_and_budget(seed):
    rng = random.Random(seed)
    deps = random_map(rng)
    refs = sorted({*deps, *(d for ds in deps.values() for d in ds)})
    tokens = {r: rng.randint(0, 9) for r in refs if not r.startswith("ghost")}
    for s in refs[:4]:
        hops = rng.choice((0, 1, 2, 5))
        budget = rng.randint(0, 40)
        got = ExplicitEdgeClosure().dependencies(s, deps, tokens, budget, hops)
        assert sum(tokens[d] for d in got) <= budget, f"seed={seed}"
        assert set(got) <= reachable(s, deps, hops) and set(got) <= set(tokens), f"seed={seed}"
        assert got == [d for d in all_dependencies(s, deps, hops) if d in got]          # nearest first, stable order
        # a non-binding budget returns every known dependency within the bound
        everything = ExplicitEdgeClosure().dependencies(s, deps, tokens, 10**9, hops)
        assert set(everything) == reachable(s, deps, hops) & set(tokens)
        # whatever the bound or the budget cut, the verifier names it: nothing is dropped silently
        kept = [s, *got]
        missing = {d for _, d in verify_dependencies(kept, deps)}
        assert missing == {d for k in kept for d in deps.get(k, ()) if d not in kept}


@pytest.mark.parametrize("seed", SEEDS)
def test_property_map_from_edges_respects_scope(seed):
    rng = random.Random(seed)
    mine, theirs = random_map(rng), random_map(rng)
    edges = [_edge("core.depends_on", a, b, scope="mine") for a, ds in mine.items() for b in ds]
    edges += [_edge("core.depends_on", a, b, scope="theirs") for a, ds in theirs.items() for b in ds]
    rng.shuffle(edges)
    got = depends_on_from_edges(edges, closure_types={"core.depends_on"}, scope="mine")
    assert {(a, b) for a, ds in got.items() for b in ds} == {(a, b) for a, ds in mine.items() for b in ds}
    for s in mine:
        assert set(all_dependencies(s, got)) == reachable(s, mine, DEFAULT_HOPS), f"seed={seed}"


def test_the_documented_example():
    deps = {"clause-7": ("definitions", "schedule-b"), "schedule-b": ("annex-1",)}
    tokens = {"clause-7": 120, "definitions": 300, "schedule-b": 900, "annex-1": 2000}
    kept = ["clause-7", *ExplicitEdgeClosure().dependencies("clause-7", deps, tokens, budget=1500)]
    assert kept == ["clause-7", "definitions", "schedule-b"]
    assert verify_dependencies(kept, deps) == (("schedule-b", "annex-1"),)
