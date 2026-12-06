"""Dependency closure (context_runtime.context_planning.closure): unit tests and property tests of its invariants.

Offline, deterministic, no optional dependency. The property tests draw random dependency maps from fixed seeds (stdlib
``random``), so a failure names the seed that reproduces it. Real ``aos.graph/v1`` edges are tested in
tests/test_dependency_closure_graph.py.
"""
from __future__ import annotations

import random
import time
from types import SimpleNamespace as NS

import pytest

from context_runtime.context_planning import (
    CORE_ORIENTATION, DEFAULT_HOPS, ClosureProvider, ExplicitEdgeClosure, Orientation, all_dependencies,
    dependencies_from_edges, verify_dependencies,
)

SEEDS = range(200)
S1 = NS(tenant="acme", kind="session_document", subject="r1")
S2 = NS(tenant="acme", kind="session_document", subject="r2")


def random_map(rng: random.Random, n: int | None = None, p: float | None = None) -> dict[str, tuple[str, ...]]:
    """A random directed graph over n refs (cycles and self-loops allowed) plus a few refs that are never keys."""
    n = n if n is not None else rng.randint(1, 14)
    p = p if p is not None else rng.choice((0.05, 0.15, 0.3, 0.6))
    refs = [f"r{i}" for i in range(n)] + [f"ghost{i}" for i in range(rng.randint(0, 2))]
    return {f"r{i}": tuple(d for d in refs if rng.random() < p) for i in range(n)}


def reachable(seed: str, deps, hops: int | None) -> set[str]:
    """Reference: the refs at shortest distance 1..hops from seed (an independent breadth-first computation)."""
    dist = {seed: 0}
    queue = [seed]
    while queue:
        n = queue.pop(0)
        for d in deps.get(n, ()):
            if d not in dist:
                dist[d] = dist[n] + 1
                queue.append(d)
    return {r for r, k in dist.items() if 1 <= k and (hops is None or k <= hops) and r != seed}


def edge(rel, src, dst, scope=S1, status="active", valid_from="", valid_to="", id=""):
    return NS(relation_type=rel, src=src, dst=dst, status=status, id=id,
              provenance=NS(scope=scope, valid_from=valid_from, valid_to=valid_to))


def deps_of(edges, types=("core.depends_on",), scope=S1, **kw):
    return dependencies_from_edges(edges, closure_types=types, scope=scope, **kw).depends_on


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


def test_transitive_dependencies_nearest_first_in_map_order():
    deps = {"a": ("b", "x"), "b": ("c",), "x": ("c", "y")}
    assert all_dependencies("a", deps) == ["b", "x", "c", "y"]
    assert all_dependencies("a", deps, hops=1) == ["b", "x"]
    assert all_dependencies("a", deps, hops=0) == []
    assert all_dependencies("nope", deps) == []


def test_cycles_terminate_and_the_seed_is_never_its_own_dependency():
    deps = {"a": ("b",), "b": ("a",), "c": ("c",)}
    assert all_dependencies("a", deps) == ["b"] == all_dependencies("a", deps, None)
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


def test_the_documented_example():
    deps = {"clause-7": ("definitions", "schedule-b"), "schedule-b": ("annex-1",)}
    tokens = {"clause-7": 120, "definitions": 300, "schedule-b": 900, "annex-1": 2000}
    kept = ["clause-7", *ExplicitEdgeClosure().dependencies("clause-7", deps, tokens, budget=1500)]
    assert kept == ["clause-7", "definitions", "schedule-b"]
    assert verify_dependencies(kept, deps) == (("schedule-b", "annex-1"),)


# ─────────────────────────── review findings, pinned (S-1..S-4, N-1, N-3..N-6) ───────────────────────────

def test_S1_orientation_hand_built_contract_graph():
    """Independent of any provider: a contract whose dependencies are written down by hand, encoded in the vocabulary's
    documented directions. Each kept item must pull exactly what a reader of it needs."""
    edges = [
        edge("core.condition_of", "condition-1", "change-1"),      # condition-1 is a condition of change-1
        edge("core.defines", "provision-defs", "term-fee"),        # provision-defs defines term-fee
        edge("core.uses_defined_term", "clause-7", "term-fee"),    # clause-7 uses term-fee
        edge("core.exception_to", "clause-9", "clause-8"),         # clause-9 is an exception to clause-8
        edge("core.survives", "clause-12", "termination"),         # clause-12 survives termination
        edge("core.cross_references", "change-1", "clause-7"),     # change-1 refers to clause-7
        edge("core.depends_on", "schedule-b", "annex-1"),
    ]
    deps = deps_of(edges, types=tuple(CORE_ORIENTATION))
    needs = {                                                       # written by hand, not derived from the table
        "change-1": {"condition-1", "clause-7", "term-fee", "provision-defs"},
        "clause-7": {"term-fee", "provision-defs"},
        "term-fee": {"provision-defs"},
        "clause-8": {"clause-9"},
        "termination": {"clause-12"},
        "schedule-b": {"annex-1"},
        "condition-1": set(), "provision-defs": set(), "clause-9": set(), "clause-12": set(), "annex-1": set(),
    }
    for item, want in needs.items():
        assert set(all_dependencies(item, deps, None)) == want, item
    assert set(verify_dependencies(["change-1"], deps)) == {("change-1", "condition-1"), ("change-1", "clause-7")}
    assert verify_dependencies(["clause-7", "term-fee"], deps) == (("term-fee", "provision-defs"),)


def test_S1_symmetric_orientation_adds_both_directions_and_covered_by_test_is_symmetric():
    assert CORE_ORIENTATION["core.covered_by_test"] is Orientation.SYMMETRIC
    deps = deps_of([edge("core.covered_by_test", "fn", "test_fn")], types=("core.covered_by_test",))
    assert deps == {"fn": ("test_fn",), "test_fn": ("fn",)}


def test_S1_a_closure_type_without_orientation_is_refused_and_can_be_supplied():
    e = edge("x-contracts.changes", "amendment-1", "clause-4")
    with pytest.raises(ValueError, match="no known orientation"):
        dependencies_from_edges([e], closure_types=("x-contracts.changes",), scope=S1)
    got = dependencies_from_edges([e], closure_types=("x-contracts.changes",), scope=S1,
                                  orientation={"x-contracts.changes": "reverse"})
    assert got.depends_on == {"clause-4": ("amendment-1",)}
    assert got.orientation["x-contracts.changes"] is Orientation.REVERSE
    with pytest.raises(ValueError):
        dependencies_from_edges([e], closure_types=("x-contracts.changes",), scope=S1,
                                orientation={"x-contracts.changes": "sideways"})


def test_S1_a_caller_can_override_a_core_orientation():
    deps = deps_of([edge("core.condition_of", "c", "x")], types=("core.condition_of",),
                   orientation={"core.condition_of": Orientation.SYMMETRIC})
    assert deps == {"x": ("c",), "c": ("x",)}


@pytest.mark.parametrize("bad", ["core.unknown", "UNKNOWN"])
def test_unknown_is_never_part_of_a_closure(bad):
    with pytest.raises(ValueError, match="never part of a closure"):
        dependencies_from_edges([], closure_types={"core.depends_on", bad}, scope=S1,
                                orientation={bad: "forward"})


@pytest.mark.parametrize("wrong", ["acme", "r1", None, "", {"tenant": "acme", "kind": "session_document", "subject": "r1"},
                                   NS(tenant="acme"), NS(tenant="", kind="k", subject="s")])
def test_S2_a_scope_of_the_wrong_shape_is_refused(wrong):
    with pytest.raises((TypeError, ValueError)):
        dependencies_from_edges([edge("core.depends_on", "a", "b")], closure_types=("core.depends_on",), scope=wrong)


def test_S2_scope_is_required_and_a_graph_scope_is_compared_by_its_ref():
    with pytest.raises(TypeError):
        dependencies_from_edges([], closure_types=("core.depends_on",))       # type: ignore[call-arg]
    assert deps_of([edge("core.depends_on", "a", "b")], scope=NS(ref=S1)) == {"a": ("b",)}


def test_S2_an_edge_with_a_malformed_scope_fails_closed():
    with pytest.raises(TypeError):
        deps_of([edge("core.depends_on", "a", "b", scope="acme")])


def test_S3_partial_must_be_a_subset_of_kept():
    with pytest.raises(ValueError, match="subset"):
        verify_dependencies(["a"], {"a": ("b",), "b": ("c",)}, partial=["b"])
    assert verify_dependencies(["a", "b"], {"a": ("b",), "b": ("c",)}, partial=["b"]) == (("a", "b"), ("b", "c"))


def test_N1_as_of_drops_edges_outside_their_validity_window_and_reports_them():
    edges = [edge("core.depends_on", "a", "old", valid_from="2026-01-01T00:00:00Z", valid_to="2026-02-01T00:00:00Z"),
             edge("core.depends_on", "a", "future", valid_from="2027-01-01T00:00:00Z"),
             edge("core.depends_on", "a", "now", valid_from="2026-03-01T00:00:00Z"),
             edge("core.depends_on", "a", "open")]
    got = dependencies_from_edges(edges, closure_types=("core.depends_on",), scope=S1, as_of="2026-06-01T00:00:00Z")
    assert got.depends_on == {"a": ("now", "open")}
    assert sorted((x.dst, x.reason) for x in got.outside_valid_time) == [("future", "outside_valid_time"),
                                                                          ("old", "outside_valid_time")]
    assert dependencies_from_edges(edges, closure_types=("core.depends_on",), scope=S1).depends_on["a"] == \
        ("future", "now", "old", "open")                                     # no as_of: windows are not applied
    # the window is half-open and fractional seconds compare as instants, not as strings
    edge_end = edge("core.depends_on", "a", "b", valid_to="2026-06-01T00:00:00Z")
    assert deps_of([edge_end], as_of="2026-06-01T00:00:00Z") == {}
    assert deps_of([edge_end], as_of="2026-05-31T23:59:59.5Z") == {"a": ("b",)}
    with pytest.raises(ValueError):
        deps_of([edge_end], as_of="yesterday")


def test_N1_pending_edges_are_reported_not_invisible():
    got = dependencies_from_edges([edge("core.condition_of", "cond", "change", status="disabled"),
                                   edge("core.depends_on", "change", "x")],
                                  closure_types=("core.condition_of", "core.depends_on"), scope=S1)
    assert got.depends_on == {"change": ("x",)}
    assert [(p.reason, p.needs) for p in got.pending] == [("pending_review", (("change", "cond"),))]


def test_other_scope_edges_are_ignored_and_counted():
    got = dependencies_from_edges([edge("core.depends_on", "a", "b"), edge("core.depends_on", "a", "secret", scope=S2)],
                                  closure_types=("core.depends_on",), scope=S1)
    assert got.depends_on == {"a": ("b",)} and got.other_scopes == 1


def test_N3_findings_are_reported_once():
    assert verify_dependencies(["a", "a"], {"a": ("b", "b")}) == (("a", "b"),)


@pytest.mark.parametrize("bad, exc", [(2.0, TypeError), (True, TypeError), ("3", TypeError), (-1, ValueError)])
def test_N4_hops_is_validated(bad, exc):
    with pytest.raises(exc):
        all_dependencies("a", {"a": ("b",)}, bad)
    with pytest.raises(exc):
        ExplicitEdgeClosure().dependencies("a", {"a": ("b",)}, {"b": 1}, 10, bad)


def test_N5_hops_none_is_unbounded_and_cycle_safe_and_linear():
    chain = {f"c{i}": (f"c{i + 1}",) for i in range(100)}
    assert len(all_dependencies("c0", chain)) == DEFAULT_HOPS
    assert verify_dependencies(["c0", *all_dependencies("c0", chain)], chain) == (("c64", "c65"),)
    assert len(all_dependencies("c0", chain, None)) == 100
    ring = {f"r{i}": (f"r{(i + 1) % 50}",) for i in range(50)}
    assert len(all_dependencies("r0", ring, None)) == 49
    fan = {"s": tuple(f"n{i}" for i in range(200_000))}
    long = {f"c{i}": (f"c{i + 1}",) for i in range(100_000)}
    t = time.perf_counter()
    assert len(all_dependencies("s", fan, None)) == 200_000
    assert len(all_dependencies("c0", long, None)) == 100_000
    assert time.perf_counter() - t < 5


def test_N6_order_is_by_edge_id_not_by_input_order():
    es = [edge("core.depends_on", "a", d, id=i) for d, i in (("z", "rcv1:03"), ("m", "rcv1:01"), ("b", "rcv1:02"))]
    assert deps_of(es) == {"a": ("m", "b", "z")}
    assert deps_of(list(reversed(es))) == {"a": ("m", "b", "z")}


def test_N2_an_alias_spelling_is_not_matched_by_exact_name():
    """Documented limit: pass normalized edges. An alias closure type has no orientation and is refused outright."""
    assert deps_of([edge("DEPENDS_ON", "a", "b")]) == {}
    with pytest.raises(ValueError, match="no known orientation"):
        deps_of([], types=("DEPENDS_ON",))


# ─────────────────────────── property tests: closure invariants ───────────────────────────

@pytest.mark.parametrize("seed", SEEDS)
def test_property_closure_matches_an_independent_reachability_and_is_idempotent(seed):
    rng = random.Random(seed)
    deps = random_map(rng)
    for s in list(deps)[:4]:
        hops = rng.choice((0, 1, 2, 3, DEFAULT_HOPS, None))
        got = all_dependencies(s, deps, hops)
        assert len(got) == len(set(got)) and s not in got
        assert set(got) == reachable(s, deps, hops), f"seed={seed}"
        closed = {s, *all_dependencies(s, deps, None)}
        for m in closed:                     # idempotent: the closure of anything in the closure adds nothing
            assert set(all_dependencies(m, deps, None)) <= closed, f"seed={seed}"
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
        for hops in (1, 2, DEFAULT_HOPS, None):
            assert set(all_dependencies(s, deps, hops)) <= set(all_dependencies(s, bigger, hops)), f"seed={seed}"
    kept = rng.sample(refs, rng.randint(0, len(refs)))
    assert set(verify_dependencies(kept, deps)) <= set(verify_dependencies(kept, bigger))


@pytest.mark.parametrize("seed", SEEDS)
def test_property_bounded_traversal_respects_hops_and_budget(seed):
    rng = random.Random(seed)
    deps = random_map(rng)
    refs = sorted({*deps, *(d for ds in deps.values() for d in ds)})
    tokens = {r: rng.randint(0, 9) for r in refs if not r.startswith("ghost")}
    for s in refs[:4]:
        hops = rng.choice((0, 1, 2, 5, None))
        budget = rng.randint(0, 40)
        got = ExplicitEdgeClosure().dependencies(s, deps, tokens, budget, hops)
        assert sum(tokens[d] for d in got) <= budget, f"seed={seed}"
        assert set(got) <= reachable(s, deps, hops) and set(got) <= set(tokens), f"seed={seed}"
        assert got == [d for d in all_dependencies(s, deps, hops) if d in got]          # nearest first, stable order
        everything = ExplicitEdgeClosure().dependencies(s, deps, tokens, 10**9, hops)
        assert set(everything) == reachable(s, deps, hops) & set(tokens)


@pytest.mark.parametrize("seed", SEEDS)
def test_property_nothing_is_dropped_silently(seed):
    """S-4, against the independent reachability oracle: whatever a hop bound or a budget cut, either the kept set holds
    every transitive dependency of the seed, or each one it misses is a reported dependency or lies behind one."""
    rng = random.Random(seed)
    deps = random_map(rng)
    refs = sorted({*deps, *(d for ds in deps.values() for d in ds)})
    tokens = {r: rng.randint(0, 9) for r in refs if not r.startswith("ghost")}
    for s in refs[:4]:
        kept = [s, *ExplicitEdgeClosure().dependencies(s, deps, tokens, rng.randint(0, 40), rng.choice((0, 1, 2, None)))]
        partial = rng.sample(kept, rng.randint(0, min(2, len(kept))))
        report = verify_dependencies(kept, deps, partial)
        whole = set(kept) - set(partial)
        lost = reachable(s, deps, None) - whole
        if not report:
            assert not lost, f"seed={seed}: closed reported but {sorted(lost)} missing"
        else:
            covered = set()
            for _, d in report:
                covered |= {d} | reachable(d, deps, None)
            assert lost <= covered, f"seed={seed}: {sorted(lost - covered)} missing and not behind any finding"


@pytest.mark.parametrize("seed", SEEDS)
def test_property_map_from_edges_respects_scope(seed):
    rng = random.Random(seed)
    mine, theirs = random_map(rng), random_map(rng)
    edges = [edge("core.depends_on", a, b, scope=S1) for a, ds in mine.items() for b in ds]
    edges += [edge("core.depends_on", a, b, scope=S2) for a, ds in theirs.items() for b in ds]
    rng.shuffle(edges)
    got = dependencies_from_edges(edges, closure_types=("core.depends_on",), scope=S1)
    assert {(a, b) for a, ds in got.depends_on.items() for b in ds} == \
        {(a, b) for a, ds in mine.items() for b in ds if a != b}
    assert got.other_scopes == sum(len(ds) for ds in theirs.values())


@pytest.mark.parametrize("seed", SEEDS)
def test_property_orientation_round_trip(seed):
    """Random 'needs' pairs encoded as edges of random core types in each type's documented direction decode to exactly
    those pairs (plus the reverse pair for symmetric types)."""
    rng = random.Random(seed)
    refs = [f"n{i}" for i in range(rng.randint(2, 10))]
    types = sorted(CORE_ORIENTATION)
    want: set[tuple[str, str]] = set()
    edges = []
    for _ in range(rng.randint(1, 20)):
        a, b = rng.sample(refs, 2)                 # a needs b
        t = rng.choice(types)
        o = CORE_ORIENTATION[t]
        edges.append(edge(t, b, a) if o is Orientation.REVERSE else edge(t, a, b))
        want |= {(a, b), (b, a)} if o is Orientation.SYMMETRIC else {(a, b)}
    got = deps_of(edges, types=types)
    assert {(a, b) for a, ds in got.items() for b in ds} == want, f"seed={seed}"
