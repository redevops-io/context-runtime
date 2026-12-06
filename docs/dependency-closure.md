# Dependency closure

`context_runtime.context_planning` answers one question for anything that assembles context under a budget: **if an item
is kept, are the items it depends on kept too?** A kept item's dependency is kept whole, or it is reported missing. Nothing
is dropped silently.

The module is pure logic over a dependency map. It has no extractor, no model and no store, and importing it needs no
optional extra. Nothing in the planner or the runtime calls it yet; it is the base that the contract extraction and
resolution work builds on.

## Model

A dependency map is `Mapping[str, Sequence[str]]`: `depends_on["a"] = ("b", "c")` means *a depends on b and on c*. Refs are
opaque strings (chunk ids, graph node refs, clause ids). A ref that appears only as a dependency is allowed: it is a
dependency that was never supplied.

## API

| name | what it does |
|---|---|
| `all_dependencies(seed, depends_on, hops=DEFAULT_HOPS)` | Every transitive dependency of `seed` within `hops` edges, breadth-first, nearest first; within one hop, in the order of each map entry. Cycle-safe (each ref is visited once); the seed is never in the result. `hops` is an `int >= 0` (`DEFAULT_HOPS` is 64) or `None` for unbounded; a bool, float or negative value raises. |
| `verify_dependencies(kept, depends_on, partial=())` | The `(item, dependency)` pairs where `item` is kept and its direct dependency is not kept whole. Empty means the kept set is closed. `partial` lists the kept items that were kept only as an excerpt; it must be a subset of `kept` (`ValueError` otherwise), so an excerpt is always checked as a dependent too, and an excerpt does **not** satisfy an edge to it. Each pair is reported once. This is the guarantee; it needs no provider. |
| `ClosureProvider` | Protocol: `name` plus `dependencies(seed, depends_on, tokens, budget, hops=DEFAULT_HOPS, *, namespace=None) -> list[str]`, the dependencies to keep under `budget` tokens. `namespace` is the caller's tenant or scope key, passed through so a provider over shared state can refuse a mismatch. |
| `ExplicitEdgeClosure` | The built-in provider (`name = "explicit-edges"`). Breadth-first over the map, nearest first, each dependency whole or absent: one without a token count (never supplied) or one too large for what is left is skipped, and a smaller later one may still fit. A negative token count raises `ValueError`. |
| `dependencies_from_edges(edges, *, closure_types, scope, orientation=None, as_of=None)` | Builds an `EdgeDependencies` from `aos.graph/v1` edges (see below). |
| `Orientation`, `CORE_ORIENTATION` | How an edge `src -> dst` maps to a dependency: `forward` (src needs dst), `reverse` (dst needs src), `symmetric` (each needs the other); the default table for the core closure types. |
| `NEVER_IN_CLOSURE` | `{"core.unknown", "UNKNOWN"}`: relation types refused as closure types. |

Use `hops=None` where the closure must be complete (contract resolution) and a bound only where context is budgeted. A bound
or a budget can leave dependencies out; `verify_dependencies` over what was finally kept names every edge they left open,
so a caller always runs it last:

```python
from context_runtime.context_planning import ExplicitEdgeClosure, verify_dependencies

deps = {"clause-7": ("definitions", "schedule-b"), "schedule-b": ("annex-1",)}
tokens = {"clause-7": 120, "definitions": 300, "schedule-b": 900, "annex-1": 2000}
kept = ["clause-7", *ExplicitEdgeClosure().dependencies("clause-7", deps, tokens, budget=1500)]
missing = verify_dependencies(kept, deps)   # (("schedule-b", "annex-1"),): reported, not dropped
```

## Graph edges

`dependencies_from_edges` reads `runtime_contracts.graph.Edge` objects (for example `TraversalResult.edges` from any
`GraphProvider`) by attribute; it never imports the contracts. It returns an `EdgeDependencies`:

| field | meaning |
|---|---|
| `depends_on` | the dependency map |
| `pending` | closure-type edges of the scope that are not active (a claim awaiting review), each an `ExcludedEdge` with the dependency pairs it would add. They add nothing to the map and are reported so a resolver can mark what they touch as unresolved rather than closed. |
| `outside_valid_time` | edges excluded by `as_of`, in the same form |
| `other_scopes` | the number of edges of other scopes that were ignored |
| `as_of`, `orientation` | what the map was built with |

Rules:

- `closure_types` names the relation types that take part in closure, normally `Vocabulary.closure_types()` of the
  vocabulary in use. Types are compared by exact name, so pass edges normalised by `Vocabulary.normalize_edge` (the memory,
  SQLite and DuckDB providers store canonical names). Listing `core.unknown` raises `ValueError`.
- **Orientation is explicit.** Every closure type needs one. `CORE_ORIENTATION` covers the core closure types of
  runtime-contracts v0.3.18, read from their documented meaning:

  | forward (src needs dst) | reverse (dst needs src) | symmetric |
  |---|---|---|
  | `depends_on`, `derived_from`, `calls`, `instantiates`, `implements`, `type_of`, `uses_defined_term`, `cross_references`, `semantic_effect` | `defines` (a term needs its definition), `condition_of` (a provision needs its conditions), `exception_to` (a rule needs its exceptions), `survives` (a termination provision needs its survival terms) | `covered_by_test` |

  `orientation={type: "forward" | "reverse" | "symmetric"}` adds or overrides entries. A closure type with no known
  orientation raises `ValueError`: an `x-<domain>` vocabulary (for example the contracts vocabulary) must supply the
  orientation of each of its closure types.
- `scope` must be a `GraphScope` or `ScopeRef` (tenant, kind and subject); a string, a dict or `None` raises. Edges are
  matched on tenant, kind and subject exactly; an edge whose own scope is malformed raises.
- `as_of` (a UTC instant such as `2026-06-01T00:00:00Z`) keeps an edge only if `valid_from <= as_of < valid_to`, an empty
  bound being open, the same window the providers apply; instants are compared as times, not as strings. With `as_of=None`
  validity windows are not applied.
- Order is deterministic: edges are taken in edge-id order (a content hash, identical in every provider), whatever order
  they are passed in, so ties within one hop follow edge ids. A repeated pair is kept once; a self-dependency is dropped.

## Guarantees and tests

`tests/test_dependency_closure.py` holds unit tests, the review findings as pinned tests, and seeded property tests (stdlib
`random`, 200 seeds per property):

- the closure equals an independent breadth-first reachability within the hop bound (and unbounded);
- it is idempotent: the closure of any member adds nothing, and the closed set verifies clean;
- it is monotone under added edges, for every hop bound, and the verifier's findings only grow;
- the provider respects the hop bound and the token budget and returns nearest first;
- nothing is dropped silently: either every transitive dependency of the seed is kept whole, or each one missing is a
  reported dependency or reachable from one (checked against the independent reachability, with excerpts);
- a map built for one scope contains exactly that scope's edges;
- orientation: a hand-written contract graph (conditions, definitions, exceptions, survival, cross references) closes to
  the dependencies written down by hand, and random dependency pairs encoded in each type's direction decode to exactly
  those pairs.

`tests/test_dependency_closure_graph.py` runs against the memory, SQLite and DuckDB graph providers: every core closure type
has an orientation; reversed types close correctly over stored edges; the closure from a provider's `core.depends_on` edges
equals the provider's own bounded `out` traversal; `as_of` agrees with the provider's valid-time filter; scopes never mix;
non-closure types are not followed. CI runs it in the "Graph tests execute" step, where a skip fails the build.
