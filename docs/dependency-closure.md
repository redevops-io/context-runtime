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
| `all_dependencies(seed, depends_on, hops=DEFAULT_HOPS)` | Every transitive dependency of `seed` within `hops` edges, breadth-first in declaration order (nearest first). Cycles terminate, the seed is never in the result, a negative `hops` follows nothing. `DEFAULT_HOPS` is 64. |
| `verify_dependencies(kept, depends_on, partial=())` | The `(item, dependency)` pairs where `item` is kept and its direct dependency is not. Empty means the kept set is closed. A dependency listed in `partial` (kept only as an excerpt) does **not** satisfy the edge. This is the guarantee; it needs no provider. |
| `ClosureProvider` | Protocol: `name` plus `dependencies(seed, depends_on, tokens, budget, hops=DEFAULT_HOPS, *, namespace=None) -> list[str]`, the dependencies to keep under `budget` tokens. `namespace` is the caller's tenant or scope key, passed through so a provider over shared state can refuse a mismatch. |
| `ExplicitEdgeClosure` | The built-in provider (`name = "explicit-edges"`). Breadth-first over the map, nearest first, each dependency whole or absent: one without a token count (never supplied) or one too large for what is left is skipped, and a smaller later one may still fit. A negative token count raises `ValueError`. |
| `depends_on_from_edges(edges, *, closure_types, scope)` | Builds the dependency map from `aos.graph/v1` edges (see below). |
| `NEVER_IN_CLOSURE` | `{"core.unknown", "UNKNOWN"}`: relation types refused as closure types. |

A bound (`hops`) or a budget can leave dependencies out. `verify_dependencies` over what was finally kept names every one of
them, so a caller always runs it last:

```python
from context_runtime.context_planning import ExplicitEdgeClosure, verify_dependencies

deps = {"clause-7": ("definitions", "schedule-b"), "schedule-b": ("annex-1",)}
tokens = {"clause-7": 120, "definitions": 300, "schedule-b": 900, "annex-1": 2000}
kept = ["clause-7", *ExplicitEdgeClosure().dependencies("clause-7", deps, tokens, budget=1500)]
missing = verify_dependencies(kept, deps)   # (("schedule-b", "annex-1"),): reported, not dropped
```

## Graph edges

`depends_on_from_edges` reads `runtime_contracts.graph.Edge` objects (for example `TraversalResult.edges` from any
`GraphProvider`) by attribute; it never imports the contracts.

- `closure_types` names the relation types that take part in closure, normally `Vocabulary.closure_types()` of the
  vocabulary in use. Types are compared by exact name, so pass edges normalised by `Vocabulary.normalize_edge`. Listing
  `core.unknown` raises `ValueError`.
- `scope` (a `GraphScope` or a `ScopeRef`) is required. Edges of any other scope are ignored, so a map is never built across
  scopes.
- Only active edges count. An edge awaiting review (`status` disabled) is ignored.
- An edge `src -> dst` becomes *src depends on dst*. A repeated edge is kept once; order is first appearance.

Per-type orientation other than `src -> dst` and valid-time (`as_of`) filtering are not applied here. They belong to the
vocabulary and to the traversal request, and arrive through `closure_types` and the edges passed in.

## Guarantees and tests

`tests/test_dependency_closure.py` holds the unit tests and seeded property tests (stdlib `random`, 200 seeds per property):

- the closure equals an independent breadth-first reachability within the hop bound;
- it is idempotent: the closure of any member adds nothing, and the closed set verifies clean;
- it is monotone under added edges, for every hop bound, and the verifier's findings only grow;
- the provider respects the hop bound and the token budget, returns nearest first, and with a non-binding budget returns
  every supplied dependency in bound; whatever was cut, `verify_dependencies` reports;
- a map built for one scope contains exactly that scope's edges.

`tests/test_dependency_closure_graph.py` runs against the memory, SQLite and DuckDB graph providers: the closure computed
from a provider's edges equals the provider's own bounded `out` traversal over the closure types, scopes never mix, and
non-closure types (including `core.unknown`) are not followed. CI runs it in the "Graph tests execute" step, where a skip
fails the build.
