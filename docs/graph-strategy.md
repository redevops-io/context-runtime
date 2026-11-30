# Graph closure strategy

An optional execution strategy in the existing planner. It adds no planner and no mandatory stage: with no graph provider bound,
the candidate set, the plan-cache keys (apart from the schema tag) and the cost model are what they were.

The providers implement the `aos.graph/v1` port of [runtime-contracts](https://github.com/redevops-io/runtime-contracts)
(`runtime_contracts.graph`: scoped, provenance-carrying edges; bounded traversal; coverage-derived completeness). That package is an
**optional** dependency (`pip install context-runtime[graph]`; add `duckdb` for the DuckDB provider). Nothing in the planner, the
runtime or the cost model imports it; the tests that need it skip without it.

## What it is

| Piece | Where |
|---|---|
| `GraphClosureRetriever(provider, scope, query=...)`: any `GraphProvider` as a `RetrieverPlugin` | `adapters/store_graph_closure.py` |
| `DuckDBGraphProvider`: the same port over one DuckDB file per scope | `adapters/store_graph_duckdb.py` |
| SQLite provider | `runtime_contracts.graph.sqlite_provider` (runtime-contracts) |
| `graph.closure` capability, registered with `register_graph_closure(registry, binding)` | `planner/graph_strategy.py` |
| Measured cost of local graph providers | `costmodel/graph_stats.py` |
| Router slots `property_graph=` (cypher/gremlin) and `graph_closure=` | `adapters/store_router.py` |

```python
reg = CapabilityRegistry.from_rules()
retr = GraphClosureRetriever(provider, scope, query="dependents_of")      # a named, parameterized, bounded query
register_graph_closure(reg, retr)                                           # a capability, not a stage
router = HopRouterRetriever(single_hop=docs, graph=hippo, graph_closure=retr)
rt = ContextRuntime(models=models, retriever=router, candidates=RegistryCandidateGenerator(reg))
```

`scope` is a `GraphScope` (tenant plus registration or owner), a mapping `tenant -> scope`, or a function `tenant -> scope | None`.
A tenant without a graph is never offered the strategy. The port is scope-only; per-principal authorisation is not part of it.

## What is claimed, and what is not

| Statement | Meaning | Not |
|---|---|---|
| `exact` | The traversal was exhaustive within its bounds over the edges **stored**. A result cut by `max_nodes`, depth (with edges left), the timeout, the token budget, the edge cap or by `top_k` is not exact. | That the stored edges are right, or that every edge in the sources was extracted. |
| `complete` | `exact`, no seed is unknown to the graph, and every contributing source version reports `complete` extraction for every requested relation type. A missing record is `unknown`. | That the extractor's coverage claim is true: it is recorded, not verified. |
| `semantic_verification: not_claimed` | Present in every receipt and trace record. | Anything about whether an edge is true. |

The planner keeps the two apart:

* **Planning.** With `require_exact` / `require_complete`, a plan is eligible only if the bound provider *declares* `exact`
  (a named query that declares it, or `declare_exact=True`); for `require_complete` it must also declare `coverage`. This is a
  statement about the provider, not about the data.
* **Execution.** The result decides. `require_complete` needs `receipt.complete`; `require_exact` needs `receipt.exact`. A result
  that fails is **demoted**: planning runs again with `graph.closure` excluded, and the next-cheapest feasible plan is built. If none
  exists the run returns a typed `Limitation` (`incomplete_evidence` for an unmet exactness/completeness requirement,
  `no_eligible_plan` otherwise). A graph that is exact but not complete satisfies `require_exact` and says it is incomplete.
* **Failure.** A provider error, or a question that names no node of the graph, demotes the candidate the same way. Nothing falls
  back silently: every demotion is a `graph` span with its reason, and in `Trace.extra["graph"]["demotions"]`.

## Routing

`graph` -> the reasoning-graph retriever (HippoRAG / SimGraph); `cypher` / `gremlin` -> a `property_graph` retriever that declares the
method; `graph.closure` -> the `graph_closure` retriever. A graph-family method with nothing bound fails loudly
(`UnboundRepresentationError`) or abstains with `on_unbound="abstain"`. Before this change `cypher` and `gremlin` fell through to the
document retriever, so a graph backend bound to them was bypassed and a `cypher` plan was answered by BM25. The planner does not
plan a graph-family method that has no binding (`router.is_bound`). The SQL providers implement neither `cypher` nor `gremlin`,
register no capability named like them, and the closure retriever never declares them.

## Plan cache

`KEY_SCHEMA` is `v3-graph`. A plan that reads a graph records `plan.extra["graph"]` (provider id, snapshot id, named query, edge count)
and `build_key(..., graph="<provider>:<snapshot id>")` adds it to the plan's sources, so a changed graph (an edge added, a coverage
record changed) is a different key and the old plan is not replayed. `_may_replay` asks for the snapshot again and refuses a cached
plan whose recorded snapshot is no longer the graph's. Plans that do not read a graph are unaffected by what happens to one. All
persisted keys of an earlier schema are unreachable by design.

## Cost model

The hard-coded graph priors (recall 0.92-0.93, +$0.03, +5 s) stay for `graph` (HippoRAG: LLM extraction + Personalized PageRank) and
`cypher`/`gremlin`. `graph.closure` is priced from observations keyed **(provider, query kind, depth bucket, graph size bucket)** held
in the existing `CostProfile`, fed by `HeuristicEstimator.observe` from the `graph` span of each executed trace:

* latency: the measured mean of the traversal; dollars: zero (a local provider makes no paid call);
* recall: the **only** learned quality signal is the fraction of runs whose evidence passed verification, blended with the neutral
  prior as 5 pseudo-observations. Runs without a verification step teach nothing about quality;
* cold start (`costmodel/graph_stats.COLD_START`): 1.0 s, $0, recall 0.70, which is the planner's default for a method it knows nothing
  about, **not** a claim that a graph retrieves 70% of anything. A question that is not graph-shaped gets the same mismatch discount as
  any specialist method.

## Trace

For every request that uses or demotes the strategy: provider id, snapshot id (and the plan's), named query, a digest of the
parameters (never the parameters: the seeds are in the question), `exact`, `complete`, truncation reasons, gaps, edge count, timing,
`semantic_verification: not_claimed`.

## Limits

* The seeds are the question's tokens that are nodes of the graph (exact match) unless a `seed_resolver` is given; there is no entity linker.
* The DuckDB provider scans the edge table once per traversal and has no read-only handle (one connection, statements are constants);
  `expire` is a logical delete there; `drop` is file deletion in both providers, not a secure wipe.
* The strategy is only offered by the registry candidate generator; the rule generator never enumerates it.
* Nothing here is a benchmark: no claim that the graph improves answers or is faster than document retrieval.
