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
| `DuckDBGraphProvider`: the same port over one DuckDB file per scope, including `Node.value` (a `node_values` table keyed by node id, as in the SQLite provider) | `adapters/store_graph_duckdb.py` |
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

## Approximation is explicit

`Constraints.allow_approximation` (default `False`; part of the plan-cache key only when set). When graph.closure cannot be used (provider
failure, no node of the question in the graph, the graph moved twice, a result that is not what the request needs) and the request does
**not** require exactness:

* `allow_approximation=False`: a typed `Limitation` (`no_eligible_plan`, detail `approximation_not_permitted`). No other retrieval runs.
* `allow_approximation=True`: the substitute is **planned** (`plan.extra["approximation_plan"]` names it before anything runs), and when it is used the
  trace has an `approximation` span and `Trace.extra["graph"]["approximation"]`: `substitutes: graph.closure`, `with: <method>`,
  `exact: false`, `complete: false`, `semantic_verification: not_claimed` and the statement
  `APPROXIMATE: <method> retrieval substituted for graph.closure (<reason>); the answer is not exact and not complete, and nothing here verifies it semantically`.
* A request with `require_exact` / `require_complete` is never approximated (the flag is ignored): the next exact plan, or a typed `Limitation`.
* `cypher` and `gremlin` are never substituted for by anything, silently or otherwise: the router has no approximation path.

## One answer, one snapshot

| Event between plan and execute | What happens | Tested on |
|---|---|---|
| a commit (the graph's snapshot id changed) | planned again once against the graph as it is; the trace records `snapshot_changed` / `replanned` with both ids; a second move demotes the candidate (Limitation, or an approximation if allowed) | scripted graph, memory, SQLite, DuckDB |
| the graph is dropped (revocation) | `provider_error` (`ScopeNotFound`), demotion, never a stale answer | memory, SQLite, DuckDB |
| retention expires evidence (clock passes the window, `expire()` not yet run) | the snapshot moves (expired edges are not live), the cached plan is not replayed, the execution finds no node or a moved snapshot: Limitation, never an expired hit | memory, SQLite, DuckDB |
| an edit during the read | the read finishes on the snapshot it began on (single read transaction); receipt, hits and `snapshot_id` agree; the next plan sees the new snapshot | SQLite, DuckDB |
| per-seed queries reading different snapshots | refused (`GraphSnapshotMoved` -> `snapshot_changed`) | memory, SQLite, DuckDB |
| hits of one answer naming different snapshots | refused | scripted graph |

Limits: seed resolution reads the graph (one `get_node` per candidate token) before the traversal, so an edit between those reads and the traversal
can change which nodes resolve - it cannot mix snapshots in the evidence, and the answer carries the traversal's snapshot. The plan cache stores plans,
not results; there is no result or context cache in Context Runtime, so nothing else can serve a stale graph answer. The reference provider holds one
lock for a whole read, so it has no concurrent edit to observe. The snapshot id covers edges, review status and coverage, not node labels.

## Release plan: from the pinned revision to a release tag

Today CI installs runtime-contracts at the head commit of runtime-contracts #48 (`RUNTIME_CONTRACTS_REV` in `.github/workflows/tests.yml`, mirrored in the
`graph` extra of `pyproject.toml`) and sets `CR_REQUIRE_GRAPH_TESTS=1`, so the graph tests execute and a missing module is an error, not a skip.
To move to a release (nothing below is done yet):

1. Merge runtime-contracts #47, retarget #48 to `main`, merge it.
2. Cut a runtime-contracts release that contains `runtime_contracts.graph` (next `0.3.x` per its `docs/RELEASE_DISCIPLINE.md`), tag it, and confirm the tag
   resolves: `pip install "runtime-contracts @ git+https://github.com/redevops-io/runtime-contracts.git@<tag>"`.
3. In this repository, one commit (prepared on branch `chore/graph-pin-release-tag`, not merged and gated on step 2): set `RUNTIME_CONTRACTS_REV`
   in the workflow and the `graph` extra in `pyproject.toml` to the tag. The guard test already accepts a sha or a `vX.Y.Z` tag, requires both pins to
   be the same, and checks the installed revision against `direct_url.json`. Run CI and check the graph tests still report no skips.
4. Merge this PR after (3), so `main` never pins an unreleased commit.

## Parity with the Go engine (context-runtime-go)

| Area | Python today | Go today | Gap | Status |
|---|---|---|---|---|
| Unknown method string | `UnknownRetrievalMethodError` (or `[]` with `on_unbound="abstain"`); never the document retriever | `SearchE` -> `ErrUnroutableMethod`; `Search` abstains (nil) | none | **fixed in both** (this PR; context-runtime-go `feat/graph-routing-parity`) |
| cypher / gremlin / graph.closure | no binding -> `UnboundRepresentationError`; a `property_graph` retriever must declare the method; never advertised by the SQL providers | no constants, no providers: `ErrUnroutableMethod`; never advertised | Go has no graph provider | routing fixed in both; provider **not done** (Go consumes a sidecar; follow-up) |
| Unbound analytical (sql, mongo, elastic, logs, api) | raises (or abstains) | sql, api, logs: `ErrUnboundMethod` (api/logs used to fall to BM25); mongo/elastic are not Go methods -> `ErrUnroutableMethod` | none | fixed in Go |
| Runtime reaction to an unservable method | planner prunes unbound graph-family candidates; execution raises | `BuildContext` turns the error into a typed `no_eligible_plan` limitation | Go does not prune at planning time | partly fixed; planning-time pruning **not done** |
| Capability discovery | per-method `method_capabilities`, `is_bound`, registry `Capability` with `available` / `step_params`, `coverage` and `exact` declared separately | router-level `Info().Capabilities` ("exact" when an analytical arm is bound); no per-method answer, no `coverage` | per-method discovery missing in Go | **not done** |
| exact vs complete | planning needs `exact` (and `coverage` for graph); execution checks the result (`exact`, `complete`); typed `incomplete_evidence` | planning needs router-level `exact`; execution: empty -> `empty_exact_result`, `at_row_cap` -> `incomplete_evidence` | Go has no graph completeness (no provider) | analytical parity holds; graph **not applicable** |
| Plan-cache key | schema `v3-graph`: intent, source name:version fingerprint, tenant, permissions, sensitivity, constraint envelope (incl. exact/complete/approximation), graph provider + snapshot | `bucket|normalized|text` (+ exact flags); default `NullPlanCache` (never replays); no sources, tenant or graph | the Go key cannot tell two tenants, two source versions or two graph snapshots apart | **not done**: safe only because the default cache never replays; must be fixed before any replaying Go cache exists |
| Replay re-validation | policy re-asked **and** graph snapshot re-asked | policy re-asked | snapshot (n/a without graph) | graph part not applicable |
| Plan vs execute snapshot | replan once, then demote; mixed snapshots refused | n/a | n/a | not applicable |
| Approximation | `allow_approximation` explicit; planned, named, traced; never for exact requests | none; `representation_fallback` marker only | flag missing | **not done** (no graph strategy to approximate) |
| Measured graph cost | observations keyed (provider, query kind, depth, size); HippoRAG prior kept for `graph` | static priors only | n/a | not applicable |
| `representation_fallback` marker | present | present | none | at parity (earlier PRs) |

## Limits

* The seeds are the question's tokens that are nodes of the graph (exact match) unless a `seed_resolver` is given; there is no entity linker.
* The DuckDB provider scans the edge table once per traversal and has no read-only handle (one connection, statements are constants);
  `expire` is a logical delete there; `drop` is file deletion in both providers, not a secure wipe.
* The strategy is only offered by the registry candidate generator; the rule generator never enumerates it.
* Nothing here is a benchmark: no claim that the graph improves answers or is faster than document retrieval.
