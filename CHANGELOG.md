# Changelog

## Unreleased

## 0.7.5 — 2026-12-22

Notes: [docs/release-0.7.5.md](docs/release-0.7.5.md).

### Added
- Optional PDF fallback through a separately supervised Docling worker (#157). `context_runtime.ingest.docling` holds a
  byte-only client (`Worker`, one private Unix socket per trust boundary, no paths or credentials sent) and
  `AdaptiveExtractor`, which calls the worker only when the caller's own native extractor reports `no_text_layer`. Every
  other native outcome (refusal, encryption, limits, malformed input) is kept. A conversion is accepted only with status
  `ok`, the SHA-256 of the bytes sent, the model asked for, a parser identity, non-empty text and a `DoclingDocument` with
  pages. The worker (`deploy/docling`) is a POSIX process with no network listener, lazy model slots, request, time and
  sampled-memory limits, and cleanup on cancellation or shutdown. Nothing is wired in by default, and no model, Docling,
  MLX or Torch dependency is added to the package.
- A pinned synthetic Mac harness comparing native and Docling PDF extraction (`benchmarks/docling_v2`, #156), with an
  illustrative evidence card (`docs/evidence/cr_docling_smoke.yaml`). Benchmark only.
- Typed semantic quantities resolved before a tool is invoked: cash flows, balances, calendar values, price bases and
  changes are kept apart (`context_runtime.execution.quantities`, #155).
- Capabilities resolved by outcome contracts, and independent scenarios composed, for callers with preauthorized
  capability catalogs: all required outputs and supplied inputs are enforced, state stays isolated and unconditional
  graphs are ordered (#154).

## 0.7.4 — 2026-12-15

Notes: [docs/release-0.7.4.md](docs/release-0.7.4.md).

### Security
- `fit_calibration` writes the single chat tenant's map to `CR_CALIBRATION_PATH` when that is set, the path the control
  plane loads it from; `CR_CALIBRATION_PATH` is now documented. `GET /learning/status` no longer lists a learned-state
  file as quarantined once it has been loaded (after an approval, say), and reports each tenant's learners (bandit,
  quality ledger, calibration map) with their own `loaded`/`quarantined`, its `scope_ref`, and whether any loaded state
  is `in_scope`. `/librechat/explain` adds `learned_state.quality_ledger` and `learned_state.evidence_here`. Approving a
  calibration map starts a new learning scope (it is part of the reward definition), so a policy learned before it no
  longer decides; status now shows that as `in_scope: false`.
- Serving with a frozen learned policy no longer copies the whole quality ledger on each request: whether a context has
  evidence is read from that context only. Only observations for the strategies the tenant declares now count as
  evidence; a loaded file's arm or ledger choice that is no longer declared does not (it used to let the first declared
  arm be served on its optimistic prior, shown in EXPLAIN as a learned reward). `suggest()` counts quality-ledger evidence
  when quality routing is on, as `retrieve` does.
- A frozen bandit serves only an arm with evidence. Where a context had observations for some declared arms, an arm
  never observed there could still win on its optimistic prior (1.0 against a learned 0.9): retrieve and suggest served
  it and EXPLAIN called it "highest learned reward (1.0)" with n=0. While frozen, `EpsilonGreedyBandit` now ranks only
  arms with at least one observation when there is one (with none, the rule is unchanged, and the chat tenant serves its
  fixed default). A caller allowed to learn still tries unseen arms first; a read-only caller (one that may not change
  learned state, such as an anonymous or reader key) is served the best observed declared arm even while learning is on,
  because its outcome is never learned. EXPLAIN calls an arm with no observation "not yet observed",
  never learned, and its `selection` names what decided: `quality` only when the quality ledger named the arm, `greedy`
  when the bandit did (as the decision record's `exploit` says). The bandit and the quality ledger share one rule for an
  observation (`learning.ledger.is_observed`: a count of at least 1), so a fractional count below 1 is evidence nowhere:
  not in `observed()`, `best()`, `/learning/status` `in_scope`, or the plan optimizer's frozen tier.
- `python -m context_runtime.scripts.fit_calibration` saves the map for one tenant. Since calibration maps became
  tenant-scoped, the control plane loads only a map fit for the tenant that loads it, but the script still saved maps
  without a tenant, so every map it wrote was quarantined. It now writes `scope.tenant` into the header: the single chat
  tenant (`CR_SHIM_MODEL_ID`) by default, or `--tenant NAME` for a `CR_TENANTS` tenant, whose per-tenant log and map
  file names it then uses. Its output says the map must still be approved before the service loads it.
- Learned state is versioned and approved, and anything else is quarantined.
  - Bandit policies, quality ledgers and calibration maps are now written with a versioned header: format, schema
    version, kind, creating version, scope (learner, tenant) and approval status. A learner writes `unapproved`; an
    operator approves with `python -m context_runtime.learning.admin approve <file> --by NAME --apply`.
  - A file without the header (every file written before this change), an unreadable one, or one of another kind, schema
    or scope is quarantined. It is not loaded and is left in place byte for byte (an unreadable policy used to be
    renamed). Nothing is written over it, its ledger included, and it is reported in the log and by the new admin route
    `GET /learning/status`. `/librechat/explain` shows `reward.learned_state`. A learner that learns over a quarantined
    file logs once, at error level, that it is learning in memory only.
  - Calibration maps are scoped to the tenant they were fit for (`CalibrationMap.save(path, scope={"tenant": ...})`); the
    control plane loads only its tenant's map.
  - The control plane loads only approved files. With `CR_FROZEN_POLICY=learned` and no approved state, it serves the
    fixed default strategy and logs that it did.
  - **Behaviour change:** learned-state files from earlier versions are no longer loaded anywhere. To continue a research
    run, approve the state it wrote, or start from a new state directory.
- The control plane's `CR_LEARNING_FROZEN` now fails closed. It learns only when the setting is explicitly `0`, `false`
  or `off`; unset, empty or any other value means frozen. The mode in effect is logged once at start-up with the reason,
  and shown by `GET /learning/status` (`learning_mode`, `learning_mode_reason`). The service passes its mode explicitly
  to every learner it builds and every request it serves, instead of relying on the library's default.
  **Behaviour change:** a research or learning deployment must now set `CR_LEARNING_FROZEN=0`. The library keeps its
  permissive default (unset means learning) and gains an opt-in `EpsilonGreedyBandit(..., frozen=True)`.
- `CR_FROZEN_POLICY` now fails closed. Unset, it means `default` (the fixed default strategy, no learned file read) where
  it meant `learned`. Serving learned state while frozen needs an explicit `CR_FROZEN_POLICY=learned`.
- A read-only credential can no longer change learned state. A chat or retrieval request made with a tenant key from
  `CR_TENANT_KEYS` used to update the bandit policy, the quality ledger, the cost-model statistics and the calibration
  rows whenever learning was on (`CR_LEARNING_FROZEN=0`, for example in adaptive research). Learning is now authorized by
  the credential as well as by the switches: only the control-plane key, and keys listed in the new `CR_LEARNING_KEYS`,
  may change learned state. Any other request runs as if learning were frozen, and so does the background learning it
  queues. Evaluation records (`CR_DECISION_LOG`) are written as before. A deployment that runs research over traffic
  carrying a tenant key must now list that key in `CR_LEARNING_KEYS`.
- `GET /memory/fact` and `GET /memory/changes` need the control-plane key. They were `reader` routes, so any tenant key
  could read every fact-store namespace, including one written for another consumer. The fact store's namespaces are not
  tied to tenants, so a tenant key cannot be scoped to some of them; it is now refused (`401`). Writing already needed the
  control-plane key.

### Changed
- **API change: `ContextRuntime.plan()` no longer decides.** It is now a read-only inspection, as SPEC §9 always
  required. The real decision is the new `ContextRuntime.decide()`, which `run()` uses.
  - With an online optimizer (`learning=True`), `plan()` returns the greedy candidate. It never explores and logs no
    decision. The plan is marked `extra["bandit"]["executed"] == False`.
  - `plan()` no longer writes the plan cache, with any optimizer. It may still return a plan that `decide()` cached.
  - Code that runs `plan()` → `build_context()` → `execute()` on a learning runtime must call `decide()` instead of
    `plan()`. Learning from an inspection plan is refused: `execute()` raises `NotADecision` before running anything,
    and so does `BanditOptimizer.learn_from_plan()`. `execute(..., learn=False)` still runs such a plan, to measure it.
  - With the default (knapsack) optimizer, `plan()` and `decide()` choose the same plan; only the cache write moved to
    `decide()`.
  - `ContextRuntimeSkillStore.assembled_context` (sidekick) serves the context it builds, so it now calls `decide()`.

### Fixed
- The chat tenants' learned evidence is now scoped. The bandit and the quality ledger learned per coarse query bucket
  only, so a tenant reconfigured with another upstream model, corpus, judge or reward definition went on deciding, and
  learning, from evidence gathered under the old one. Every tenant the control plane builds now
  learns in a `LearningScope` (`context_runtime/learning/scope.py`: model fingerprint, prompt, strategy set, workload,
  corpus digest, authorization boundary, reward definition), and its context keys are prefixed with the scope's ref.
  Learned files written before this change are kept but never read by a scoped tenant. With `CR_FROZEN_POLICY=learned`,
  each request whose context holds no learned evidence under the tenant's scope is served the fixed default (missing
  evidence is not a match), and the log says so once per scope. Quality-ledger evidence counts only with
  `CR_QUALITY_ROUTING=1`. New: `CR_LEARNING_MODEL_FINGERPRINT`,
  `CR_CORPUS_VERSION`, and `LibreChatTenant(learning_scope=...)`. That is a different thing from a learned-state file's
  header `scope` (which learner and tenant the file is for). A policy file's header also names the learning scope its
  latest learning was in (`scope.learning_scope`); this is for an operator and is not checked at load.
- Feedback now has one meaning per decision. A turn could be rewarded up to three times (the judge's score, `kept`, and
  `kept` again on a resend), all as separate observations, and implicit signals joined to a decision through the request
  text. `/librechat/retrieve` returns a `decision_id` (except in the standard mode, whose response is unchanged), which
  `/librechat/judge` and `/librechat/feedback` accept. Each decision has one reward, from its highest-precedence outcome
  kind (judge < implicit < explicit). A repeat is a no-op, a new value corrects the old one
  (`LibreChatTenant.correct_outcome`), and `revoke_outcome` withdraws one. Pending is not zero, and outcomes may arrive
  late and out of order within a window (7 days by default). A decision that closes without one is recorded as
  `CENSORED`. Outcome records gain `outcome_kind`, `event` and `event_kind`; the schema stays `cr.decision-log/1`. The
  bandit gains `retract`, and its ledger a `retract` op that `rebuild` honours. Only an observation still in the learned
  state is retracted: one already removed by an operator's reset or rollback, or by retention, is a counted no-op
  (`stale_retractions`), so a revocation never takes out later evidence. EXPLAIN keeps `context_key` as it was and
  shows the scope as `scope_ref`.
- Learned state is no longer kept forever. A learned context not changed for `CR_LEARNING_MAX_AGE_DAYS` (default 90,
  at most 365) is forgotten and recorded as a ledger `reset` from source `retention`. The age comes from the ledger,
  never from the file's modification time. Retention is suspended while frozen, so a frozen policy is served unchanged.
  `EpsilonGreedyBandit(max_age_s=...)` is off by default outside the control plane. `QualityLedger(frozen=...)` gives
  the quality ledger an instance kill switch like the bandit's; the control plane passes its learning mode to it.
  A context past its retention reads as never observed everywhere a policy is shown, without anything being forgotten
  by reading. `/librechat/explain`, `/librechat/compare`, `suggest()` and `policy()` therefore agree. Compare and
  suggest now show the arm EXPLAIN shows: the fixed or quality-routed strategy, else the bandit's greedy arm. Before,
  compare showed the bandit's stored best, stale or not, and fell back to the second declared strategy.
- The chat tenant's ε-greedy draw now records the probability it served with. In learning mode its decision records said
  `p: null`, so no chat log could support an off-policy estimate, although the probability is known: the draw explores
  uniformly over all strategies, the greedy one included, so the greedy one has 1-ε+ε/m and each other ε/m.
  `EpsilonGreedyBandit.choose(ctx)` returns the arm with that probability and draws exactly as `select` does, so seeded
  runs make the same choices. Decision records, from the chat tenant and from `BanditOptimizer`, now carry
  `propensity_status: EXACT`. `propensity_status()` honours a recorded `UNAVAILABLE` or `INVALID`, and rejects a `p`
  outside (0, 1]. `offpolicy_estimate(..., on_ineligible="refuse")` raises `IneligiblePropensity` instead of leaving such
  rows out. Records written before this change keep `p: null` and stay excluded; their probability is never
  reconstructed.
- The learning kill switch (`CR_LEARNING_FROZEN=1`) now stops every learning path, not only the bandit's. Calibration rows
  (`CR_CALIBRATE=1`) and the chat tenant's per-passage judge were gated only by the caller's credential, so a frozen tenant
  serving the control-plane key still appended rows a calibration map is fit from. `CalibrationLog.append` now refuses
  while frozen, and the tenant skips both. The cost-model statistics and graph-provider observations
  (`HeuristicEstimator.observe`) stop too, also on `ContextRuntime.execute`. A frozen bandit writes nothing, its start-up
  ledger entries included (`save()` and the baseline). The background learning job skips the judge while frozen unless
  evaluation records are on. With `CR_FROZEN_POLICY=default` the vibexgen planner and the module fleet's tenants read no
  learned file either; the mode is decided before the fleet stands its tenants up at start-up. What the switch leaves on (evaluation records, the cost-model statistics read for
  `explain`/`simulate` intervals, operator reset and rollback, traces) is listed in `docs/chat-demo-learning-modes.md`.
- Inspection is read only. `ContextRuntime.plan()`, `explain()` and `simulate()`, and `LibreChatTenant.explain()`, ran the
  online optimizer's real selection: each call drew from its random generator (changing the next real decision), could
  return an exploratory pick shown as the chosen plan, and wrote a decision record for a plan nobody executed. Reading a
  learned value also created the context it read, and `explain(analyze=True)` fed its measuring run into the learner and
  the cost-model statistics. They now read only: they report the candidate the current policy would serve without
  exploring, labelled `mode: "inspect"`, `executed: False` and without a selection probability (`/librechat/explain` adds
  `decision.executed`, `decision.selection` and a `status` per candidate). The new `ContextRuntime.decide()` is the real
  decision, and `run()` uses it. Inspection writes nothing at all, the plan cache included: only `decide()` caches a plan,
  with any optimizer.
- `BanditOptimizer` (`ContextRuntime(learning=True)`) no longer compares a cost-model score with a learned reward. An
  untried plan was ranked by `PlanScore.total`, a utility on its own scale (roughly -3.4 to 1.7), against the learned mean
  reward (in [0, 1]) of the plans already tried. The first plan observed usually beat every untried one, and greedy locked
  onto it. The greedy rule is now lexicographic. While learning, every eligible plan is tried, in cost-model order,
  before learned means decide among them (forced initial exploration). A plan served `forced_attempts` times (default
  `FORCED_ATTEMPTS`, 10) without any reward arriving (its execution failed, the data-use guard skipped learning, or the
  feedback is late) then ranks below the plans that have a reward, so a plan that never yields a reward is not served
  greedily for good. While frozen, plans with a reward rank above the others, and with no reward at all the cost model
  decides as before; a frozen selection counts no attempt. The logged probabilities are unchanged (1-ε for the greedy
  plan, ε/(m-1) for each other) and stay exact. On the frozen selector benchmark (`eval/selector`, synthetic) the change
  is worse in no scenario for any of its three configurations, under either prior.
- The chat tenants' evaluation records (`CR_DECISION_LOG=1`) now keep to their retention while the control plane runs.
  Expired records were purged only at start-up, so a long-running process kept them past `CR_DECISION_LOG_MAX_AGE_DAYS`.
  They are now purged at least once an hour.
- The retention of those records follows a fixed policy: 30 days by default, up to 90 days only with a complete
  authorization (`CR_DECISION_LOG_RETENTION_AUTHORIZED_BY`, `_AUTHORIZED_AT` as ISO-8601, `CR_DECISION_LOG_RETENTION_REASON`),
  never more. The control plane refuses to start with a retention over 90 days, over 30 days without the authorization,
  or one that is not a whole positive number of days. Before, any number was accepted, including an unbounded one. The
  effective retention and its authorization are logged at start-up and shown in `/librechat/explain` under
  `reward.decision_log`.
- `CR_DIVER=1` no longer passes silently when the DIVER temporal arm cannot be built. Without the `rag` extra
  (redevops-rag, sentence-transformers, the bge model) the control plane used to drop the arm and answer `temporal`
  queries single-hop while the deployment still said `CR_DIVER=1`. Start-up now fails with `DiverUnavailableError`
  naming the cause. An empty DIVER index, which still falls back to single-hop until the corpus is indexed, is logged
  once. A tenant whose corpus is sharded (`shards(...)` in `CR_TENANTS`) has no DIVER route, since its shards replace
  the router; with `CR_DIVER=1` that is now logged at start-up. Without `CR_DIVER` nothing changes.
- The learning kill switch now stops everything a chat tenant learns. With `CR_LEARNING_FROZEN=1`, `LibreChatTenant`
  stopped updating its bandit, but kept updating and writing its quality ledger and the cost-model statistics on every
  turn. Now the quality ledger refuses observations while frozen (`QualityLedger.observe`), and a frozen chat tenant
  leaves the cost-model statistics alone. A frozen tenant with quality routing exploits what the ledger learned instead
  of exploring an arm whose count can no longer grow.

### Added
- The DIVER temporal arm reports what each search did. Every hit it returns carries `meta["diver"]`: `rounds` (the
  question plus one per sub-query), `subqueries`, `expand_calls`, `rerank_calls`, `upstream_calls` and `elapsed_ms`.
  `/librechat/explain` and `/librechat/compare` show it on the `temporal` rows, so a deployment can check that DIVER
  ran more than one round and count its reasoning calls without changing any setting. A `temporal` row without it came
  from the single-hop fallback. Prompts and model outputs are not kept.
- `CR_FROZEN_POLICY` in the control plane: `default` (also when unset; see Security above) serves the declared default
  strategy while frozen and reads no learned file (bandit policy, quality ledger, calibration map), leaving existing files
  untouched, and `learned` serves the saved, approved policy, frozen. It has no effect while learning is on.
- Opt-in evaluation records for the chat tenants (`CR_DECISION_LOG=1`, with a required `CR_DECISION_LOG_SALT` and
  `CR_DECISION_LOG_MAX_AGE_DAYS`, default 30). Each turn writes a decision record, and each judgment or implicit signal
  writes an outcome record, in the decision-log format. These are records only: no policy is updated.
- The chat demo compose file defaults to the standard mode: `CR_QUALITY_ROUTING=0`, `CR_LLM_JUDGE=0`,
  `CR_LEARNING_FROZEN=1`, `CR_FROZEN_POLICY=default`, and the state directory comes from `CR_STATE_DIR` (default `/data`).
  The three modes are described in [docs/chat-demo-learning-modes.md](docs/chat-demo-learning-modes.md).

## 0.7.3 — 2026-12-12

Notes: [docs/release-0.7.3.md](docs/release-0.7.3.md).

### Fixed
- The off-policy estimate now leaves out rows it cannot trust. `offpolicy_values` weighted every row, and read a row
  without `p` as `p = 1`, so a probability logged by an earlier revision, or none at all, counted as if the choice had
  been certain. It now uses only rows that `propensity_status` calls `"valid"`. `optimizer.online.offpolicy_estimate`
  returns the same values together with how many rows were used and how many were skipped as `"invalid"` or
  `"missing"`. `include="all"` gives the earlier numbers, only to reproduce them.
- `OutcomeEvent` no longer claims a propensity it does not have. `p` defaults to `None`, and `OutcomeEvent.from_plan`
  records `None` when the plan carries no bandit probability; before, both recorded `1.0`. Stored events load as
  before.

### Added
- Decision logging for the online selector, off by default (`optimizer.decision_log`, `BanditOptimizer(decision_log=...)`,
  [docs/decision-log.md](docs/decision-log.md)). Each decision is recorded before it is served: a random id, a digest
  of the context (never the context; salted with a secret when one is given), the eligible arms with their cost-model prior and learned `(n, mean)`, the
  served arm with `p`, `p_candidate`, `p_basis`, ε, discount and the kill-switch state, and a policy version. Outcomes are
  joined by id: `PENDING` (no outcome; never a zero reward), `UNVERIFIED`, `VERIFIED_SUCCESS`, `VERIFIED_FAILURE`, or
  `CENSORED` (with a reason). Optional shadow candidates record what another ε would have served, from their own random
  stream. Reference stores (memory, JSON Lines) apply a retention limit and delete by tenant or by decision. Choices are
  unchanged with logging on: a seeded run serves the same plans with the same `p`. A failing sink never reaches serving;
  it is counted and logged once. `learning=True` does not turn logging on, and the kill switch does not turn it off.
- Provider data-use enforcement (`context_runtime.policy`, docs/PROVIDER_DATA_USE.md): a deterministic `decide()` over a tri-state per
  dimension (ALLOWED / RESTRICTED / PROHIBITED / UNKNOWN, UNKNOWN denies), provenance labels that travel with hits and only tighten
  (derived data inherits the strictest input), and `DataUseGuard` wired into `ContextRuntime(data_use=...)`: provider data is checked
  before it reaches a model (typed `Limitation("data_use_denied")`), before an outcome enters the online optimizer, and before chat
  memory keeps a turn. Off by default; synthetic data is exempt and the receipt says so. `RunResult.provenance` carries the answer's label.
- `MCPClient` hooks for governed execution, all backwards compatible (`mount_mcp` and every existing call are unchanged):
  `discover()` returns the server's `initialize` result and its complete, paginated tool list (`MCPDiscovery`, typed
  `MCPToolDescriptor` with `fingerprint()`: a SHA-256 over name, title, description, both schemas and annotations, for
  pinning a tool and refusing it when it changes). `stdio(..., timeout=, max_response_bytes=)`, `http(..., timeout=,
  max_response_bytes=)` and `call_tool(..., timeout=)` bound the wait for an answer and its size. Failures are typed and
  still `RuntimeError`s with the same message: `MCPTransportError` carries `sent` (False = the request was never written,
  True/None = it may have been executed: the outcome is unknown), `timed_out`, `oversize`; `MCPProtocolError` carries the
  JSON-RPC `code` and `request_rejected`. `list_tools()` follows `nextCursor`. Every descriptor field, `readOnlyHint`
  included, remains the server's own claim and is never used to classify risk.
- `eval/selector/`: the frozen selector benchmark (`SPEC.json`, its committed SHA-256, synthetic `RESULTS.md`) and
  `eval/selector_eval.py`, which drives the real `BanditOptimizer`. It is the regression gate for any change to how the
  selector chooses (`eval/selector/README.md`). Not part of the installed package.

## 0.7.2 — 2026-12-11

Notes: [docs/release-0.7.2.md](docs/release-0.7.2.md).

### Fixed
- `BanditOptimizer.select` logged the wrong selection probability whenever two or more plans were eligible: ε/m + (1-ε) for
  the greedy plan and ε/m for an explored one, although exploration only picks among the other m-1 plans. It now logs
  1-ε and ε/(m-1). `p` is the probability of the logged arm (the sum over eligible candidates with the same plan key, which
  is what learning and `offpolicy_values` group by); `p_candidate` is that of the served candidate; `eligible` is m.
  Choices are unchanged: a seeded run serves the same plans as before.
- The learning kill switch (`CR_LEARNING_FROZEN=1`, or the bandit's `.frozen`) now stops `BanditOptimizer`'s exploration
  too, as `learning/registry.py` already stated; before, only learning stopped. A frozen decision is logged with
  `frozen: true` and probability 1.
### Added
- `p_basis` on the logged bandit record and on `OutcomeEvent` says what `p` means (`optimizer.online.P_BASIS`).
  `optimizer.online.propensity_status(row)` tells a usable probability (`"valid"`) from one logged by an earlier revision
  (`"invalid"`, unless it is exactly 1) or none (`"missing"`). Earlier records are classified, never corrected: they do
  not say whether two eligible candidates shared an arm.

## 0.7.1 — 2026-12-08

Notes: [docs/release-0.7.1.md](docs/release-0.7.1.md).

### Changed
- agent-harness is the optional `agents` extra instead of a base dependency. The base install needs only pyyaml; contract
  facts (`context_runtime.contracts`, with the `graph` extra) and the source verifier import and resolve without agent-harness.
  The `test`, `dev` and `control-plane` extras carry the same agent-harness pin, so those installs are unchanged.
- Without agent-harness, importing `context_runtime.tools` (and every module built on it: `integrations.*`,
  `compression.transcript`, `control_plane`) raises `ModuleNotFoundError` naming the `agents` extra; `exc.name` is still
  `agent_harness`.
### Added
- A CI job, "contracts (no agent-harness)", installs `.[graph]` only and runs `tests/test_contracts_without_agent_harness.py`.

## 0.7.0 — 2026-12-08

Notes: [docs/release-0.7.0.md](docs/release-0.7.0.md).

### Added
- Contracts: model-assisted reading (P5). A local model maps value sentences no rule read to contract slots at index time;
  every proposal is verified deterministically and sets a value only after a named person's signed, verified confirmation.
- Contracts: answers are checked against the stored documents before they are returned; each presenting fact is re-derived
  from the documents by the rules, and its decision must name every document of its family.
### Changed
- Contracts: amendments, statements of work, exhibits, schedules and notices are linked to their agreement from the forms
  real documents use (heading "… TO <agreement>", recitals described in words with a date, initials, contract ids in words);
  a reference that does not resolve to exactly one base keeps the document an unknown member and its figures withheld.
- Contracts: a part, subsidiary instrument or notice changes only the slots it names; another agreement between the same
  parties is left out only when it never refers to this one or its terms.
- Contracts: a bare "$" takes the family's one stated dollar currency or is withheld; date-named slots take date values.
- Contracts: a derived figure is withheld while an input it names changes, unless it is recomputed by reference.
- Contracts: revocation, expiry and withdrawal are read only from whole-sentence templates (runtime-contracts v0.3.20);
  precedence wording with a negation, exception, scope or time limit, and a heading with two signing dates, are withheld.
- Contracts: resolution never reads the wall clock; `link_scope(..., clock=...)` injects one.
- Contracts: a sentence no rule read that refers to an instrument of the contract, and a document of the reader scope that
  could belong to the contract but is not a member, withhold the slots they could change (fail closed).
- The `graph` and `context-state` extras pin runtime-contracts v0.3.20.
### Fixed
- Contracts: an effect phrase no longer makes the rest of its sentence count as read.
- Contracts: a document in another folder no longer makes the verifier drop every figure.
- Contracts: a genuine amendment in another folder is no longer set aside because its parties are spelled differently.
- Contracts: a derivation stated in another sentence or clause ("This amount is calculated as …") withholds the derived figure
  while an input changes.
- CI: the graph tests run once and are checked from the suite's report.

## 0.6.0 — 2026-12-06

Notes: [docs/release-0.6.0.md](docs/release-0.6.0.md).

- **Feature: dependency closure** (`context_runtime.context_planning`; [docs/dependency-closure.md](docs/dependency-closure.md)). `verify_dependencies` names every kept item whose dependency is not kept whole; `all_dependencies`, the budgeted `ExplicitEdgeClosure` provider and `dependencies_from_edges` (dependency maps from `aos.graph/v1` edges, with explicit orientation, `as_of` and a report of edges awaiting review). Pure logic; no optional extra needed. (#112)
- **Feature: `Node.value` in the DuckDB graph provider.** Valued nodes (the runtime-contracts `TypedValue`) are stored, re-checked on read, covered by `drop`, transactions and snapshot ids, and pass the `node_values` conformance check. The `graph` extra now pins runtime-contracts v0.3.19. (#113)
- **Feature: contract facts, rules-first extraction and deterministic verification** (`context_runtime.contracts`; [docs/contract-facts-extraction.md](docs/contract-facts-extraction.md)). Reads registered contractual documents into the runtime-contracts `x-contracts` graph items (instruments, families, provisions, defined terms, slots, assertions with typed values, changes, effects, conditions, precedence), each grounded in a verbatim span. Family membership rests on the instrument's own words; unresolved targets stay unresolved. `ContractIndexer` writes one registration's scope as a whole and re-reads changed documents only. Calls no model. (#114)
- **Feature: contract resolution** (`context_runtime.contracts`; [docs/contract-resolution.md](docs/contract-resolution.md)). `link_scope` links one reader's registrations; `resolve_events` decides a slot's status and value as of a date (ER-01 rules R1-R10 under the runtime-contracts chain rules); `resolve_context` returns the runtime-contracts `ResolvedContext` for the slots a question names or its passages show; `ReaderScopeResolver` binds every answer to one snapshot and raises `SnapshotChanged` rather than mix two. Every in-force fact of an amended contract carries the disclosed limit `UNRECOGNISED_WORDING`: an amending document that words a term differently, without change wording, may not be recognised. (#115)

- **Feature (opt-in): graph closure strategy** ([docs/graph-strategy.md](docs/graph-strategy.md)). Graph providers of the `aos.graph/v1` port (runtime-contracts `runtime_contracts.graph`, optional extra `graph`) as one more planner capability, `graph.closure`: `DuckDBGraphProvider` (bounded recursive CTE, drop = delete + remnant check), `GraphClosureRetriever` (any provider as a `RetrieverPlugin`; hits carry `meta.path`, `meta.snapshot_id`, `meta.completeness`, edge `version`/`content_hash`), registered in the `CapabilityRegistry` so `RegistryCandidateGenerator` offers it only when a graph is bound. `exact` and `complete` are separate: a result that is not what the request requires is demoted to the next-cheapest feasible plan or a typed `Limitation`, with the reason in the trace; `semantic_verification` is always `not_claimed`. The cost of a local graph is measured per (provider, query kind, depth bucket, graph size bucket), not priced like HippoRAG.
- **Fix (a graph method with nothing bound answered from BM25).** `cypher` and `gremlin` fell through `HopRouterRetriever` to the document retriever, so a graph backend bound to them was bypassed. A graph-family method with no binding now fails loudly (`UnboundRepresentationError`) or abstains with `on_unbound="abstain"`; the planner does not plan an unbound graph-family method. Behaviour change for a router that was relying on the fall-through.
- **Plan cache key schema `v3-graph`.** A plan that reads a graph records and keys on the provider id and the graph snapshot id, and replay re-validates the snapshot. Persisted keys of the earlier schema are unreachable (re-planned once).

- **Fix (an analytical question answered from document retrieval said nothing).** With no provider that declares `exact` for the planned method and no `require_exact`, the plan now carries `plan.extra["representation_fallback"]` (`detected`, `used`, `method`, `exact: false`, `reason`). Nothing about routing or answers changes; the same marker exists in the Go engine. With `require_exact` the request is still refused (`NoEligiblePlan`).

Notes: [docs/exactness-and-completeness.md](docs/exactness-and-completeness.md).

- **Fix (an exact aggregate was costed as a temporal or multi-hop question).** `HeuristicEstimator` tested the bucket before the analytical representation, so `hybrid` top-k retrieval outranked `sql` for questions that need a computed answer. The representation is now evaluated first. Behaviour change on the default path.
- **Fix (the retriever and the model were shown the plan-cache key as the question).** The normalised key is sorted and de-duplicated. Exactness-constrained requests, and any request with `Config.natural_question=True`, now carry the user's own question to the retriever and the reasoners. Other requests are unchanged.
- **Feature:** `Constraints.require_exact` / `require_complete`. Feasibility (a provider that declares the `exact` capability) is checked before cost; with none, `NoEligiblePlan` / a typed `Limitation`, never a silent top-k answer. Defaults are off and plan-cache keys are unchanged when they are off.

- **Feature: typed-operation provider** (`context_runtime.adapters.store_typed`). The application registers typed, exact operations (how to recognise a request, compute, render, and which facts the rendering is accountable for) behind the existing retriever seam; the module names no domain. It declares `exact` and `typed`, and falls back to a wrapped natural-language retriever.
- **Feature: narration verification** (`context_runtime.verification.narration`). A model's wording of typed results may not omit or change the attached facts (token-boundary matching, units, no figure absent from the structured result or the question); a failing narration is replaced by the structured rendering and the report says so (`RunResult.narration`, a `narration` trace span). Inert unless a provider attaches facts; `Config.verify_narration`.
- **Feature (opt-in): deterministic fast path** (`Config.fast_path`). With `require_exact`, a request that is analytical by the existing intent classification and resolves to typed calls that cover everything it asks for runs without plan selection, context construction or a model call (`RunResult.path == "fast"`). Anything else, any error, and any optimizer with a policy take the normal path.

## 0.5.2 — 2026-11-25

Notes: [docs/release-0.5.2.md](docs/release-0.5.2.md).

- **Self-Improvement Memory selection** (`context_runtime.learning.sim_select`): when an `agent-harness.sim/1` record does not fit a budget, a view that keeps every problem visible, every attempt and measured field of a shown problem, and the regression evidence that bears on the decision; the complete record is returned when it fits. No claim that a view is as good as the complete record.

## 0.5.1 — 2026-11-25

Notes: [docs/release-0.5.1.md](docs/release-0.5.1.md).

- **Fix:** an answer that failed the generation check was recorded in the learning stream as verified. (#102)
- **Security fix:** the compaction archive wrote whole tool outputs readable by every local account (`0755` directory, `0644` files). New directories are `0700` and files `0600`; existing ones keep their modes. (#102)
- **CI:** the geo demo image publishes from a version tag again; the `v0.5.0` tag published none. (#103)

## 0.5.0 — 2026-11-25

Upgrade notes: [docs/release-0.5.0.md](docs/release-0.5.0.md).

- **Security fix (a policy-rejected plan was executed).** When no candidate was both within the hard limits and permitted, `KnapsackOptimizer` and `BanditOptimizer` fell back to all candidates and served a rejected plan as feasible; a candidate over a hard limit was never shown to the policy. The fallback is now limited to permitted candidates, and `PolicyDenied` is raised when there are none. **Breaking:** callers with a policy must handle it. (#99)
- **Security fix (a cached plan was replayed against the policy).** `ContextRuntime.plan()` returned the cached plan whatever the policy now said, including one cached for another identity. A cached plan is replayed only if the policy permits it now. (#100)
- **Learning:** a ledger with provenance for the shared bandit, per-context rollback and reset, a kill switch, and a registry of every learner; a corrupt policy file is set aside, not overwritten ([docs/LEARNERS.md](docs/LEARNERS.md)). (#98)
- **Fix:** a reward that is not a finite number is refused, and a policy file poisoned by one is healed on load. (#97)
- **Fix (CrowdSec decisions tool showed simulated bans when the configured CrowdSec could not be read).** `crowdsec_decisions` fell back to its built-in sample feed on any failure of the live local API and answered `ok` with three made-up banned addresses. A configured CrowdSec that is unreachable, refuses the key or answers something that is not a list of decisions is now an error with no decisions; "no decisions" (`null`) is an empty list. The sample feed is used only where no CrowdSec is configured, and every row and line of it says `simulated`.
- **Vulnerability feeds: a failed feed can be told from an empty one.** `fetch_nvd`, `fetch_osv`, `fetch_osv_by_id`, `fetch_snyk` and `collect` take `errors=` (a list) and add one entry per feed that could not be read. Without it they answer `[]` as before, which is also what "no known vulnerabilities" looks like. Advisory and organisation ids are written into feed URLs as one path segment.

- **Security fix (`pure_read` could be claimed by code that leaves the process).** The check that proves an injected tool inert treated a name bound by an `import` inside the callable as visible, so `import subprocess` above `subprocess.getoutput(...)`, `httpx.request("POST", ...)`, `sqlite3.connect(...).execute("DELETE ...")`, `os.kill(...)` and a computed callee (`getattr(x, name)(...)`) were all registered as `read`. An import now makes its name visible only when the module is one of `INERT_MODULES`; reflective builtins (`getattr`, `__import__`, `eval`, `exec`, `open`, ...) and computed callees are opaque. A callable refused by this needs `delegated(...)`, as before for any other opaque callee. `tests/test_pure_read_local_imports.py`.
- **Security fix (runtime scan: the host that was checked was not always the host that was scanned).** The scope check read the host of `allowed.example:80@other.example` as `allowed.example`, while nuclei and ZAP were given `http://allowed.example:80@other.example`, whose host is `other.example`. One parse now decides both. A target with user information, a backslash, a blank or control character, a scheme other than http(s), or a host that is not a DNS name or an IP address (a leading `-` would be read by a tool as an option) is out of scope and no process is started for it.
- **Security fix (Salesforce account lookup).** `search_account` put the domain or name it was given into the SOQL text unescaped; the domain comes from a tool call. Both are now escaped as literals (quotes, backslash, and the `LIKE` wildcards), and `get_account` / `update_account` refuse an id that is not a record id before any request.

- **Breaking change (tool authorization): a Context Runtime tenant no longer starts without an authorization plane.** Every integration tenant and the module fleet resolves an authorizer at construction (`context_runtime/tools/authz.py`): an explicit `authorizer=`, else a plane installed process-wide with `context_runtime.tools.set_default_authorizer(...)` (what `agentic_os.app_gate.install_gate` does), else an explicitly declared local authority — `local_trust=True` with a written `local_trust_reason`, or `CR_LOCAL_AUTHORITY="<why this process is trusted>"`. None of the three raises `RegistryConfigurationError` at construction instead of denying every call later; `CR_LOCAL_AUTHORITY=1` is refused, because a value that carries no reason is how an allow-all switch reaches a production manifest. This follows agent-harness #33 (a registry with no authorizer denies everything) and #34 (a tool with no declared risk class is permitted by no grant).
- **Behaviour change (risk classes are declared, never inferred).** `mount_mcp(..., actions={...}, default_action="write")` and `AgentConsole.tool(..., action=...)` take the class from the integrator; `readOnlyHint`/`title` pass through as annotations and relax the **approval** gate only. An MCP server is not allowed to grade its own risk. `AgentConsole.validate()` is the start-up check that refuses to serve a console with no plane.
- **Behaviour change (the module fleet):** standing a module up with no plane no longer kills the process — `Fleet.up()` follows `AgentConsole`'s rule (`on_missing="deny_later"`), because the embedding application installs its gate a moment after import and a container that never answers `/health` is worse than one that denies. It warns once, and every tool call stays denied (`missing_authorizer`) until a plane exists. **`/status` looks identical either way** — that is what the warning is for.
- **Behaviour change (fleet actions of discovered modules):** a `CATALOG` action without a recorded class is still a start-up error, because this file wrote those names. An action inferred from a module the registry discovered at run time (e.g. `sidekick.coder`) is now registered **unclassified** — matched by no grant, so denied — with one warning naming it. Before this it was impossible to run a custom module at all, and guessing `read` for an unread action is the failure this migration removes.
- **Pin:** `agent-harness` `6b8ba3a` → `7e422f541f` (fail-closed authorizer decisions + `ToolSpec.action`). `Dockerfile`, `deploy/geo-demo/Dockerfile.aks` and `deploy/proxmox-demo/Dockerfile.contextruntime` move with it; `tests/test_container.py` / `tests/test_geo_image.py` fail if they drift apart.

- **Fix (Windows):** `JsonlExporter` appends each trace through `locked_append` (inter-process and in-process lock, one write, explicit newline, no per-trace `fsync`). A bare `open(path, "a")` loses lines when writers overlap on Windows, where the C runtime appends as seek-then-write. `locked_append` gains `durable=False`. The exporter waits at most 1 s for the lock; if it cannot get it the trace is dropped and one warning is logged per exporter. A test fails on any new lock-free append writer in the repository's Python code. **Visible differences:** a `<name>.jsonl.lock` sidecar file (0600) is created next to the trace file; in a read-only directory, or one holding a sidecar owned by another user, `export` now raises `PermissionError` where the bare append worked (the runtime and `MultiExporter` swallow exporter errors, so the trace is lost; one warning is logged); on Windows each line now ends in LF, where text-mode append wrote CRLF, so a trace file written by an older version and then appended to can mix the two (`splitlines()` and `json.loads` accept both).

Native Windows and macOS portability of the core library. Details and the verification status of each item: [docs/native-portability.md](docs/native-portability.md).

- **Breaking change (corpus identifiers and policy scopes, all operating systems):** a corpus reference whose path segment is a Windows device name (`con`, `prn`, `aux`, `nul`, `conin$`, `conout$`, `com0`-`com9`, `lpt0`-`lpt9`, case-insensitive, with or without an extension such as `nul.txt`) is refused: `POST /librechat/ingest` answers `400 {"detail": "invalid corpus reference"}`. These names were accepted on Linux and macOS before. The policy store stores a scope with such a name under `<name>~` (for example `con~/app.jsonl`; `con` and `con_` stay separate files) and shortens file-name components over 128 characters (`...~<digest>`); rules saved under the old file names are not found and nothing is migrated automatically.
- **Behaviour change (`Archive`):** a default `Archive()` (no directory given) now lives in a `TemporaryDirectory` that is removed when the archive is garbage-collected or the interpreter exits. Before, the `mkdtemp` directory and the archived tool outputs survived the process. Pass an explicit `directory` to keep them; an explicit directory is never removed.
- Explicit `encoding="utf-8"` for every text-mode file access and text subprocess call (the locale code page is no longer used); `tests/test_encoding_explicit.py` and a ruff PLW1514 step guard the common call forms.
- `NamedTemporaryFile` that is reopened by name uses `delete_on_close=False`; the ZAP work directory is removed after the report is read; the `json.load(open(...))` handle leaks are fixed.
- CI: Windows and macOS (Apple Silicon) test lanes next to the Ubuntu job; the test workflow also runs for pull requests of any base branch.
- `iter_corpus_files(root)`: one deterministic enumeration (NFC, POSIX-style labels, component-wise code point order) for every corpus scan; for NFC names the order is what `sorted(Path.rglob("*"))` gave on Linux. **Behaviour changes:** a single file passed as the root is now indexed by the text stores (it returned nothing before); NFD file names get NFC labels, ids and `filename` values; Windows junctions and other directory reparse points are not entered and are refused by ingestion; files that share a name get the same chunk id as before, and one warning now says so (the id format is unchanged so existing indexes stay valid).
- New `context_runtime/platform_services.py`: per-user state, config and cache directories (macOS Application Support and Caches, Windows `%LOCALAPPDATA%`, XDG on Linux), `atomic_write`, `file_lock`, `locked_append`, `ensure_private_dir`; the rename-based stores and append-only logs use them. Containers keep their layout: in a container the historical locations (`.context-runtime`, `config.yaml`, `/data/context-runtime/policy`, `/data/market-radar/...`) apply even when `CONTEXT_RUNTIME_HOME` is set (it is `/data` in the compose files); an item's own variable (`POLICY_DIR` ...) still wins. Detection recognises Docker/Podman marker files, Kubernetes, ECS/Fargate, Cloud Run and `/proc/1/cgroup`; `CONTEXT_RUNTIME_CONTAINER=1|0` overrides it.
- **Behaviour change (outside containers):** state, config and caches default to the platform locations. A non-empty `.context-runtime` (or a `config.yaml`) in the working directory is still used, even if the platform location exists, and one warning names both paths and how to migrate; nothing is moved automatically.
- **Behaviour change (permissions):** state files written through `atomic_write`, `locked_append` and the lock files are created 0600, and directories created by `ensure_private_dir` 0700 (the process umask, typically 0644 / 0755, applied before). An existing file keeps its mode and a read-only target is refused as `write_text` did; a symlink at the target is written through. Set `CONTEXT_RUNTIME_SHARED=1` to get the umask defaults back for a directory shared with other users or containers.
- **Behaviour change (locking):** `RuleStore` read-modify-write and the other stores' logs take an inter-process lock. On a file system that cannot lock (`ENOLCK`, `ENOTSUP`, `EOPNOTSUPP`) `CONTEXT_RUNTIME_LOCKING=best-effort` logs one warning and serialises threads of the process only; `strict` raises. Unset, the policy store (governance data) is strict and the other stores best-effort.
- **Behaviour change (DuckDB `fts`):** `DuckDBStore` no longer runs `INSTALL fts` by default. It loads a configured (`CONTEXT_RUNTIME_DUCKDB_FTS_EXTENSION`, `CONTEXT_RUNTIME_DUCKDB_EXTENSION_DIR`) or already installed extension, or `CONTEXT_RUNTIME_DUCKDB_INSTALL_FTS=1` allows a one-time download. Without the extension it logs one warning and uses an APPROXIMATE in-memory lexical fallback that is not score-compatible with the engine: no stop-word or digit removal, no stemming (`the` and `404` match, `errors` does not match `error`), other score scale.
- `ImageRetriever` falls back to exact cosine search when turbovec rejects the embedding width (turbovec needs a multiple of 8); before, such a width raised `ValueError` whenever turbovec was installed.
- CI additions: a `macos-26` Apple Silicon lane next to `macos-15`; the Windows and macOS lanes install a pinned, SHA-512-verified caddy so the demo-proxy tests run there; every test run ends with a skip summary that marks `UNVERIFIED` items.
- Docs: [docs/native-portability.md](docs/native-portability.md) (breaking changes, directories, DuckDB extension provisioning, Windows ACL scope, what is verified).

## 0.4.1 — 2026-10-30

Upgrade notes and the full list of changes: [docs/release-0.4.1.md](docs/release-0.4.1.md).

- **Behaviour change (control plane, authentication):** the control plane fails closed. With no `CONTEXT_RUNTIME_API_KEY` (or `AGENTIC_OS_API_KEY`) set, every route except `GET /health` answers `503`; with a key set, a missing or wrong credential is `401`. Before, the mutating routes were open when no key was set. The routes that were open with or without a key (`/approvals`, `/jobs/*`, `/status`, `/api/fleet`, `/notify/status`, `/agent/policy/*`, `/modules`, the dashboards, `/vibex/*` reads, `/librechat/retrieve|compare|explain|image|policy`, `/v1/*`) now need a credential. `GET /health` returns `{"status": "ok"}` only (no module count). `/docs`, `/redoc` and `/openapi.json` are not served. Every route has an access class (public, reader, admin); see SECURITY.md.
- **Behaviour change (tenant keys):** the `reader` routes accept the control-plane key or a key from `CR_TENANT_KEYS`; callers without a credential no longer reach the default tenant. `CR_ALLOW_ANONYMOUS_TENANTS=1` now lets every authenticated caller use every tenant and no longer admits callers without a credential.
- **Behaviour change (ingestion):** `POST /librechat/ingest` takes a corpus identifier (or a path relative to the root) and only indexes inside `CONTEXT_RUNTIME_CORPUS_ROOT`; with no root configured it answers `503`. Absolute paths, traversal, encoded or Windows-style separators and symlinks that leave the corpus are refused.
- Credentials are compared with `hmac.compare_digest` (control-plane key and tenant keys).
- `Dockerfile` (and `deploy/proxmox-demo/Dockerfile.contextruntime`): installs `agent-harness` at the commit `pyproject.toml` pins, verified by the archive's sha256, so the image starts; before, the image failed at start with `ModuleNotFoundError: agent_harness`. `tests/test_container.py` builds the image and checks 503, 401 and 200.
- Deployment templates no longer ship a default key (`context-runtime`); the proxmox demo proxy is an allowlist of the reader routes, adds a read-only tenant key and answers every other `/librechat/*` and `/v1/*` path with 404; `tests/test_demo_proxy.py` runs it end to end with Caddy (skipped when caddy is absent).
- **Behaviour change (MCP):** stdio MCP servers no longer inherit the whole parent environment. `MCPClient.stdio` passes an allowlisted set of
  variables plus the explicit `env` mapping; secrets in the parent environment do not reach the server. Servers that relied on an inherited
  variable (for example an API key) need it in `env`, or `inherit_env=True`, or `CONTEXT_RUNTIME_MCP_INHERIT_ENV=1`. The bundled `deploy_scan` mount now passes its own `SCAN_*` settings (and `DOCKER_HOST`, `DOCKER_CONTEXT`) explicitly. See SECURITY.md.

## Merged from the w4 line (formerly v4), 2026-10-27

- Lossless transcript compaction for agent loops: `compression/transcript.py`, `compression/contract.py`, `integrations/agent_harness.py` (`ContextRuntimeManager`; offline BM25 archive search by default, `redevops-rag` optional via `use_redevops_rag=True`) and its tests (#48, #57).
- The tool contract now comes from `agent-harness` (pinned to a commit): `tools/base.py` re-exports it (#48).
- `[rag]` extra pinned to `redevops-rag` `3a6c253` (was the `v0.4.0` tag).
- Test dependencies declared as the `test` extra; CI installs it and runs the whole suite; gitleaks secret scan in CI; HippoRAG and graphiti pinned to commits.
- Docs: public-clarity pass (STATUS with a versions section, evidence cards, docs check), `docs/transcript-contract.md`.
- Version declared as 0.4.0 (`pyproject.toml`, `context_runtime.__version__`), matching the `v0.4.0` tag.
- Already on `main` and unchanged by this merge: the control-plane hardening of #44 and the licence of #51 (via #60).

## 0.3.x — unreleased

The 0.3.x line is additive and default-serial throughout: each new path is opt-in and
byte-for-byte the previous behavior unless enabled. This "Unreleased" section accumulates
the v0.3.x work staged across the coordinated-release feature branches, so both the
geospatial and the concurrency entries appear here on every 0.3.x branch (which is also
what keeps this file merge-clean).

### Intelligence Gateway integration (opt-in)

- `context_runtime/integrations/intelligence_gateway.py`: a goal can declare a gateway need (`gateway_source(...)`); `GatewayCandidateGenerator` offers gateway retrieval plans only when the
  gateway says the capability is served and entitled, a quote is available and fits `max_cost_usd`, and the goal is not `restricted` (nor `internal`, unless opted in).
  `GatewayRetriever` runs only needs the planner recorded, re-quotes, refuses a price above the planned quote, and sends the quoted price as the gateway's ceiling. Only the capability, subject
  references, fields and purpose leave: never the goal text, a provider list or a jurisdiction. Any refusal or outage yields no gateway evidence. Goals without a gateway source are unchanged.
- Known gateway-side gap, pinned by a contract test: the stock gateway has no answer synthesizer, so `/v1/resolve` charges and returns an empty answer.

### Control plane hardening

- Module proxy validates paths; tenants are bound to credentials (`CR_TENANT_KEYS`, `CR_ALLOW_ANONYMOUS_TENANTS`).

### Geospatial capabilities + zoning intelligence

Geospatial support as a **Runtime capability, not a separate Geospatial Runtime**: a parcel's geometry,
CRS, jurisdiction and temporal state become typed evidence, and spatial operations become capabilities
the planner selects, composes, verifies and governs. Fully additive and offline; no existing path changes.

- **Typed spatial evidence** (`context_runtime.geospatial.contracts`): `GeoRef` (geometry identity via a
  canonical, hashable `geometry_hash`; explicit CRS; jurisdiction; valid/observed time) extends — never
  replaces — the evidence-native model. Domain vocabulary: `ParcelEntity`, `UseDisposition`
  (PERMITTED / CONDITIONAL / SPECIAL_EXCEPTION / PROHIBITED / **UNKNOWN**), `LandUseConstraint`, a
  normalized use ontology.
- **CPU-authoritative spatial engine** (`context_runtime.geospatial.engine`): pure-Python, exact,
  dependency-free point-in-polygon, polygon intersection, area, centroid, distance, and centroid spatial
  join. Binary ops **refuse a silent CRS mismatch** (raise so the planner inserts an explicit REPROJECT).
  Heavier backends (shapely/PostGIS/DuckDB-Spatial/GPU) are planner-selectable on measured crossover —
  the accelerator changes latency, never the answer.
- **Zoning-intelligence tenant** (`context_runtime.integrations.zoning_intelligence` +
  `examples/zoning_intelligence.py`): the geospatial reference benchmark. The Runtime learns *which
  evidence to acquire* (Regrid · ATTOM · official GIS · ordinance) per use-difficulty bucket. A
  deterministic-first, fail-safe resolver reconciles evidence and only concludes PERMITTED when the
  evidence is sufficient — making **false-permitted a structural impossibility** for reconciled bundles
  (the blocking SLO). Measured: learned **+0.894 reward at 1.4× lower evidence cost** than
  always-thorough, **0 false-permits vs 1** for single-provider. Includes use-first land search,
  dependency-scoped incremental recomputation, and population-governance drift detection.

### Opt-in reasoner + retrieval concurrency

The independent calls a plan already makes now overlap instead of running strictly one after another.

- **Reasoner fork/join** (`context_runtime/reasoner/_concurrency.py`): a mixture strategy's independent
  model calls — `debate` passes, `plan_worker_critic` workers, self-consistency samples — fan out
  concurrently when `CR_REASONER_CONCURRENCY>1` (default 1 = serial). Order-preserving, so the
  judge/critic/vote reconciliation sees identical inputs in identical order — the answer is unchanged,
  only wall-clock. Concurrency is *how* a strategy's calls run, never *which* calls it makes.
- **Retrieval overlap** (`context_runtime/_parallel.py`): the hybrid BM25 ∥ vector legs and the
  two-stage stage-1 recalls overlap when `CR_RETRIEVAL_CONCURRENCY>1` (default 1 = serial),
  order-preserved so RRF fusion is deterministic regardless of the setting.

## 0.2.0 — freshness sourced from evidence (v0.2.x final stabilization)

Correctness/completeness fix to functionality v0.2.x already advertised. The freshness *scoring*, the
`REFRESH` verdict, and the EXPLAIN lineage *renderer* shipped in Slice 5 — but freshness was never
**sourced** from the evidence being evaluated, the REFRESH gate was off the normal serving path, and
the EXPLAIN lineage was not populated by any production path. This release wires all three end-to-end.
Entirely opt-in: with no `FreshnessPolicy`, freshness is `1.0` and every path is byte-for-byte the
legacy one.

**What is now true**

- **`Hit` carries evidence identity** — `version`, `content_hash`, `observed_at` flow from the
  retriever. The redevops-rag binding (`store_redevops`) supplies them from the canonical `EvidenceRef`
  that redevops-rag 0.2.1 now emits; `store_inmemory` carries them when the corpus provides them.
- **Freshness derived from evidence** (`context_runtime.freshness`): `FreshnessPolicy`
  (`age_decay` | `ttl`) turns a hit's `observed_at` (vs an `as_of` reference) into a `[0,1]` score;
  `score_hits` aggregates (worst-evidence governs). Unknown timestamps → `1.0` (never penalized).
- **REFRESH on the normal serving path** — `ContextRuntime(..., freshness_policy=...)` computes
  freshness from the retrieved evidence in `run()`/`execute()`, records it on `PlanScore.freshness` and
  `RunResult.freshness`, and — when the evidence is staler than `min_freshness` — declines to serve,
  returning `RunResult(refresh=True, refresh_reason=...)` before the reason step. No longer a
  test-only `BanditOptimizer` configuration.
- **EXPLAIN populated, not merely rendered** — `freshness.lineage_from_hits(...)` /
  `explain_hit_row(...)` build the lineage from the actual served evidence, so EXPLAIN names the exact
  source ref / version / content-hash / freshness used.

**Backward compatibility** — `Hit`/`RunResult` gained fields with defaults; `run`/`execute` gained an
optional `as_of`. With no `FreshnessPolicy` the runtime behaves identically to 0.2.0 (verified). New
tests: `tests/test_freshness_sourced.py` (the Slice-5 primitive tests remain in
`tests/test_freshness_slice5.py`).
