# Learning modes for the chat tenants

The control plane's chat tenants (`LibreChatTenant`, one per model in `CR_TENANTS`) can learn which retrieval strategy
to serve from what happens in a conversation. This page says what learns, what is read at start-up, and how to run a
chat deployment in one of three modes. `deploy/proxmox-demo/chat-demo.compose.yml` defaults to the standard mode.

| Mode | What it does |
|---|---|
| **standard** (the default) | Serves a fixed default strategy. Nothing adapts, and no learned file is read or written. |
| **shadow evaluation** | Like standard, and also writes decision and outcome records for offline evaluation. No policy is updated. |
| **adaptive research** | Explicit opt-in. The policy, the quality ledger and the cost-model statistics learn from every turn made with a credential that may learn, and persist. |

## Who may change learned state

The switches below say whether a deployment learns. The caller's credential says whether a given request may
(`security.may_learn`, `context_runtime/control_plane/security.py`): only the control-plane key
(`CONTEXT_RUNTIME_API_KEY`) and a key listed in `CR_LEARNING_KEYS`. Any other credential, such as a tenant key from
`CR_TENANT_KEYS` that a public proxy adds, is read-only in every mode. Its request runs as if `CR_LEARNING_FROZEN=1` were
set for that request alone (`request_learning`, `context_runtime/integrations/bandit.py`, set by the control plane's
access gate):

- no bandit update, and no exploration: the bandit and the quality ledger serve what they learned;
- no quality-ledger observation and no cost-model statistics;
- no calibration rows and no passage judge;
- the learning queued for the background pool carries the same answer (`_submit_learn`), and without evaluation records
  it is skipped, so no judge model is called.

What is served is what the mode selects, without exploring. Evaluation records (`CR_DECISION_LOG`) are not learned state:
a reader's turns still write decision and outcome records, with the decision recorded as `frozen`.

## What a chat turn learns from

`/v1/chat/completions` answers first, then runs `_learn_in_background` off the response path
(`context_runtime/control_plane/app.py`):

- **Implicit feedback** (`_infer_feedback`). A new question after an answer marks that answer `kept`, and an identical
  resend marks it `regenerated` (`LibreChatTenant.record_feedback`).
- **A judgment** of the retrieved context (`record_judgment`). This is the LLM judge when `CR_LLM_JUDGE=1` and a judge
  model can be built, and the local heuristic judge otherwise.

Both reach `LibreChatTenant._learn` (`context_runtime/integrations/librechat.py`), which can change these:

| Learned value | File under the state directory | What it influences |
|---|---|---|
| ε-greedy bandit policy | `librechat_bandit_<tenant>.json`, plus `<that>.ledger.jsonl` | the strategy served (`_select`) |
| quality ledger (only with `CR_QUALITY_ROUTING=1` or `CR_QUALITY=1`) | `librechat_quality_<tenant>.json` | the strategy served, when quality routing is on |
| cost-model statistics (`estimator.observe`) | `costmodel_stats.json` (shared by the whole process) | see below |
| calibration rows (only with `CR_CALIBRATE=1`) | `librechat_calib_log_<tenant>.jsonl` | nothing until someone fits a calibration map from them |

**The cost-model statistics do not choose plans or strategies.** `HeuristicEstimator.estimate()`
(`context_runtime/costmodel/estimators.py`) scores candidates from fixed priors. It reads no statistics, except the
observations of local `graph.closure` providers, which a chat turn never records. The statistics written by a chat turn
(`StatisticsStore`) are read only by `ContextRuntime.explain()` (reported as-is) and by `ContextRuntime.simulate()`
(the width of the predicted intervals). Chat routing does not call either. They are still learned values, so a frozen
chat tenant does not write them (see below).

A calibration map (`librechat_calibration_<tenant>.json`) is only ever written by an operator running
`python -m context_runtime.scripts.fit_calibration` (with `--tenant <tenant>` for a `CR_TENANTS` tenant), and loaded
only once approved. When present, it changes the confidence shown for each hit, the reward and,
if `CR_ABSTAIN_THRESHOLD` is set, whether the tenant abstains.

## What learned state is scoped to

Every chat tenant the control plane builds learns in a **learning scope** (`LearningScope`,
`context_runtime/learning/scope.py`). Evidence gathered in one scope never updates or informs another. The scope has seven
components:

| Component | What the control plane puts there |
|---|---|
| model | `CR_LEARNING_MODEL_FINGERPRINT`, else `model:<CR_UPSTREAM_MODEL>`, else `model:none` |
| prompt | a digest of the chat system prompt |
| strategy | the strategy-set version plus the keys of the tenant's declared strategies |
| workload | `tenant:<id>` |
| corpus | `CR_CORPUS_VERSION` (else `unversioned`), the configured corpus, and a manifest digest of every directory the tenant ingests (relative path, size, and digests of the first and last 64 KiB of each file) |
| authorization boundary | `tenant:<id>`, narrowed by `authorization_boundary(...)` for work that runs inside a narrower one |
| reward | the reward version and definition: cost weight, β, the signal table, the outcome kinds, the judge's identity and the calibration map |

The scope's ref is `scope:` plus 16 hex characters of a SHA-256 of its canonical form (`learning-scope/1`). The bandit's
context key becomes `<ref>|<context>`. So a new model fingerprint, a re-ingested or versioned corpus, another judge or a
recalibration starts from no evidence, while the files keep their shape. The first update in a scope writes a `scope`
entry to the bandit's ledger with the components, so a ledger can be read back to what each ref meant. The quality ledger
uses the same keys. EXPLAIN (`/librechat/explain`) shows `context_key` as the context label, as before scoping, and the
scope's ref in a separate `scope_ref` field.

Learned files written before scoping hold unscoped keys. A scoped tenant never reads them and never removes them. With
`CR_FROZEN_POLICY=learned`, the fixed default (`hybrid:k5:norr`) is served for each request whose context holds no learned
evidence: no observation in that context under the tenant's current scope, in the bandit, or in the quality ledger when
`CR_QUALITY_ROUTING=1` (only then does the ledger choose an arm). Missing evidence is not a match: evidence from before
scoping, from another scope or from another context never stands in, and the declared first strategy is never served for
lack of evidence. Evidence is also counted per arm: where a context has observations for some declared arms, only those
arms decide (the best of them), and an arm never observed there is not served on its optimistic prior. An observation is
a count of at least 1 in the bandit or the ledger. The log names the scope the first time this happens in it. `/librechat/explain` shows
`reward.learned_state.evidence_here` for the request; `GET /learning/status` shows each tenant's `scope_ref`, whether any
loaded state is `in_scope`, and each learner's `loaded`/`quarantined` (bandit, quality ledger, calibration map). The
standard mode (`CR_FROZEN_POLICY=default`) reads no learned state at all and is unaffected.

The calibration map is part of the reward definition, so approving a map, or a new one, starts a new scope. A policy
and a ledger learned before that map was approved still load, but hold no evidence in the new scope, and the fixed
default is served (`in_scope: false`). Approve the calibration map before the learning period whose policy it should be
used with. Set `CR_CORPUS_VERSION` when a corpus changes in ways the manifest digest cannot see (an edit in the middle of a
large file that keeps its size). Computing the manifest digest reads the head and tail of every file once at start-up:
about 0.6 s for a corpus of 5,000 files (20 MB) on a first read, 0.14 s once the files are cached, next to the indexing
the same start-up already does.

The cost-model statistics and the calibration rows are not scoped: neither chooses a strategy (see above).

## One outcome per decision

`/librechat/retrieve` returns a `decision_id` whenever an outcome can be learned or recorded (learning on, or
`CR_DECISION_LOG=1`); in the standard mode the response is unchanged. `/librechat/judge` and `/librechat/feedback` accept
it, and the chat endpoint's background learning uses it for its own turn. Without one, an outcome joins to the latest
open decision for that request text, and a regenerate joins to the one before the turn being regenerated.

Each decision has at most one reward, from its highest-precedence outcome kind: `judge` < `implicit` (kept, copied,
regenerated) < `explicit` (thumbs, edits, ratings).

- **Repeats change nothing.** The same kind with the same value is a duplicate. A judgment followed by `kept` twice is one
  observation, worth `kept`.
- **Corrections replace.** A new value of a kind replaces that kind's old value; if it is the deciding kind, the old
  reward is taken back out of the bandit and the quality ledger and the new one put in. `LibreChatTenant.correct_outcome`
  refuses a kind that has no value yet.
- **Revocations withdraw.** `revoke_outcome(decision_id, kind)` takes a kind back out; the decision falls back to the next
  kind it still has, or becomes pending again. Retraction is exact for the default bandit. A recency-weighted bandit
  (`discount > 0`) retracts by rolling its ledger back, and refuses (no change) when it has no ledger.
- **Only what is still there is taken out.** The bandit tracks which observations are still in its learned state. One
  that an operator's reset or rollback, or retention, has already removed is not retracted again (that would remove
  someone else's evidence in its place): the retraction is a no-op, counted in `stale_retractions`, and the decision's
  new outcome, if it has one, is learned as usual. The quality ledger does the same for contexts it has forgotten. The
  ledger reproduces the live policy after every one of these.
- **Pending is not zero.** Nothing is learned for a decision until an outcome arrives. Outcomes may arrive late and in any
  order within the decision's window (`outcome_window_s`, default 7 days; at most `max_open_decisions`, default 10 000,
  are kept open). A decision that closes without an outcome is recorded as `CENSORED` in the decision log, and a later
  outcome for it is refused.
- **Frozen refuses, as before.** While frozen, every outcome is refused by the bandit and counted, one per report, and
  nothing changes.

Open decisions live in memory: a restart closes them without a record, and an outcome for one of them afterwards is
refused.

## The switches

| Variable | Default in code | Effect |
|---|---|---|
| `CR_LEARNING_FROZEN` | frozen (fails closed) | The kill switch. The control plane learns only when it is explicitly `0`, `false` or `off`. Unset, empty, or any other value means frozen: nothing in the process learns, explores or writes learned state; see [What the kill switch stops](#what-the-kill-switch-stops) for the full list and the records it deliberately leaves on. The mode in effect and why is logged once at start-up (`learning mode: frozen (CR_LEARNING_FROZEN unset -> frozen (fail-closed))`) and shown by `GET /learning/status`. |
| `CR_FROZEN_POLICY` | `default` | What decides while frozen. `default` (also when it is unset: a missing setting fails closed) serves the declared default strategy (`hybrid`, k=5, no rerank) and reads no learned file: no bandit policy, no quality ledger, no calibration map. `learned` serves learned state an operator approved (see [Learned-state files](#learned-state-files-versions-approval-quarantine)); without any, it serves the fixed default and logs that it did. It has no effect while learning is on. |
| `CR_QUALITY_ROUTING` | off | Route on the quality ledger instead of the bandit. |
| `CR_CALIBRATION_PATH` | `<state-dir>/librechat_calibration.json` | Where the single chat tenant loads its calibration map from (only an approved map fit for that tenant is loaded), and where `fit_calibration` writes it without `--tenant`. A `CR_TENANTS` tenant always uses `librechat_calibration_<tenant>.json` in the state directory. |
| `CR_LLM_JUDGE` | off | Use an LLM judge for the reward. The request and the retrieved context are sent to the judge model. |
| `CR_LEARNING_KEYS` | none | Credentials, `;`-separated, that may change learned state besides the control-plane key. A key listed here still needs `CR_TENANT_KEYS` for its tenants and never opens an admin route. |
| `CR_DECISION_LOG` | off | Write decision and outcome records (shadow evaluation). Needs `CR_DECISION_LOG_SALT`. |
| `CR_DECISION_LOG_SALT` | none | A secret mixed into the context digests. The control plane refuses to start with `CR_DECISION_LOG=1` and no salt. |
| `CR_DECISION_LOG_MAX_AGE_DAYS` | 30 | Retention in whole days. 1 to 30 needs nothing more. 31 to 90 needs the three authorization variables below. Over 90, or not a whole positive number, is refused. Older records are removed at start-up and at least once an hour while running. |
| `CR_DECISION_LOG_RETENTION_AUTHORIZED_BY` | none | Who authorized a retention over 30 days: a role or a ticket reference, not a personal address. |
| `CR_DECISION_LOG_RETENTION_AUTHORIZED_AT` | none | When, as an ISO-8601 time. |
| `CR_DECISION_LOG_RETENTION_REASON` | none | Why, in one line. |
| `CR_LEARNING_MAX_AGE_DAYS` | 90 | How long a learned context is kept without a change, in whole days from 1 to 365. An older context is forgotten (a ledger `reset` from source `retention`) and never decides. A context's age is the time of its last update, retraction or reset in the ledger; a context the ledger gives no time for (a file from before the ledger) starts counting at start-up, never from the file's modification time. Retention is suspended while frozen: a frozen policy is served as it is and nothing is forgotten, in memory or on disk; the first change after learning resumes forgets what is then too old. Not a whole number in range is refused at start-up. |
| `CR_LEARNING_MODEL_FINGERPRINT` | the upstream model id | The model component of the learning scope. Set it to a version or a fingerprint so a model update starts a new scope. |
| `CR_CORPUS_VERSION` | `unversioned` | Part of the corpus component of the learning scope. |
| `CONTEXT_RUNTIME_HOME` | platform state directory | The state directory. The chat compose file sets it from `CR_STATE_DIR` (default `/data`). |

All of these are read once, at start-up. A change needs a restart of the control plane.

## What the kill switch stops

`CR_LEARNING_FROZEN=1` applies to every learner in the process, and so does a request made with a credential that may
not learn. While it is on:

- **No learning.** No bandit update (chat tenants, the vibexgen planner, the module fleet, `BanditOptimizer`), no
  quality-ledger observation, no cost-model statistics and no graph-provider observations (`HeuristicEstimator.observe`,
  on the chat path and in `ContextRuntime.execute`). Each refusal is counted where the learner keeps a counter
  (`refused_while_frozen`).
- **No exploration.** Every selector serves what its mode selects without a random draw.
- **No learning input.** No calibration rows (`CalibrationLog.append` refuses) and no per-passage judge. The background
  judge does not run either, unless evaluation records are on (below).
- **No persistence.** A frozen bandit writes no policy snapshot and no ledger entry, at start-up included.
- **No learned state read, with `CR_FROZEN_POLICY=default`.** No chat policy, quality ledger or calibration map, and no
  vibexgen or module-fleet policy: those start unlearned. With `CR_FROZEN_POLICY=learned` the saved policies are read
  because that setting asks for them to decide.

It deliberately leaves these on:

- **Evaluation records** (`CR_DECISION_LOG=1`): decision and outcome records, described under shadow evaluation. They are
  records, not learned state; nothing reads them back. To give an outcome its reward the judge still runs (the local
  heuristic unless `CR_LLM_JUDGE=1`).
- **Reading the cost-model statistics** at start-up. They only widen or narrow `explain`/`simulate` intervals and never
  choose a plan or a strategy.
- **Operator corrections**: `python -m context_runtime.learning.admin reset|rollback ... --apply` names who asked and is
  recorded in the ledger. They are not learning.
- **Traces** (`trace_dir`, exporters): operational telemetry of what ran.

## Standard (the default)

```bash
CR_QUALITY_ROUTING=0
CR_LLM_JUDGE=0
CR_LEARNING_FROZEN=1
CR_FROZEN_POLICY=default
```

- **Served:** the default strategy for every request. `/librechat/explain` reports `learning_frozen: true` and
  `fixed_strategy` in its `reward` block, and `/librechat/policy` is empty.
- **Read at start-up:** no bandit policy, no quality ledger, no calibration map. Files left by earlier learning stay
  where they are, byte for byte, and do not influence what is served.
- **Written:** nothing learned. Feedback and judgments still arrive. The bandit refuses them (`refused_while_frozen`),
  and the tenant stops before the quality ledger and the cost-model statistics. Nothing is sent to a judge model.
- **Still read:** the cost-model statistics. They are shared by the whole process and loaded with it, and they
  influence only `explain`/`simulate` intervals, as described above.

To freeze while serving what was learned before, set `CR_FROZEN_POLICY=learned`. The saved bandit policy then decides,
and with `CR_QUALITY_ROUTING=1` the saved quality ledger decides, without exploring. Nothing is written in either case.
Only files an operator approved are loaded; when there is none (no file, or only quarantined ones), the fixed default
strategy is served instead and the start-up log says so.

## Shadow evaluation

Standard, plus:

```bash
CR_DECISION_LOG=1
CR_DECISION_LOG_SALT=...     # a secret, from your secret store
# CR_DECISION_LOG_MAX_AGE_DAYS=30   # over 30 (at most 90) needs CR_DECISION_LOG_RETENTION_AUTHORIZED_BY/_AT/_REASON
```

Each turn writes one **decision record** to `librechat_decisions_<tenant>.jsonl` (mode 0600) in the state directory.
The record holds the served arm, the mode (`fixed`), `p = 1`, the bandit's view of every arm and whether learning was
frozen. Each judgment or implicit signal on that turn adds an **outcome record** with the reward the learner would
have received (`UNVERIFIED`), with the signal's name as `reason` (`librechat-judgment`, `librechat-feedback:kept`, …).
No policy is updated. The records use the decision-log format and its reference store
(`context_runtime/optimizer/decision_log.py`, [decision-log.md](decision-log.md)):

- **Privacy.** A record holds no request, retrieved or answer text. The context (intent bucket) is kept only as a salted
  sha256 digest, and the tenant is the model id.
- **Retention.** 30 days by default. Up to 90 days only with a complete authorization: who, when (ISO-8601) and why, one
  line each, in the three `CR_DECISION_LOG_RETENTION_*` variables. Over 90 days is refused even with one. A retention over
  30 days without a complete authorization stops the control plane at start-up. Records older than the retention are
  purged at start-up and at least once an hour while the service runs. `delete_by_tenant` and `delete_by_decision_id`
  work as documented.
- **Visible to the operator.** The start-up log has one line per tenant with the retention and, when there is one, the
  authorization (logger `context_runtime.decision_log`). `/librechat/explain` shows the same under
  `reward.decision_log`. Neither ever shows the salt.
- **The judge.** It stays the local heuristic unless `CR_LLM_JUDGE=1` is also set. Set that only where the deployment's
  data-use terms allow sending requests and retrieved context to the judge model. It is a separate decision from
  turning on the records.
- **Shadow candidates.** The decision log's ε-candidates are a `BanditOptimizer` feature and are not wired here. While
  frozen they would all equal the served arm anyway. Comparing other strategies offline uses the records together with
  the read-only `/librechat/compare` view.

The records are evidence and nothing reads them back. Turning them on in a public deployment is a data-use decision.

## Adaptive research (explicit opt-in)

```bash
CR_QUALITY_ROUTING=1
CR_LLM_JUDGE=1          # optional; needs a judge model and data-use terms that allow it
CR_LEARNING_FROZEN=0
```

`CR_LEARNING_FROZEN=0` must be set explicitly: a control plane started without it is frozen (it fails closed), and so is
one started with a value it does not recognise. `CR_FROZEN_POLICY` has no effect while learning is on, so leaving it at
the compose default is fine. For a request made
with a credential that may learn (the control-plane key, or a key in `CR_LEARNING_KEYS`), behaviour is what it was
before these modes existed.

A deployment whose chat traffic arrives through a proxy that adds a read-only tenant key learns nothing from that traffic,
even with these switches on. To run research over it, the operator lists that key in `CR_LEARNING_KEYS` as well
(`CR_LEARNING_KEYS=<the proxy's key>`), or gives the research traffic a separate key that is listed there and bound in
`CR_TENANT_KEYS`. Either is an explicit decision; take it back out of `CR_LEARNING_KEYS` when the research ends. The tenant loads the policy and the quality ledger from
the state directory if an operator approved them; any other file there is quarantined and the tenant starts blank, in
memory only, for that file. It explores, learns from every turn's feedback and judgment, and persists after each update,
including the cost-model statistics. What it writes is unapproved: after a restart it is loaded again only once an
operator approves it.

## Learned-state files: versions, approval, quarantine

A bandit policy, a quality ledger and a calibration map are written as versioned learned-state files
(`context_runtime/learning/state.py`). The header has the format and schema version, the kind of state, the version that
created it, its scope (the learner and the tenant), and an approval status. A learner writes `unapproved`. Only an
operator approves a file, with the service that uses it stopped:

```bash
python -m context_runtime.learning.admin approve <state-dir>/librechat_bandit_<tenant>.json --by "<role or ticket>"           # preview
python -m context_runtime.learning.admin approve <state-dir>/librechat_bandit_<tenant>.json --by "<role or ticket>" --apply
```

The control plane loads a learned-state file only if it is versioned, of the tenant's scope, and approved. Any other file
is **quarantined**:

- files written before the header existed;
- unreadable files;
- files of another kind, schema or tenant;
- unapproved files.

A quarantined file is not loaded and is left in place byte for byte: never renamed, rewritten or deleted. Nothing is
written over it, its ledger included. It is reported once in the log (logger `context_runtime.learning`) and listed with
the reason and a count by the admin route `GET /learning/status`. `/librechat/explain` shows `learned_state.quarantined`
per tenant. A file without the header cannot be approved. A tenant that learns over a quarantined file learns in memory
only, and the log says so once, at error level (`... is LEARNING IN MEMORY ONLY ...`): nothing it learns survives a
restart until the file is approved or moved.

A calibration map is scoped to the tenant it was fit for. Fit it with the script, which saves it for one tenant, then
approve it and restart:

```bash
python -m context_runtime.scripts.fit_calibration                    # the single chat tenant (CR_SHIM_MODEL_ID): CR_CALIBRATION_PATH if set
python -m context_runtime.scripts.fit_calibration --tenant finance   # a CR_TENANTS tenant: librechat_calibration_finance.json
python -m context_runtime.learning.admin approve <state-dir>/librechat_calibration_finance.json --by "<role or ticket>" --apply
```

The single chat tenant loads its map from `CR_CALIBRATION_PATH` when that is set (default:
`<state-dir>/librechat_calibration.json`), and the script writes there by default too; `--out` overrides it. A `CR_TENANTS`
tenant always uses `<state-dir>/librechat_calibration_<tenant>.json`. From code,
`fit_from_log(log).save(path, scope={"tenant": "<tenant>"})` does the same. A map fit for another tenant, or
saved without a tenant, is quarantined. To start a new learning period, point the state directory at a
new one (below).

In standard mode (`CR_FROZEN_POLICY=default`) no learned file is opened at all, so none is reported there.

With `CR_DECISION_LOG=1` as well, each decision record carries the probability the ε-greedy draw served its arm with,
marked `propensity_status: EXACT`. The draw explores uniformly over all declared strategies, the greedy one included, so
with m strategies the greedy one has 1-ε+ε/m and each other ε/m. For ε = 0.12 and six strategies that is 0.90 and 0.02.
Off-policy estimates can then use these records ([decision-log.md](decision-log.md)). Records written before this field
existed have `p: null` and are left out of such estimates.

### Starting from a clean slate without deleting anything

Point the state directory at a new, empty directory, for example `CR_STATE_DIR=/data/research-2027-01` with the chat
compose file (or `CONTEXT_RUNTIME_HOME` directly). The tenants then start with no learned state, and everything already
under the old directory stays as it was. This moves the whole state directory, including the cost-model statistics and
the control plane's other state. Paths that are configured absolutely, such as `CR_DIVER_DB_DIR`, do not move. To go
back, point it at the old directory again.

## Keeping deployments consistent

A deployment that keeps its own copy of the chat compose file should carry the same defaults:
`CR_QUALITY_ROUTING=${CR_QUALITY_ROUTING:-0}`, `CR_LLM_JUDGE=${CR_LLM_JUDGE:-0}`,
`CR_LEARNING_FROZEN=${CR_LEARNING_FROZEN:-1}` and `CR_FROZEN_POLICY=${CR_FROZEN_POLICY:-default}`. The control plane
itself now fails closed on both (unset means frozen and `default`); the compose defaults say the same thing explicitly.
A research or learning deployment must set `CR_LEARNING_FROZEN=0`. Without a control plane
image that includes this change, `CR_FROZEN_POLICY` is ignored. A frozen tenant then serves the saved policy, and the
cost-model statistics keep being written.
