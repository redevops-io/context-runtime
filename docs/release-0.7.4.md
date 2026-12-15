# Release 0.7.4

A learning-integrity release on [0.7.3](release-0.7.3.md). It changes what may learn, what learned state is trusted, and what
a frozen service serves. The full list is in [CHANGELOG.md](../CHANGELOG.md).

## Why

0.7.3 made the selector's logged probabilities trustworthy for an estimate. A review of every learning path then found that
the evidence the learners keep could still be wrong, stale or written by a caller that should not write it:
- the chat tenant logged `p: null` for its own ε-greedy draws, so no chat log could support an off-policy estimate;
- `plan()`, `explain()` and `simulate()` ran the real selection, so inspecting a runtime changed what it learned and served;
- the kill switch stopped the bandit but not the quality ledger, calibration rows or cost-model statistics;
- any learned-state file on disk was loaded, whatever wrote it and for whatever model, corpus or tenant;
- a turn could be rewarded up to three times, and evidence learned under one model or corpus decided for the next;
- `BanditOptimizer` compared a cost-model score with a learned reward, so the first plan observed usually locked in.

## What changed

- **Exact chat propensities.** The chat tenant's ε-greedy draw records the probability it served with
  (`propensity_status: EXACT`), and estimates can refuse rows without one (`on_ineligible="refuse"`). Older records keep
  `p: null` and stay excluded.
- **Inspection is read only.** `plan()`, `explain()` and `simulate()` report what the current policy would serve without
  exploring, logging or writing the plan cache. The real decision is the new `ContextRuntime.decide()`, which `run()` uses.
  Learning from an inspection plan is refused (`NotADecision`).
- **One kill switch for every learning path.** `CR_LEARNING_FROZEN=1` also stops calibration rows, the per-passage judge, the
  quality ledger, the cost-model statistics and graph-provider observations. A frozen bandit writes nothing.
- **The service fails closed.**
  - In the control plane, `CR_LEARNING_FROZEN` unset, empty or unrecognised means frozen; only `0`, `false` or `off` learns.
  - `CR_FROZEN_POLICY` unset means `default`: the fixed default strategy, with no learned file read.
  - The mode and its reason are logged at start-up and shown by `GET /learning/status`.
- **Learned state is versioned and approved.**
  - Policies, quality ledgers and calibration maps carry a header (format, schema, kind, scope, approval).
  - The control plane loads only approved files; anything else is quarantined in place, byte for byte, and reported.
  - `fit_calibration` writes a map for one tenant (`--tenant`).
- **Scoped evidence, one outcome per decision, retention.**
  - Each chat tenant learns inside a `LearningScope` (model, prompt, strategies, workload, corpus, authorization boundary,
    reward definition); evidence from another scope does not decide.
  - Each decision has one reward from its highest-precedence outcome; repeats are no-ops, corrections replace, revocations
    retract.
  - Learned contexts not changed for `CR_LEARNING_MAX_AGE_DAYS` (default 90) are forgotten.
- **Only credentials allowed to learn change learned state** (the control-plane key and `CR_LEARNING_KEYS`).
- **Frozen serving uses observed arms only.** A frozen policy serves the fixed default for a context without evidence, and
  ranks only arms observed there; EXPLAIN names what decided.
- **`BanditOptimizer` ranks lexicographically.** While learning, every eligible plan is tried in cost-model order before learned
  means decide; a plan that never yields a reward stops being forced after `forced_attempts`. Logged probabilities are unchanged.
- Also in this release: provider data-use enforcement (`context_runtime.policy`, [PROVIDER_DATA_USE.md](PROVIDER_DATA_USE.md)),
  governed MCP client hooks, DIVER trace fields and a start-up failure when `CR_DIVER=1` cannot be honoured, bounded retention
  for chat evaluation records, and the chat demo compose file defaulting to the standard (frozen) mode.

## Upgrading from 0.7.3

- **A learning deployment must now set `CR_LEARNING_FROZEN=0`** on the control plane. Unset means frozen. The library keeps its
  permissive default (`EpsilonGreedyBandit(..., frozen=True)` is the opt-in).
- **Serving learned state while frozen needs `CR_FROZEN_POLICY=learned`** and an approved file.
- **Learned-state files from earlier versions are not loaded.** Approve them with
  `python -m context_runtime.learning.admin approve <file> --by NAME --apply`, or start from a new state directory.
- **Code that runs `plan()` → `build_context()` → `execute()` on a learning runtime must call `decide()`.**
- Research over traffic carrying a tenant key must list that key in `CR_LEARNING_KEYS`.
- `GET /memory/fact` and `GET /memory/changes` need the control-plane key.
- Chat evaluation-record retention above 30 days needs a recorded authorization, and above 90 days is refused.

## Verification

- One test file per fix: `test_chat_propensity.py`, `test_readonly_inspection.py`, `test_kill_switch_everywhere.py`,
  `test_learned_state_quarantine.py`, `test_learning_scope_feedback.py`, `test_bandit_optimizer_exploration.py`,
  `test_fit_calibration_tenant.py`, `test_frozen_fallback_per_context.py`, `test_frozen_arm_level_evidence.py`,
  `test_chat_learning_authorization.py`.
- `test_chat_learning_modes.py` pins the fail-closed defaults: an unset or unrecognised `CR_LEARNING_FROZEN` is frozen, and an
  unset `CR_FROZEN_POLICY` serves the fixed default and reads no learned file.
- The frozen selector benchmark (`eval/selector`, synthetic) shows the optimizer change worse in no scenario for any of its
  three configurations, under either prior.
- Test counts: 4,090 passed and 62 skipped on Linux at the release commit's parent; CI ran the full suite on Linux, Windows and
  two macOS versions for every change.
