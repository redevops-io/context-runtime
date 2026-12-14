# Decision log for the online selector

`context_runtime.optimizer.decision_log` records what the online selector (`BanditOptimizer`) decided and on what state.
Each decision is written before the plan is served, and its outcome is added later.
The point is to collect evidence, for example on how good the cost-model prior is for plans not yet tried, or how a
different exploration rate would have behaved.
It does not learn and it does not change any choice.

**It is off by default.** Nothing is logged unless an optimizer is built with `decision_log=`.
`ContextRuntime(learning=True)` does not turn it on.

```python
from context_runtime.optimizer.decision_log import DecisionLog, JsonlDecisionStore, VERIFIED_SUCCESS
from context_runtime.optimizer.online import BanditOptimizer

store = JsonlDecisionStore("/var/lib/app/decisions.jsonl", max_age_s=30 * 24 * 3600)
log = DecisionLog(store, tenant="tenant-ref-42", salt=SECRET_SALT,
                  shadow=[{"name": "eps-0.05", "epsilon": 0.05}])          # optional
opt = BanditOptimizer(estimator, decision_log=log)

plan = opt.select(scored, goal, context="multi_hop")    # decision record written here, before serving
...
opt.learn_from_plan(plan, reward)                       # outcome record: UNVERIFIED, with the measured reward
log.outcome(plan.extra["bandit"]["decision_id"], VERIFIED_SUCCESS, reward=1.0)   # a later verified result
```

## What a decision record holds

The record is a plain dict with schema `cr.decision-log/1` and `kind: "decision"`.

| field | meaning |
|---|---|
| `decision_id` | random (`d-` + 24 hex digits), never derived from content; also put in `plan.extra["bandit"]` to join outcomes |
| `at` | seconds since the epoch, from the log's clock |
| `tenant` | the opaque reference the caller gave `DecisionLog`, or `null` |
| `context_digest` | `sha256:` of the selection context, mixed with `salt` when one is given; never the context itself |
| `eligible` | one entry per eligible candidate: `arm` (plan key), `prior` (cost-model total; it orders plans without a reward among themselves and is never compared with a learned `mean`), `n` and `mean` learned so far (`mean` is `null` when `n` is 0) |
| `m` | number of eligible candidates |
| `arm`, `mode`, `p`, `p_candidate`, `p_basis` | exactly what the optimizer logged in `plan.extra["bandit"]`, so `propensity_status(record)` is `"valid"` |
| `propensity_status` | `EXACT`: `p` is the selector's own probability of serving the logged arm, computed from its sampling rule and the state the choice saw. `UNAVAILABLE`: the selector did not record one |
| `epsilon`, `discount`, `frozen` | the bandit's settings, and whether the kill switch was on |
| `scope_ref` | the chat tenant's learning-scope ref (`scope:` + 16 hex digits, see [chat-demo-learning-modes.md](chat-demo-learning-modes.md)); absent when the tenant learns unscoped. `context_digest` is of the context label without the scope |
| `policy_version` | digest of the optimizer's parameters and the Context Runtime version |
| `shadow` | optional: per shadow candidate, its `name`, `epsilon`, the `arm` and `mode` it would have served, its `p`/`p_candidate`, and `probs` (its probability for every eligible arm, summing to 1) |

Shadow candidates use their own random stream, so the optimizer's draws, and therefore what is served, are the same with
or without them. Their probabilities stay under `shadow`. They never appear in the served `p`.
Today a candidate can differ in `epsilon` only. It ranks with the same learned state as the served policy.

## Which records an off-policy estimate may use

`offpolicy_estimate` (and `offpolicy_values`) weight a row only when `propensity_status(row)` is `"valid"`:

- `propensity_status: EXACT` with a `p` in (0, 1] and `p_basis: arm-marginal/1`;
- rows from before `propensity_status` was recorded, with `p_basis: arm-marginal/1`, or with `p == 1`.

Everything else is left out and counted in `skipped`. That covers a recorded `UNAVAILABLE` or `INVALID`, a `p` of
`null`, a `p` outside (0, 1], and an older `BanditOptimizer` `p` without a basis. Chat decisions recorded before the chat
tenant logged its probability have `mode: "bandit"` and `p: null`, so they are always left out. Their probability is
never reconstructed from the other fields.

Pass `on_ineligible="refuse"` to make the estimate raise `IneligiblePropensity` instead, with the counts, whenever the
log holds such a row.

## Outcome records

An outcome record is `kind: "outcome"` with `decision_id`, `at`, `tenant` and `status`.
The status is one of `PENDING`, `UNVERIFIED`, `VERIFIED_SUCCESS`, `VERIFIED_FAILURE` or `CENSORED`.
It also carries `reward`, `abstained` and, when given, `reason`.

- **No outcome means pending.** A decision without an outcome reads as `PENDING` (`outcome_status(records, id)`). It is
  never a zero reward.
- **No reward for `PENDING` or `CENSORED`.** Their `reward` is always `null`, and `CENSORED` needs a `reason`.
- **Abstained decisions.** An abstained decision has no served-arm reward.
- **Rewards from the runtime.** The reward `learn_from_plan` reports is the runtime's measured reward, not a
  verification, so it is logged as `UNVERIFIED`.
- **Bad input is refused.** Invalid combinations raise `ValueError` before anything is written.

Outcome records written through a join table (`PendingOutcomes`, below) also carry `outcome_kind` (the kind deciding the
reward, or null), `event` (`observed`, `duplicate`, `corrected`, `revoked` or `expired`) and `event_kind` (the kind the
event was about). Every such record states the decision's outcome after the event, so the latest record for a decision
is its outcome: a revoked decision with nothing left reads `PENDING` again. Readers that do not know these fields can
ignore them; the schema stays `cr.decision-log/1`.

### Joining outcomes to decisions

`PendingOutcomes` (`context_runtime/optimizer/decision_log.py`) holds the open decisions by id, each with what it served
and the latest value per outcome kind. It keeps a decision for `window_s` (default 7 days) and at most `max_decisions`
(default 10 000) at once, dropping the oldest first. A decision that expires or is dropped without any outcome is
passed to `on_expire`; the chat tenant records it as `CENSORED` with the reason `outcome window expired` or `evicted`.
`hold(decision_id)` gives the entry under a lock, so reconciling an outcome with what was learned is atomic.

## Privacy

**Kept to digests and references.**
- Records hold no goal text, retrieved content, prompts or answers, and no raw context string.
- The selection context is an intent bucket from a small vocabulary. An unsalted digest of it can be reversed by trying
  the bucket names, so pass a secret `salt` if the bucket names are themselves sensitive.

**Callers must keep identifiers out of `context` and plan keys.**
- `context` comes from the caller or from `context_of`.
- Plan keys come from the retrieval method, generation strategy and model tier.
- The built-in caller, `ContextRuntime(learning=True)`, uses the constant context `"default"`.
- A caller that supplies its own `context_of` must not return user identifiers or user content from it.
- `tenant` must be an opaque reference, not a name or email.

**Retention.**
- Both reference stores take `max_age_s`.
- `MemoryDecisionStore` drops expired records on every write.
- `JsonlDecisionStore` drops them when `purge_expired()` is called, which should be done on a schedule.
- An expired decision takes its outcomes with it, even ones reported later.

**Deletion.**
- `delete_by_tenant(tenant)` removes every record of a tenant.
- `delete_by_decision_id(id)` removes one decision and its outcomes.
- The JSONL store rewrites its file atomically, with mode 0600. Run retention and deletion from one process; appends
  from several processes are safe.

## Failures and the kill switch

- **Failures never reach serving.** A sink that raises, or any error while building a record, never reaches
  `select`, `learn_from_plan` or `execute`. It is counted in `DecisionLog.errors` and logged once. When a decision
  record could not be written, the plan carries no `decision_id`.
- **The kill switch does not stop logging.** `CR_LEARNING_FROZEN=1`, or the bandit's `.frozen`, stops learning and
  exploration for the served policy and for every shadow candidate. Decisions are still logged, with `frozen: true`,
  so a frozen period stays visible in the evidence.

## Deployment

This module is a mechanism only. Turning it on anywhere, and choosing the retention period, the salt and where the file
lives, is a deployment decision. Production use needs the owner's approval.
