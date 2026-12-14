# What learns in the Context Runtime, and how to see, stop and undo it

**The rule.** A learner chooses among alternatives somebody declared, or keeps a statistic that informs such a choice. No
learner changes policy, approval, authorization, egress or verification code or configuration. The list of every learner,
with what it may change, is `context_runtime/learning/registry.py`; `tests/test_learner_registry.py` fails when a class that
learns is not on it. Nothing here optimizes the optimizer, and nothing promotes a learned value into configuration.

Two things the registry says plainly:

* Most learners go through the shared bandit and so have its switch, reset, rollback and ledger. Pattern memory and the
  zoning population governor have **no kill switch and no ledger**. The cost model and the quality ledger have no ledger,
  but `CR_LEARNING_FROZEN=1` stops them.
* `LearningAggregator` is the one learner whose set of arms is not fixed in code: an outcome event naming an unknown plan
  shape adds it. Whoever can publish to its bus can add an arm.

## The shared bandit

**Provenance.** Every observation of a persisted policy is appended to `<policy>.ledger.jsonl` (mode 0600) with who or what
produced it: only `source`, `run_id`, `principal`, `plan_hash`. It takes no request or customer text. Attribute without
changing the learners in between:

    from context_runtime.learning.ledger import provenance
    with provenance(source="verifier", run_id=run.id, principal=user):
        tenant.record_outcome(question, success)

An observation nobody attributed is recorded as `unattributed`. A policy learned before the ledger existed starts it as a
baseline. The ledger is bounded (20 MB, then one older file; history restarts from a baseline).

**Stop.** `CR_LEARNING_FROZEN=1` (or `bandit.frozen = True`, or `EpsilonGreedyBandit(..., frozen=True)` to freeze it
before its file is read): nothing is learned, nothing is explored and nothing is
written (no snapshot, no ledger entry); what was already learned still decides. While frozen, only arms with at least
one observation decide, where a context has any: an arm never observed is not served on its optimistic prior, because
nothing would ever correct it. To stop the learned values deciding, reset them. The switch also stops the quality ledger, the cost-model statistics, calibration rows and the chat tenant's passage
judge; [chat-demo-learning-modes.md](chat-demo-learning-modes.md#what-the-kill-switch-stops) lists what it stops and what it
leaves on. In the control plane, `CR_FROZEN_POLICY=default` serves a fixed
default strategy instead and reads no learned file (see [chat-demo-learning-modes.md](chat-demo-learning-modes.md)).

**Who decides the default.** For the library the switch is permissive, as it always was: `CR_LEARNING_FROZEN` unset, or
anything but `1`/`true`/`yes`/`on`, means learning is on (`learning_frozen()`). A service that must fail closed decides
itself and passes its decision explicitly (`frozen=True` on each learner it builds, `request_learning(False)` around the
work it serves). The control plane does: it learns only when `CR_LEARNING_FROZEN` is explicitly `0`, `false` or `off`, and
an unset or unrecognised value means frozen. A research or learning deployment of the control plane must therefore set
`CR_LEARNING_FROZEN=0`.

**Inspection is read only.** `ContextRuntime.plan`, `explain` and `simulate`, and `LibreChatTenant.explain`, `compare`,
`suggest` and `policy`, change nothing a learner holds: no random draw, no exploration counter, no learned value or
context entry, no calibration row, no decision record. They show the arm the current policy would serve without
exploring (`bandit.greedy`, `BanditOptimizer.preview`) and label it as not executed; the other candidates are alternatives,
"not executed". They write no plan-cache entry either. The real decision is `ContextRuntime.decide` (used by `run`) and the
tenant's `retrieve`. A plan from `plan()` is never learned from: `execute` on a learning runtime and
`BanditOptimizer.learn_from_plan` refuse it with `NotADecision`, so code that executes a plan must take it from `decide()`.
`tests/test_readonly_inspection.py` checks every piece of learner state byte for byte before and after.

**Undo.** With the service stopped:

    python -m context_runtime.learning.admin status   policy.json
    python -m context_runtime.learning.admin rollback policy.json --by NAME --principal P          # preview
    python -m context_runtime.learning.admin rollback policy.json --by NAME --principal P --apply
    python -m context_runtime.learning.admin reset    policy.json --by NAME --context CTX --apply
    python -m context_runtime.learning.admin approve  policy.json --by NAME --apply        # versioned files only

A rollback is applied only if the ledger reproduces the live policy. If an entry was ever lost (a full disk, a deleted
line) it refuses, because it could not say what the policy would have been.

**Versioned, approved, or quarantined.** A persisted policy is a versioned learned-state file (`learning/state.py`): a
header with the format, schema version, kind, creating version, scope and approval status, then the state. A file without
that header (anything written before it existed), a damaged one, or one of another kind or scope is **quarantined**: not
loaded, left where it is byte for byte (it used to be renamed), never written over (its ledger included), and reported
(`status()["quarantined"]`, one warning, `learning.state.quarantined()`). Learning, if on, starts blank in memory. With
`require_approved=True`, which the control plane always sets, a file is loaded only once an operator approved it
(`admin approve`). New learning is written back as unapproved.

## Selecting from a Self-Improvement Memory

`context_runtime/learning/sim_select.py` chooses what to show of an agent-harness `agent-harness.sim/1` record when the
complete record, which the method (arXiv:2611.18856 §3.2) gives the optimizer, does not fit a budget. It is not a learner
and stores nothing. When the record fits, it is returned unchanged. Otherwise it returns a view for one decision in which
no problem disappears (shown, or listed with its failed predictions and broken tasks), a shown problem keeps every attempt
and every measured field, regression evidence bearing on the decision is always shown, and relationships between problems
are stated; if that does not fit it raises rather than drop evidence. `select()` also returns a report (tokens, what was
compacted or omitted, relevant problems omitted) for comparing it with complete memory.

**Not established:** that an optimizer does as well with a view as with the complete record. No optimizer run exists yet.

## Not built

A record of lessons separate from the learned values; a promotion gate for anything stronger than a choice among declared
arms; a held-out regression guard per learner; tenant identity in the bandit's key (isolation is each tenant owning its
instance and file).
