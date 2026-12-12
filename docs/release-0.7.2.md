# Release 0.7.2

A correctness release on [0.7.1](release-0.7.1.md) for the online plan selector. The full list is in
[CHANGELOG.md](../CHANGELOG.md).

## Why

`BanditOptimizer` records, with every decision, the probability with which it served the chosen plan, so that the logs can
be used for off-policy estimates (`offpolicy_values`, `OutcomeEvent.p`). With two or more eligible plans that probability
was wrong: the selector serves the greedy plan with probability 1-ε and, when it explores, picks among the *other* m-1
plans, but it logged ε/m + (1-ε) and ε/m. Every inverse-propensity weight computed from those logs was therefore wrong
too.

Separately, the learning kill switch (`CR_LEARNING_FROZEN=1`, or the bandit's `.frozen`) stopped learning but not this
selector's exploration.

## What changed

- **Logged probabilities.** Each decision records `p` (the probability of the logged arm, summed over eligible candidates
  that share its plan key), `p_candidate` (the served candidate's), `eligible` (m) and `p_basis` (`arm-marginal/1`).
  `OutcomeEvent` carries `p_basis` too.
- **Kill switch.** A frozen selector exploits only, and logs `p = 1` and `frozen: true`.
- **Earlier records.** `optimizer.online.propensity_status(row)` returns `"valid"`, `"invalid"` or `"missing"`. A record
  without `p_basis` is valid only when its `p` is exactly 1; the rest are classified invalid and never rewritten, because
  they do not say whether two eligible candidates shared an arm.

## Upgrading from 0.7.1

- Choices do not change: a seeded selector serves the same plans as in 0.7.1. Only what is logged changes.
- If you kept decision logs from `ContextRuntime(learning=True)` or a `BanditOptimizer` of your own, filter them with
  `propensity_status` before computing off-policy estimates.
- The learning selector stays off by default (`learning=False`); nothing changes for a runtime that does not turn it on.

## Verification

`tests/test_online_optimizer.py` serves 20,000 decisions per seeded fixture and checks that the logged probabilities sum to
one and match the observed serving frequencies (exploit and explore, ties, one eligible plan, policy-filtered plans, two
candidates sharing an arm). Further tests cover both freeze switches, that the first 40 choices of a seeded run equal those
recorded with 0.7.1, `propensity_status`, and `OutcomeEvent` round trips including an event written before this release.
