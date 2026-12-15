# Release 0.7.3

A correctness and evidence release on [0.7.2](release-0.7.2.md) for the online plan selector. The full list is in
[CHANGELOG.md](../CHANGELOG.md).

## Why

0.7.2 made the selector log the probability it actually served with. Two gaps remained:
- **The estimate.** `offpolicy_values` still used every row, and read a row without `p` as `p = 1`. A probability logged
  by an earlier revision, or none at all, therefore counted as a certain choice.
- **The events.** `OutcomeEvent` invented that certainty: `p` defaulted to `1.0`, also for plans that carried no
  probability.

The selector also had no way to collect evidence about its own decisions without changing them. That evidence is what
any later change to its defaults must rest on.

## What changed

- **Off-policy estimates use only trustworthy rows.**
  - `offpolicy_values` uses only the rows that `propensity_status` calls `"valid"`.
  - `offpolicy_estimate` returns the same values plus the number of rows used and skipped, by reason.
  - `include="all"` reproduces the earlier numbers.
- **No invented propensities.**
  - `OutcomeEvent.p` is `None` when it is not known.
  - Stored events load unchanged.
- **Decision logging, off by default.**
  - Enable it with `BanditOptimizer(decision_log=DecisionLog(store, ...))`; see [decision-log.md](decision-log.md).
  - Each decision is recorded before it is served, and outcomes are joined to it later by id.
  - A decision without an outcome stays `PENDING`; it is never a zero reward.
  - Records hold digests and references only. Stores apply a retention limit and delete by tenant or by decision.
  - Optional shadow candidates record what another exploration rate would have served. They use their own random stream.
- **A regression gate for the selector.**
  - `eval/selector/` holds the frozen benchmark: specification, committed hash and synthetic results.
  - `eval/selector_eval.py` is its harness.
  - Any proposal that changes how the selector chooses is evaluated against it first ([README](../eval/selector/README.md)).

## Upgrading from 0.7.2

- Choices do not change: a seeded selector serves the same plans with the same logged probabilities as in 0.7.2, with
  decision logging on or off.
- Code that computes off-policy estimates gets fewer rows if its logs contain earlier-revision or unknown probabilities.
  Call `offpolicy_estimate` to see how many were skipped.
- Code that reads `OutcomeEvent.p` must accept `None`.
- Decision logging and the learning selector both stay off unless configured. Turning either on is a deployment decision.

## Verification

- `tests/test_online_optimizer.py`:
  - rows that are invalid or missing a probability are excluded and counted;
  - `include="all"` matches values recorded with 0.7.2;
  - on 5,000 decisions logged by the selector itself, each arm's self-normalised estimate is within four standard errors
    of its true mean.
- `tests/test_decision_log.py`:
  - 10,000 seeded decisions give identical choices and probabilities with logging off, on, with shadow candidates, and
    with a failing sink;
  - records are written before their outcomes;
  - marker strings in contexts never reach a record;
  - plus retention, deletion, and round trips.
- Test counts: 3,700 passed and 25 skipped on 0.7.2 `main`, 3,706 with the estimator change. CI ran the full suite on
  Linux, Windows and two macOS versions for every change.
