# Selector regression benchmark

This directory is the canonical regression benchmark for the online plan selector (`context_runtime/optimizer/online.py`,
`BanditOptimizer`). Every proposal that would change how the selector chooses must be evaluated against it before it can
be considered. That covers a new default, a new exploration rule, a new prior, or a new update rule.

| file | what it is |
|---|---|
| `SPEC.json` | the frozen specification: scenarios, seeds, policies and the promotion criterion. Never edited. |
| `SPEC.json.sha256` | its SHA-256. `eval/selector_eval.py` refuses a spec that does not match. |
| `RESULTS.md` | the held-out results of the first comparison. **Synthetic**: simulated feedback, no real traffic. |

Run the harness:

```bash
PYTHONPATH=. python eval/selector_eval.py --smoke                                         # quick check, checks the spec hash
PYTHONPATH=. python eval/selector_eval.py evaluate --spec eval/selector/SPEC.json --out "$OUT"   # the frozen comparison; OUT is a new output directory
```

## What passing means

`SPEC.json` holds the criterion (`criterion`). A challenger passes only if all of these hold:
- it is better than the default in at least 3 of the 5 base scenarios, including one of drifting, novel or many_plans;
- it is worse in none of the 8 scenarios;
- it meets the cold-start guardrail in every scenario.

The tests are paired and one-sided, with a Bonferroni correction for "better".

Passing this benchmark is necessary, not sufficient:
- **Regression gate.** A selector change that fails here is not proposed further.
- **New learning methods** must also be qualified on independent scenarios they were not developed on:
  - a new frozen specification with held-out scenario families, not only fresh seeds of these;
  - committed, with its hash, before any evaluation run.

  Reusing this benchmark's scenarios for development and qualification at once does not count.
- **Defaults** change only with shadow-log evidence from real traffic (`docs/decision-log.md`) and owner approval.

## Rules for this directory

- A frozen spec is never edited. A correction is a new file (for example `SPEC@2.json` with its own `.sha256`), committed
  before it is run, and the earlier output is kept.
- Results are labelled synthetic unless they come from real decision logs collected under `docs/decision-log.md`.
