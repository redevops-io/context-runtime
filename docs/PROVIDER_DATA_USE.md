# Provider data-use enforcement in the Context Runtime

A provider's terms decide what may be done with the data its connector returns: whether it may go to an external model, be kept, be learned from, be used for training, be pooled across customers. The registry of those terms (a tri-state per dimension, `UNKNOWN` = deny, with clause references and legal-review status) lives in agentic-os (`agentic_os/integrations/business/provider_data_use.yaml`; operator guide `docs/PROVIDER_DATA_USE_POLICY.md` there). This runtime enforces it where it moves data.

## What is here

- `context_runtime/policy/data_use.py`: the decision engine. One standard-library file, **the same file agentic-os ships**; `tests/data/data_use_conformance.json` runs against both copies, and each repo pins the file's SHA-256. `decide(request)` is a pure function: no clock, I/O, randomness or model. Provenance labels (`Label`, `Tagged`) only ever tighten: `derive()` unions its inputs' provider policies, so derived data carries the strictest restriction of any input.
- `context_runtime/policy/data_use_guard.py`: `DataUseGuard` adapts it to retrieved `Hit`s and model plugins; `DataUseGuardedModel` checks each model call against the provenance scope it runs in.

## Labels on hits

A hit carries its label in `meta["data_use"]` (`tag_hit(hit, label)`). The guard reads three cases:

| Hit | Treatment |
|---|---|
| has a label | judged by the provider policy it carries (and today's registry, if one is given) |
| no label, but `meta` names a provider (`provider`, `connector`, `source_provider`) | the label was stripped: denied (`DENY_UNTAGGED`) |
| neither | local data, not gated; with `DataUseGuard(strict=True)` it is untagged and denied |

## Enforcement points

| Point | Status | Where |
|---|---|---|
| Model egress: provider data to a model | implemented | `ContextRuntime.execute` checks the hits before any model call (typed `Limitation("data_use_denied")`, no call made); every model call inside is wrapped and checked again |
| Learning: an outcome derived from provider data entering the online optimizer | implemented | `execute` skips `learn_from_plan` unless runtime adaptive learning is allowed; the decision is in `trace.extra["data_use"]` |
| Operational telemetry: cost/latency statistics | implemented | `estimator.observe` needs operational use only |
| Persistence: chat memory | implemented | `ChatMemoryStore(data_use=guard).add(turn, provenance=run.provenance)` |
| Persistence: traces, plan cache, evidence store | designed only | traces hold the question text and chunk ids; they are not gated here, so treat a trace sink as part of the trust boundary |
| Export | in agentic-os | `DataUseGate.export`, `DataUseEgressPolicy` |

`RunResult.provenance` is the label of the answer (derived from every hit's label): carry it with the answer to the next gate.

## Using it

```python
from context_runtime import ContextRuntime
from context_runtime.policy import DataUseGuard, ModelDestination

guard = DataUseGuard(registry,                       # a PolicyRegistry; None = rely on the policy frozen into each label
                     seal_key=key,                   # optional: HMAC-seal labels so an edited label is refused
                     destinations={"my_local_model": ModelDestination("in_boundary_model")},
                     default_destination=ModelDestination("external_model"))   # an unnamed model is treated as external
rt = ContextRuntime(models=..., retriever=..., data_use=guard)
```

`destinations` is keyed by the model plugin's `info().name`. Conditions a destination can attest (`destination_no_training`, `destination_zero_retention`, `written_agreement_with_recipient`) go in `ModelDestination(conditions=...)`; they are what a RESTRICTED dimension asks for. Without a guard (`data_use=None`) nothing changes.

Synthetic data (a label from `synthetic_label("generator-name")`) is exempt, and the receipt says so. Use it for development, research and evaluation wherever provider data-use rights are unclear.

## Limits

A caller with code access can build a label; the optional seal key raises the bar but is not a boundary against that caller. Untagged data from a surface that never adopted labels is only caught in `strict` mode or when it still names its provider.
