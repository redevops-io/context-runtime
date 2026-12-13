# Query Board response contract (`cr.query-board/v3`, trace `cr.retrieval-trace/v1`)

The Query Board (the LibreChat retrieval panel) reads two read-only control-plane routes, `POST /librechat/compare` and
`POST /librechat/explain`. This document fixes their JSON shapes, the execution trace they share with the chat response
(`POST /v1/chat/completions`), how a trace is bound to the request that produced it, and what changed from the earlier
shapes: the unversioned one the panel read first (v1 below) and `cr.query-board/v2` (adaptive selection, by-question
reuse of a chat turn's execution). No route was added or renamed: a gate that allows `POST /v1/chat/completions`,
`POST /librechat/compare` and `POST /librechat/explain` needs no change.

## Semantics

* **Every request executes afresh.** A chat turn selects the retrieval strategy, runs it, selects the generation
  strategy and writes the answer with it. Nothing is shared between requests: two visitors asking the same question, or
  one visitor asking twice, get two executions.
* **Execution ids, not lookups by question.** Each execution gets an execution id: 192 random bits
  (`secrets.token_urlsafe(24)`, 32 URL-safe characters), not derived from the request. It is returned only in the response
  of the request that executed (chat: the `X-CR-Execution-Id` header and `context_runtime.execution_id`; compare, explain
  and `/librechat/retrieve`: `execution_id`). The runtime keeps the execution in memory, bound to the caller's
  authorization context (a digest of the credential, never the credential, and its scope `read-only | may-learn`), the
  tenant (model) and a digest of the request text, for at most 120 s (`CR_TRACE_TTL_S`, capped at 120), in a bounded
  registry of 512 executions per tenant. It is never written to disk, a log or a learning record. There is no lookup
  by question.
* **Eviction.** When the registry is full the oldest execution is dropped first. Under a flood of requests through one
  shared credential an id can therefore stop working before 120 s; explain and compare then return the same 404 as for
  an unknown or expired id, with nothing about why. The gate's per-visitor and per-day limits bound the flood rate.
* **Per-visitor isolation in the demo.** Visitors reach the runtime through LibreChat's server, which uses one shared read
  credential, so the runtime cannot tell visitors apart; the credential digest alone does not isolate them. Isolation
  comes from the id: LibreChat stores it on the visitor's own message (LibreChat enforces per-user message access) and
  sends it with that message's explain or compare. Without the id nobody, including the original visitor, gets that
  execution back.
* **explain with `execution_id` describes the strategy actually executed.** It returns that execution, with the
  retrieval and generation strategies that ran and its trace (`trace_source: "chat_turn"` for a chat turn's execution).
  Nothing is re-run. The id is honoured only for the same credential digest and scope, the same tenant and, when
  `request` is sent, the same request; otherwise, and after expiry, the answer is `404 {"detail": "unknown or expired
  execution"}`, the same for unknown, expired and mismatched ids, so ids cannot be probed.
* **explain without `execution_id` executes explicitly.** It runs the selection and retrieval once (DIVER when the
  optimizer selects it: up to two upstream calls), labels it `trace_source: "query_board"`, and returns the trace inline
  with its own `execution_id`. No answer is generated, so its `generation.applied` is `false`. A gate in front of the
  control plane should count explain and compare against the same retrieval limits as chat turns.
* **compare executes the requested alternatives.** `strategies` names the alternatives to run side by side; each one is
  executed explicitly and its evidence returned. DIVER runs only when it is named (`"diver"` or `"temporal"`). Without
  `strategies` compare runs the cheap methods (bm25, vector, hybrid, community, graph) and the tenant's modality arms, as
  the panel displays them. With `execution_id`, `chosen`, `served`, `generation` and `trace` are that execution's (not
  re-selected); without it they come from one explicit execution (`trace_source: "query_board"`).
* **Permissions.** Every hop (first pass, each DIVER round, the union before the listwise rerank, the rerank output, the
  final evidence, and every compare column) is filtered by the tenant's evidence scope: the corpus it indexed and the
  optional document policy (`CR_DOCUMENT_POLICY_FILE`). Rows outside it are dropped before they reach the rerank prompt,
  the answer or the response, and counted (`dropped_by_scope`). The tenant is still chosen by the credential
  (`CR_TENANT_KEYS`); a model the credential is not bound to is refused (403).
* **No learning.** In standard mode (learning frozen, `CR_FROZEN_POLICY=default`) selection reads no learned state and
  nothing is written. Traces live only in responses and in the 120 s registry above; `CR_DECISION_LOG` is unchanged.

## Generation strategy (standard mode)

The chat answer is written with the generation strategy selected for the execution: the planner's ladder entry point for
the request's intent bucket (`reasoner/strategies.py`, a static per-bucket prior; no model call is made to choose). Every
strategy is composed on the same base, so none can widen the evidence or relax grounding and citations:

1. the fixed grounded prompt, verbatim (`You are a helpful assistant. Answer using the RETRIEVED CONTEXT below when
   relevant, citing [n]. If it is insufficient, say so.`);
2. one grounding and citation rule, identical for every strategy (only facts from the RETRIEVED CONTEXT, every fact cited
   with its `[n]`, no source outside it, say so when the answer is not there);
3. the strategy's answer style (`terse`, `reason`, `decompose`, `mapreduce`), followed by one format rule: output-format
   instructions elsewhere in the conversation (for example a required final-answer line) take precedence over the style's;
4. the same `RETRIEVED CONTEXT` block (the served, scope-filtered passages, first 6000 characters).

The client's own system messages, if any, are appended to this one system message, after the context, in their order:
upstream chat templates such as Qwen's and Llama's accept a single leading system message and reject a second one. The
other messages are passed unchanged, and only the last user message drives retrieval.

The fixed grounded prompt on its own (1 + 4, byte-identical to the earlier shim prompt) is the baseline and the
deterministic fallback. It is used when the tenant is in fixed or learned mode, when generation is pinned
(`CR_ADAPTIVE_GENERATION=fixed`), when selection cannot decide (strategy layer off, no ladder, unknown strategy), and when
the selected strategy's call fails or returns an empty answer. That last case makes exactly one more call, with the fixed
grounded prompt (never more: if that call fails, the request fails as it did before), logs a warning
(`context_runtime.generation`), records `fallback: {from, to, reason}`, lists both calls in `generation.attempts[]`, and
counts both in `costs.generation.calls` and the response's `usage`.

## Requests

```json
POST /librechat/compare
{ "request": "string", "k": 5, "model": "context-runtime-finance",
  "strategies": ["bm25", "vector", "hybrid", "community", "graph", "image", "diver"],
  "execution_id": "optional: from the response that executed the request" }

POST /librechat/explain
{ "request": "string", "k": 5, "model": "context-runtime-finance",
  "execution_id": "optional" }
```

`request` is optional when `execution_id` is given (then the execution's own request is used; if `request` is sent it
must match). Neither `request` nor `execution_id` given: `422`. `execution_id` is at most 64 characters. `k` is clamped to
1..10. `strategies` is optional (at most 12 entries); entries are method names, or strategy keys whose method part is used
(`"hybrid:k5:norr"` -> `hybrid`); `diver` and `temporal` both mean DIVER. Unknown or unavailable names are returned in
`ignored_strategies` and not executed.

## Chat completion

```
HTTP/1.1 200
X-CR-Execution-Id: <32 URL-safe characters>
```

```json
{
  "id": "chatcmpl-...", "object": "chat.completion", "choices": ["..."], "usage": {"...": "every generation call"},
  "context_runtime": {
    "contract": "cr.query-board/v3",
    "execution_id": "same as the header",
    "strategy": "temporal:k8:norr", "selection_mode": "adaptive", "engine": "diver",
    "citations": ["chunk ids"], "confidence": 1.0, "abstained": false, "retrieval_score": 0.7, "reward": 0.0,
    "suggestion": "...",
    "trace": "the execution trace (cr.retrieval-trace/v1)"
  }
}
```

Streamed (`stream: true`): the same header; the `context_runtime` block is a top-level field of the final chunk, which
is an ordinary OpenAI `chat.completion.chunk` object (`{"id", "object": "chat.completion.chunk", "created", "model",
"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "context_runtime": {...}}`), sent before
`data: [DONE]`. OpenAI-compatible SSE parsers ignore the extra field.

The body (or the final chunk) is the carrier to rely on: a gate may drop response headers (the demo gate forwards only
`content-type`), so `X-CR-Execution-Id` is a convenience for clients that see it.

## compare response

```json
{
  "contract": "cr.query-board/v3",
  "request": "string",
  "methods": {
    "hybrid": [ { "chunk_id": "a.txt::0", "filename": "a.txt", "score": 0.83, "snippet": "first 240 chars",
                  "text": "first 1500 chars", "image_url": "optional", "p_rel": "optional",
                  "diver": "optional: DIVER summary (see below)" } ],
    "temporal": [ "rows as above; each carries diver" ]
  },
  "alternatives": {
    "hybrid":   { "executed": true, "latency_ms": 31.2, "n": 5, "dropped_by_scope": 0 },
    "temporal": { "executed": true, "engine": "diver", "latency_ms": 2710.4, "n": 5,
                  "trace": "a DIVER trace (see below)", "error": "present only when DIVER could not run" }
  },
  "ignored_strategies": [],
  "chosen": { "key": "temporal:k8:norr", "method": "temporal", "final_k": 8, "rerank": false,
              "bucket": "temporal", "learned": null, "mode": "adaptive", "engine": "diver", "query_type": null },
  "generation": { "...": "the generation block (see explain)" },
  "served": { "context": "the served passages, first 4000 chars", "citations": ["chunk ids"] },
  "trace_source": "chat_turn | query_board",
  "execution_id": "the execution described",
  "trace": "the execution trace (cr.retrieval-trace/v1)"
}
```

The method key for DIVER is `temporal` (as in v1). A client that renders only a fixed list of method keys keeps working; a
DIVER column appears only when the client asks for it.

## explain response

```json
{
  "contract": "cr.query-board/v3",
  "request": "string", "intent_bucket": "temporal", "knowledge_representation": "document",
  "query_type": null, "context_key": "temporal",
  "decision": {
    "chosen": { "key": "temporal:k8:norr", "method": "temporal", "final_k": 8, "rerank": false, "engine": "diver" },
    "mode": "adaptive",
    "fallback": null,
    "candidates": [
      { "key": "hybrid:k5:norr", "method": "hybrid", "final_k": 5, "rerank": false, "stage": "first_pass",
        "cost_units": 1.0, "bandit": null,
        "quality": { "n": null, "quality": 0.6551, "cost": 0.1471 },
        "estimate": { "expected_recall": null, "expected_accuracy": 0.6551, "cost_usd": 0.05, "latency_s": 8.0,
                      "upstream_calls": 0, "score": 0.531, "expected_improvement": null },
        "chosen": true, "reason": "highest score under the static cost model" },
      { "key": "temporal:k8:norr", "method": "diver", "stage": "escalation", "bandit": null, "...": "...",
        "estimate": { "expected_recall": 0.62, "upstream_calls": 2, "expected_improvement": 0.031, "...": "..." },
        "chosen": true, "reason": "expected quality improvement outweighs its cost and latency" }
    ]
  },
  "generation": { "enabled": true, "policy": "adaptive", "bucket": "temporal", "ladder": ["mapreduce", "reason"],
                  "selected": "mapreduce", "strategy": "mapreduce", "applied": true, "fallback": null,
                  "attempts": [ { "strategy": "mapreduce", "latency_ms": 2210.0, "ok": true,
                                  "usage": { "prompt_tokens": 1830, "completion_tokens": 210 } } ],
                  "source": "...", "candidates": ["..."] },
  "retrieval": { "temporal": [ "the served rows, each with served: true" ] },
  "served": { "method": "temporal", "n": 8, "citations": ["..."], "max_p_rel": null, "abstain": false,
              "abstain_reason": null },
  "reward": { "learning_frozen": true, "fixed_strategy": null, "selection_mode": "adaptive", "calibrated": false,
              "quality_routing": false, "reward_beta": 0.5, "decision_log": null, "policy": "...", "note": "..." },
  "trace_source": "chat_turn | query_board",
  "execution_id": "the execution described",
  "trace": "the execution trace (cr.retrieval-trace/v1)"
}
```

`decision.candidates` lists, in adaptive mode, the first-pass candidates the optimizer scored (`stage: "first_pass"`;
methods the planner offered that are not first-pass strategies of the tenant appear with `key: null`), then the two
escalation candidates (`stage: "escalation"`: keep the first pass, or DIVER). Both a first-pass row and an escalation row
can be `chosen` (the first pass ran, then the escalation decided). In learned and fixed modes the candidates are the
tenant's strategies with their learned values, as in v1.

`retrieval` holds only the executed strategy's rows (v1 ran every method again here; that hidden re-run is gone). Use
compare for side-by-side alternatives.

## The execution trace (`cr.retrieval-trace/v1`)

Returned as `trace` by compare and explain, as `context_runtime.trace` in the chat completion, and as `trace` by
`/librechat/retrieve`. At most 32 KB of JSON: id lists (per-hop evidence, rerank input) are capped and long strings
(queries, subqueries) truncated, tightening until it fits; `truncated` says whether anything was cut. The served ids
(`execution.evidence`) are never cut.

```json
{
  "contract": "cr.retrieval-trace/v1",
  "trace_id": "16 hex",
  "execution_id": "32 URL-safe characters",
  "truncated": false,
  "tenant": "context-runtime-finance",
  "mode": "adaptive | fixed | learned",
  "selection": {
    "selector": "cost-optimizer | fixed | bandit | quality-ledger",
    "optimizer": "KnapsackOptimizer", "estimator": "HeuristicEstimator (static priors)",
    "diver_policy": "auto | off | always",
    "params_digest": "16 hex: digest of the selector parameters",
    "params": { "selector": "adaptive-execution/1", "priors": { "diver_gain": 0.35, "...": "..." }, "weights": {},
                "generation": { "policy": "adaptive | fixed", "layer_enabled": true, "ladders": {} } },
    "features": {
      "intent_bucket": "temporal", "representation": "document", "intent_confidence": 0.8,
      "complexity": 0.55, "complexity_signals": ["intent:temporal", "comparative or change"],
      "terms": 9, "entities": 1,
      "evidence": { "sufficiency": 0.61, "term_coverage": 0.67, "anchor_coverage": 0.5,
                    "best_hit_coverage": 0.56, "hits": 5, "documents": 5, "anchors": 2 }
    },
    "candidates": [ "as in explain.decision.candidates, raw estimate fields" ],
    "first_pass": "hybrid:k5:norr",
    "escalation": "sufficiency 0.61, complexity 0.55: expected improvement +0.031 outweighs 2 upstream calls and 3.0 s",
    "chosen": "temporal:k8:norr",
    "engine": "diver | single_pass",
    "fallback": null,
    "learned_state_read": false
  },
  "generation": { "policy": "adaptive", "selected": "mapreduce", "strategy": "mapreduce", "applied": true,
                  "fallback": null, "attempts": ["..."], "ladder": ["mapreduce", "reason"], "source": "..." },
  "execution": {
    "strategy": "temporal:k8:norr", "method": "temporal", "final_k": 8, "engine": "diver",
    "hops": [
      { "hop": 0, "kind": "first_pass", "strategy": "hybrid:k5:norr", "method": "hybrid",
        "evidence": ["chunk ids"], "dropped_by_scope": 0, "latency_ms": 38.1 },
      { "hop": 1, "kind": "expand", "engine": "diver", "upstream_calls": 1, "subqueries": ["..."], "latency_ms": 1210.0 },
      { "hop": 2, "kind": "retrieve", "engine": "diver", "query_kind": "question", "query": "...",
        "evidence": ["ids"], "dropped_by_scope": 0, "latency_ms": 40.2 },
      { "hop": 3, "kind": "retrieve", "engine": "diver", "query_kind": "subquery", "query": "...", "evidence": ["ids"] },
      { "hop": 6, "kind": "union", "engine": "diver", "evidence": ["ids"] },
      { "hop": 7, "kind": "rerank", "engine": "diver", "upstream_calls": 1, "skipped": false, "rerank_failed": false,
        "input": ["ids"], "evidence": ["ids"], "dropped_by_scope": 0, "latency_ms": 1400.0 }
    ],
    "evidence": ["the served chunk ids, in order"],
    "diver": { "reasoning": true, "rounds": 4, "subqueries": 3, "expand_calls": 1, "rerank_calls": 1,
               "upstream_calls": 2, "elapsed_ms": 2690.0, "pool": 25, "stage_ms": {}, "tokens": null,
               "rerank_failed": false, "dropped_by_scope": 0, "evidence": ["ids"] }
  },
  "permissions": { "tenant": "context-runtime-finance", "bounded": true, "corpus_roots": 2, "indexed_names": 5030,
                   "document_policy": "none | configured", "checked_hops": 8, "dropped_by_scope": 0,
                   "credential_scope": "read-only | may-learn" },
  "costs": { "upstream_calls": 2, "tokens": { "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0 },
             "latency_ms": { "select": 1.2, "first_pass": 38.1, "escalate": 0.4, "diver": 2690.0,
                             "total_retrieval": 2731.0 },
             "generation": { "calls": 1, "prompt_tokens": 1830, "completion_tokens": 210, "total_tokens": 2040,
                             "cost_usd": null },
             "inference": { "upstream_calls": 3, "prompt_tokens": 1830, "completion_tokens": 210,
                            "total_tokens": 2040, "cost_usd": null, "usage_reported": true } }
}
```

* `hops[*].evidence` are chunk ids, after the scope filter. Hop numbers are consecutive within one execution.
* `selection.fallback` is set when the optimizer could not decide, a first-pass candidate failed, or DIVER was selected
  and could not run as DIVER (empty index, no reasoning upstream, empty expansion, no evidence in scope):
  `{"from": "optimizer | <strategy key> | diver", "to": "hybrid:k5:norr", "reason": "..."}`. A DIVER fallback is also
  logged. The served evidence is then the declared default strategy's.
* `generation.selected` is what selection picked, `generation.strategy` what wrote the answer, `generation.fallback`
  `{from, to, reason}` or `null`, `generation.applied` whether an answer was generated with it (`false` for a Query Board
  execution and for an abstention). `fixed_grounded` names the fixed grounded prompt.
* `costs.upstream_calls` and `costs.tokens` cover the model calls made during retrieval (DIVER's expansion and rerank).
  `costs.generation` covers the answer's calls (two when a strategy fell back), `costs.inference` both. `cost_usd` is set
  when `CR_PRICE_PROMPT_PER_MTOK` and `CR_PRICE_COMPLETION_PER_MTOK` are, else `null`. Token counts are 0 when the
  upstream reports no usage (`usage_reported: false`).

## Learned values in standard mode

In standard mode (`mode: "adaptive"`) and fixed mode no learned state is read, and the contract does not carry learned
values. Learned-state fields are optional: clients must accept `null` or absent.

| field | v1 | v2/v3, adaptive mode |
|---|---|---|
| `explain.decision.candidates[].bandit` | `{n, value}` | `null` |
| `explain.decision.candidates[].quality` | learned `{n, quality, cost, blended}` | `{n: null, quality: expected_accuracy, cost: normalized estimated cost}` (static estimate) |
| `compare.chosen.learned` | bool | `null` (in learned mode: bool, as v1) |
| `compare.generation.candidates[].bandit` | learned values | `{n: 0, value: 0.0}` (no bandit is read; kept for shape) |

## Deploy order

1. The Query Board client that (a) treats `bandit` as optional and (b) stores `context_runtime.execution_id` (or the
   `X-CR-Execution-Id` header) on the user's message and sends it with that message's explain and compare ships
   **before, or together with**, a control-plane image that runs this contract.
2. A v1/v2 client that sends only `request` keeps working: it gets an explicit Query Board execution
   (`trace_source: "query_board"`), not the chat turn's. Under v2 it got the chat turn's execution by question; v3 removes
   that lookup on purpose.
3. The Query Board client deployed today formats `c.bandit.value` without a null check, so its explain strip fails on adaptive-mode
   responses (standard mode, `CR_FROZEN_POLICY=default`). Fixed mode (`CR_FROZEN_POLICY=fixed`) and learned modes keep
   `bandit` objects. The current deployment (fixed hybrid, fixed grounded prompt) stays the baseline until the client
   ships.

`tests/test_adaptive_execution.py::test_the_v1_fields_the_live_query_board_reads_are_still_present` pins the v1 fields
that client reads; `test_read_only_tenant_key_through_the_chat_and_query_board_routes` pins the v3 chat, explain and
compare fields and the 404s.

## Compatibility

| client read | v3 |
|---|---|
| `compare.methods[m][]` `{chunk_id, filename, score, snippet, text, image_url}` | unchanged |
| `compare.chosen.{key, method, bucket}` | unchanged |
| `compare.chosen.learned` | `null` in adaptive and fixed modes |
| `compare.served.citations` | unchanged (the described execution's) |
| `explain.decision.candidates[0..3].{key, chosen, reason, quality, cost_units}` | unchanged keys; values are the static estimates in adaptive mode |
| `explain.decision.candidates[].bandit.value` | `null` in adaptive mode (see above) |
| `explain.retrieval` with every method | only the executed strategy (side-by-side moved to compare) |
| v2: explain/compare by `request` returned the chat turn's execution | returns an explicit execution; pass `execution_id` for the chat turn's |
| v2: `generation.applied: false` | `true` when the answer was generated with it; see `generation.strategy` and `fallback` |
| new | `execution_id` (chat header and body, compare, explain, retrieve), `trace.truncated`, `costs.generation`, `costs.inference` |

## Configuration

| variable | default | meaning |
|---|---|---|
| `CR_FROZEN_POLICY` | `learned` | while frozen: `default` = adaptive selection (no learned state), `fixed` = hybrid:k5:norr for every request and the fixed grounded prompt, `learned` = the saved policy |
| `CR_ADAPTIVE_DIVER` | `auto` | DIVER in adaptive mode: `auto` (optimizer decides), `off` (never), `always` (every request) |
| `CR_ADAPTIVE_GENERATION` | `adaptive` | generation in adaptive mode: `adaptive` (the selected strategy) or `fixed` (the fixed grounded prompt) |
| `CR_GENSTRATEGY` | off | the generation-strategy ladders; off = the fixed grounded prompt |
| `CR_DIVER_GAIN_PRIOR`, `CR_DIVER_LATENCY_PRIOR_S`, `CR_DIVER_CALL_COST_USD`, `CR_DIVER_UPSTREAM_CALLS_PRIOR`, `CR_DIVER_COMPLEXITY_FLOOR`, `CR_ADAPTIVE_TIER` | see `integrations/adaptive_retrieval.py` | the selector's static priors (recorded in `selection.params`) |
| `CR_ADAPTIVE_FIRST_PASS_DOMINATED` | `vector` | comma-separated first-pass methods not offered on their own when the tenant has `hybrid`, which fuses their ranking with BM25; `none` offers every method |
| `CR_TRACE_TTL_S` | 120 | how long an execution id is honoured; capped at 120, 0 disables lookups |
| `CR_PRICE_PROMPT_PER_MTOK`, `CR_PRICE_COMPLETION_PER_MTOK` | unset | USD per million tokens, for `cost_usd` |
| `CR_DOCUMENT_POLICY_FILE` | unset | JSON `{"<tenant>" or "*": {"allow": [glob], "deny": [glob]}}` over document paths and file names |
