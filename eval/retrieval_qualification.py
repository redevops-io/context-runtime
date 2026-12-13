"""Qualification harness for adaptive execution: retrieval arms A-D, generation replay, and the combined plan.

Runs the control plane in this process (its real chat route through the ASGI stack, the real tenants, corpora, DIVER
index and upstream model, all configured from the environment as a deployment would be) and writes one JSON object per
(item, arm) in the results schema of a pre-registered qualification spec. Requests run sequentially.

Arms (stage 1). Each arm is the configuration a deployment would set, applied through the control plane's own
configuration functions, so the selector an arm gets is the one that configuration produces:

  A   CR_FROZEN_POLICY=fixed                                   fixed hybrid:k5:norr
  B   CR_FROZEN_POLICY=default CR_ADAPTIVE_DIVER=off           the cost optimizer without DIVER
  C   CR_FROZEN_POLICY=default CR_ADAPTIVE_DIVER=always        DIVER on every request
  D   CR_FROZEN_POLICY=default CR_ADAPTIVE_DIVER=auto          the cost optimizer with DIVER as a candidate
  S3L D with CR_ADAPTIVE_GENERATION=adaptive                   the combined plan, live (optional)

Stage 1 pins generation to the fixed grounded prompt (CR_ADAPTIVE_GENERATION=fixed) for A-D. Stage 2 replays arm D's
served evidence (ids, text, order) into the runtime's generation step: S2F with the fixed grounded prompt, S2A with the
generation strategy the runtime selects. Nothing retrieves during stage 2.

  python eval/retrieval_qualification.py stage1 --items dev.jsonl --spec SPEC.md --out results_stage1.jsonl
  python eval/retrieval_qualification.py stage2 --items dev.jsonl --spec SPEC.md --stage1 results_stage1.jsonl \\
      --evidence-out evidence_D.jsonl --out results_stage2.jsonl
  python eval/retrieval_qualification.py freeze-info --spec SPEC.md --out freeze_info.json

Measurement (recorded in the freeze file):
  latency_ms      wall clock around the in-process HTTP request (send to last byte of the response body)
  upstream_calls  model calls the runtime made for the request, from its trace: DIVER expansion and rerank plus every
                  generation call. The embedder runs in process (no inference endpoint), so it adds none
  cpu_ms          process CPU time (user + system) consumed during the request
  peak_rss_mb     the process's highest RSS during the request, sampled at 20 Hz from /proc/self/status
  retrieval_ms    trace costs.latency_ms.total_retrieval (request start in the runtime to evidence served)
  selection_ms    trace generation.selection_ms (generation-strategy selection)
  generation_ms   trace costs.latency_ms.generation (sum of the generation calls, first byte sent to response read)
  tokens          upstream-reported usage: DIVER calls (trace costs.tokens) plus generation calls (costs.generation)
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import random
import re
import secrets
import sys
import threading
import time

SEED = 20261213
STAGE1_ARMS = ("A", "B", "C", "D")
ARM_ENV = {
    "A": {"CR_FROZEN_POLICY": "fixed", "CR_ADAPTIVE_DIVER": "auto", "CR_ADAPTIVE_GENERATION": "fixed"},
    "B": {"CR_FROZEN_POLICY": "default", "CR_ADAPTIVE_DIVER": "off", "CR_ADAPTIVE_GENERATION": "fixed"},
    "C": {"CR_FROZEN_POLICY": "default", "CR_ADAPTIVE_DIVER": "always", "CR_ADAPTIVE_GENERATION": "fixed"},
    "D": {"CR_FROZEN_POLICY": "default", "CR_ADAPTIVE_DIVER": "auto", "CR_ADAPTIVE_GENERATION": "fixed"},
    "S3L": {"CR_FROZEN_POLICY": "default", "CR_ADAPTIVE_DIVER": "auto", "CR_ADAPTIVE_GENERATION": "adaptive"},
    "S2F": {"CR_FROZEN_POLICY": "default", "CR_ADAPTIVE_DIVER": "auto", "CR_ADAPTIVE_GENERATION": "fixed"},
    "S2A": {"CR_FROZEN_POLICY": "default", "CR_ADAPTIVE_DIVER": "auto", "CR_ADAPTIVE_GENERATION": "adaptive"},
}
MAX_TOKENS = int(os.getenv("QUAL_MAX_TOKENS", "4096"))
RETRIES = 2
WARMUP = 5
_CITE = re.compile(r"\[(\d+(?:\s*(?:[,;]|–|-|and)\s*\d+)*)\]")


# ──────────────────────────── inputs ────────────────────────────

def load_items(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def spec_system_message(spec_path: str) -> str:
    """The system message of the spec's settings section: the block quote after '**Prompt.**', joined verbatim."""
    with open(spec_path, encoding="utf-8") as fh:
        text = fh.read()
    after = text.split("**Prompt.**", 1)[1]
    lines, started = [], False
    for line in after.splitlines():
        if line.startswith(">"):
            started = True
            lines.append(line[1:].strip())
        elif started:
            break
    if not lines:
        raise SystemExit("no system message block quote after **Prompt.** in the spec")
    return " ".join(lines)


def norm_id(x: str) -> str:
    return str(x).split("::", 1)[0].rsplit("/", 1)[-1]


def evidence_hash(ids) -> str:
    return hashlib.sha256("\n".join(norm_id(i) for i in (ids or [])).encode("utf-8")).hexdigest()


def cited_ids(answer: str, served: list[str]) -> list[str]:
    """[n] markers (also [1, 3], [1-3]) mapped to the n-th served chunk, in first-cited order."""
    out: list[str] = []
    for m in _CITE.finditer(answer or ""):
        nums: list[int] = []
        for part in re.split(r"\s*(?:[,;]|and)\s*", m.group(1)):
            rng = re.split(r"\s*(?:–|-)\s*", part)
            if len(rng) == 2 and rng[0].isdigit() and rng[1].isdigit() and int(rng[1]) - int(rng[0]) < 50:
                nums.extend(range(int(rng[0]), int(rng[1]) + 1))
            elif part.strip().isdigit():
                nums.append(int(part))
        for n in nums:
            if 1 <= n <= len(served) and served[n - 1] not in out:
                out.append(served[n - 1])
    return out


# ──────────────────────────── measurement ────────────────────────────

class RssSampler:
    """The process's RSS, sampled at 20 Hz; ``window()`` gives the peak since the last reset."""

    def __init__(self, hz: float = 20.0):
        self.period, self.peak, self._stop = 1.0 / hz, 0.0, threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()

    @staticmethod
    def rss_mb() -> float:
        try:
            with open("/proc/self/status", encoding="ascii") as fh:
                for line in fh:
                    if line.startswith("VmRSS:"):
                        return int(line.split()[1]) / 1024.0
        except OSError:
            pass
        import resource
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return r / (1024.0 * 1024.0) if sys.platform == "darwin" else r / 1024.0

    def _run(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, self.rss_mb())
            time.sleep(self.period)

    def reset(self):
        self.peak = self.rss_mb()

    def window(self) -> float:
        return round(max(self.peak, self.rss_mb()), 1)


@contextlib.contextmanager
def env(values: dict):
    old = {k: os.environ.get(k) for k in values}
    os.environ.update({k: v for k, v in values.items() if v is not None})
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


# ──────────────────────────── the runtime in process ────────────────────────────

class Runtime:
    def __init__(self):
        self.admin_key = secrets.token_urlsafe(24)
        self.reader_key = secrets.token_urlsafe(24)
        os.environ["CONTEXT_RUNTIME_API_KEY"] = self.admin_key          # throwaway, this process only
        os.environ["CR_TENANT_KEYS"] = f"{self.reader_key}=*"
        os.environ.setdefault("CR_FROZEN_POLICY", "default")
        os.environ.setdefault("CR_ADAPTIVE_GENERATION", "fixed")
        t = time.perf_counter()
        import context_runtime.control_plane.app as cp                   # builds and indexes the tenants
        from context_runtime.integrations import librechat as lc
        from fastapi.testclient import TestClient
        self.startup_s = round(time.perf_counter() - t, 1)
        self.cp, self.lc = cp, lc
        self.client = TestClient(cp.app, raise_server_exceptions=False,
                                 headers={"Authorization": f"Bearer {self.reader_key}"})
        self.rss = RssSampler()
        self.last_ctx: dict = {}
        self._arms: dict = {}
        original_retrieve = lc.LibreChatTenant.retrieve

        def retrieve(tenant, request, *, caller=None):                  # keep the served texts for the row
            ctx = original_retrieve(tenant, request, caller=caller)
            self.last_ctx = {"ids": [h.chunk_id for h in ctx.hits], "texts": [h.text for h in ctx.hits],
                             "context": ctx.context}
            return ctx
        lc.LibreChatTenant.retrieve = retrieve

    def configure(self, arm: str) -> dict:
        """Apply an arm's configuration to every tenant through the control plane's own configuration functions."""
        cp = self.cp
        if arm not in self._arms:
            with env(ARM_ENV[arm]):
                self._arms[arm] = {tid: (cp._fixed_strategy(t.strategies), cp._adaptive_selector())
                                   for tid, t in cp._TENANTS.items()}
        for tid, tenant in cp._TENANTS.items():
            tenant.fixed_strategy, tenant.adaptive = self._arms[arm][tid]
        return {tid: self.describe(t) for tid, t in cp._TENANTS.items()}

    @staticmethod
    def describe(tenant) -> dict:
        sel = tenant.adaptive
        return {"mode": tenant.selection_mode,
                "fixed_strategy": tenant.fixed_strategy.key if tenant.fixed_strategy else None,
                "diver_policy": sel.diver_policy if sel else None,
                "generation_policy": sel.generation_policy if sel else "fixed",
                "params_digest": sel.params_digest() if sel else None,
                "candidates": [s.key for s in tenant.strategies],
                "diver_arm": tenant.diver_arm() is not None}

    def chat(self, model: str, system: str, question: str) -> tuple[int, dict, float]:
        body = {"model": model, "stream": False, "temperature": 0, "max_tokens": MAX_TOKENS,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": question}]}
        t = time.perf_counter()
        r = self.client.post("/v1/chat/completions", json=body)
        data = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
        return r.status_code, data, round((time.perf_counter() - t) * 1000.0, 1)

    def learned_state_hash(self) -> str:
        """Digest of every tenant's learned state as loaded (bandit statistics, quality ledger, calibration)."""
        h = hashlib.sha256()
        for tid in sorted(self.cp._TENANTS):
            t = self.cp._TENANTS[tid]
            h.update(tid.encode())
            h.update(json.dumps(t.bandit.stats, sort_keys=True, default=str).encode())
            h.update(repr(getattr(t.quality_ledger, "data", None)).encode())
            h.update(repr(getattr(t.calibration, "maps", t.calibration)).encode())
        return h.hexdigest()


def price_config() -> dict:
    return {"per_call_usd": float(os.getenv("QUAL_PRICE_PER_CALL_USD", "0")),
            "per_mtok_prompt_usd": float(os.getenv("CR_PRICE_PROMPT_PER_MTOK", "0") or 0),
            "per_mtok_completion_usd": float(os.getenv("CR_PRICE_COMPLETION_PER_MTOK", "0") or 0),
            "note": os.getenv("QUAL_PRICE_NOTE", "self-hosted model: no metered price, USD cost is 0")}


def usd(calls, pt, ct, prices) -> float | None:
    if calls is None:
        return None
    return round(calls * prices["per_call_usd"] + (pt or 0) * prices["per_mtok_prompt_usd"] / 1e6
                 + (ct or 0) * prices["per_mtok_completion_usd"] / 1e6, 8)


# ──────────────────────────── rows ────────────────────────────

def stage1_row(rt: Runtime, item: dict, arm: str, system: str, prices: dict) -> dict:
    row = {"item_id": item["id"], "arm": arm, "run": 0, "stage": 1, "tenant": item["tenant"], "error": None,
           "retries": 0}
    for attempt in range(RETRIES + 1):
        rt.last_ctx = {}
        rt.rss.reset()
        c0 = time.process_time()
        status, data, latency = rt.chat(item["tenant"], system, item["question"])
        cpu = round((time.process_time() - c0) * 1000.0, 1)
        peak = rt.rss.window()
        if status < 500 and status != 0:
            break
        row["retries"] = attempt + 1
        print(f"  retry {item['id']} {arm}: HTTP {status}", file=sys.stderr, flush=True)
    row.update(latency_ms=latency, cpu_ms=cpu, peak_rss_mb=peak)
    if status != 200 or "context_runtime" not in data:
        row.update(error=f"HTTP {status}", answer="", cited_ids=[], retrieved_ids=[], served_texts=[],
                   upstream_calls=None, strategy=None, diver_selected=False)
        return row
    cr = data["context_runtime"]
    tr = cr.get("trace") or {}
    costs, gen = tr.get("costs") or {}, tr.get("generation") or {}
    inf, gcost = costs.get("inference") or {}, costs.get("generation") or {}
    served = list(cr.get("citations") or [])
    texts = rt.last_ctx.get("texts") if rt.last_ctx.get("ids") == served else None
    answer = (data.get("choices") or [{}])[0].get("message", {}).get("content", "") or ""
    hops = (tr.get("execution") or {}).get("hops") or []
    rounds = [h.get("evidence") or [] for h in hops if h.get("kind") in ("first_pass", "retrieve")]
    calls = inf.get("upstream_calls")
    pt = inf.get("prompt_tokens") if inf else None
    ct = inf.get("completion_tokens") if inf else None
    fb = gen.get("fallback")
    fb = fb if fb and fb.get("from") is not None else None      # a strategy that failed, not "nothing to select"
    sel_fb = (tr.get("selection") or {}).get("fallback")
    row.update(
        answer=answer, cited_ids=cited_ids(answer, served), retrieved_ids=served, retrieved_ids_by_round=rounds,
        served_texts=texts if texts is not None else [], served_texts_captured=texts is not None,
        evidence_hash=evidence_hash(served),
        upstream_calls=calls, strategy=cr.get("strategy"), diver_selected=cr.get("engine") == "diver",
        engine=cr.get("engine"), intent_bucket=((tr.get("selection") or {}).get("features") or {}).get("intent_bucket"),
        selection_fallback=sel_fb,
        generation_strategy=gen.get("strategy"), generation_strategy_selected=gen.get("selected") or gen.get("strategy"),
        generation_strategy_applied=gen.get("strategy"), fallback=bool(fb), fallback_reason=(fb or {}).get("reason"),
        prompt_tokens=pt, completion_tokens=ct, usage_complete=bool(inf.get("usage_complete")),
        generation_prompt_tokens=gcost.get("prompt_tokens"), generation_completion_tokens=gcost.get("completion_tokens"),
        retrieval_ms=(costs.get("latency_ms") or {}).get("total_retrieval"),
        selection_ms=gen.get("selection_ms"), generation_ms=(costs.get("latency_ms") or {}).get("generation"),
        cost=usd(calls, pt, ct, prices), diver=(tr.get("execution") or {}).get("diver"),
        trace_truncated=tr.get("truncated"), abstained=cr.get("abstained"))
    return row


def stage2_row(rt: Runtime, item: dict, arm: str, ev: dict, system: str, prices: dict) -> dict:
    cp, lc = rt.cp, rt.lc
    tenant = cp._TENANTS[item["tenant"]]
    texts = list(ev.get("served_texts") or [])
    ids = list(ev.get("retrieved_ids") or [])
    row = {"item_id": item["id"], "arm": arm, "run": 0, "stage": 2, "tenant": item["tenant"], "error": None,
           "retries": 0, "retrieved_ids": ids, "served_texts": texts, "evidence_hash": evidence_hash(ids),
           "strategy": ev.get("strategy"), "diver_selected": bool(ev.get("diver_selected")), "retrieval_ms": None}
    sel = tenant.adaptive
    t = time.perf_counter()
    first = sel.first_pass(item["question"], tenant.strategies, tenant=tenant.tenant_id)   # planning only, no retrieval
    plan_ms = round((time.perf_counter() - t) * 1000.0, 3)
    generation = dict(first.generation)
    strategy = next((s for s in tenant.strategies if s.key == ev.get("strategy")), tenant.strategies[0])
    req = cp.ChatCompletionReq(model=item["tenant"], temperature=0, max_tokens=MAX_TOKENS, stream=False,
                               messages=[{"role": "system", "content": system},
                                         {"role": "user", "content": item["question"]}])
    for attempt in range(RETRIES + 1):
        ctx = lc.ChatContext(item["question"], strategy, (), "\n\n".join(f"[{i + 1}] {x}" for i, x in enumerate(texts)),
                             first.plan, trace={"generation": dict(generation), "costs": {"upstream_calls": 0}})
        rt.rss.reset()
        c0, w0 = time.process_time(), time.perf_counter()
        try:
            answer, _usage, _model = cp._generate_answer(tenant, req, ctx)
            err = None
        except Exception as exc:  # noqa: BLE001 — infrastructure error: retried, then recorded
            answer, err = "", f"{type(exc).__name__}"
        latency = round((time.perf_counter() - w0) * 1000.0, 1)
        cpu, peak = round((time.process_time() - c0) * 1000.0, 1), rt.rss.window()
        if err is None:
            break
        row["retries"] = attempt + 1
        print(f"  retry {item['id']} {arm}: {err}", file=sys.stderr, flush=True)
    tr = ctx.trace
    gen, costs = tr.get("generation") or {}, tr.get("costs") or {}
    g = costs.get("generation") or {}
    fb = gen.get("fallback")
    fb = fb if fb and fb.get("from") is not None else None
    calls = g.get("calls")
    row.update(error=err, answer=answer, cited_ids=cited_ids(answer, ids), latency_ms=latency, cpu_ms=cpu,
               peak_rss_mb=peak, upstream_calls=calls, generation_strategy=gen.get("strategy"),
               generation_strategy_selected=gen.get("selected") or gen.get("strategy"),
               generation_strategy_applied=gen.get("strategy"), fallback=fb is not None,
               fallback_reason=(fb or {}).get("reason"), prompt_tokens=g.get("prompt_tokens"),
               completion_tokens=g.get("completion_tokens"), usage_complete=bool(g.get("usage_complete")),
               generation_prompt_tokens=g.get("prompt_tokens"), generation_completion_tokens=g.get("completion_tokens"),
               selection_ms=gen.get("selection_ms"), planning_ms=plan_ms,
               generation_ms=(costs.get("latency_ms") or {}).get("generation"),
               cost=usd(calls, g.get("prompt_tokens"), g.get("completion_tokens"), prices),
               generation_attempts=gen.get("attempts"))
    return row


# ──────────────────────────── runs ────────────────────────────

def _done(path: str) -> set:
    if not os.path.exists(path):
        return set()
    with open(path, encoding="utf-8") as fh:
        return {(r["item_id"], r["arm"]) for r in map(json.loads, filter(str.strip, fh))}


def _batch_stats(rows: list[dict]) -> dict:
    out: dict = {}
    for arm in sorted({r["arm"] for r in rows}):
        rs = [r for r in rows if r["arm"] == arm]
        cpu = [r["cpu_ms"] for r in rs if r.get("cpu_ms") is not None]
        out[arm] = {"rows": len(rs), "cpu_ms_total": round(sum(cpu), 1),
                    "cpu_ms_mean": round(sum(cpu) / len(cpu), 1) if cpu else None,
                    "peak_rss_mb_max": max((r.get("peak_rss_mb") or 0.0) for r in rs) if rs else None,
                    "errors": sum(1 for r in rs if r.get("error"))}
    return out


def run(stage: str, args) -> None:
    system = spec_system_message(args.spec)
    items = load_items(args.items)
    if args.limit:
        items = items[: args.limit]
    prices = price_config()
    rt = Runtime()
    print(f"runtime up in {rt.startup_s}s; tenants: {sorted(rt.cp._TENANTS)}", file=sys.stderr, flush=True)
    arms = tuple(a.strip() for a in args.arms.split(",")) if args.arms else (
        STAGE1_ARMS if stage == "stage1" else ("S2F", "S2A"))
    configs = {a: rt.configure(a) for a in arms}
    evidence: dict = {}
    warm_evidence: dict = {}
    if stage == "stage2":
        evidence = write_evidence(args.stage1, args.evidence_out)
        if args.warmup_evidence:
            with open(args.warmup_evidence, encoding="utf-8") as fh:
                warm_evidence = {r["item_id"]: r for r in map(json.loads, filter(str.strip, fh))}
    done = _done(args.out) if args.resume else set()
    rng = random.Random(SEED)
    orders = []
    for it in items:
        o = list(arms)
        rng.shuffle(o)
        orders.append(o)
    if args.warmup_items and not done:
        warm = load_items(args.warmup_items)[:WARMUP]
        for arm in arms:
            rt.configure(arm)
            for it in warm:
                if stage == "stage1" or arm == "S3L":
                    rt.chat(it["tenant"], system, it["question"])
                else:
                    ev = warm_evidence.get(it["id"]) or evidence.get(it["id"]) or {"retrieved_ids": [],
                                                                                    "served_texts": []}
                    stage2_row(rt, it, arm, ev, system, prices)
        print(f"warm-up done ({len(warm)} items per arm, discarded)", file=sys.stderr, flush=True)
    written: list[dict] = []
    kept: list[str] = []
    if args.resume and os.path.exists(args.out):                 # rewritten, then continued (one writer, no append)
        with open(args.out, encoding="utf-8") as fh:
            kept = [line for line in fh if line.strip()]
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.writelines(kept)
        for it, order in zip(items, orders):
            for arm in order:
                if (it["id"], arm) in done:
                    continue
                rt.configure(arm)
                if stage == "stage1" or arm == "S3L":
                    row = stage1_row(rt, it, arm, system, prices)
                    row["stage"] = 3 if arm == "S3L" else 1
                else:
                    ev = evidence.get(it["id"]) or {"retrieved_ids": [], "served_texts": []}
                    row = stage2_row(rt, it, arm, ev, system, prices)
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()
                written.append(row)
                print(f"{it['id']} {arm} {row.get('strategy')} gen={row.get('generation_strategy_applied')} "
                      f"{row.get('latency_ms')}ms err={row.get('error')}", file=sys.stderr, flush=True)
    meta = {"stage": stage, "items": len(items), "arms": list(arms), "arm_configs": configs, "seed": SEED,
            "arm_orders": {it["id"]: o for it, o in zip(items, orders)}, "batch": _batch_stats(written),
            "startup_s": rt.startup_s, "prices": prices, "learned_state_hash": rt.learned_state_hash(),
            "system_message_sha256": hashlib.sha256(system.encode()).hexdigest()}
    with open(args.out + ".meta.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)


def write_evidence(stage1_path: str, out_path: str) -> dict:
    """evidence_D.jsonl from the stage-1 D rows: item_id, retrieved_ids (in order), served_texts, evidence_hash."""
    ev: dict = {}
    with open(stage1_path, encoding="utf-8") as fh:
        for r in map(json.loads, filter(str.strip, fh)):
            if r.get("arm") != "D":
                continue
            ids = [] if r.get("error") else list(r.get("retrieved_ids") or [])
            texts = [] if r.get("error") else list(r.get("served_texts") or [])
            if ids and len(texts) != len(ids):
                raise SystemExit(f"stage-1 D row {r['item_id']} has no served texts for its ids")
            ev[r["item_id"]] = {"item_id": r["item_id"], "retrieved_ids": ids, "served_texts": texts,
                                "evidence_hash": evidence_hash(ids), "strategy": r.get("strategy"),
                                "diver_selected": r.get("diver_selected"), "intent_bucket": r.get("intent_bucket"),
                                "diver": r.get("diver")}
    with open(out_path, "w", encoding="utf-8") as fh:
        for v in ev.values():
            fh.write(json.dumps(v, ensure_ascii=False) + "\n")
    return ev


# ──────────────────────────── freeze information ────────────────────────────

def manifest(directory: str) -> dict:
    lines, n = [], 0
    for name in sorted(os.listdir(directory)):
        p = os.path.join(directory, name)
        if os.path.isfile(p):
            with open(p, "rb") as fh:
                lines.append(f"{name}\t{hashlib.sha256(fh.read()).hexdigest()}")
            n += 1
    return {"files": n, "sha256": hashlib.sha256("".join(f"{x}\n" for x in lines).encode("utf-8")).hexdigest()}


def freeze_info(args) -> None:
    rt = Runtime()
    from context_runtime.integrations import generation as gen
    from context_runtime.reasoner import strategies as genstrat
    system = spec_system_message(args.spec)
    arms = {a: rt.configure(a) for a in ("A", "B", "C", "D", "S2F", "S2A")}
    rt.configure("D")
    sel = next(t.adaptive for t in rt.cp._TENANTS.values() if t.adaptive is not None)
    prompts = {"fixed_preamble": gen.FIXED_PREAMBLE, "grounding_rule": gen.GROUNDING_RULE,
               "format_rule": gen.FORMAT_RULE,
               **{f"style:{k}": v.system for k, v in sorted(genstrat.STRATEGIES.items())}}
    composed = {k: hashlib.sha256(gen.compose_system("[1] CONTEXT", k).encode()).hexdigest()
                for k in [gen.FIXED, *sorted(genstrat.STRATEGIES)]}
    model_ids = None
    try:
        import httpx
        base = os.getenv("CR_UPSTREAM_BASE_URL", "").rstrip("/")
        headers = {"Authorization": f"Bearer {os.environ['CR_UPSTREAM_API_KEY']}"} \
            if os.getenv("CR_UPSTREAM_API_KEY") else {}
        model_ids = [m.get("id") for m in httpx.get(base + "/models", headers=headers, timeout=30).json().get("data", [])]
    except Exception as exc:  # noqa: BLE001
        model_ids = f"unavailable ({type(exc).__name__})"
    corpora = {}
    for tid, cdir, sspec in rt.cp._parse_tenants_spec(os.getenv("CR_TENANTS", "")):
        if cdir and os.path.isdir(cdir):
            corpora[tid] = {"dir": cdir, **manifest(cdir)}
        else:
            corpora[tid] = {"shards": sspec}
    info = {
        "arms": arms, "arm_env": ARM_ENV,
        "selector_params": sel.params(),
        "learned_state_hash": rt.learned_state_hash(),
        "generation": {"policy_stage1": "fixed", "s2f_pinned_strategy": gen.FIXED,
                       "ladders": {b: list(v) for b, v in sorted(genstrat._ACTIVE_PRIORS.items())},
                       "per_strategy_settings": {k: {"thinking": v.thinking, "max_tokens": v.max_tokens,
                                                     "extractive": v.extractive, "cost_units": v.cost_units}
                                                 for k, v in sorted(genstrat.STRATEGIES.items())},
                       "prompt_sha256": {k: hashlib.sha256(v.encode()).hexdigest() for k, v in prompts.items()},
                       "composed_template_sha256": composed,
                       "context_chars": gen.CONTEXT_CHARS},
        "upstream": {"model": os.getenv("CR_UPSTREAM_MODEL"), "served_model_ids": model_ids,
                     "diver_model": os.getenv("CR_DIVER_MODEL") or os.getenv("CR_UPSTREAM_MODEL"),
                     "temperature": os.getenv("CR_UPSTREAM_TEMPERATURE"),
                     "max_tokens": {"generation": MAX_TOKENS, "floor": os.getenv("CR_UPSTREAM_MAX_TOKENS"),
                                    "diver": os.getenv("CR_DIVER_MAX_TOKENS", "4096")},
                     "top_p": "not sent (upstream default; generation is greedy at temperature 0)",
                     "seed": "not supported by the chat shim (not sent)"},
        "embedder": os.getenv("REDEVOPS_RAG_EMBED_MODEL"),
        "system_message": system, "system_message_sha256": hashlib.sha256(system.encode()).hexdigest(),
        "system_message_injection": "sent as a system-role message; the runtime appends it to its single leading "
                                    "system message (after the grounding instructions and the retrieved context), "
                                    "because the upstream accepts one system message; the user message (the "
                                    "question, verbatim) alone drives retrieval",
        "corpora": corpora, "prices": price_config(),
        "env": {k: os.getenv(k) for k in sorted(os.environ) if k.startswith("CR_") and k not in (
            "CR_UPSTREAM_API_KEY", "CR_UPSTREAM_BASE_URL", "CR_TENANT_KEYS", "CR_DECISION_LOG_SALT",
            "CR_LEARNING_KEYS", "CR_PUBLIC_READ_KEY")},
        "measurement": __doc__.split("Measurement (recorded in the freeze file):", 1)[1].strip(),
        "startup_s": rt.startup_s,
    }
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(info, fh, indent=2, default=str)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("command", choices=("stage1", "stage2", "freeze-info"))
    ap.add_argument("--items")
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arms", default="")
    ap.add_argument("--stage1")
    ap.add_argument("--evidence-out")
    ap.add_argument("--warmup-items")
    ap.add_argument("--warmup-evidence", help="stage 2: an evidence_D file covering the warm-up items (dev)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args(argv)
    if args.command == "freeze-info":
        freeze_info(args)
    else:
        run(args.command, args)


if __name__ == "__main__":
    main()
