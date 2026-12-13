"""LibreChat × Context Runtime — chat as a self-learning retrieval tenant.

Context Runtime handles context for every app; LibreChat is the chat app. Each user
message is a decision point: *how should we retrieve context for this request?* The
tenant lets a contextual bandit pick a **retrieval strategy** (method · depth · rerank)
per request-type, retrieves from the multimodal corpus, and learns from the ONE signal
that matters for a RAG chat — **how well the retrieved context actually answers the
request**, scored by an LLM judge (LLM-as-a-judge). Same shared bandit + cost-model as
every other tenant; only the arms (retrieval strategies) and the reward (judged
retrieval quality − retrieval cost) are app-specific.

The measurable benchmark is retrieval quality vs. the user request, so the loop is:
    request → plan → bandit picks strategy → retrieve → LLM judges the context →
    reward → policy learns the best strategy for that kind of request.
"""
from __future__ import annotations

import hashlib
import hmac
import logging
import secrets
import os
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field

from ..adapters.store_inmemory import InMemoryStore
from ..runtime.runtime import ContextRuntime
from ..types import Goal, Hit, Plan, Trace
from .bandit import EpsilonGreedyBandit
from .calibration import CalibrationLog, CalibrationMap
from .loadmeter import LoadMeter

# ──────────────────────────── the arms: retrieval strategies ────────────────────────────


@dataclass(frozen=True)
class RetrievalStrategy:
    """How to retrieve context for a request (the bandit arm)."""

    method: str = "hybrid"   # "bm25" | "vector" | "hybrid" | "graph"
    final_k: int = 5         # how many chunks to surface
    rerank: bool = False     # spend an extra rerank pass (more cost)

    @property
    def key(self) -> str:
        return f"{self.method}:k{self.final_k}:{'rr' if self.rerank else 'norr'}"

    def cost_units(self) -> float:
        # deeper retrieval + a rerank pass cost more; the frontier is cheapest-good-enough.
        extra = {"graph": 0.4, "community": 0.3, "temporal": 0.9}.get(self.method, 0.0)
        return self.final_k / 5.0 + (0.8 if self.rerank else 0.0) + extra


DEFAULT_STRATEGIES: tuple[RetrievalStrategy, ...] = (
    RetrievalStrategy("bm25", 3, False),      # cheap keyword
    RetrievalStrategy("hybrid", 5, False),    # the sensible default
    RetrievalStrategy("hybrid", 8, True),     # thorough + rerank
    RetrievalStrategy("vector", 5, False),    # semantic
    RetrievalStrategy("graph", 6, False),     # multi-hop (connective questions)
    RetrievalStrategy("community", 4, False),  # global/broad (aggregation questions)
)

# Cross-modal / visual-document / video arms — added to a tenant's strategy set only when the
# matching modality store is wired (CR_MULTIMODAL), so the bandit never picks a visual/temporal
# method against a text-only retriever. colpali (late-interaction pages) and video (timestamped
# segments) are the more expensive arms, so the cost-based planner only spends them when they win.
IMAGE_STRATEGY = RetrievalStrategy("image", 5, False)
COLPALI_STRATEGY = RetrievalStrategy("colpali", 5, False)
VIDEO_STRATEGY = RetrievalStrategy("video", 5, False)
MODALITY_METHODS = ("image", "colpali", "video")   # non-text arms, dynamically shown in compare()

# DIVER temporal-reasoning arm — added to a tenant's strategy set only when the temporal store is
# wired (CR_DIVER). It is the priciest arm (LLM query-expansion + listwise rerank), so the
# cost-based planner spends it only on the reasoning-intensive / temporal queries where it beats
# hybrid. Its "temporal" route resolves to the redevops-rag DIVER retriever (store_diver).
TEMPORAL_STRATEGY = RetrievalStrategy("temporal", 8, False)
REASONING_METHODS = ("temporal",)   # reasoning/temporal arms, dynamically shown in compare()

# The retrieval methods the transparency view (compare()) runs side-by-side. Modality + reasoning
# methods are appended dynamically in compare() only for the arms the tenant actually has.
COMPARE_METHODS = ("bm25", "vector", "hybrid", "community", "graph")

COST_LAMBDA = 0.15   # how much retrieval cost trades against judged quality

# Implicit user actions → a retrieval-quality score in [0,1]. This is the app's NATIVE
# success signal (the fleet-pattern reward): a kept/thumbs-up answer means the retrieved
# context was good; a regenerate/thumbs-down means it wasn't. Cheaper, truer, and
# deterministic vs. an LLM judge — which becomes only a cold-start bootstrap.
SIGNAL_REWARDS: dict[str, float] = {
    "thumbs_up": 1.0, "kept": 0.9, "copied": 0.9, "accepted": 0.9, "cited": 0.9,
    "follow_up": 0.6, "edited": 0.5, "neutral": 0.5,
    "regenerated": 0.15, "abandoned": 0.1, "thumbs_down": 0.0, "rejected": 0.0,
}


# ──────────────────────────── the LLM judge (the reward signal) ────────────────────────────

# A judge maps (request, retrieved_context) → quality in [0,1]. In production this is an
# LLM ("rate how well this context answers the request"); offline it is a heuristic.
Judge = "callable(request: str, context: str, hits: tuple[Hit, ...]) -> float"


def heuristic_judge(request: str, context: str, hits: tuple[Hit, ...]) -> float:
    """Offline stand-in for the LLM judge: coverage of the request's salient terms in
    the retrieved context, lightly rewarding grounded (non-empty, multi-source) results."""
    terms = {w for w in _tokens(request) if len(w) > 2}
    if not terms:
        return 0.0
    ctx = context.lower()
    covered = sum(1 for t in terms if t in ctx)
    coverage = covered / len(terms)
    grounding = min(1.0, len({h.filename for h in hits}) / 3.0)
    return round(0.8 * coverage + 0.2 * grounding, 4)


def llm_judge(model) -> Judge:
    """Build an LLM-as-a-judge from any ModelPlugin. It asks the model to score, 0..1,
    how well the retrieved context answers the request, and parses the number."""
    def _judge(request: str, context: str, hits: tuple[Hit, ...]) -> float:
        prompt = (
            "You are grading a retrieval system for a chat assistant. Given a USER "
            "REQUEST and the CONTEXT the system retrieved, rate from 0.0 to 1.0 how well "
            "the context lets an assistant answer the request (1.0 = fully sufficient and "
            "on-topic, 0.0 = irrelevant/empty). Reply with ONLY the number.\n\n"
            f"USER REQUEST:\n{request}\n\nRETRIEVED CONTEXT:\n{context[:2000]}\n\nSCORE:")
        from ..types import ModelRequest
        # Reasoning models (e.g. kimi-k2.6) emit reasoning before the answer and can
        # exhaust max_tokens mid-reasoning, returning EMPTY content — and reasoning
        # length is non-deterministic. Give ample headroom and retry on an empty reply
        # so a transient over-reason doesn't silently score 0.
        import os
        budget = int(os.getenv("CR_JUDGE_MAX_TOKENS", "2048"))
        attempts = int(os.getenv("CR_JUDGE_RETRIES", "2"))
        for _ in range(max(1, attempts)):
            result = model.complete(ModelRequest(messages=[{"role": "user", "content": prompt}],
                                                 capability="judge", max_tokens=budget))
            if (result.text or "").strip():
                return _parse_score(result.text)
        return 0.0
    return _judge


def llm_passage_judge(model):
    """Build a PER-PASSAGE relevance judge from any ModelPlugin — the labels the
    calibration map needs. One batched call asks the model which retrieved passages are
    relevant to the request and returns a 0/1 label per passage (mapped to [0,1]).

    Returns a callable ``(request, hits) -> tuple[float, ...]`` aligned with ``hits``.
    Per-query judges (heuristic_judge/llm_judge) only score the whole context; calibrating
    score→P(relevant) needs a signal at the granularity of the thing being scored — the
    passage — so this exists alongside them, not instead of them.
    """
    import os

    def _judge(request: str, hits: tuple[Hit, ...]) -> tuple[float, ...]:
        if not hits:
            return ()
        listing = "\n".join(f"[{i+1}] {(h.text or '')[:300]}" for i, h in enumerate(hits))
        prompt = (
            "You grade retrieval for a chat assistant. For the USER REQUEST below, decide "
            "for EACH numbered passage whether it is relevant/useful for answering the "
            "request. Reply with ONLY the numbers of the relevant passages, comma-separated "
            "(e.g. '1,3,4'); reply 'none' if none are relevant.\n\n"
            f"USER REQUEST:\n{request}\n\nPASSAGES:\n{listing}\n\nRELEVANT:")
        from ..types import ModelRequest
        budget = int(os.getenv("CR_JUDGE_MAX_TOKENS", "2048"))
        result = model.complete(ModelRequest(messages=[{"role": "user", "content": prompt}],
                                             capability="judge", max_tokens=budget))
        import re as _re
        idxs = {int(x) for x in _re.findall(r"\d+", result.text or "")}
        return tuple(1.0 if (i + 1) in idxs else 0.0 for i in range(len(hits)))
    return _judge


def _parse_score(text: str) -> float:
    import re
    m = re.search(r"(\d*\.?\d+)", text or "")
    if not m:
        return 0.0
    try:
        return max(0.0, min(1.0, float(m.group(1))))
    except ValueError:
        return 0.0


def _tokens(s: str) -> list[str]:
    import re
    return re.findall(r"\w+", s.lower())


def reward_from_judgment(score: float, strategy: RetrievalStrategy,
                         strategies: tuple[RetrievalStrategy, ...] = DEFAULT_STRATEGIES,
                         rel_signal: float | None = None, beta: float = 0.0) -> float:
    """Judged retrieval quality minus a normalized retrieval-cost penalty.

    The bandit previously learned from the per-query judge ALONE — it never saw how
    relevant the actually-served passages were (hit.score was thrown away). When a
    calibration map is active, ``rel_signal`` is the mean calibrated P(relevant) of the
    served hits and ``beta`` blends it into the quality term, so a strategy that returns
    genuinely relevant passages is rewarded even when the coarse per-query judge is
    lukewarm. beta=0 (or rel_signal=None) ⇒ exact legacy reward.
    """
    return reward_components(score, strategy, strategies, rel_signal, beta)[2]


def reward_components(score: float, strategy: RetrievalStrategy,
                     strategies: tuple[RetrievalStrategy, ...] = DEFAULT_STRATEGIES,
                     rel_signal: float | None = None, beta: float = 0.0) -> tuple[float, float, float]:
    """Decompose the reward into ``(quality, normalized_cost, reward)``.

    The scalar reward blends the two; keeping them apart lets the quality ledger route on
    error-character (not just $) and lets EXPLAIN show *why* an arm won. quality is the judged/
    served-relevance term (no cost penalty); cost is the arm's cost normalized to the arm set."""
    quality = score if (rel_signal is None or beta <= 0.0) else (1.0 - beta) * score + beta * rel_signal
    max_cost = max(s.cost_units() for s in strategies)
    cost_norm = strategy.cost_units() / max_cost if max_cost else 0.0
    reward = round(max(0.0, quality - COST_LAMBDA * cost_norm), 4)
    return round(quality, 4), round(cost_norm, 4), reward


# ──────────────────────────── the tenant ────────────────────────────


@dataclass
class ChatContext:
    request: str
    strategy: RetrievalStrategy
    hits: tuple[Hit, ...]
    context: str
    plan: Plan
    probs: tuple[float, ...] = ()   # calibrated P(relevant) per hit (() when uncalibrated)
    max_p_rel: float = 1.0          # confidence of the best hit (1.0 when uncalibrated)
    abstain: bool = False           # best hit below the abstain threshold → too weak to answer
    trace: dict = field(default_factory=dict)   # the execution trace (docs/query-board-contract.md); ephemeral


@dataclass
class Execution:
    """One executed retrieval for a request: what was selected, what ran, and its trace. Kept in memory for a short time
    (TRACE_TTL_S) so the Query Board's explain/compare describe this execution instead of running it again."""
    ctx_key: str
    plan: Plan
    strategy: RetrievalStrategy
    hits: tuple[Hit, ...]
    trace: dict
    source: str                      # chat_turn | query_board
    created: float = 0.0
    execution_id: str = ""
    request: str = ""


class ExecutionNotFound(LookupError):
    """An execution id that is unknown, expired, or bound to another caller, tenant or request."""


MAX_TRACE_TTL_S = 120.0
MAX_EXECUTIONS = 512
MAX_TRACE_BYTES = 32 * 1024
_TRACE_LIST_CAP = (50, 12, 0)        # ids kept per list, per tightening step
_TRACE_STR_CAP = (300, 120, 60)      # chars kept per string (queries, subqueries, notes), per step


def _shrink(value, list_cap: int, str_cap: int, cut: list):
    if isinstance(value, str):
        if len(value) > str_cap:
            cut.append(1)
            return value[:str_cap]
        return value
    if isinstance(value, list):
        out = [_shrink(v, list_cap, str_cap, cut) for v in value[:list_cap]] if (
            all(isinstance(v, str) for v in value)) else [_shrink(v, list_cap, str_cap, cut) for v in value]
        if len(out) < len(value):
            cut.append(1)
        return out
    if isinstance(value, dict):
        return {k: _shrink(v, list_cap, str_cap, cut) for k, v in value.items()}
    return value


def bound_trace(trace: dict, limit: int = MAX_TRACE_BYTES) -> dict:
    """The trace as returned and kept: at most ``limit`` bytes of JSON. Id lists (per-hop evidence, rerank input) are
    capped and long strings (queries, subqueries) truncated, tightening until it fits; the ids actually served
    (execution.evidence) are always kept. ``truncated`` says whether anything was cut."""
    import json as _json
    served = list(((trace or {}).get("execution") or {}).get("evidence") or [])
    out = trace
    for list_cap, str_cap in zip(_TRACE_LIST_CAP, _TRACE_STR_CAP):
        cut: list = []
        out = _shrink(trace, list_cap, str_cap, cut)
        if isinstance(out.get("execution"), dict):
            out["execution"]["evidence"] = served
        out["truncated"] = bool(cut)
        if len(_json.dumps(out, ensure_ascii=False, default=str).encode("utf-8")) <= limit:
            return out
    ex = out.get("execution") if isinstance(out.get("execution"), dict) else {}
    ex["hops"] = [{"hop": h.get("hop"), "kind": h.get("kind"), "engine": h.get("engine")}
                  for h in ex.get("hops") or [] if isinstance(h, dict)]
    out["truncated"] = True
    return out


TRACE_CONTRACT = "cr.retrieval-trace/v1"
QUERY_BOARD_CONTRACT = "cr.query-board/v3"


class LibreChatTenant:
    """LibreChat as a Context Runtime tenant: learns the retrieval strategy that yields
    the best LLM-judged context per request-type, over an ingested (multimodal) corpus."""

    def __init__(self, corpus_dir: str | None = None, runtime: ContextRuntime | None = None,
                 retriever=None, bandit: EpsilonGreedyBandit | None = None,
                 strategies: tuple[RetrievalStrategy, ...] = DEFAULT_STRATEGIES,
                 judge: Judge | None = None, persist_path: str | None = None,
                 query_expander=None, calibration: CalibrationMap | None = None,
                 calib_log: CalibrationLog | None = None, load_meter: LoadMeter | None = None,
                 passage_judge=None, cost_profile=None, load_aware: bool = False,
                 abstain_threshold: float | None = None, reward_beta: float = 0.0,
                 query_classifier=None, quality_ledger=None, quality_routing: bool = False,
                 quality_min_samples: int = 3, fixed_strategy: RetrievalStrategy | None = None,
                 decision_log=None, adaptive=None, scope=None, tenant_id: str = "",
                 trace_ttl_s: float | None = None):
        self.runtime = runtime or ContextRuntime.default([])
        self.retriever = retriever or InMemoryStore([])
        # optional query rewrite applied to the RETRIEVAL query only (e.g. cross-language
        # expansion). Planning, learning keys, and the answer keep the original request.
        self.query_expander = query_expander
        if corpus_dir:
            self.retriever.index(corpus_dir)
        self.strategies = strategies
        self.bandit = bandit or EpsilonGreedyBandit(strategies, epsilon=0.12, persist_path=persist_path)
        self.judge = judge or heuristic_judge
        # ── opt-in machinery (all None/False ⇒ exact legacy behaviour) ──
        self.calibration = calibration        # score→P(relevant) map, applied at retrieve time
        self.calib_log = calib_log            # append (score, label) rows to fit the map from
        self.load_meter = load_meter          # in-flight load signal for load-aware depth
        self.passage_judge = passage_judge    # per-passage relevance labels for calibration
        self.cost_profile = cost_profile      # measured latency table for the sizer's budget guard
        self.load_aware = load_aware          # size the expensive stage by load (Tier A + B)
        self.abstain_threshold = abstain_threshold  # best P(relevant) below this ⇒ abstain
        self.reward_beta = reward_beta        # blend served-hit calibrated relevance into reward
        # modality-intent classifier: folds a query-type axis into the bandit context so the
        # policy can learn method-per-(intent, modality) — e.g. chart queries → the image arm.
        self.query_classifier = query_classifier
        # quality ledger: tracks per-(ctx, arm) QUALITY apart from cost. quality_routing ⇒ route by
        # learned quality (explore-then-exploit) instead of the bandit's scalar reward; either way
        # the ledger records and feeds EXPLAIN. Off ⇒ exact legacy bandit selection.
        self.quality_ledger = quality_ledger
        self.quality_routing = quality_routing
        self.quality_min_samples = int(quality_min_samples)
        # fixed_strategy: serve this one declared arm for every request; neither the bandit nor the quality ledger chooses.
        # The control plane sets it when learning is frozen and learned state must not decide (CR_FROZEN_POLICY=default).
        if fixed_strategy is not None and fixed_strategy not in strategies:
            raise ValueError(f"the fixed strategy {fixed_strategy.key} is not one of this tenant's strategies")
        self.fixed_strategy = fixed_strategy
        # decision_log (optimizer.decision_log.DecisionLog, opt-in): one decision record per retrieve and one outcome record
        # per judgment or feedback, joined by a random id. Records only: it changes no choice and learns nothing, and the
        # kill switch does not stop it, so a frozen tenant can still be evaluated offline (see docs/chat-demo-learning-modes.md).
        self.decision_log = decision_log
        # adaptive (integrations.adaptive_retrieval.AdaptiveSelector): per-request, cost-based selection from signals that
        # are not learned (the control plane sets it when learning is frozen with CR_FROZEN_POLICY=default). It reads no
        # bandit, ledger, calibration or cost statistics. A fixed strategy, when also given, wins.
        if fixed_strategy is not None and adaptive is not None:
            raise ValueError("a tenant serves either a fixed strategy or adaptive selection, not both")
        self.adaptive = adaptive
        self.tenant_id = tenant_id or "default"
        # the evidence scope (integrations.evidence_scope): applied to every hop of every retrieval this tenant serves
        from .evidence_scope import EvidenceScope
        self.scope = scope or EvidenceScope(tenant=self.tenant_id)
        # ephemeral executions (in memory, per caller and request, a short TTL): what explain/compare describe
        ttl = float(os.getenv("CR_TRACE_TTL_S", "120") if trace_ttl_s is None else trace_ttl_s)
        self.trace_ttl_s = max(0.0, min(MAX_TRACE_TTL_S, ttl))
        self._executions: OrderedDict[str, tuple[str, str, Execution]] = OrderedDict()
        self._exec_lock = threading.Lock()
        self._decisions: dict[str, tuple[str, bool]] = {}   # request key -> (decision id, abstained)
        # pending/last hold everything a later reward needs: plan, arm, hits (for calibration
        # logging), and the exact bandit context used at select time (so update matches).
        self._pending: dict[str, tuple[Plan, RetrievalStrategy, tuple[Hit, ...], str]] = {}
        self._last: dict[str, tuple[Plan, RetrievalStrategy, tuple[Hit, ...], str]] = {}
        self._maps_lock = threading.Lock()   # guards _pending/_last (FastAPI threadpool)

    def ingest(self, corpus_dir: str) -> dict:
        """Index (more of) the corpus into the retriever, and record it in the tenant's evidence scope."""
        out = self.retriever.index(corpus_dir)
        self.scope.add_corpus(corpus_dir)
        return out

    @property
    def selection_mode(self) -> str:
        """fixed (one declared strategy), adaptive (per request, not learned) or learned (bandit / quality ledger)."""
        if self.fixed_strategy is not None:
            return "fixed"
        if self.adaptive is not None:
            return "adaptive"
        return "learned"

    def diver_arm(self):
        """The DIVER retriever behind this tenant's `temporal` route, when there is one (else None)."""
        seen, stack = set(), [self.retriever]
        while stack:
            r = stack.pop()
            if r is None or id(r) in seen:
                continue
            seen.add(id(r))
            if hasattr(r, "search_traced") and getattr(r, "name", "") == "diver_temporal":
                return r
            stack.extend(getattr(r, a, None) for a in ("temporal", "text"))
        return None

    def _select_ctx(self, plan: Plan, request: str | None = None) -> str:
        """The bandit context. Load-aware mode appends a coarse load band so the policy
        learns load-conditioned depth (shallow arms when busy, deep when idle); the
        multimodal classifier appends a query-type axis so it can learn method-per-modality
        (chart→image, timestamp→video). Both reuse the existing bandit rather than a second
        selector that would fight it — they just make the context key richer."""
        parts = [plan.intent.bucket]
        if self.query_classifier is not None and request is not None:
            try:
                parts.append(self.query_classifier(request))
            except Exception:
                pass
        if self.load_aware and self.load_meter is not None:
            parts.append(self.load_meter.band())
        return ":".join(parts)

    def _select(self, ctx_key: str) -> RetrievalStrategy:
        """Pick the arm. Quality routing (opt-in) explores under-sampled arms then exploits the
        best learned QUALITY (not the cost-blended scalar reward the bandit maximizes), so a
        genuinely better method/provider isn't locked out by cheapness. Default ⇒ the bandit.
        A fixed strategy, when set, is served as is. While learning is frozen the ledger is not
        explored (it no longer learns, so exploring would repeat the same arm): what it learned decides."""
        if self.fixed_strategy is not None:
            return self.fixed_strategy
        if self.quality_routing and self.quality_ledger is not None:
            keys = [s.key for s in self.strategies]
            if self.bandit.is_frozen:
                key = self.quality_ledger.best(ctx_key, keys)          # None ⇒ the bandit's (frozen) choice below
            else:
                key = self.quality_ledger.route(ctx_key, keys, min_samples=self.quality_min_samples)
            chosen = next((s for s in self.strategies if s.key == key), None)
            if chosen is not None:
                return chosen
        return self.bandit.select(ctx_key)

    def retrieve(self, request: str, *, caller: dict | None = None) -> ChatContext:
        """Select a strategy for the request, run it and return the context (no judging yet — call record_feedback
        (native signal) or record_judgment (bootstrap)). Learned mode: the bandit / quality ledger pick; fixed mode: the
        declared strategy; adaptive mode: the cost optimizer over non-learned signals, DIVER included. Every call executes
        afresh; its execution id (in the trace) is returned only to this caller."""
        ex = self.execution(request, caller=caller, source="chat_turn")
        plan, strategy, hits, ctx_key = ex.plan, ex.strategy, ex.hits, ex.ctx_key

        # Calibrate scores → P(relevant); optionally load-size the expensive stage; abstain.
        probs, max_p, abstain = self._calibrate(strategy, hits)
        if probs and self.load_aware and self.load_meter is not None:
            band = self.load_meter.band()
            from ..scheduler.load_aware import size_expensive_stage
            decision = size_expensive_stage(
                list(probs), load_band=band, requested_k=strategy.final_k,
                requested_rerank=strategy.rerank, cost_profile=self.cost_profile,
                max_latency_seconds=None)
            hits = hits[:decision.final_k]
            probs = probs[:decision.final_k]

        context = "\n\n".join(f"[{i+1}] {h.text}" for i, h in enumerate(hits))
        key = self._key(request)
        decision = self._log_decision(ctx_key, strategy, abstain) if self.decision_log is not None else None
        with self._maps_lock:
            self._pending[key] = (plan, strategy, hits, ctx_key)
            self._last[key] = (plan, strategy, hits, ctx_key)   # persists for late implicit feedback
            if decision is not None:
                if len(self._decisions) > 4096:
                    self._decisions.clear()
                self._decisions[key] = decision
        return ChatContext(request, strategy, hits, context, plan,
                           probs=probs, max_p_rel=max_p, abstain=abstain, trace=ex.trace)

    # ──────────────────────────── execution (selection + retrieval + trace) ────────────────────────────

    @staticmethod
    def _binding(caller: dict | None, tenant: str) -> str:
        """The authorization context an execution id is bound to: the credential identity and scope, and the tenant."""
        c = caller or {}
        raw = "\x00".join((str(c.get("id", "")), str(c.get("scope", "")), tenant))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    @staticmethod
    def _request_digest(request: str) -> str:
        return hashlib.sha256((request or "").encode("utf-8")).hexdigest()

    def _purge_locked(self) -> None:
        now = time.monotonic()
        while self._executions:
            _, (_, _, ex) = next(iter(self._executions.items()))
            if now - ex.created <= self.trace_ttl_s and len(self._executions) <= MAX_EXECUTIONS:
                break
            self._executions.popitem(last=False)

    def execution(self, request: str, *, caller: dict | None = None, source: str = "chat_turn") -> Execution:
        """Execute the selection and retrieval for the request (always fresh: no execution is shared between requests)
        and register it under a new, unguessable execution id (192 random bits) bound to the caller's credential
        identity and scope, the tenant and the request digest. The id goes back only in this response; with it, and
        only with the same binding, explain/compare can describe this execution for TRACE_TTL_S (at most 120 s).
        In memory only; nothing is written."""
        ex = self._execute(request, source)
        ex.execution_id = secrets.token_urlsafe(24)
        ex.request = request
        ex.trace = bound_trace({**ex.trace, "execution_id": ex.execution_id})
        if self.trace_ttl_s > 0:
            with self._exec_lock:
                self._executions[ex.execution_id] = (self._binding(caller, self.tenant_id),
                                                     self._request_digest(request), ex)
                self._purge_locked()
        return ex

    def lookup_execution(self, execution_id: str, request: str | None, caller: dict | None = None) -> Execution:
        """The registered execution for ``execution_id``, only while it has not expired, when it was made for this
        caller's authorization context (credential identity and scope) on this tenant, and — when the request text is
        given — for this request. Anything else (unknown, expired, another credential, tenant or request) is the same
        ExecutionNotFound, so a lookup reveals nothing about other executions. There is no lookup by question."""
        if not isinstance(execution_id, str) or not execution_id or len(execution_id) > 64:
            raise ExecutionNotFound("unknown or expired execution")
        with self._exec_lock:
            self._purge_locked()
            entry = self._executions.get(execution_id)
        if entry is None:
            raise ExecutionNotFound("unknown or expired execution")
        binding, digest, ex = entry
        ok = hmac.compare_digest(binding, self._binding(caller, self.tenant_id))
        if request:
            ok = hmac.compare_digest(digest, self._request_digest(request)) and ok
        if not ok:
            raise ExecutionNotFound("unknown or expired execution")
        return ex

    def _execution_for(self, request: str, caller: dict | None, execution_id: str | None) -> Execution:
        if execution_id:
            return self.lookup_execution(execution_id, request, caller)
        return self.execution(request, caller=caller, source="query_board")

    def _scoped(self, hits) -> tuple[tuple[Hit, ...], int]:
        kept, dropped = self.scope.filter_hits(hits)
        return tuple(kept), dropped

    def _search(self, rq: str, strategy: RetrievalStrategy) -> tuple[tuple[Hit, ...], dict]:
        """One retrieval hop with the scope applied; returns the kept hits and the hop record."""
        t = time.perf_counter()
        hits = tuple(self.retriever.search(rq, k=strategy.final_k, method=strategy.method))
        if strategy.rerank:
            hits = hits[:strategy.final_k]
        hits, dropped = self._scoped(hits)
        return hits, {"kind": "retrieve", "strategy": strategy.key, "method": strategy.method,
                      "evidence": [h.chunk_id for h in hits], "dropped_by_scope": dropped,
                      "latency_ms": round((time.perf_counter() - t) * 1000.0, 1)}

    def _default_strategy(self) -> RetrievalStrategy:
        d = RetrievalStrategy()
        return d if d in self.strategies else self.strategies[0]

    def _strategy_for(self, method: str) -> RetrievalStrategy:
        if method == "temporal":
            return next((s for s in self.strategies if s.method == "temporal"), TEMPORAL_STRATEGY)
        return next((s for s in self.strategies if s.method == method), self._default_strategy())

    def _execute(self, request: str, source: str) -> Execution:
        started = time.perf_counter()
        rq = self._expand(request)
        if self.adaptive is not None and self.fixed_strategy is None:
            return self._execute_adaptive(request, rq, source, started)
        plan = self.runtime.plan(Goal(text=request))
        ctx_key = self._select_ctx(plan, request)
        t = time.perf_counter()
        # a Query Board execution must not perturb learning: no exploration draw, no context created in the policy
        strategy = self._select(ctx_key) if source == "chat_turn" else self._select_readonly(ctx_key)
        select_ms = round((time.perf_counter() - t) * 1000.0, 1)
        hits, hop = self._search(rq, strategy)
        hop["hop"] = 0
        diver = next((h.meta["diver"] for h in hits if isinstance(h.meta.get("diver"), dict)), None)
        if strategy.method == "temporal":
            hop["engine"] = "diver" if diver else "single_hop_fallback"
        mode = self.selection_mode
        if mode == "fixed":
            selection = {"selector": "fixed", "reason": "fixed default strategy: learning is frozen and learned state "
                                                        "is not used", "learned_state_read": False}
        else:
            selection = {"selector": ("quality-ledger" if self.quality_routing and self.quality_ledger is not None
                                      else "bandit"),
                         "reason": "learned policy" + (" (frozen: what was learned decides)" if self.bandit.is_frozen
                                                       else ""),
                         "learned_state_read": True}
        selection.update(features={"intent_bucket": plan.intent.bucket, "context_key": ctx_key},
                         candidates=[], chosen=strategy.key, fallback=None)
        upstream = int(diver.get("upstream_calls", 0)) if diver else 0
        trace = self._trace(mode, selection, self._generation_block(plan.intent.bucket, strategy.method,
                                                                    plan.chosen.model_tier),
                            strategy, hits, [hop], upstream, None,
                            {"select": select_ms, "first_pass": hop["latency_ms"]}, started)
        return Execution(ctx_key, plan, strategy, hits, trace, source, time.monotonic())

    def _select_readonly(self, ctx_key: str) -> RetrievalStrategy:
        """What the learned policy would serve, read without exploring or writing: the fixed strategy, else the quality
        ledger's best, else the bandit's greedy arm, else the declared default."""
        if self.fixed_strategy is not None:
            return self.fixed_strategy
        keys = [s.key for s in self.strategies]
        key = None
        if self.quality_routing and self.quality_ledger is not None:
            key = self.quality_ledger.best(ctx_key, keys)
        if key is None:
            key = self.bandit.policy().get(ctx_key)
        return next((s for s in self.strategies if s.key == key), None) or self._default_strategy()

    def _diver_ready(self, diver) -> tuple[bool, str]:
        if diver is None:
            return False, "no DIVER arm on this tenant"
        if not getattr(diver, "reasoning", False):
            return False, "no reasoning upstream for DIVER"
        return True, ""

    def _execute_adaptive(self, request: str, rq: str, source: str, started: float) -> Execution:
        from ..adapters.store_diver import DiverExecutionError
        from ..types import Candidate, Intent, PlanScore
        sel = self.adaptive
        default = self._default_strategy()
        timings: dict[str, float] = {}
        hops: list[dict] = []
        fallback = None
        t = time.perf_counter()
        try:
            first = sel.first_pass(request, self.strategies, tenant=self.tenant_id)
            first_strategy = self._strategy_for(first.method) if first.fallback is None else default
            if first.fallback is not None:
                fallback = {"from": "optimizer", "to": default.key, "reason": first.fallback["reason"]}
        except Exception as exc:  # noqa: BLE001 — the optimizer could not decide: the declared default serves
            first, first_strategy = None, default
            fallback = {"from": "optimizer", "to": default.key,
                        "reason": f"the optimizer could not decide ({type(exc).__name__})"}
        timings["select"] = round((time.perf_counter() - t) * 1000.0, 1)
        intent = first.intent if first is not None else Intent(bucket="unknown")
        plan = (first.plan if first is not None and first.plan is not None else
                Plan(intent=intent, chosen=Candidate(steps=()), score=PlanScore()))
        diver = self.diver_arm() if sel.diver_policy != "off" else None
        diver_ok, why = self._diver_ready(diver)
        served_strategy, served_hits = first_strategy, ()
        diver_trace = None
        escalation = None

        if sel.diver_policy == "always" and diver_ok:
            # arm C: DIVER on every request, no first pass
            from .adaptive_retrieval import query_features
            features = {"intent_bucket": intent.bucket, "representation": intent.representation,
                        **query_features(request, intent), "evidence": None}
            esc_reason, esc_rows, use_diver = "DIVER on every request (policy always)", [], True
        else:
            try:
                served_hits, hop = self._search(rq, first_strategy)
            except Exception as exc:  # noqa: BLE001 — a failing first-pass candidate: the declared default serves
                if first_strategy == default:
                    raise
                fallback = {"from": first_strategy.key, "to": default.key,
                            "reason": f"the first-pass strategy failed ({type(exc).__name__})"}
                first_strategy = served_strategy = default
                served_hits, hop = self._search(rq, default)
            hop.update(hop=0, kind="first_pass")
            hops.append(hop)
            timings["first_pass"] = hop["latency_ms"]
            served_strategy = first_strategy
            t = time.perf_counter()
            if first is not None:
                escalation = sel.escalate(request, first, served_hits, first_strategy.key,
                                          diver_available=diver_ok, diver_unavailable_reason=why)
                features, esc_reason, esc_rows = escalation.features, escalation.reason, escalation.candidates
                use_diver = escalation.use_diver
            else:
                features, esc_reason, esc_rows, use_diver = {"intent_bucket": intent.bucket}, "", [], False
            timings["escalate"] = round((time.perf_counter() - t) * 1000.0, 1)
            if sel.diver_policy == "always" and not diver_ok:
                esc_reason = f"DIVER requested on every request but unavailable ({why})"

        if use_diver:
            t = time.perf_counter()
            try:
                d_hits, diver_trace = diver.search_traced(rq, self._strategy_for("temporal").final_k, scope=self.scope)
                if not d_hits:
                    raise DiverExecutionError("DIVER returned no evidence within the tenant's scope")
                served_strategy, served_hits = self._strategy_for("temporal"), tuple(d_hits)
                for h in diver_trace["hops"]:
                    hops.append({**h, "hop": len(hops), "engine": "diver"})
            except Exception as exc:  # noqa: BLE001 — recorded and logged: never a silent single-round answer
                reason = f"{type(exc).__name__}: {exc}"
                logging.getLogger("context_runtime.diver").warning(
                    "tenant %s: DIVER was selected and could not run (%s); serving %s", self.tenant_id, reason,
                    default.key)
                fallback = {"from": "diver", "to": default.key, "reason": reason}
                if diver_trace is None:
                    diver_trace = {"engine": "diver", "error": reason}
                if served_hits and served_strategy == default:
                    pass                                             # the first pass already ran the default
                else:
                    served_strategy = default
                    served_hits, hop = self._search(rq, default)
                    hop.update(hop=len(hops), kind="fallback")
                    hops.append(hop)
            timings["diver"] = round((time.perf_counter() - t) * 1000.0, 1)

        candidates = list(first.candidates if first is not None else []) + list(esc_rows)
        selection = {"selector": "cost-optimizer", "optimizer": "KnapsackOptimizer", "estimator": "HeuristicEstimator "
                     "(static priors)", "diver_policy": sel.diver_policy, "params_digest": sel.params_digest(),
                     "params": sel.params(), "features": features, "candidates": candidates,
                     "first_pass": first_strategy.key, "escalation": esc_reason,
                     "chosen": served_strategy.key, "engine": "diver" if diver_trace and "error" not in diver_trace
                     and served_strategy.method == "temporal" else "single_pass",
                     "fallback": fallback, "learned_state_read": False}
        if first is not None:
            generation = dict(first.generation)
        else:
            from .generation import FIXED
            generation = {"policy": sel.generation_policy, "selected": FIXED, "strategy": FIXED, "applied": False,
                          "source": "the optimizer could not decide",
                          "fallback": {"from": None, "to": FIXED, "reason": "the optimizer could not decide"}}
        upstream = int((diver_trace or {}).get("upstream_calls", 0))
        tokens = (diver_trace or {}).get("tokens")
        trace = self._trace("adaptive", selection, generation, served_strategy, served_hits, hops, upstream, tokens,
                            timings, started, diver=diver_trace)
        return Execution(intent.bucket, plan, served_strategy, tuple(served_hits), trace, source, time.monotonic())

    def _trace(self, mode: str, selection: dict, generation: dict, strategy: RetrievalStrategy, hits, hops: list,
               upstream_calls: int, tokens, timings: dict, started: float, diver: dict | None = None) -> dict:
        timings = {**timings, "total_retrieval": round((time.perf_counter() - started) * 1000.0, 1)}
        return {
            "contract": TRACE_CONTRACT,
            "trace_id": hashlib.sha256(f"{id(self)}:{time.time_ns()}".encode()).hexdigest()[:16],
            "tenant": self.tenant_id, "mode": mode,
            "selection": selection, "generation": generation,
            "execution": {"strategy": strategy.key, "method": strategy.method, "final_k": strategy.final_k,
                          "engine": selection.get("engine") or ("diver" if diver else "single_pass"),
                          "hops": hops, "evidence": [h.chunk_id for h in hits],
                          "diver": ({k: v for k, v in diver.items() if k != "hops"} if diver else None)},
            "permissions": {**self.scope.describe(), "checked_hops": len(hops),
                            "dropped_by_scope": sum(int(h.get("dropped_by_scope", 0) or 0) for h in hops)},
            "costs": {"upstream_calls": upstream_calls, "tokens": tokens, "latency_ms": timings},
        }

    def _calibrate(self, strategy: RetrievalStrategy,
                            hits: tuple[Hit, ...]) -> tuple[tuple[float, ...], float, bool]:
        """Map each hit's raw score → calibrated P(relevant) (identity if no map), stash it
        on the hit for the panel, and decide abstention from the best calibrated score."""
        if self.calibration is None or not hits:
            return (), 1.0, False
        probs = tuple(round(self.calibration.apply(strategy.method, float(h.score)), 4) for h in hits)
        for h, p in zip(hits, probs):
            h.meta["p_rel"] = p
        max_p = max(probs) if probs else 0.0
        abstain = self.abstain_threshold is not None and max_p < self.abstain_threshold
        return probs, max_p, abstain

    def _expand(self, request: str) -> str:
        """Apply the optional query rewrite (cross-language expansion) for retrieval only."""
        if self.query_expander is None:
            return request
        try:
            return self.query_expander(request) or request
        except Exception:
            return request

    # ──────────────────────────── the Query Board (docs/query-board-contract.md) ────────────────────────────

    def compare_methods(self, strategies=None) -> tuple[list[str], list[str]]:
        """The alternatives compare() executes: the requested ones (DIVER = `temporal`, alias `diver`), else the default
        set — the cheap methods plus the modality arms the tenant has. DIVER runs only when asked for by name."""
        arms = {s.method for s in self.strategies}
        if not strategies:
            return list(COMPARE_METHODS) + [m for m in MODALITY_METHODS if m in arms], []
        allowed = set(COMPARE_METHODS) | {m for m in MODALITY_METHODS if m in arms}
        if "temporal" in arms or self.diver_arm() is not None:
            allowed.add("temporal")
        out, ignored = [], []
        for s in strategies:
            m = str(s).strip().lower()
            m = "temporal" if m == "diver" else m.split(":", 1)[0]
            (out if m in allowed and m not in out else ignored).append(m if m in allowed else str(s)[:40])
        return out, [i for i in ignored if i not in out]

    def compare(self, request: str, k: int = 5, *, strategies=None, caller: dict | None = None,
                execution_id: str | None = None) -> dict:
        """Retrieval transparency: execute the requested alternative strategies side by side (each one's evidence, DIVER
        with its per-hop trace when asked for), and report the strategy actually selected for this request with its
        trace — with ``execution_id`` that execution (chosen/served are its, not re-selected), else one execution made
        now and returned inline. Read only: no exploration, no learning, nothing written."""
        ex = self._execution_for(request, caller, execution_id)
        request = request or ex.request
        rq = self._expand(request)
        methods, ignored = self.compare_methods(strategies)
        per: dict[str, list[dict]] = {}
        alts: dict[str, dict] = {}
        for m in methods:
            t = time.perf_counter()
            info: dict = {"executed": True}
            if m == "temporal":
                diver = self.diver_arm()
                hits = []
                info["engine"] = "diver"
                if diver is None:
                    info.update(executed=False, error="no DIVER arm on this tenant")
                else:
                    try:
                        hits, dtrace = diver.search_traced(rq, k, scope=self.scope)
                        info["trace"] = dtrace
                    except Exception as exc:  # noqa: BLE001 — shown in the column, never substituted
                        info["error"] = f"{type(exc).__name__}: {exc}"
            else:
                try:
                    hits = self.retriever.search(rq, k=k, method=m)
                except Exception:
                    hits = ()
                hits, dropped = self._scoped(hits)
                info["dropped_by_scope"] = dropped
            info["latency_ms"] = round((time.perf_counter() - t) * 1000.0, 1)
            info["n"] = len(hits)
            per[m] = [self._compare_hit(m, h) for h in hits]
            alts[m] = info
        chosen = ex.strategy
        bucket = ex.plan.intent.bucket
        served = "\n\n".join(f"[{i + 1}] {h.text}" for i, h in enumerate(ex.hits))
        sel = ex.trace.get("selection", {})
        return {
            "contract": QUERY_BOARD_CONTRACT,
            "request": request,
            "methods": per,
            "alternatives": alts,
            "ignored_strategies": ignored,
            "chosen": {"key": chosen.key, "method": chosen.method, "final_k": chosen.final_k,
                       "rerank": chosen.rerank, "bucket": bucket,
                       "learned": (None if self.selection_mode != "learned" else bool(sel.get("learned_state_read"))),
                       "mode": self.selection_mode, "engine": ex.trace.get("execution", {}).get("engine"),
                       "query_type": (self.query_classifier(request)
                                      if self.query_classifier is not None else None)},
            "generation": self._generation_for(ex),
            "served": {"context": served[:4000], "citations": [h.chunk_id for h in ex.hits]},
            "trace_source": ex.source,
            "execution_id": ex.execution_id,
            "trace": ex.trace,
        }

    def _generation_for(self, ex: Execution) -> dict:
        bucket = ex.plan.intent.bucket
        if self.selection_mode == "adaptive":
            from ..reasoner import strategies as genstrat
            block = genstrat.explain_block(bucket, method=ex.strategy.method, tier=self.adaptive.priors.tier,
                                           bandit=None)
            return {**block, **{k: v for k, v in ex.trace.get("generation", {}).items()
                                if k in ("policy", "selected", "strategy", "source", "applied", "fallback",
                                         "attempts", "usage", "note")}}
        return self._generation_block(bucket, ex.strategy.method, ex.plan.chosen.model_tier)

    def _generation_block(self, bucket: str, method: str, tier: str) -> dict:
        """The generation-strategy decision for the panel — the answer-plane mirror of the retrieval
        block. Reads learned values from the runtime's generation bandit when present."""
        from ..reasoner import strategies as genstrat
        opt = getattr(self.runtime, "optimizer", None)
        return genstrat.explain_block(bucket, method=method, tier=tier,
                                      bandit=getattr(opt, "bandit", None))

    def _compare_hit(self, method: str, h: Hit) -> dict:
        """One hit for the transparency panel, with calibrated P(relevant) when available —
        an honest confidence number, not a scale-free raw score. Image hits carry an
        image_url so the panel can render a thumbnail instead of text."""
        d = {"chunk_id": h.chunk_id, "filename": h.filename,
             "score": round(float(h.score), 4), "snippet": (h.text or "")[:240],
             "text": (h.text or "")[:1500]}
        if self.calibration is not None and self.calibration.has(method):
            d["p_rel"] = round(self.calibration.apply(method, float(h.score)), 4)
        # image + colpali pages are servable as thumbnails; video hits carry a timestamp deep-link
        if h.meta.get("type") in ("image", "page_image"):
            from urllib.parse import quote
            d["image_url"] = f"/librechat/image?chunk_id={quote(h.chunk_id)}"
        if method == "video" and h.meta.get("type") == "video_segment":
            d["start"] = h.meta.get("start")
            d["end"] = h.meta.get("end")
            d["deep_link"] = h.meta.get("deep_link")
        # the DIVER temporal arm's trace: retrieval rounds, reasoning calls (expansion, rerank) and time taken. A
        # temporal row without it was answered by the single-hop fallback.
        if isinstance(h.meta.get("diver"), dict):
            d["diver"] = dict(h.meta["diver"])
        return d

    def explain(self, request: str, k: int = 5, *, caller: dict | None = None,
                execution_id: str | None = None) -> dict:
        """EXPLAIN — 'why did it retrieve *that*?' for the strategy actually executed: with ``execution_id``, that
        execution (a chat turn's, returned only to its caller; its trace, not a re-run), else one execution made now and
        returned inline (trace_source "query_board"). The decision lists every candidate with its estimate (adaptive:
        expected recall/accuracy, cost, latency, upstream calls, score; learned: the learned values), then what was
        served, the generation strategy applied, the per-hop evidence and costs. Read only — no exploration, no
        learning."""
        ex = self._execution_for(request, caller, execution_id)
        request = request or ex.request
        chosen, tr = ex.strategy, ex.trace
        bucket = ex.plan.intent.bucket
        ctx_key = ex.ctx_key
        qtype = self.query_classifier(request) if self.query_classifier is not None else None
        mode = self.selection_mode
        candidates = []
        if mode == "adaptive":
            max_cost = max([c.get("cost_usd") or 0.0 for c in tr["selection"]["candidates"]] + [1e-9])
            for c in tr["selection"]["candidates"]:
                s = self._strategy_for(c["method"] if c["method"] != "diver" else "temporal")
                candidates.append({
                    "key": c.get("key") or s.key, "method": c["method"], "final_k": s.final_k, "rerank": s.rerank,
                    "stage": c.get("stage"), "cost_units": round(s.cost_units(), 3),
                    "bandit": None,                                         # nothing learned is read in this mode
                    "quality": ({"n": None, "quality": c["expected_accuracy"],
                                 "cost": round((c.get("cost_usd") or 0.0) / max_cost, 4)}
                                if c.get("expected_accuracy") is not None else None),
                    "estimate": {k2: c.get(k2) for k2 in ("expected_recall", "expected_accuracy", "cost_usd",
                                                         "latency_s", "upstream_calls", "score",
                                                         "expected_improvement")},
                    "chosen": bool(c.get("chosen")), "reason": c.get("reason", ""),
                })
        else:
            for s in self.strategies:
                n, val = self.bandit.value(ctx_key, s.key)
                qs = self.quality_ledger.stat(ctx_key, s.key) if self.quality_ledger is not None else None
                candidates.append({
                    "key": s.key, "method": s.method, "final_k": s.final_k, "rerank": s.rerank,
                    "cost_units": round(s.cost_units(), 3),
                    "bandit": {"n": int(n), "value": round(val, 4)},
                    "quality": ({"n": qs.n, "quality": qs.quality, "cost": qs.cost,
                                 "blended": qs.blended(self.quality_ledger.cost_weight)} if qs else None),
                    "chosen": s.key == chosen.key,
                })
            candidates.sort(key=lambda c: (not c["chosen"], -c["bandit"]["value"]))
            for c in candidates:
                if c["chosen"] and self.fixed_strategy is not None:
                    c["reason"] = "fixed default strategy: learning is frozen and learned state is not used"
                elif c["chosen"]:
                    c["reason"] = ("quality-routed: best learned quality"
                                   if self.quality_routing and self.quality_ledger is not None
                                   else f"highest learned reward ({c['bandit']['value']})")
                elif c["bandit"]["n"] < self.quality_min_samples:
                    c["reason"] = f"under-explored (n={c['bandit']['n']})"
                else:
                    c["reason"] = f"lower learned value ({c['bandit']['value']})"

        # ── what was served, from the execution (no re-run) ──
        served_ids = {h.chunk_id for h in ex.hits}
        rows = []
        for h in ex.hits:
            d = self._compare_hit(chosen.method, h)
            d["served"] = h.chunk_id in served_ids
            rows.append(d)
        probs, max_p, abstain = self._calibrate(chosen, tuple(ex.hits))
        served = {
            "method": chosen.method, "n": len(ex.hits),
            "citations": [h.chunk_id for h in ex.hits],
            "max_p_rel": round(max_p, 4) if probs else None,
            "abstain": abstain,
            "abstain_reason": (f"best P(relevant) {max_p:.2f} < threshold {self.abstain_threshold}"
                               if abstain else None),
        }
        reward = {
            "policy": ("when learning is on, the native implicit signal (kept/regenerated/thumbs) is the primary "
                       "reward and the LLM judge a cold-start bootstrap; learning_frozen says whether it is on"),
            "calibrated": self.calibration is not None,
            "reward_beta": self.reward_beta,
            "quality_routing": self.quality_routing and self.quality_ledger is not None,
            "learning_frozen": self.bandit.is_frozen,
            "fixed_strategy": self.fixed_strategy.key if self.fixed_strategy is not None else None,
            "selection_mode": mode,
            # evaluation records (opt-in): whether they are kept, for how long, and who authorized a longer retention
            "decision_log": (None if self.decision_log is None else
                             {"on": True, **getattr(self.decision_log.sink, "retention", {})}),
            "note": ("reward = quality − λ·cost; the quality ledger keeps the two terms apart so "
                     "routing can prefer a genuinely better arm at equal cost"),
        }
        return {
            "contract": QUERY_BOARD_CONTRACT,
            "request": request, "intent_bucket": bucket,
            "knowledge_representation": getattr(ex.plan.intent, "representation", "document"),
            "query_type": qtype, "context_key": ctx_key,
            "decision": {"chosen": {"key": chosen.key, "method": chosen.method,
                                    "final_k": chosen.final_k, "rerank": chosen.rerank,
                                    "engine": tr.get("execution", {}).get("engine")},
                         "mode": mode, "candidates": candidates,
                         "fallback": tr.get("selection", {}).get("fallback")},
            "generation": self._generation_for(ex),
            "retrieval": {chosen.method: rows}, "served": served, "reward": reward,
            "trace_source": ex.source, "execution_id": ex.execution_id, "trace": tr,
        }

    def image_path(self, chunk_id: str) -> str | None:
        """Resolve an image/page chunk_id → file path via any wired modality store (for serving)."""
        for name in ("image", "colpali", "video"):
            store = getattr(self.retriever, name, None)
            if store is not None and hasattr(store, "path_for"):
                path = store.path_for(chunk_id)
                if path is not None:
                    return path
        return None

    def annotate_relevance(self, request: str, hits: tuple[Hit, ...]) -> None:
        """Run the per-passage judge (if configured) and stash labels on hits so the next
        calibration-log write carries per-passage relevance instead of a weak query label."""
        if self.passage_judge is None or not hits:
            return
        from .bandit import request_may_learn
        if not request_may_learn():          # the labels feed calibration only: nothing to do for a caller that may not learn
            return
        try:
            labels = self.passage_judge(request, hits)
            for h, r in zip(hits, labels):
                h.meta["rel"] = float(r)
        except Exception:
            pass

    def record_feedback(self, request: str, signal: str) -> float:
        """Learn from an IMPLICIT user action (kept / regenerated / thumbs_up / …) — the
        app's NATIVE success signal. This is the primary online reward (cheaper, truer, and
        deterministic vs. an LLM judge, which is now only a cold-start bootstrap)."""
        with self._maps_lock:
            entry = self._last.get(self._key(request))
        if entry is None:
            return 0.0
        plan, strategy, hits, ctx_key = entry
        from ..learning.ledger import default_provenance
        # the signal's NAME only, and only a known one: what a client sends is not copied into the ledger
        with default_provenance(source=f"librechat-feedback:{signal if signal in SIGNAL_REWARDS else 'unknown'}"):
            return self._learn(request, plan, strategy, SIGNAL_REWARDS.get(signal, 0.5), hits, ctx_key)

    def _learn(self, request: str, plan: Plan, strategy: RetrievalStrategy, score: float,
               hits: tuple[Hit, ...] = (), ctx_key: str | None = None) -> float:
        ctx = ctx_key or plan.intent.bucket
        quality, cost_norm, reward = reward_components(
            score, strategy, self.strategies, rel_signal=self._served_relevance(hits), beta=self.reward_beta)
        from ..learning.ledger import default_provenance
        with default_provenance(source="librechat-score"):      # a caller that did not say more (the judge path names itself)
            self.bandit.update(ctx, strategy, reward)            # refused (and counted) while frozen
        self._log_outcome(request, reward)                       # evaluation record (opt-in): never learns
        self._log_calibration(plan, strategy, score, hits)
        if self.bandit.is_frozen:
            # The kill switch stops every learned value this tenant feeds, not only the bandit's: the quality ledger and the
            # cost-model statistics are left exactly as they were, in memory and on disk.
            return reward
        if self.quality_ledger is not None:   # keep quality apart from cost, for routing + EXPLAIN
            self.quality_ledger.observe(ctx, strategy.key, quality, cost_norm)
        self.runtime.estimator.observe(plan, Trace(
            plan_id=plan.id, goal_text=request, actual_tokens=strategy.final_k * 200,
            verification_passed=score >= 0.6))
        return reward

    def _log_decision(self, ctx_key: str, strategy: RetrievalStrategy, abstain: bool) -> tuple[str, bool] | None:
        """Write a decision record for the arm just chosen; return (decision id, abstained), or None if it was not written.
        Reads state only. The record holds a (salted) digest of the context key, arm keys and numbers: no request text."""
        log = self.decision_log
        try:
            from ..optimizer.decision_log import policy_version
            from ..optimizer.online import P_BASIS
            frozen = self.bandit.is_frozen
            eligible = []
            for s in self.strategies:
                n, mean = self.bandit.value(ctx_key, s.key)
                eligible.append({"arm": s.key, "prior": self.bandit.optimistic, "n": n,
                                 "mean": round(mean, 6) if n > 0 else None})
            if self.fixed_strategy is not None:
                mode, p = "fixed", 1.0
            elif self.adaptive is not None:
                mode, p = "adaptive", 1.0         # deterministic given the request and the evidence: nothing learned
            elif self.quality_routing and self.quality_ledger is not None:
                mode, p = "quality", 1.0          # deterministic given the ledger
            elif frozen:
                mode, p = "exploit", 1.0          # a frozen bandit does not explore
            else:
                mode, p = "bandit", None          # a live ε-greedy draw: its propensity is not recorded
            served = {"arm": strategy.key, "mode": mode, "p": p, "p_candidate": p,
                      "p_basis": P_BASIS if p is not None else None, "epsilon": self.bandit.epsilon,
                      "discount": self.bandit.discount, "frozen": frozen}
            version = policy_version({"selector": "LibreChatTenant", "mode": mode, "epsilon": self.bandit.epsilon,
                                      "strategies": [s.key for s in self.strategies]})
            decision_id = log.new_decision_id()
        except Exception:                                       # noqa: BLE001 — a log never breaks serving
            log._emit_failed()
            return None
        if log.decision(decision_id=decision_id, context=ctx_key, eligible=eligible, served=served,
                        policy_version=version):
            return decision_id, bool(abstain)
        return None

    def _log_outcome(self, request: str, reward: float) -> None:
        """Write an outcome record (UNVERIFIED: a judge or an implicit signal, not a verification) for the decision this
        request was served under. Nothing is written without a decision log or without a logged decision."""
        if self.decision_log is None:
            return
        with self._maps_lock:
            decision = self._decisions.get(self._key(request))
        if decision is None:
            return
        from ..learning.ledger import clean_provenance
        from ..optimizer.decision_log import UNVERIFIED
        decision_id, abstained = decision
        source = clean_provenance(None)["source"]      # the signal's name (e.g. librechat-feedback:kept), never its text
        try:
            self.decision_log.outcome(decision_id, UNVERIFIED, reward=None if abstained else reward,
                                      abstained=abstained, reason=source)
        except Exception:                                       # noqa: BLE001 — a log never breaks serving
            self.decision_log._emit_failed()

    def _served_relevance(self, hits: tuple[Hit, ...]) -> float | None:
        """Mean calibrated P(relevant) of the served hits — the retrieval-quality signal the
        reward was missing. None (⇒ legacy reward) unless a calibration map annotated them."""
        if self.calibration is None or not hits:
            return None
        ps = [h.meta["p_rel"] for h in hits if "p_rel" in h.meta]
        return sum(ps) / len(ps) if ps else None

    def _log_calibration(self, plan: Plan, strategy: RetrievalStrategy, score: float,
                         hits: tuple[Hit, ...]) -> None:
        """Append the (per-hit raw score, relevance label) row the calibration map is fit
        from. Per-passage labels are used when a passage judge annotated the hits (h.meta
        ['rel']); otherwise the per-query judge score is the weak label (fit() falls back)."""
        if self.calib_log is None or not hits:
            return
        from .bandit import request_may_learn
        if not request_may_learn():          # calibration rows are learning input: a caller that may not learn adds none
            return
        rows = [{"chunk_id": h.chunk_id, "score": round(float(h.score), 6),
                 "rel": h.meta.get("rel")} for h in hits]
        try:
            self.calib_log.append(strategy.method, plan.intent.bucket, score, rows)
        except Exception:
            pass   # logging must never break a chat turn

    def record_judgment(self, request: str, score: float) -> float:
        """Feed a judged retrieval-quality score (0..1) back — used for the offline
        heuristic/LLM cold-start BOOTSTRAP. Prefer record_feedback (the app's native
        implicit signal) for online learning."""
        key = self._key(request)
        with self._maps_lock:
            entry = self._pending.pop(key, None) or self._last.get(key)
        if entry is None:
            return 0.0
        plan, strategy, hits, ctx_key = entry
        from ..learning.ledger import default_provenance
        with default_provenance(source="librechat-judgment"):
            return self._learn(request, plan, strategy, score, hits, ctx_key)

    def handle(self, request: str, judge: Judge | None = None) -> tuple[ChatContext, float, float]:
        """Retrieve → judge → learn, in one call. Returns (context, judged_score, reward)."""
        ctx = self.retrieve(request)
        self.annotate_relevance(request, ctx.hits)   # per-passage labels for calibration (opt-in)
        score = (judge or self.judge)(request, ctx.context, ctx.hits)
        reward = self.record_judgment(request, score)
        return ctx, score, reward

    def suggest(self, request: str) -> str:
        """The retrieval strategy LibreChat has learned for this kind of request."""
        if self.fixed_strategy is not None:
            return self.fixed_strategy.key
        if self.adaptive is not None:
            return "(adaptive: selected per request, nothing learned)"
        plan = self.runtime.plan(Goal(text=request))
        return self.bandit.policy().get(plan.intent.bucket, "(unlearned)")

    def policy(self) -> dict[str, str]:
        """The learned strategy per context. Empty while a fixed strategy or adaptive selection serves: no learned value
        decides then."""
        if self.fixed_strategy is not None or self.adaptive is not None:
            return {}
        return self.bandit.policy()

    @staticmethod
    def _key(request: str) -> str:
        return hashlib.sha256(request.encode()).hexdigest()[:16]
