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
from dataclasses import dataclass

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
                 decision_log=None):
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
        self._decisions: dict[str, tuple[str, bool]] = {}   # request key -> (decision id, abstained)
        # pending/last hold everything a later reward needs: plan, arm, hits (for calibration
        # logging), and the exact bandit context used at select time (so update matches).
        self._pending: dict[str, tuple[Plan, RetrievalStrategy, tuple[Hit, ...], str]] = {}
        self._last: dict[str, tuple[Plan, RetrievalStrategy, tuple[Hit, ...], str]] = {}
        import threading
        self._maps_lock = threading.Lock()   # guards _pending/_last (FastAPI threadpool)

    def ingest(self, corpus_dir: str) -> dict:
        """Index (more of) the corpus into the retriever."""
        return self.retriever.index(corpus_dir)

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

    def _select(self, ctx_key: str, *, inspect: bool = False) -> RetrievalStrategy:
        """Pick the arm. Quality routing (opt-in) explores under-sampled arms then exploits the
        best learned QUALITY (not the cost-blended scalar reward the bandit maximizes), so a
        genuinely better method/provider isn't locked out by cheapness. Default ⇒ the bandit.
        A fixed strategy, when set, is served as is. While learning is frozen the ledger is not
        explored (it no longer learns, so exploring would repeat the same arm): what it learned decides.
        ``inspect=True`` (EXPLAIN) answers without deciding: the fixed or quality-routed strategy, else the bandit's greedy
        arm. It never reaches the bandit's draw (``choose``): no random number, no counter, nothing changed."""
        if inspect:
            routed = self._routed(ctx_key)
            return routed[0] if routed is not None else self.bandit.greedy(ctx_key)
        return self._select_logged(ctx_key)[0]

    def _routed(self, ctx_key: str) -> tuple[RetrievalStrategy, str] | None:
        """The deterministic part of the selection: ``(strategy, "fixed"|"quality")``, or None when the bandit decides.
        Reads state only."""
        if self.fixed_strategy is not None:
            return self.fixed_strategy, "fixed"
        if self.quality_routing and self.quality_ledger is not None:
            keys = [s.key for s in self.strategies]
            if self.bandit.is_frozen:
                key = self.quality_ledger.best(ctx_key, keys)          # None ⇒ the bandit's (frozen) choice below
            else:
                key = self.quality_ledger.route(ctx_key, keys, min_samples=self.quality_min_samples)
            chosen = next((s for s in self.strategies if s.key == key), None)
            if chosen is not None:
                return chosen, "quality"
        return None

    def _select_logged(self, ctx_key: str) -> tuple[RetrievalStrategy, str, float, float]:
        """``_select`` plus how the arm was chosen: ``(strategy, mode, p, p_candidate)``. ``mode`` is ``fixed``,
        ``quality`` (deterministic given the ledger), or the bandit draw's ``explore``/``exploit``. ``p`` is the exact
        probability that this selection serves the strategy's key from the current state (``Choice.p``); the fixed and
        quality paths are deterministic, so 1."""
        routed = self._routed(ctx_key)
        if routed is not None:
            return routed[0], routed[1], 1.0, 1.0
        c = self.bandit.choose(ctx_key)
        return c.arm, c.mode, c.p, c.p_candidate

    def retrieve(self, request: str) -> ChatContext:
        """Plan the request, let the bandit pick a strategy, and retrieve context.
        No judging yet — call record_feedback (native signal) or record_judgment (bootstrap)."""
        plan = self.runtime.plan(Goal(text=request))
        ctx_key = self._select_ctx(plan, request)
        strategy, mode, p, p_candidate = self._select_logged(ctx_key)
        rq = self._expand(request)
        hits = tuple(self.retriever.search(rq, k=strategy.final_k, method=strategy.method))
        if strategy.rerank:
            hits = hits[:strategy.final_k]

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
        decision = (self._log_decision(ctx_key, strategy, abstain, mode=mode, p=p, p_candidate=p_candidate)
                    if self.decision_log is not None else None)
        with self._maps_lock:
            self._pending[key] = (plan, strategy, hits, ctx_key)
            self._last[key] = (plan, strategy, hits, ctx_key)   # persists for late implicit feedback
            if decision is not None:
                if len(self._decisions) > 4096:
                    self._decisions.clear()
                self._decisions[key] = decision
        return ChatContext(request, strategy, hits, context, plan,
                           probs=probs, max_p_rel=max_p, abstain=abstain)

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

    def compare(self, request: str, k: int = 5) -> dict:
        """Retrieval transparency: run EVERY method side-by-side and report what the learned
        policy actually chose + served. This is the 'show your work' view — it makes the
        core thesis visible: the runtime evaluates strategies and serves the best one. Read
        only — no bandit exploration, no state mutation, so it never perturbs learning."""
        rq = self._expand(request)
        # show a modality column only when this tenant actually has that arm (image/colpali/video)
        methods = list(COMPARE_METHODS)
        arms = {s.method for s in self.strategies}
        methods += [m for m in MODALITY_METHODS if m in arms]
        methods += [m for m in REASONING_METHODS if m in arms]
        per: dict[str, list[dict]] = {}
        for m in methods:
            try:
                hits = self.retriever.search(rq, k=k, method=m)
            except Exception:
                hits = ()
            per[m] = [self._compare_hit(m, h) for h in hits]
        plan = self.runtime.plan(Goal(text=request))
        bucket = plan.intent.bucket
        key = None if self.fixed_strategy is not None else self.bandit.policy().get(self._select_ctx(plan, request))
        chosen = (self.fixed_strategy or next((s for s in self.strategies if s.key == key), None)
                  or self.strategies[1])
        hits = self.retriever.search(rq, k=chosen.final_k, method=chosen.method)
        if chosen.rerank:
            hits = hits[:chosen.final_k]
        served = "\n\n".join(f"[{i + 1}] {h.text}" for i, h in enumerate(hits))
        return {
            "request": request,
            "methods": per,
            "chosen": {"key": chosen.key, "method": chosen.method, "final_k": chosen.final_k,
                       "rerank": chosen.rerank, "bucket": bucket, "learned": key is not None,
                       "query_type": (self.query_classifier(request)
                                      if self.query_classifier is not None else None)},
            "generation": self._generation_block(bucket, chosen.method, plan.chosen.model_tier),
            "served": {"context": served[:4000], "citations": [h.chunk_id for h in hits]},
        }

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

    def explain(self, request: str, k: int = 5) -> dict:
        """EXPLAIN — the runtime's answer to 'why did it retrieve *that*?'. The database analogue of
        EXPLAIN ANALYZE: it exposes the plan's decision (every candidate arm with its learned value,
        the quality/cost decomposition, and why it won or lost), the per-method retrieval trace with
        **calibrated P(relevant)** (so a high-raw-score but low-relevance hit is visible), what the
        chosen arm actually served, the abstention decision, and how the reward is computed. Read
        only — no bandit exploration, no learning — so inspecting never perturbs the policy."""
        rq = self._expand(request)
        plan = self.runtime.plan(Goal(text=request))
        bucket = plan.intent.bucket
        ctx_key = self._select_ctx(plan, request)
        qtype = self.query_classifier(request) if self.query_classifier is not None else None
        # what the current policy would serve now (respects quality routing), read without deciding: no exploratory draw
        chosen = self._select(ctx_key, inspect=True)
        if self.fixed_strategy is not None:
            selection = "fixed"
        elif self.quality_routing and self.quality_ledger is not None:
            selection = "quality"
        else:
            selection = "greedy"

        # ── decision: every arm, its learned value + quality/cost decomposition + why ──
        candidates = []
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
                "status": "would be served" if s.key == chosen.key else "not executed",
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

        # ── retrieval trace: every method side by side, calibrated P(rel), served-marked ──
        served_hits = list(self.retriever.search(rq, k=chosen.final_k, method=chosen.method))
        if chosen.rerank:
            served_hits = served_hits[:chosen.final_k]
        served_ids = {h.chunk_id for h in served_hits}
        methods = list(COMPARE_METHODS)
        arms = {s.method for s in self.strategies}
        methods += [m for m in MODALITY_METHODS if m in arms]
        methods += [m for m in REASONING_METHODS if m in arms]
        retrieval: dict[str, list[dict]] = {}
        for m in methods:
            try:
                hits = self.retriever.search(rq, k=k, method=m)
            except Exception:
                hits = ()
            rows = []
            for h in hits:
                d = self._compare_hit(m, h)
                d["served"] = (m == chosen.method and h.chunk_id in served_ids)
                rows.append(d)
            retrieval[m] = rows

        # ── served + abstain ──
        probs, max_p, abstain = self._calibrate(chosen, tuple(served_hits))
        served = {
            "method": chosen.method, "n": len(served_hits),
            "citations": [h.chunk_id for h in served_hits],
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
            # whether learned state was loaded for this tenant, and whether a file was found and quarantined instead
            "learned_state": {"loaded": bool(getattr(self.bandit, "loaded", False)),
                              "quarantined": getattr(self.bandit, "quarantined", None) is not None},
            # evaluation records (opt-in): whether they are kept, for how long, and who authorized a longer retention
            "decision_log": (None if self.decision_log is None else
                             {"on": True, **getattr(self.decision_log.sink, "retention", {})}),
            "note": ("reward = quality − λ·cost; the quality ledger keeps the two terms apart so "
                     "routing can prefer a genuinely better arm at equal cost"),
        }
        return {
            "request": request, "intent_bucket": bucket,
            "knowledge_representation": getattr(plan.intent, "representation", "document"),
            "query_type": qtype, "context_key": ctx_key,
            # EXPLAIN executes nothing: "chosen" is what the current policy would serve (frozen or learned), never an
            # exploratory draw; every other candidate is a hypothetical alternative, not executed.
            "decision": {"chosen": {"key": chosen.key, "method": chosen.method,
                                    "final_k": chosen.final_k, "rerank": chosen.rerank},
                         "executed": False, "selection": selection,
                         "explores": selection == "greedy" and not self.bandit.is_frozen and self.bandit.epsilon > 0.0,
                         "epsilon": self.bandit.epsilon,
                         "candidates": candidates},
            "generation": self._generation_block(bucket, chosen.method, plan.chosen.model_tier),
            "retrieval": retrieval, "served": served, "reward": reward,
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
        if self.bandit.is_frozen:            # the labels feed calibration only: nothing to do while learning is frozen
            return                           # (the kill switch, or a caller that may not learn), and no judge model is called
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

    def _log_decision(self, ctx_key: str, strategy: RetrievalStrategy, abstain: bool, *, mode: str | None = None,
                      p: float | None = None, p_candidate: float | None = None) -> tuple[str, bool] | None:
        """Write a decision record for the arm just chosen; return (decision id, abstained), or None if it was not written.
        Reads state only. The record holds a (salted) digest of the context key, arm keys and numbers: no request text.

        ``mode``, ``p`` and ``p_candidate`` come from the selection that served the arm (``_select_logged``), so the
        record's propensity is the exact one, marked ``propensity_status: EXACT``. Without them the record says
        ``UNAVAILABLE`` and off-policy estimates leave it out; a probability is never filled in after the fact."""
        log = self.decision_log
        try:
            from ..optimizer.decision_log import policy_version
            from ..optimizer.online import EXACT, P_BASIS, UNAVAILABLE
            frozen = self.bandit.is_frozen
            eligible = []
            for s in self.strategies:
                n, mean = self.bandit.value(ctx_key, s.key)
                eligible.append({"arm": s.key, "prior": self.bandit.optimistic, "n": n,
                                 "mean": round(mean, 6) if n > 0 else None})
            if self.fixed_strategy is not None:
                policy = "fixed"
            elif self.quality_routing and self.quality_ledger is not None:
                policy = "quality"                # deterministic given the ledger
            elif frozen:
                policy = "exploit"                # a frozen bandit does not explore
            else:
                policy = "bandit"                 # a live ε-greedy draw
            if p is None:
                mode, p_candidate, status = policy, None, UNAVAILABLE
            else:
                p, p_candidate, status = round(float(p), 6), round(float(p_candidate if p_candidate is not None else p), 6), EXACT
            served = {"arm": strategy.key, "mode": mode, "p": p, "p_candidate": p_candidate,
                      "p_basis": P_BASIS if p is not None else None, "propensity_status": status,
                      "epsilon": self.bandit.epsilon, "discount": self.bandit.discount, "frozen": frozen}
            version = policy_version({"selector": "LibreChatTenant", "mode": policy, "epsilon": self.bandit.epsilon,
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
        if self.bandit.is_frozen:            # calibration rows are learning input: none while learning is frozen (the kill
            return                           # switch, or a caller that may not learn)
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
        plan = self.runtime.plan(Goal(text=request))
        return self.bandit.policy().get(plan.intent.bucket, "(unlearned)")

    def policy(self) -> dict[str, str]:
        """The learned strategy per context. Empty while a fixed strategy is served: no learned value decides then."""
        if self.fixed_strategy is not None:
            return {}
        return self.bandit.policy()

    @staticmethod
    def _key(request: str) -> str:
        return hashlib.sha256(request.encode()).hexdigest()[:16]
