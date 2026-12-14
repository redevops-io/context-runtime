"""ContextRuntime — the orchestrator (SPEC §9).

Wires the plugins and implements the lifecycle:
    Goal → Intent → Plan → Execution Graph → Schedule → Retrieve/Compress/Reason/Verify
         → Response + Trace + (cost-model observe)

``run`` = plan → build_context → execute → verify, composed. The granular methods are
exposed for inspection and reuse. ``plan``/``explain``/``simulate`` never execute.
"""
from __future__ import annotations

from dataclasses import replace

from ..compression.structural import StructuralCompressor
from ..costmodel.estimators import HeuristicEstimator
from ..execution import graph as graphmod
from ..observability import traces
from ..learning.reward import DefaultReward
from ..optimizer.knapsack import KnapsackOptimizer
from ..optimizer.online import NotADecision, is_inspection
from ..plancache.cache import NullPlanCache, SnapshotPlanCache, build_key
from ..planner.candidates import RuleCandidateGenerator
from ..planner import representations
from ..planner.graph_strategy import (GRAPH_CLOSURE, GRAPH_FAMILY_UNBOUND_PRUNED, NOT_CLAIMED, GraphSnapshotMoved,
                                      receipt_digest_fields)
from ..planner.intent import RuleIntentAnalyzer
from ..plugins.base import NoEligiblePlan
from ..types import Limitation
from ..reasoner.single_shot import SingleShotReasoner
from ..reasoner.strategies import reasoner_for
from ..scheduler.schedule import TopoScheduler
from ..types import (
    BuiltContext,
    Candidate,
    Constraints,
    Explanation,
    Goal,
    Interval,
    Plan,
    PlanScore,
    ReasonRequest,
    RunResult,
    Simulation,
    SourceRef,
)
from ..verification.narration import facts_from_hits, serve_verified
from ..verification.verifier import CitationVerifier
from .config import Config

_TIER_MODELS = ("local", "cheap", "premium")


class _GraphDemotion(Exception):
    """The graph.closure candidate cannot be used for THIS request: the provider failed, no seed of the question is in the graph, or
    its result is not exact / not complete where the request requires it. Carries the trace record; never swallowed."""

    def __init__(self, record: dict) -> None:
        self.record = record
        super().__init__(record.get("reason", "graph demoted"))


class ContextRuntime:
    def __init__(self, *, models, retriever, estimator=None, config: Config | None = None,
                 intent=None, candidates=None, optimizer=None, compressor=None,
                 scheduler=None, verifier=None, plan_cache=None, exporter=None,
                 learning: bool = False, reward=None, freshness_policy=None, data_use=None):
        self.config = config or Config()
        # models: a dict tier->ModelPlugin, or a single ModelPlugin used for all tiers
        if not isinstance(models, dict):
            models = {t: models for t in _TIER_MODELS}
        self.models = models
        self.retriever = retriever
        self.estimator = estimator or HeuristicEstimator(stats_path=self.config.stats_path)
        self.intent = intent or RuleIntentAnalyzer()
        self.candidates = candidates or RuleCandidateGenerator(
            default_top_k=self.config.top_k, final_k=self.config.final_k,
            target_tokens=self.config.target_tokens,
        )
        # learning=True puts the online BanditOptimizer on the DEFAULT serving path (the audit's gap:
        # the machinery existed but the runtime defaulted to the static knapsack optimizer and never
        # fed reward back). execute() then closes the loop via the shared RewardContract below.
        self.learning = learning
        if optimizer is not None:
            self.optimizer = optimizer
        elif learning:
            from ..optimizer.online import BanditOptimizer
            self.optimizer = BanditOptimizer(self.estimator, context_of=lambda g: "default")
        else:
            self.optimizer = KnapsackOptimizer(self.estimator)
        self.reward = reward or DefaultReward()
        self.compressor = compressor or StructuralCompressor()
        self.scheduler = scheduler or TopoScheduler()
        self.verifier = verifier or CitationVerifier()
        # Deterministic-replay plan cache by default (keyed on source_fingerprint = pinned evidence
        # identity). Under online learning the optimizer must re-select every call, so caching is off
        # (NullPlanCache) unless the caller injects one explicitly.
        self.plan_cache = plan_cache or (NullPlanCache() if learning else SnapshotPlanCache())
        self.exporter = exporter        # optional TraceExporter (Langfuse/OTel/JSONL)
        # Evidence-sourced freshness on the DEFAULT serving path (v0.2.x freshness-from-evidence).
        # None / disabled → freshness stays 1.0 and execute() is byte-for-byte the legacy path; set a
        # FreshnessPolicy to derive freshness from retrieved evidence and gate REFRESH at serve time.
        self.freshness_policy = freshness_policy
        # Provider data-use policy (context_runtime.policy.data_use_guard.DataUseGuard). None = off: nothing changes. With a guard, hits that carry a
        # provider label (meta["data_use"]) are checked before they reach a model and before the outcome of answering them enters a learner.
        self.data_use = data_use

    # ──────────────────────────── construction ────────────────────────────

    @classmethod
    def default(cls, docs: list[dict] | None = None, **kw) -> "ContextRuntime":
        """Fully-offline runtime: stub models per tier + in-memory store."""
        from ..adapters.model_stub import StubModel
        from ..adapters.store_inmemory import InMemoryStore

        models = {t: StubModel(tier=t) for t in _TIER_MODELS}
        return cls(models=models, retriever=InMemoryStore(docs or []), **kw)

    @classmethod
    def from_config(cls, path: str) -> "ContextRuntime":
        cfg = Config.from_yaml(path)
        # model plugin
        if cfg.model == "litellm":
            from ..adapters.model_litellm import LiteLLMModel
            models = LiteLLMModel(default_tier=cfg.default_tier)
        else:
            from ..adapters.model_stub import StubModel
            models = {t: StubModel(tier=t) for t in _TIER_MODELS}
        # store plugin
        if cfg.store == "redevops_rag":
            from ..adapters.store_redevops import RedevopsRagRetriever
            retriever = RedevopsRagRetriever()
        else:
            from ..adapters.store_inmemory import InMemoryStore
            retriever = InMemoryStore([])
        return cls(models=models, retriever=retriever, config=cfg)

    # ──────────────────────────── planning (no execution) ────────────────────────────

    def _coerce_goal(self, goal, sources, constraints) -> Goal:
        if isinstance(goal, Goal):
            return goal
        srcs = tuple(s if isinstance(s, SourceRef) else SourceRef(name=str(s)) for s in (sources or ()))
        cons = constraints or Constraints()
        if isinstance(cons, dict):
            cons = Constraints(**cons)
        return Goal(text=str(goal), sources=srcs, constraints=cons)

    @staticmethod
    def _method_of(cand: Candidate) -> str:
        return cand.steps[0].params.get("method", "hybrid") if cand.steps else "hybrid"

    def _servable(self, cands, goal):
        """Drop candidates whose graph-family method (cypher, gremlin, graph.closure) has nothing bound to it. A router that cannot
        serve a method fails loudly at execution, so planning it would only turn a possible plan into a failed one. Never prunes to
        empty (the failure then surfaces, loudly), and leaves every other method alone."""
        is_bound = getattr(self.retriever, "is_bound", None)
        if is_bound is None:
            return cands
        tenant = goal.constraints.tenant
        kept = [c for c in cands if self._method_of(c) not in GRAPH_FAMILY_UNBOUND_PRUNED
                or is_bound(self._method_of(c), tenant)]
        return kept or cands

    def _select(self, inspect: bool):
        """The optimizer's selection for a real decision, or for an inspection. An optimizer that can explore or log (an
        online one) offers ``preview``, a pure read of what it would serve; a static optimizer's ``select`` is already one."""
        return (getattr(self.optimizer, "preview", None) if inspect else None) or self.optimizer.select

    def _make_plan(self, goal: Goal, *, exclude: frozenset = frozenset(), inspect: bool = False):
        intent = self.intent.analyze(goal)
        cands = self.candidates.prune(self.candidates.generate(intent, goal), goal)
        cands = self._servable(cands, goal)
        if exclude:
            considered = sorted({self._method_of(c) for c in cands})
            cands = [c for c in cands if self._method_of(c) not in exclude]
            if not cands:
                raise NoEligiblePlan(f"no plan remains after demoting {', '.join(sorted(exclude))}", considered)
        cands = self._exact_feasible(cands, goal)
        scored: list[tuple[Candidate, PlanScore]] = [(c, self.optimizer.score(c, goal)) for c in cands]
        # pass the intent bucket as the selection context — an online (Gen-4) optimizer keys its
        # contextual bandit on it; the static optimizer ignores it.
        plan = self._select(inspect)(scored, goal, context=intent.bucket)
        plan = replace(plan, intent=intent)   # attach the real intent
        plan = self._mark_graph(plan, goal, exclude, inspect=inspect)
        return self._mark_representation_fallback(plan, goal), scored, intent

    def _graph_state(self, goal: Goal):
        state = getattr(self.retriever, "graph_state", None)
        return state(goal.constraints.tenant) if state is not None else None

    def _mark_graph(self, plan: Plan, goal: Goal, excluded: frozenset = frozenset(), *, inspect: bool = False) -> Plan:
        """A plan that reads a graph provider records WHICH graph: provider, snapshot id of the graph scope, named query. The
        snapshot is what the plan-cache key and replay validation compare; ``semantic_verification`` is always ``not_claimed``."""
        if not plan.chosen.steps or self._method_of(plan.chosen) != GRAPH_CLOSURE:
            return plan
        state = self._graph_state(goal)
        if state is None:
            return plan
        record = {"provider": state["provider"], "snapshot_id": state["snapshot_id"], "query": state.get("query", "closure"),
                  "edges": state.get("edges"), "semantic_verification": NOT_CLAIMED}
        extra = {**plan.extra, "graph": record}
        c = goal.constraints
        if c.allow_approximation and not (c.require_exact or c.require_complete) and not excluded:
            # The alternative is part of the PLAN, named before anything runs: what would be substituted if the graph cannot be used.
            try:
                alt, _, _ = self._make_plan(goal, exclude=frozenset({GRAPH_CLOSURE}), inspect=inspect)
                extra["approximation_plan"] = {"substitutes": GRAPH_CLOSURE, "alternative_method": self._method_of(alt.chosen),
                                               "alternative_tier": alt.chosen.model_tier, "exact": False}
            except NoEligiblePlan:
                pass
        return replace(plan, extra=extra)

    def _mark_representation_fallback(self, plan: Plan, goal: Goal) -> Plan:
        """A question that reads as ANALYTICAL (an aggregate, a structured lookup) but is not served by a provider that declares ``exact`` for the method the plan chose is not an error
        when exactness was not required, and it is not silent either: the plan says what was detected, what actually answers it and that the answer is not exact (a document store
        returns top-k whatever the method label says). With ``require_exact`` / ``require_complete`` the request is refused instead (``NoEligiblePlan``), so this only ever marks the
        unconstrained path. Mirrors the Go engine's ``plan.Extra["representation_fallback"]``."""
        from ..planner import representations  # noqa: PLC0415
        c = goal.constraints
        if plan.intent.representation != "analytical" or c.require_exact or c.require_complete or not plan.chosen.steps:
            return plan
        method = plan.chosen.steps[0].params.get("method", "hybrid")
        if representations.representation_for(method) == "analytical" and "exact" in self._method_capabilities(method):
            return plan
        used = representations.representation_for(method)
        note = {"detected": "analytical", "used": "document" if used == "analytical" else used, "method": method, "exact": False,
                "reason": "the question reads as analytical but no bound provider declares the exact capability for it; answered from document retrieval (top-k, not exact)"}
        return replace(plan, extra={**plan.extra, "representation_fallback": note})

    def _method_capabilities(self, method: str) -> frozenset:
        """Capabilities the bound provider declares for a retrieval method. A router answers per method; a plain retriever declares the
        methods it serves plus any capability tokens in its ``info().capabilities``."""
        per_method = getattr(self.retriever, "method_capabilities", None)
        if per_method is not None:
            return frozenset(per_method(method))
        info = getattr(self.retriever, "info", None)
        caps = frozenset(info().capabilities) if info is not None else frozenset()
        return frozenset({"exact", "coverage"}) & caps if method in caps else frozenset()

    @staticmethod
    def _required_capabilities(method: str, c) -> frozenset:
        """What a provider must DECLARE for ``method`` to be planned under the request's correctness requirements. ``exact`` (the
        traversal is exhaustive within its bounds) is one thing; ``complete`` (extraction coverage) is another, and a graph method
        that cannot report coverage cannot be asked for it. Whether a particular result IS exact / complete is decided when it is
        executed (see ``_build_context``): a declaration is a promise about the provider, not about the data."""
        need = {"exact"}
        if c.require_complete and method == GRAPH_CLOSURE:
            need.add("coverage")
        return frozenset(need)

    def _exact_feasible(self, cands, goal):
        """Feasibility BEFORE cost: with require_exact / require_complete only plans whose retrieval method is served by a provider that
        declares "exact" may be scored. If none exists the request fails with a typed NoEligiblePlan - never a top-k fallback."""
        c = goal.constraints
        if not (c.require_exact or c.require_complete):
            return cands
        methods = [x.steps[0].params.get("method", "hybrid") for x in cands]
        ok = [x for x, m in zip(cands, methods) if self._required_capabilities(m, c) <= self._method_capabilities(m)]
        if not ok and cands:
            # The generator restricts candidates to the intent's representation. A caller that REQUIRES exactness has said the answer must
            # be computed, so widen to every bound exact method (same plan shape, no rerank of an exact result) before giving up.
            from ..planner import representations
            from ..types import StepSpec
            for m in representations.methods_for("analytical"):
                if "exact" in self._method_capabilities(m):
                    base = cands[0]
                    steps = tuple(st for st in base.steps if st.type != "rerank")
                    steps = (StepSpec("retrieve", {**steps[0].params, "method": m}),) + steps[1:]
                    ok.append(replace(base, steps=steps))
        if not ok:
            raise NoEligiblePlan("no bound provider declares the 'exact' capability for any candidate retrieval method", sorted(set(methods)))
        return ok

    def plan(self, goal, *, sources=None, constraints=None) -> Plan:
        """The plan the runtime would serve for ``goal`` now, without deciding anything: a read-only inspection. With an
        online optimizer it is the greedy choice under the current policy, labelled ``executed: False``; it draws no
        random number, registers nothing, logs no decision and learns nothing, so calling it any number of times leaves
        the next real decision exactly as it was. ``decide`` (what ``run`` uses) is the decision itself."""
        return self._plan(self._coerce_goal(goal, sources, constraints), inspect=True)

    def decide(self, goal, *, sources=None, constraints=None) -> Plan:
        """The plan to execute: the optimizer's real decision. An online optimizer may explore here and logs the decision
        when it has a decision log; ``run`` composes ``decide → build_context → execute → verify``. With a static
        optimizer it is the same plan ``plan`` returns."""
        return self._plan(self._coerce_goal(goal, sources, constraints), inspect=False)

    def _plan(self, g: Goal, *, inspect: bool) -> Plan:
        # the fresh selection runs first (with a policy it raises PolicyDenied when nothing is permitted), then the cache
        plan, _, intent = self._make_plan(g, inspect=inspect)
        key = build_key(intent, g, graph=self._graph_key(plan))
        cached = self.plan_cache.get(key)
        if cached is not None and self._may_replay(cached, plan, g):
            return replace(cached, cache="hit")
        if not inspect:
            self.plan_cache.put(key, plan)       # an inspection writes nothing, the plan cache included: only a decision is cached
        return plan

    @staticmethod
    def _graph_key(plan: Plan) -> str:
        g = plan.extra.get("graph")
        return f"{g['provider']}:{g['snapshot_id']}" if g else ""

    def _may_replay(self, cached: Plan, fresh: Plan, goal: Goal) -> bool:
        """Whether a cached plan may be executed NOW. The cache key covers the goal, its sources, constraints, tenant and
        permissions - not what policy decides. Policy can change while a process runs, and two identities can share a key,
        so a replayed plan is asked again: policy must still permit it, and the optimizer must not rank it infeasible when
        it has a feasible plan to offer. Anything else falls back to the fresh selection, which then replaces it.

        A plan that read a graph is replayed only while that graph is the one it was made against: the snapshot id is asked again,
        not trusted from the key (the graph can change between the key and the replay, and a retention window moves with time)."""
        recorded = cached.extra.get("graph")
        if recorded is not None:
            state = self._graph_state(goal)
            if state is None or (state["provider"], state["snapshot_id"]) != (recorded["provider"], recorded["snapshot_id"]):
                return False
        score = self.optimizer.score(cached.chosen, goal)
        policy = getattr(self.optimizer, "policy", None)
        if policy is not None and policy.feasible(cached.chosen, goal, score) is not None:
            return False
        return score.feasible or not fresh.score.feasible

    # ──────────────────────────── context assembly ────────────────────────────

    def build_context(self, plan: Plan, goal: Goal | None = None) -> BuiltContext:
        """Retrieve and assemble. A graph.closure plan that cannot be used is DEMOTED, not trusted, and nothing falls back silently:

        * the graph changed between planning and execution (snapshot id differs) -> planned again ONCE against the graph as it is now;
          if it moves again, the candidate is demoted. An answer is never assembled from two snapshots;
        * the provider failed, no node of the question is in the graph, or the result is not exact / not complete where the request
          requires it -> the candidate is demoted. If the request requires exactness, the next-cheapest EXACT plan is built or a typed
          ``Limitation`` is returned. If it does not, a different retrieval would be an approximation: it is built only when
          ``Constraints.allow_approximation`` is set - planned, named and recorded in the trace as an approximation substituted for
          graph.closure - and otherwise the context carries a typed ``Limitation``.

        Every reason is carried to the trace (``ctx.extra["graph_demotions"]``, ``ctx.extra["approximation"]``)."""
        demotions: list[dict] = []
        replanned = False
        approximation: dict | None = None
        while True:
            try:
                ctx = self._build_context(plan, goal)
                break
            except _GraphDemotion as d:
                demotions.append(d.record)
                if goal is None:
                    ctx = self._graph_limitation(plan, goal, demotions, "no alternative plan can be chosen without a goal")
                    break
                if d.record.get("reason") == "snapshot_changed" and not replanned:
                    replanned = True
                    d.record["outcome"] = "replanned"
                    try:
                        plan, _, _ = self._make_plan(goal)
                    except NoEligiblePlan as e:
                        ctx = self._graph_limitation(plan, goal, demotions, e.reason)
                        break
                    continue
                c = goal.constraints
                if not (c.require_exact or c.require_complete) and not c.allow_approximation:
                    ctx = self._graph_limitation(plan, goal, demotions, "the request does not allow an approximate answer "
                                                 "(Constraints.allow_approximation is false), so no other retrieval is substituted", approx=True)
                    break
                try:
                    alt, _, _ = self._make_plan(goal, exclude=frozenset({GRAPH_CLOSURE}))
                except NoEligiblePlan as e:
                    ctx = self._graph_limitation(plan, goal, demotions, e.reason)
                    break
                if not (c.require_exact or c.require_complete):
                    planned = plan.extra.get("approximation_plan") or {}
                    method = self._method_of(alt.chosen)
                    approximation = {
                        "substitutes": GRAPH_CLOSURE, "with": method, "tier": alt.chosen.model_tier, "exact": False, "complete": False,
                        "reason": d.record.get("reason"), "planned_in_advance": planned.get("alternative_method") == method,
                        "semantic_verification": NOT_CLAIMED,
                        "statement": f"APPROXIMATE: {method} retrieval substituted for graph.closure ({d.record.get('reason')}); the answer is not "
                                     "exact and not complete, and nothing here verifies it semantically"}
                    alt = replace(alt, extra={**alt.extra, "approximation": approximation})
                plan = alt
        extra = dict(ctx.extra)
        if demotions:
            extra["graph_demotions"] = demotions
        if approximation is not None and ctx.limitation is None:
            extra["approximation"] = approximation
        return replace(ctx, extra=extra) if extra != ctx.extra else ctx

    def _graph_limitation(self, plan: Plan, goal: Goal | None, demotions: list[dict], why: str, *, approx: bool = False) -> BuiltContext:
        """No usable plan is left after demoting graph.closure: a typed limitation that says which graph reason made it so."""
        last = demotions[-1]
        reason = last.get("reason", "unusable")
        incomplete = reason in ("incomplete", "not_exact")
        text = (f"the graph result cannot satisfy the request ({reason}: {'; '.join(map(str, last.get('gaps') or [])) or last.get('error', '')})"
                f" and no other plan does: {why}")
        kind = "incomplete_evidence" if incomplete else "no_eligible_plan"
        detail = (GRAPH_CLOSURE, "approximation_not_permitted") if approx else (GRAPH_CLOSURE,)
        return BuiltContext(plan=plan, graph=graphmod.build(plan.id, plan.chosen), hits=(), limitation=Limitation(kind, text, detail),
                            question=goal.text if goal is not None else None, extra={"graph_demotions": list(demotions)})

    def _build_context(self, plan: Plan, goal: Goal | None = None) -> BuiltContext:
        steps = {s.type: s.params for s in plan.chosen.steps}
        method = steps.get("retrieve", {}).get("method", "hybrid")
        top_k = steps.get("retrieve", {}).get("top_k", self.config.top_k)
        final_k = steps.get("rerank", {}).get("final_k", self.config.final_k)
        target_tokens = steps.get("compress", {}).get("target_tokens", self.config.target_tokens)

        natural = goal is not None and method in getattr(self.retriever, "natural_query_methods", ())
        query = goal.text if natural else (plan.intent.normalized or goal.text if goal else plan.intent.normalized)
        graph_used = None
        if method == GRAPH_CLOSURE and getattr(self.retriever, "search_with_receipt", None) is not None:
            hits, graph_used = self._graph_retrieve(plan, goal, query, top_k, method)
        else:
            hits = self.retriever.search(query, k=top_k, method=method)
        if "rerank" in steps:
            hits = hits[:final_k]

        packed = self.compressor.assemble(hits, target_tokens=target_tokens)
        kept = sum(max(1, len(h.text) // 4) for h in hits)
        budget = {"keep": kept, "compress": packed.tokens, "drop": max(0, kept - packed.tokens)}

        limitation = None
        if goal is not None and (goal.constraints.require_exact or goal.constraints.require_complete):
            if not hits:
                limitation = Limitation("empty_exact_result", "the exact query returned no rows, so no value can be asserted", (method,))
            elif goal.constraints.require_complete and any((h.meta or {}).get("at_row_cap") for h in hits):
                limitation = Limitation("incomplete_evidence", "the exact result reached the provider's row cap and may be truncated", (method,))

        g = graphmod.build(plan.id, plan.chosen)
        return BuiltContext(
            plan=plan, graph=g, hits=tuple(hits),
            assembled_text=packed.text, token_budget=budget, limitation=limitation,
            question=(goal.text if goal is not None and (self.config.natural_question or goal.constraints.require_exact
                                                          or goal.constraints.require_complete) else None),
            extra={"graph": graph_used} if graph_used is not None else {},
        )

    def _graph_retrieve(self, plan: Plan, goal: Goal | None, query: str, top_k: int, method: str):
        """Run the graph strategy and decide, from the RESULT, whether it may be used. ``exact`` (the traversal was exhaustive within
        its bounds) and ``complete`` (every contributing source reports complete extraction) are checked separately against what the
        request requires; a provider error, an unresolved question and an unmet requirement each raise ``_GraphDemotion``."""
        planned = plan.extra.get("graph") or {}
        base = {"outcome": "demoted", "provider": planned.get("provider"), "snapshot_id": planned.get("snapshot_id"),
                "query": planned.get("query"), "semantic_verification": NOT_CLAIMED}
        tenant = goal.constraints.tenant if goal is not None else None
        try:
            hits, receipt = self.retriever.search_with_receipt(query, top_k, method, tenant=tenant)
        except GraphSnapshotMoved as e:
            raise _GraphDemotion({**base, "reason": "snapshot_changed", "error": str(e)[:200]}) from e
        except Exception as e:                                       # noqa: BLE001 - demoted with the reason, never swallowed
            raise _GraphDemotion({**base, "reason": "provider_error", "error": f"{type(e).__name__}: {str(e)[:200]}"}) from e
        c = goal.constraints if goal is not None else None
        # One snapshot, start to finish: the one the plan was made against, and the one every hit was read from.
        read = receipt.get("snapshot_id")
        if planned.get("snapshot_id") and read and read != planned["snapshot_id"]:
            raise _GraphDemotion({**base, **receipt_digest_fields(receipt), "outcome": "demoted", "reason": "snapshot_changed",
                                  "planned_snapshot_id": planned["snapshot_id"], "read_snapshot_id": read})
        if any((h.meta or {}).get("snapshot_id") not in (None, read) for h in hits):
            raise _GraphDemotion({**base, **receipt_digest_fields(receipt), "outcome": "demoted", "reason": "snapshot_changed",
                                  "error": "hits of one answer name different snapshots"})
        reason = None
        if not receipt.get("seeds"):
            reason = "no_seed"
        elif c is not None and c.require_complete and not receipt.get("complete"):
            reason = "incomplete"
        elif c is not None and (c.require_exact or c.require_complete) and not receipt.get("exact"):
            reason = "not_exact"
        if reason is not None:
            raise _GraphDemotion({**base, **receipt_digest_fields(receipt), "outcome": "demoted", "reason": reason})
        used = {**receipt_digest_fields(receipt), "outcome": "used", "edges_in_graph": planned.get("edges"),
                "plan_snapshot_id": planned.get("snapshot_id")}
        return hits, used

    # ──────────────────────────── execution ────────────────────────────

    @staticmethod
    def _trace_graph(ctx: BuiltContext, tb) -> None:
        """What the graph strategy did, in the trace: provider id, snapshot id, named query and the parameters DIGEST (never the
        parameters), exact and complete as separate facts, why a graph plan was demoted, and ``semantic_verification: not_claimed``."""
        used, demoted = ctx.extra.get("graph"), ctx.extra.get("graph_demotions", ())
        approx = ctx.extra.get("approximation")
        if used is None and not demoted:
            return
        t = traces.now()
        for d in demoted:
            tb.span("graph", "retrieve", dict(d), t, t)
        if used is not None:
            tb.span("graph", "retrieve", dict(used), t, t)
        if approx is not None:
            tb.span("approximation", "retrieve", dict(approx), t, t)
        tb.set_extra("graph", {"used": used, "demotions": [dict(d) for d in demoted], "approximation": dict(approx) if approx else None,
                               "semantic_verification": NOT_CLAIMED})

    def execute(self, ctx: BuiltContext, goal: Goal | None = None, *, as_of=None, learn: bool = True) -> RunResult:
        """Run a built context. ``learn=False`` (EXPLAIN ANALYZE) runs it without recording anything learned from it: no
        cost-model observation and no reward to the online optimizer."""
        if learn and self.learning and hasattr(self.optimizer, "learn_from_plan") and is_inspection(ctx.plan):
            raise NotADecision("this plan came from plan() (or explain/simulate), which inspects and decides nothing: no "
                               "draw, no decision record. Executing it with learning on would credit a reward to an arm the "
                               "policy never chose. Build the context from decide() (or call run()), or pass learn=False.")
        tb = traces.TraceBuilder(ctx.plan.id, goal.text if goal else ctx.plan.intent.normalized)
        self._trace_graph(ctx, tb)
        if ctx.limitation is not None:      # typed limitation: no model call, no prose answer
            return RunResult(answer="", plan=ctx.plan, trace=tb.finalize(), limitation=ctx.limitation, freshness=ctx.plan.score.freshness)

        # schedule (decides when/where; recorded for inspection)
        t0 = traces.now()
        sched = self.scheduler.schedule(ctx.graph, (goal.constraints if goal else Constraints()))
        tb.span("schedule", "schedule", {"waves": len(sched.waves)}, t0, traces.now())

        # retrieve span (work done in build_context; record the outcome)
        tb.span("retrieve", "retrieve", {"hits": len(ctx.hits), "tokens": ctx.token_budget.get("compress", 0)},
                t0, traces.now())

        # freshness gate (v0.2.x freshness-from-evidence). Derive freshness from the retrieved
        # evidence's source timestamps, record it on the plan score, and — if a policy is configured
        # and the evidence is staler than its bar — REFRESH instead of serving. Disabled (no policy)
        # ⇒ this whole block is skipped and the path is byte-for-byte the legacy one.
        if self.freshness_policy is not None and getattr(self.freshness_policy, "enabled", False):
            from .. import freshness as _fresh
            from ..abstention import AbstentionGate
            fr = _fresh.score_hits(ctx.hits, as_of=as_of, policy=self.freshness_policy)
            ctx = replace(ctx, plan=replace(ctx.plan, score=replace(ctx.plan.score, freshness=fr)))
            gate = AbstentionGate(min_confidence=self.freshness_policy.min_confidence,
                                  min_freshness=self.freshness_policy.min_freshness)
            verdict = gate.evaluate(ctx.plan.score, goal)
            if verdict.refresh:
                tb.span("freshness", "freshness", {"freshness": round(fr, 4), "action": "refresh"},
                        t0, traces.now())
                return RunResult(
                    answer="", plan=ctx.plan, trace=tb.finalize(), citations=(),
                    freshness=fr, refresh=True, refresh_reason=verdict.reason,
                )

        # reason (Reasoner -> Router -> Model). Unified dispatch over both reasoning lines, keyed by the
        # plan's chosen strategy (SPEC 4.4):
        #   single_shot                            -> SingleShotReasoner (legacy path, byte-for-byte)
        #   plan_worker_critic / debate / tool_loop -> concrete multi-shot reasoners (reasoner_for)
        #   any generation-strategy arm            -> StrategyReasoner (self-consistency / refine / verify)
        # The two strategy namespaces are disjoint, so one classification routes unambiguously.
        tier = ctx.plan.chosen.model_tier
        model = self.models.get(tier) or next(iter(self.models.values()))
        answer_label = None
        if self.data_use is not None:
            dec = self.data_use.check_model(ctx.hits, model)
            if dec is not None:
                tb.span("data_use", "verify", {"point": "model-egress", "allowed": dec.allowed, "code": dec.code,
                                               "decision_id": dec.decision_id, "clause": dec.clause_ref}, t0, traces.now())
                if not dec.allowed:       # provider data does not go to this model: no call is made, and the reason is typed
                    return RunResult(answer="", plan=ctx.plan, trace=tb.finalize(), freshness=ctx.plan.score.freshness,
                                     limitation=Limitation("data_use_denied", dec.reason, (dec.decision_id, dec.code, dec.clause_ref)))
                answer_label = self.data_use.answer_label(ctx.hits)
                if answer_label is not None:      # every model call below (sub-calls of multi-shot reasoners included) is checked again at the call
                    from ..policy.data_use_guard import DataUseGuardedModel
                    model = DataUseGuardedModel(model, self.data_use)
        _rstep = next((s for s in ctx.plan.chosen.steps if s.type == "reason"), None)
        strategy = (_rstep.params.get("strategy") if _rstep else None) or "single_shot"
        if strategy == "single_shot":
            reasoner = SingleShotReasoner(model)
        elif strategy in ("plan_worker_critic", "debate", "tool_loop"):
            reasoner = reasoner_for(strategy, model)
        else:
            from ..reasoner.strategy_reasoner import StrategyReasoner
            reasoner = StrategyReasoner(model, strategy,
                                        verify=bool(_rstep and _rstep.params.get("verify")),
                                        samples=int(_rstep.params.get("self_consistency") or 0) if _rstep else 0)
        t1 = traces.now()
        if self.data_use is not None and answer_label is not None:      # second line: every model call in here is checked against the hits' label
            from ..policy.data_use_guard import DataUseDenied, provenance_scope
            try:
                with provenance_scope(self.data_use.label_of(ctx.hits)):
                    result = reasoner.reason(ReasonRequest(context=ctx, capability="synthesis",
                                                           constraints=(goal.constraints if goal else Constraints())))
            except DataUseDenied as e:
                return RunResult(answer="", plan=ctx.plan, trace=tb.finalize(), freshness=ctx.plan.score.freshness,
                                 limitation=Limitation("data_use_denied", e.decision.reason,
                                                       (e.decision.decision_id, e.decision.code, e.decision.clause_ref)))
        else:
            result = reasoner.reason(ReasonRequest(context=ctx, capability="synthesis",
                                                   constraints=(goal.constraints if goal else Constraints())))
        narration = None
        facts = facts_from_hits(ctx.hits) if self.config.verify_narration else []
        if facts:   # a provider attached facts: the narration may not omit or change them (serve the structured rendering otherwise)
            structured = "\n".join(h.text for h in ctx.hits if (h.meta or {}).get("facts"))
            served, narration = serve_verified(result.text, facts, structured, question=ctx.question or (goal.text if goal else ""))
            if served != result.text:
                result = replace(result, text=served)
            tb.span("narration", "verify", {"status": narration.status, "findings": list(narration.findings)}, t1, traces.now())
        tb.span("reason", "reason", {"model": result.model, "tier": result.tier,
                                     "tokens": result.prompt_tokens + result.completion_tokens,
                                     "cost_usd": result.est_cost_usd}, t1, traces.now())
        tb.add_cost(result.est_cost_usd, result.prompt_tokens + result.completion_tokens)

        # verify (part of execution when the plan requires it)
        verdict = None
        if any(s.type == "verify" for s in ctx.plan.chosen.steps):
            t2 = traces.now()
            verdict = self.verifier.verify(result, ctx.plan, ctx)
            tb.span("verify", "verify", {"passed": verdict.passed, "confidence": verdict.confidence,
                                         "findings": list(verdict.findings)}, t2, traces.now())
            tb.set_verified(verdict.passed)

        citations = tuple(h.chunk_id for h in ctx.hits)
        tb.set_citations(citations)
        trace = tb.finalize()

        # close the loop: record estimate-vs-actual into the cost-model statistics. These are content-free numbers (cost, tokens, latency):
        # operational telemetry, gated only on operational use when provider data was involved.
        tel = self.data_use.check_telemetry(ctx.hits) if self.data_use is not None else None
        if learn and (tel is None or tel.allowed):
            self.estimator.observe(ctx.plan, trace)
        # and — when learning is on — fold a measured reward back into the online optimizer, so the
        # DEFAULT serving path learns which (retrieval × tier × strategy) arm wins per bucket. Runtime-level adaptive learning
        # on provider data needs the provider's terms to allow it (docs/PROVIDER_DATA_USE.md); otherwise the update is skipped.
        learn_from_run = learn
        allowed = self.data_use.check_learning(ctx.hits, kind="adaptive") if (self.data_use is not None and self.learning) else None
        if allowed is not None:
            trace = replace(trace, extra={**trace.extra, "data_use": {"learning": {"allowed": allowed.allowed, "code": allowed.code,
                                                                                   "decision_id": allowed.decision_id}}})
        if learn_from_run and self.learning and hasattr(self.optimizer, "learn_from_plan") and (allowed is None or allowed.allowed):
            self.optimizer.learn_from_plan(ctx.plan, self.reward.reward(trace, verdict))
        if self.config.trace_dir:
            traces.save_trace(trace, self.config.trace_dir)
        if self.exporter is not None:   # ship to Langfuse / OTel / JSONL
            try:
                self.exporter.export(trace)
            except Exception:
                pass

        return RunResult(
            answer=result.text, plan=ctx.plan, trace=trace, citations=citations,
            cost_usd=trace.actual_cost_usd, verdict=verdict, freshness=ctx.plan.score.freshness, narration=narration,
            provenance=answer_label,
        )

    def verify(self, result: RunResult) -> RunResult:
        """Idempotent: verification already ran inside execute when required."""
        return result

    # ──────────────────────────── the core command ────────────────────────────

    def _typed_resolver(self):
        r = self.retriever
        r = getattr(r, "typed_resolver", None) or r
        return r if hasattr(r, "resolve") and hasattr(r, "execute") else None

    def _fast_path(self, g: Goal) -> "RunResult | None":
        """Deterministic fast path: only for a request that REQUIRES exactness, is analytical by the existing intent classification, and
        resolves to typed calls that cover everything it asks for. Anything else (and any error) takes the normal path."""
        if not (self.config.fast_path and g.constraints.require_exact) or getattr(self.optimizer, "policy", None) is not None:
            return None
        resolver = self._typed_resolver()
        if resolver is None:
            return None
        intent = self.intent.analyze(g)
        if representations.classify(intent.bucket, g.text) != "analytical":
            return None
        try:
            resolution = resolver.resolve(g.text)
            if resolution is None or not resolution.covered:
                return None
            tb = traces.TraceBuilder("fast-path", g.text)
            t0 = traces.now()
            hits = resolver.execute(resolution)
            if not hits:
                return None
            tb.span("fast_path", "retrieve", {"operations": [c.op.name for c in resolution.calls], "model_calls": 0}, t0, traces.now())
        except Exception:
            return None
        citations = tuple(h.chunk_id for h in hits)
        tb.set_citations(citations)
        return RunResult(answer="\n".join(h.text for h in hits), plan=None, trace=tb.finalize(), citations=citations, path="fast")

    def run(self, goal, *, sources=None, constraints=None, as_of=None) -> RunResult:
        g = self._coerce_goal(goal, sources, constraints)
        fast = self._fast_path(g)
        if fast is not None:
            return fast
        try:
            plan = self.decide(g)
        except NoEligiblePlan as e:
            tb = traces.TraceBuilder("no-plan", g.text)
            return RunResult(answer="", plan=None, trace=tb.finalize(), limitation=Limitation("no_eligible_plan", e.reason, e.considered))
        ctx = self.build_context(plan, g)
        return self.verify(self.execute(ctx, g, as_of=as_of))

    # ──────────────────────────── explain / simulate (no execution) ────────────────────────────

    def explain(self, goal, *, analyze: bool = False, sources=None, constraints=None) -> Explanation:
        g = self._coerce_goal(goal, sources, constraints)
        plan, scored, intent = self._make_plan(g, inspect=True)     # read only: what would be served, not a decision
        chosen = plan.chosen
        rejected_sources = tuple(
            (s.name, "not selected by chosen retrieval method") for s in g.sources
        )
        retrieved = tuple(s.name for s in g.sources) or ("(default store)",)
        token_budget = {"target_tokens": self.config.target_tokens, "final_k": self.config.final_k}

        analyze_trace = None
        if analyze:
            # EXPLAIN ANALYZE runs the plan to measure it, and learns nothing from that run
            ctx = self.build_context(plan, g)
            analyze_trace = self.execute(ctx, g, learn=False).trace

        return Explanation(
            intent=intent,
            candidates=tuple(scored),
            chosen=plan,
            retrieved_sources=retrieved,
            rejected_sources=rejected_sources,
            token_budget=token_budget,
            estimated=chosen and plan.score,
            statistics=self.estimator.statistics(intent.bucket),
            plan_cache=plan.cache,
            analyze=analyze_trace,
        )

    def simulate(self, goal, *, sources=None, constraints=None) -> Simulation:
        g = self._coerce_goal(goal, sources, constraints)
        plan, _, intent = self._make_plan(g, inspect=True)          # read only, like explain
        s = plan.score
        samples = getattr(getattr(self.estimator, "stats", None), "samples", lambda: 0)()

        def interval(field_name: str, point: float) -> Interval:
            stats = getattr(self.estimator, "stats", None)
            if stats is not None and samples > 0:
                _, low, high = stats.interval(field_name)
                # recentre on this plan's estimate, keep the learned half-width
                half = max((high - low) / 2, 0.0)
                return Interval(point=round(point, 4), low=round(max(0.0, point - half), 4),
                                high=round(point + half, 4))
            # cold start: honest wide ±50%
            return Interval(point=round(point, 4), low=round(point * 0.5, 4), high=round(point * 1.5, 4))

        method = next((st.params.get("method") for st in plan.chosen.steps if st.type == "retrieve"), "hybrid")
        return Simulation(
            expected_cost_usd=interval("cost_usd", s.cost_usd),
            expected_latency_seconds=interval("latency_seconds", s.latency_seconds),
            expected_tokens=interval("expected_accuracy", float(self.config.target_tokens)),
            expected_confidence=s.expected_accuracy,
            expected_models=(plan.chosen.model_tier,),
            expected_retrieval=(method,),
            plan_id=plan.id,
            based_on_samples=samples,
        )

    # ──────────────────────────── helpers ────────────────────────────

    def index(self, path: str) -> dict:
        return self.retriever.index(path)
