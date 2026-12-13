"""Cost estimators (SPEC §3, §3.1). v0.1 = heuristic; path → learned → neural.

``estimate()`` predicts the PlanScore fields for a candidate; ``observe()`` records
estimate-vs-actual into the statistics store (the trust layer); ``statistics()``
exposes calibration. The learner that *consumes* observations to improve estimates is
v0.3 — v0.1 just collects honestly.
"""
from __future__ import annotations

from pathlib import Path

from ..planner import representations, rules
from ..types import Candidate, CostModelStatistics, Goal, Plan, PlanScore, Trace
from . import graph_stats
from . import score as score_mod
from .profile import CostProfile
from .statistics import StatisticsStore

# rough per-tier cost/latency priors ($ per call, seconds per call)
TIER_COST = {"local": 0.0, "cheap": 0.05, "premium": 0.4}
TIER_LATENCY = {"local": 4.0, "cheap": 8.0, "premium": 18.0}
# rough per-tier quality priors
TIER_ACCURACY = {"local": 0.62, "cheap": 0.78, "premium": 0.9}
TIER_HALLUCINATION = {"local": 0.18, "cheap": 0.1, "premium": 0.05}

METHOD_RECALL = {"bm25": 0.6, "vector": 0.7, "hybrid": 0.85, "code": 0.8, "graph": 0.75,
                 "temporal": 0.7}


class HeuristicEstimator:
    version = "heuristic-0.1"

    def __init__(self, stats_path: str | Path | None = None, profile=None):
        self.stats = StatisticsStore(
            estimator_version=self.version,
            path=Path(stats_path) if stats_path else None,
        )
        # Optional CostProfile: measured stage latency replacing the TIER_LATENCY prior
        # when a cell has samples (DSpark's profiled cost table). None ⇒ pure heuristic.
        self.profile = profile
        # Measured cost of LOCAL graph providers (method "graph.closure"), keyed (provider, query kind, depth bucket, graph
        # size bucket). Backed by the same CostProfile when one is given (so it persists with it), else process-local.
        self.graph_obs = graph_stats.GraphCostObservations(profile if profile is not None else CostProfile())

    def estimate(self, candidate: Candidate, goal: Goal) -> PlanScore:
        tier = candidate.model_tier
        steps = {s.type: s.params for s in candidate.steps}

        method = steps.get("retrieve", {}).get("method", "hybrid")
        recall = METHOD_RECALL.get(method, 0.7)
        # a local graph provider is priced from its own observations (or the documented cold start), never as HippoRAG
        gprior = None
        if method == "graph.closure":
            rp = steps["retrieve"]
            gprior = self.graph_obs.predict(graph_stats.key_for(rp.get("provider"), rp.get("query"),
                                                                rp.get("max_depth"), rp.get("edges")))
            recall = gprior.recall
        reranked = "rerank" in steps
        verified = "verify" in steps

        # Intent-aware retrieval: the answer to some questions lives in a representation that plain
        # document retrieval structurally can't reach, so the estimator gives the matching engine a
        # recall edge (and discounts the mismatched methods). This is *how the planner routes* — the
        # optimizer then picks the boosted specialist. Each branch mirrors a real engine choice.
        bucket, _risk = rules.classify(goal.text)
        want = representations.classify(bucket, goal.text)   # the representation the query needs
        if want == "analytical":
            # aggregates / structured filters ("how many … per …"): only the DB retriever can compute them; document retrieval returns
            # prose about the topic, not the number. Evaluated FIRST: the candidate generator already restricted candidates to this
            # representation, so a "temporal" or "multi_hop" bucket must not shadow it (it used to, and `hybrid` then outranked `sql`).
            recall = 0.9 if method in ("sql", "mongo", "elastic") else recall * 0.6
        elif bucket == "multi_hop":
            # multi-hop reasoning: the answer is in the connections — HippoRAG reaches it. (vs redevops-rag)
            recall = 0.93 if method == "graph" else (recall if gprior is not None else recall * 0.55)
        elif bucket == "temporal":
            # point-in-time / what-changed / provenance: needs the bi-temporal store. (Graphiti vs document)
            recall = 0.9 if method == "temporal" else recall * 0.6
        elif want == "graph":
            # a graph-representation query that is NOT multi-hop reasoning = a deterministic ownership /
            # entity-link lookup → the property-graph traversal is exact where document retrieval only
            # finds mentions of the entity. This is how the planner routes Neo4j/Neptune vs HippoRAG.
            recall = 0.92 if method in ("cypher", "gremlin") else (recall if gprior is not None else recall * 0.6)
        elif bucket == "exact_lookup":
            # exact identifiers (an LEI, a sanctions/case reference): lexical exact match beats dense,
            # which returns semantically-near but wrong entities. (BM25 vs vectors)
            recall = 0.9 if method == "bm25" else (recall * 0.75 if method == "hybrid" else recall)
        elif bucket == "conceptual":
            # semantic/conceptual questions ("what kind of …", "similar to …"): dense embeddings are
            # the point; lexical overlap misses paraphrase. (dense vectors)
            recall = 0.88 if method == "vector" else (recall * 0.9 if method == "hybrid" else recall)
        # property-graph traversal (cypher/gremlin) is a bounded pointer-walk in a DB — fast, unlike
        # HippoRAG's KG-build + Personalized PageRank; only `graph` pays that price.
        is_graph = method == "graph"      # HippoRAG-like: KG build + PPR; the local graph.closure method pays no such price
        # On a question that is not graph-shaped a graph.closure plan gets the same mismatch discount every specialist method gets
        # (the analytical and temporal branches above already applied it).
        if gprior is not None and bucket != "multi_hop" and want not in ("graph", "analytical") and bucket != "temporal":
            recall = recall * 0.6
        # Evidence-informed estimate (adaptive execution, after a first retrieval pass): the caller measured how much of the
        # question the evidence in hand covers and passes this candidate's expected recall, which then replaces the method
        # prior above. A candidate that spends model calls inside retrieval (DIVER's expansion and rerank) declares them, with
        # a configured price per call and the latency it adds. Without these params the estimate is exactly as before.
        rp = steps.get("retrieve", {})
        if "expected_recall" in rp:
            recall = max(0.0, min(0.99, float(rp["expected_recall"])))
        retrieval_calls = max(0, int(rp.get("upstream_calls", 0) or 0))
        retrieval_cost = retrieval_calls * max(0.0, float(rp.get("call_cost_usd", 0.0) or 0.0))
        retrieval_latency = max(0.0, float(rp.get("extra_latency_s", 0.0) or 0.0))

        base_acc = TIER_ACCURACY.get(tier, 0.7)
        accuracy = min(0.99, base_acc * (0.7 + 0.3 * recall) + (0.04 if reranked else 0.0))

        # graph retrieval pays for the KG build + Personalized PageRank hop
        cost = (TIER_COST.get(tier, 0.1) + (0.01 if reranked else 0.0) + (0.03 if is_graph else 0.0)
                + (gprior.cost_usd if gprior is not None else 0.0) + retrieval_cost)
        # Base model latency: measured (profiled) when available, else the tier prior.
        base_lat = TIER_LATENCY.get(tier, 8.0)
        if self.profile is not None:
            measured = self.profile.latency(f"synthesis:{tier}", 1)
            if measured is not None:
                base_lat = measured
        latency = (base_lat + (2.0 if reranked else 0.0)
                   + (3.0 if verified else 0.0) + (5.0 if is_graph else 0.0)
                   + (gprior.latency_seconds if gprior is not None else 0.0) + retrieval_latency)

        hallucination = TIER_HALLUCINATION.get(tier, 0.12) * (0.5 if verified else 1.0)
        risk = {"low": 0.1, "medium": 0.3, "high": 0.6}.get(goal.constraints.sensitivity, 0.1)
        context_loss = 0.0 if "compress" not in steps else 0.15
        verify_conf = 0.8 if verified else 0.0
        cache_hit = 0.0   # Plan Cache is v0.2

        raw = PlanScore(
            expected_accuracy=round(accuracy, 4),
            cache_hit_probability=cache_hit,
            verification_confidence=verify_conf,
            cost_usd=round(cost, 4),
            latency_seconds=round(latency, 2),
            risk=risk,
            hallucination_probability=round(hallucination, 4),
            context_loss=context_loss,
        )
        return score_mod.finalize(raw, goal.constraints.weight_overrides)

    def _observe_graph(self, plan: Plan, trace: Trace) -> None:
        """Fold what a graph.closure execution cost into the keyed observations (nothing happens for any other plan)."""
        steps = {s.type: s.params for s in plan.chosen.steps}
        if steps.get("retrieve", {}).get("method") != "graph.closure":
            return
        for span in trace.spans:
            a = span.attrs
            if span.name == "graph" and a.get("outcome") == "used":
                key = graph_stats.key_for(a.get("provider"), a.get("query"), a.get("depth"), a.get("edges_in_graph"))
                self.graph_obs.observe(key, seconds=a.get("elapsed_seconds"), verified=trace.verification_passed,
                                       exact=a.get("exact"), complete=a.get("complete"), hits=a.get("hits"))

    def observe(self, plan: Plan, trace: Trace) -> None:
        self._observe_graph(plan, trace)
        est = plan.score
        self.stats.observe(
            estimates={
                "cost_usd": est.cost_usd,
                "latency_seconds": est.latency_seconds,
                "expected_accuracy": est.expected_accuracy,
            },
            actuals={
                "cost_usd": trace.actual_cost_usd,
                "latency_seconds": trace.actual_latency_seconds,
                # proxy: verification pass ≈ accuracy signal we can observe cheaply
                "expected_accuracy": 1.0 if trace.verification_passed else (
                    est.expected_accuracy if trace.verification_passed is None else 0.0
                ),
            },
        )

    def statistics(self, bucket: str | None = None) -> CostModelStatistics:
        return self.stats.snapshot(bucket)
