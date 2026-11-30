"""Measured cost of LOCAL graph providers (the ``graph.closure`` method).

The cost model used to price every graph method like HippoRAG (recall 0.92-0.93, +$0.03, +5 s): a Personalized-PageRank
build behind an LLM extraction. A bounded traversal over a local edge table is a different thing - it costs latency and
memory, not dollars - and what it costs is measurable. This module keeps those measurements in the existing
:class:`~context_runtime.costmodel.profile.CostProfile` (online means, JSON-persisted when the profile has a path), keyed

    (provider, query kind, depth bucket, graph size bucket)

and ``HeuristicEstimator.observe`` feeds it from the ``graph`` span of every executed trace. Nothing is hard-coded about
how GOOD the graph is: until a key has samples the estimator uses :data:`COLD_START`, which is deliberately neutral,
and the only quality signal it learns is the fraction of runs whose evidence passed verification (a proxy the cost model
already uses for accuracy), blended with the neutral prior by pseudo-counts so a handful of runs cannot swing it.
The remote/LLM graph method (``graph``) keeps its own prior and is untouched.
"""
from __future__ import annotations

from dataclasses import dataclass

from .profile import CostProfile

#: What the estimator assumes for a key with no samples. Documented, conservative, not a claim:
#:   latency_seconds - one second of traversal per request (a bounded local query is much faster; the estimate errs high so
#:                     the strategy does not win on speed it has not shown);
#:   cost_usd        - zero: a local provider makes no paid call;
#:   recall          - 0.70, the planner's neutral default for a method it knows nothing about (``METHOD_RECALL`` fallback).
#:                     It is NOT a statement that the graph retrieves 70% of anything.
COLD_START = {"latency_seconds": 1.0, "cost_usd": 0.0, "recall": 0.70}
#: Pseudo-observations the neutral recall prior is worth when blending with the measured verification rate.
PRIOR_WEIGHT = 5


def depth_bucket(depth: int | None) -> int:
    d = depth if isinstance(depth, int) and depth > 0 else 4
    return 1 if d <= 1 else 2 if d == 2 else 4 if d <= 4 else 8


def size_bucket(edges: int | None) -> str:
    if not isinstance(edges, int) or edges < 0:
        return "unknown"
    return "xs" if edges < 1_000 else "s" if edges < 10_000 else "m" if edges < 100_000 else "l"


def key_for(provider: str | None, query: str | None, depth: int | None, edges: int | None) -> str:
    return f"graph.closure|{provider or 'unknown'}|{query or 'closure'}|d{depth_bucket(depth)}|s{size_bucket(edges)}"


@dataclass(frozen=True)
class GraphPrediction:
    latency_seconds: float
    cost_usd: float
    recall: float
    samples: int
    source: str            # "measured" | "cold_start"


class GraphCostObservations:
    """Observations keyed (provider, query kind, depth bucket, graph size bucket), stored in a ``CostProfile``."""

    def __init__(self, profile: CostProfile | None = None):
        self.profile = profile if profile is not None else CostProfile()

    def observe(self, key: str, *, seconds: float | None, verified: bool | None = None,
                exact: bool | None = None, complete: bool | None = None, hits: int | None = None) -> None:
        if isinstance(seconds, (int, float)) and seconds >= 0:
            self.profile.observe(f"{key}|latency", 1, float(seconds))
        for name, flag in (("verified", verified), ("exact", exact), ("complete", complete)):
            if flag is not None:
                self.profile.observe(f"{key}|{name}", 1, 1.0 if flag else 0.0)
        if isinstance(hits, int):
            self.profile.observe(f"{key}|hits", 1, float(hits))

    def predict(self, key: str) -> GraphPrediction:
        n = self.profile.samples(f"{key}|latency", 1)
        latency = self.profile.latency(f"{key}|latency", 1) if n else None
        nv = self.profile.samples(f"{key}|verified", 1)
        verified = self.profile.latency(f"{key}|verified", 1) if nv else None
        recall = COLD_START["recall"]
        if verified is not None:
            recall = (nv * verified + PRIOR_WEIGHT * COLD_START["recall"]) / (nv + PRIOR_WEIGHT)
        measured = latency is not None
        return GraphPrediction(latency_seconds=latency if measured else COLD_START["latency_seconds"],
                               cost_usd=COLD_START["cost_usd"], recall=round(recall, 4), samples=n,
                               source="measured" if measured else "cold_start")

    def rate(self, key: str, name: str) -> float | None:
        """Observed fraction of runs for which ``exact`` / ``complete`` / ``verified`` held (None: never observed)."""
        return self.profile.latency(f"{key}|{name}", 1) if self.profile.samples(f"{key}|{name}", 1) else None
