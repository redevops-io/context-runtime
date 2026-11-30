"""The graph closure strategy: an OPTIONAL execution strategy in the existing planner (not a stage).

``graph.closure`` is one more retrieval *capability*. It is registered in the :class:`CapabilityRegistry` only
when a graph provider is bound, so the :class:`RegistryCandidateGenerator` enumerates it only then; with none
bound the candidate set, the plan-cache keys and the cost model are exactly what they were. It adds no stage
and no planner.

What the strategy may and may not say (the contract is runtime-contracts' ``aos.graph/v1``):

* ``exact``    - the traversal was exhaustive within its bounds over the edges that are STORED.
* ``complete`` - additionally, every contributing source reports complete extraction for every requested
  relation type. Coverage is the extractor's claim; it is recorded, not verified.
* ``semantic_verification`` is always ``"not_claimed"``: neither flag says an edge is true.

This module imports nothing from the contracts. The runtime sees a *binding* (any retriever that offers
``graph_state`` and ``search_with_receipt``) and plain-dict receipts.
"""
from __future__ import annotations

from typing import Any, Callable

from ..registry import Capability, CapabilityRegistry
from ..types import Goal

GRAPH_CLOSURE = "graph.closure"
#: The only value a receipt may carry for ``semantic_verification``.
NOT_CLAIMED = "not_claimed"
#: Methods of the graph family whose binding must exist before they can be planned.
GRAPH_FAMILY_UNBOUND_PRUNED = frozenset({"cypher", "gremlin", GRAPH_CLOSURE})


class GraphSnapshotMoved(RuntimeError):
    """One graph answer was assembled from more than one snapshot of the graph (the graph changed between its reads). Such an answer is
    never served: the runtime treats it as a demotion with reason ``snapshot_changed``."""


def _tenant(goal: Goal) -> str | None:
    return goal.constraints.tenant


def graph_closure_capability(binding: Any, *, buckets: frozenset[str] = frozenset({"*"})) -> Capability:
    """The ``graph.closure`` capability for a bound graph retriever.

    ``available(goal)`` is evaluated per request (is there a graph for this tenant?), ``step_params(goal)`` puts what the cost
    model keys on (provider, query kind, depth, graph size) into the retrieve step. Priors are neutral relative hints for
    ordering only; the cost model decides, from measurements once it has them.
    """
    def available(goal: Goal) -> bool:
        return binding.graph_state(_tenant(goal)) is not None

    def step_params(goal: Goal) -> dict[str, Any]:
        state = binding.graph_state(_tenant(goal)) or {}
        return {"provider": state.get("provider", "unknown"), "query": state.get("query", "closure"),
                "max_depth": state.get("max_depth"), "edges": state.get("edges")}

    caps = frozenset(binding.info().capabilities) if hasattr(binding, "info") else frozenset()
    return Capability(
        key=GRAPH_CLOSURE, kind="retrieval", value=GRAPH_CLOSURE, buckets=buckets,
        cost_prior=0.10, quality_prior=0.50, local=True, tags=frozenset({"retrieval", "graph", "local"}),
        meta={"available": available, "step_params": step_params, "declares": sorted(caps),
              "semantic_verification": NOT_CLAIMED})


def register_graph_closure(registry: CapabilityRegistry, binding: Any | None, **kw: Any) -> Capability | None:
    """Register ``graph.closure`` for ``binding`` (a ``GraphClosureRetriever`` or a router that has one). With no binding
    nothing is registered and the planner is unchanged. Returns the capability, or None."""
    if binding is None or getattr(binding, "graph_state", None) is None:
        return None
    cap = graph_closure_capability(binding, **kw)
    registry.register(cap)
    return cap


def receipt_digest_fields(receipt: dict[str, Any]) -> dict[str, Any]:
    """The part of a receipt that goes into a trace span: provenance of the call, never its parameters."""
    keep = ("provider", "snapshot_id", "query", "parameters_digest", "exact", "complete", "truncation_reasons", "gaps",
            "semantic_verification", "seeds", "unresolved_seeds", "hits", "depth", "edges", "elapsed_seconds",
            "scope_kind")
    return {k: receipt[k] for k in keep if k in receipt}


Predicate = Callable[[Goal], bool]
