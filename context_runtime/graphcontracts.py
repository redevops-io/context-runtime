"""Lazy access to the graph contracts (``runtime_contracts.graph``, the ``aos.graph/v1`` port).

The contracts are an OPTIONAL dependency (``pip install context-runtime[graph]``). Nothing in the planner,
the runtime or the cost model imports them: a graph strategy only ever sees a receipt (a plain dict) and a
retriever. The providers and the closure retriever import the contracts through :func:`graph_contracts` at
construction time, so importing ``context_runtime`` never needs them.
"""
from __future__ import annotations

from types import ModuleType


class GraphContractsUnavailable(RuntimeError):
    """``runtime_contracts.graph`` is not installed (or is too old to have the graph contracts)."""


def graph_contracts() -> ModuleType:
    """The ``runtime_contracts.graph`` module, or a clear error that names the extra to install."""
    try:
        import runtime_contracts.graph as graph
    except ImportError as exc:                                   # pragma: no cover - exercised without the extra
        raise GraphContractsUnavailable(
            "the graph providers need runtime_contracts.graph (aos.graph/v1): `pip install context-runtime[graph]`"
        ) from exc
    return graph
