"""Resolve semantic outcomes independently of a planner's preferred implementation.

Inputs are opaque domain identifiers. This module never invokes a tool or infers
permissions. The caller supplies only capabilities authorized for this request.
"""

from collections.abc import Iterable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from ..types import ExecutionGraph, GraphNode
from .graph import validate


@dataclass(frozen=True)
class Capability:
    inputs: frozenset[str]
    outputs: frozenset[str]


class Unresolved(ValueError):
    """Ask for a missing constraint instead of dropping it or choosing by order."""


def resolve_capability(
    catalog: Mapping[str, Capability],
    proposed: str,
    *,
    required: Iterable[str],
    bound: Iterable[str],
) -> str:
    """Keep an adequate proposal, otherwise require exactly one lossless substitute."""
    outputs, inputs = frozenset(required), frozenset(bound)
    if proposed not in catalog or not outputs:
        raise Unresolved("unknown proposal or missing outcome")
    matches = [
        k for k, spec in catalog.items() if outputs <= spec.outputs and inputs <= spec.inputs
    ]
    if proposed in matches:
        return proposed
    if len(matches) != 1:
        raise Unresolved("no unique capability preserves all outcomes and inputs")
    return matches[0]


def variations(
    state: Sequence[Mapping[str, Any]], *, index: int, field: str, values: Sequence[Any], limit: int
) -> list[list[dict[str, Any]]]:
    """Branch independent snapshots from one reviewed state, never from a sibling."""
    if (
        type(index) is not int
        or not 0 <= index < len(state)
        or field not in state[index]
        or not 0 < len(values) <= limit
    ):
        raise Unresolved("invalid variation target or count")
    branches = []
    for value in values:
        branch = [deepcopy(dict(row)) for row in state]
        branch[index][field] = deepcopy(value)
        branches.append(branch)
    return branches


def dependency_order(graph: ExecutionGraph) -> tuple[GraphNode, ...]:
    """Stable execution order for unconditional graphs, rejecting branches and loops."""
    validate(graph)
    parents: dict[str, set[str]] = {node.id: set() for node in graph.nodes}
    for edge in graph.edges:
        if edge.kind != "then":
            raise Unresolved("conditional edges require a control-flow scheduler")
        parents[edge.dst].add(edge.src)
    done: set[str] = set()
    order = []
    while len(order) < len(graph.nodes):
        for node in graph.nodes:
            if node.id not in done and parents[node.id] <= done:
                done.add(node.id)
                order.append(node)
                break
        else:
            raise Unresolved("cyclic dependencies")
    return tuple(order)
