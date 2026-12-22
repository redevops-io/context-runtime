import pytest

from context_runtime.execution.composition import (
    Capability,
    Unresolved,
    dependency_order,
    resolve_capability,
    variations,
)
from context_runtime.types import ExecutionGraph, GraphEdge, GraphNode


def test_select_by_evidence_contract():
    inputs = frozenset({"invoice", "currency"})
    tools = {
        "count": Capability(inputs, frozenset({"total"})),
        "match": Capability(inputs, frozenset({"total", "unmatched"})),
    }
    assert resolve_capability(tools, "count", required=["unmatched"], bound=inputs) == "match"
    assert resolve_capability(tools, "count", required=["total"], bound=inputs) == "count"
    tools["other"] = tools["match"]
    for proposal, required, bound in [
        ("count", ["unmatched"], inputs),
        ("count", ["total"], ["unknown"]),
        ("unknown", ["total"], inputs),
        ("match", [], inputs),
    ]:
        with pytest.raises(Unresolved):
            resolve_capability(tools, proposal, required=required, bound=bound)


def test_independent_branches_and_bounds():
    original = [{"units": 5, "lines": [1]}]
    a, b = variations(original, index=0, field="units", values=[0, 8], limit=2)
    a[0]["lines"].append(2)
    assert original == [{"units": 5, "lines": [1]}]
    assert b == [{"units": 8, "lines": [1]}]
    with pytest.raises(Unresolved):
        variations(original, index=0, field="units", values=[1, 2], limit=1)


def test_order_and_control_flow():
    a, b = (GraphNode(kind="delegate", id=k) for k in ("a", "b"))
    edge = GraphEdge(src="a", dst="b")
    assert dependency_order(ExecutionGraph(nodes=(b, a), edges=(edge,))) == (a, b)
    with pytest.raises(ValueError):
        dependency_order(ExecutionGraph(nodes=(a, b), edges=(edge, GraphEdge(src="b", dst="a"))))
    with pytest.raises(ValueError):
        dependency_order(
            ExecutionGraph(
                nodes=(a, b),
                edges=(GraphEdge(src="b", dst="a", kind="on_condition", condition="ok"),),
            )
        )
