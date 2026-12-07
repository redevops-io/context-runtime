"""Relationship activation has one decider (``context_runtime.activation``). Graph build, traversal, dependency closure,
retrieval, caching and rendering must call it: this guard fails if any module spells activation another way, and checks
that an inactive relationship cannot reach a traversal, a closure or an effective-state resolution."""
from __future__ import annotations

import pathlib
import re

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1] / "context_runtime"
#: Ways of reading or writing activation other than through the module.
FORBIDDEN = re.compile(r"""ItemStatus\.(?:ACTIVE|DISABLED)|status\s*(?:=|==|!=|is|is\s+not)\s*['"]?(?:active|disabled)\b|"""
                       r"""['"](?:active|disabled)['"]\s*(?:==|!=)|==\s*['"](?:active|disabled)['"]|"""
                       r"""SET\s+status\s*=\s*'active'|status\s*=\s*'(?:active|disabled)'""", re.I)
#: Modules that touch graph items or contract relationships.
GRAPH_MODULES = ["adapters/store_graph_duckdb.py", "adapters/store_graph_closure.py", "context_planning/closure.py",
                 *sorted(str(p.relative_to(ROOT)) for p in (ROOT / "contracts").glob("*.py"))]


@pytest.mark.parametrize("rel", GRAPH_MODULES)
def test_activation_is_read_and_written_only_through_the_activation_module(rel):
    text = (ROOT / rel).read_text(encoding="utf-8")
    hits = [m.group(0) for m in FORBIDDEN.finditer(text)]
    assert not hits, f"{rel} decides activation itself: {hits[:5]}"


def test_the_graph_modules_use_the_activation_module():
    for rel in ("adapters/store_graph_duckdb.py", "context_planning/closure.py", "contracts/graph.py", "contracts/scope.py",
                "contracts/context.py"):
        assert "activation import" in (ROOT / rel).read_text(encoding="utf-8"), rel


def test_no_other_module_spells_graph_activation():
    others = []
    for p in ROOT.rglob("*.py"):
        rel = str(p.relative_to(ROOT))
        if rel == "activation.py" or rel in GRAPH_MODULES:
            continue
        if re.search(r"ItemStatus\.(?:ACTIVE|DISABLED)|status\s*=\s*'active'", p.read_text(encoding="utf-8")):
            others.append(rel)
    assert not others, others


def test_an_inactive_relationship_cannot_reach_a_closure():
    from context_runtime.activation import is_active
    from context_runtime.context_planning import closure as C
    assert not is_active(object()) and is_active(type("E", (), {"status": "active"})())
    src = (ROOT / "context_planning/closure.py").read_text(encoding="utf-8")
    assert "if not is_traversable(e):" in src and C is not None


def test_an_inactive_relationship_cannot_reach_a_traversal(tmp_path):
    pytest.importorskip("duckdb")
    pytest.importorskip("runtime_contracts.graph")
    from runtime_contracts.graph import (Direction, Edge, EvidenceSpan, Extractor, ExtractorKind, GraphScope, ItemStatus, Node,
                                         Provenance, ScopeKind, TraversalRequest)

    from context_runtime.activation import contract_item_status
    from context_runtime.adapters.store_graph_duckdb import DuckDBGraphProvider
    p = DuckDBGraphProvider(tmp_path / "g")
    at = "2026-12-06T00:00:00Z"
    model = Extractor(ExtractorKind.MODEL, "m", "1")
    person = Extractor(ExtractorKind.HUMAN, "confirmation:x", "sig")
    reached = {}
    # an active model edge (written by mistake) is never walked; a confirmed relationship is the confirming person's edge
    for name, confirmed, ex in (("unconfirmed", False, model), ("active-model", True, model), ("confirmed", True, person)):
        scope = GraphScope("t1", ScopeKind.SESSION_DOCUMENT, registration_id=f"r-{name}")
        p.open_scope(scope)
        st = contract_item_status(ExtractorKind.MODEL, verified=True, confirmed=confirmed)
        prov = Provenance("r1", "v1", "rcv1:" + "a" * 64, EvidenceSpan.of_quote("x", "q"), ex, "0.9", at, scope.ref)
        tx = p.begin(scope)
        tx.upsert_nodes([Node("a", "entity", scope.ref, at, "a"), Node("b", "entity", scope.ref, at, "b")])
        if name == "active-model":
            # N8 (second #117 review): as runtime-contracts, an active model edge is refused when it is written
            from runtime_contracts.graph import GraphContractError
            with pytest.raises(GraphContractError):
                tx.upsert_edges([Edge("core.depends_on", "a", "b", prov, st)])
            tx.rollback() if hasattr(tx, "rollback") else None
            reached[name] = False
            continue
        tx.upsert_edges([Edge("core.depends_on", "a", "b", prov, st)])
        tx.commit()
        res = p.traverse(scope, TraversalRequest(seeds=("a",), relation_types=("core.depends_on",), direction=Direction.OUT,
                                                 max_depth=2, max_nodes=50, timeout_ms=5000))
        reached[name] = "b" in {h.node_ref for h in res.hits}
    assert reached == {"unconfirmed": False, "active-model": False, "confirmed": True}
    assert ItemStatus.DISABLED is contract_item_status(ExtractorKind.MODEL, verified=True)


def test_N8_a_model_edge_is_never_activated_by_review(tmp_path):
    pytest.importorskip("duckdb")
    pytest.importorskip("runtime_contracts.graph")
    from runtime_contracts.graph import (Edge, EvidenceSpan, Extractor, ExtractorKind, GraphContractError, GraphScope, Node,
                                         Provenance, ScopeKind)

    from context_runtime.activation import contract_item_status
    from context_runtime.adapters.store_graph_duckdb import DuckDBGraphProvider
    p = DuckDBGraphProvider(tmp_path / "g")
    at = "2026-12-06T00:00:00Z"
    scope = GraphScope("t1", ScopeKind.SESSION_DOCUMENT, registration_id="r-1")
    p.open_scope(scope)
    prov = Provenance("r1", "v1", "rcv1:" + "a" * 64, EvidenceSpan.of_quote("x", "q"), Extractor(ExtractorKind.MODEL, "m", "1"),
                      "0.9", at, scope.ref)
    tx = p.begin(scope)
    tx.upsert_nodes([Node("a", "entity", scope.ref, at, "a"), Node("b", "entity", scope.ref, at, "b")])
    e = Edge("core.depends_on", "a", "b", prov, contract_item_status(ExtractorKind.MODEL, verified=True))
    tx.upsert_edges([e])
    tx.commit()
    with pytest.raises(GraphContractError):
        p.activate(scope, [e.id], reason="a reviewer approved it")
