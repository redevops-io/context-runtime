"""Approximation is explicit. When graph.closure cannot be used and the request does not need an exact answer, a different retrieval is
substituted ONLY if the request says it accepts an approximation (``Constraints.allow_approximation``, default False); the substitute is
named in the plan, and the trace says it is an approximation. Otherwise the result is a typed ``Limitation``. A request that requires
exactness is never approximated. Nothing is ever silently substituted for cypher / gremlin / graph.closure.
"""
from __future__ import annotations

import pytest
from graph_fakes import Q, FakeGraph, retrieval_method, runtime

from context_runtime.adapters.store_hipporag import SimGraphRetriever
from context_runtime.adapters.store_inmemory import InMemoryStore
from context_runtime.adapters.store_router import HopRouterRetriever, UnboundRepresentationError
from context_runtime.plancache.cache import build_key
from context_runtime.planner.graph_strategy import GRAPH_CLOSURE
from context_runtime.types import Constraints


def spans(res, name):
    return [s for s in res.trace.spans if s.name == name]


def failing():
    g = FakeGraph()
    g.fail = RuntimeError("store is locked")
    return g


def test_without_the_flag_an_unusable_graph_is_a_typed_limitation_and_nothing_else_is_retrieved():
    res = runtime(failing()).run(Q)
    assert res.limitation is not None and res.limitation.kind == "no_eligible_plan"
    assert "approximation_not_permitted" in res.limitation.detail and "allow_approximation" in res.limitation.reason
    assert not res.answer and not res.citations, "no document retrieval was substituted"
    assert spans(res, "approximation") == []
    assert spans(res, "graph")[0].attrs["reason"] == "provider_error"


def test_with_the_flag_the_substitute_is_planned_named_and_traced_as_an_approximation():
    rt = runtime(failing())
    c = Constraints(allow_approximation=True)
    plan = rt.plan(Q, constraints=c)
    assert retrieval_method(plan) == GRAPH_CLOSURE
    planned = plan.extra["approximation_plan"]
    assert planned["substitutes"] == GRAPH_CLOSURE and planned["alternative_method"] != GRAPH_CLOSURE and planned["exact"] is False
    res = rt.run(Q, constraints=c)
    assert res.limitation is None and res.answer and retrieval_method(res.plan) == planned["alternative_method"]
    a = spans(res, "approximation")[0].attrs
    assert a["substitutes"] == GRAPH_CLOSURE and a["with"] == planned["alternative_method"] and a["planned_in_advance"] is True
    assert a["exact"] is False and a["complete"] is False and a["semantic_verification"] == "not_claimed"
    assert a["statement"].startswith("APPROXIMATE:") and f"{a['with']} retrieval substituted for graph.closure" in a["statement"]
    assert res.trace.extra["graph"]["approximation"]["with"] == a["with"] and res.trace.extra["graph"]["used"] is None
    assert res.plan.extra["approximation"]["substitutes"] == GRAPH_CLOSURE


def test_a_request_that_requires_exactness_is_never_approximated():
    g = FakeGraph()
    g.complete = False
    res = runtime(g).run(Q, constraints=Constraints(require_exact=True, require_complete=True, allow_approximation=True))
    assert res.limitation.kind == "incomplete_evidence" and not res.answer and spans(res, "approximation") == []
    assert "approximation" not in res.plan.extra if res.plan else True
    plan = runtime(FakeGraph()).plan(Q, constraints=Constraints(require_exact=True, allow_approximation=True))
    assert "approximation_plan" not in plan.extra


def test_a_working_graph_is_used_and_nothing_is_called_an_approximation():
    res = runtime(FakeGraph()).run(Q, constraints=Constraints(allow_approximation=True))
    assert retrieval_method(res.plan) == GRAPH_CLOSURE and spans(res, "approximation") == []
    assert res.trace.extra["graph"]["approximation"] is None


def test_the_flag_is_part_of_the_plan_cache_key_only_when_set():
    rt = runtime(FakeGraph())
    g0 = rt._coerce_goal(Q, None, Constraints())
    g1 = rt._coerce_goal(Q, None, Constraints(allow_approximation=True))
    _, _, i0 = rt._make_plan(g0)
    _, _, i1 = rt._make_plan(g1)
    assert build_key(i0, g0).constraint_envelope != build_key(i1, g1).constraint_envelope
    assert build_key(i0, g0) == build_key(i0, rt._coerce_goal(Q, None, Constraints(allow_approximation=False)))


@pytest.mark.parametrize("method", ["cypher", "gremlin", "graph.closure"])
def test_the_router_never_substitutes_for_a_graph_method_whatever_the_request_allows(method):
    r = HopRouterRetriever(single_hop=InMemoryStore([{"chunk_id": "d", "filename": "d", "text": "svc-a", "created_at": None}]),
                           graph=SimGraphRetriever([]))
    with pytest.raises(UnboundRepresentationError):
        r.search("svc-a", 5, method)                # the flag lives in the planner; the router has no approximation path
