"""The graph closure strategy inside the EXISTING planner (no new planner, never a mandatory stage).

A fake graph binding stands in for a provider, so these run without the optional graph contracts. What is proved:

* chosen when it is cheaper and exact; not chosen when no provider is bound (or the tenant has no graph);
* ``exact`` and ``complete`` are separate: exact-only requests accept an incompletely extracted graph, exact+complete requests
  refuse it at execution, with the reason in the trace and a typed limitation (or the next-cheapest feasible plan);
* a provider failure demotes the candidate with a traced reason - no silent fallback;
* the trace names the provider, the snapshot, the named query and a parameters DIGEST, and says ``semantic_verification: not_claimed``.
"""
from __future__ import annotations

import json

import pytest
from graph_fakes import DOCS, Q, FakeGraph, receipt, retrieval_method, runtime

from context_runtime.adapters.store_hipporag import SimGraphRetriever
from context_runtime.adapters.store_inmemory import InMemoryStore
from context_runtime.adapters.store_router import HopRouterRetriever
from context_runtime.planner.candidates_registry import RegistryCandidateGenerator
from context_runtime.planner.graph_strategy import GRAPH_CLOSURE, register_graph_closure
from context_runtime.registry import CapabilityRegistry
from context_runtime.runtime.runtime import ContextRuntime
from context_runtime.types import Constraints, Hit, PluginInfo


def graph_span(result):
    return [s for s in result.trace.spans if s.name == "graph"]


# ───────────────────────────── when the strategy is a candidate at all ─────────────────────────────

def test_with_no_provider_bound_the_candidate_set_is_what_it_was():
    plain = ContextRuntime.default(DOCS, candidates=RegistryCandidateGenerator(CapabilityRegistry.from_rules()))
    reg = CapabilityRegistry.from_rules()
    assert register_graph_closure(reg, None) is None and reg.get(GRAPH_CLOSURE) is None
    a = plain.explain(Q)
    b = ContextRuntime.default(DOCS, candidates=RegistryCandidateGenerator(reg)).explain(Q)
    assert [c.steps[0].params["method"] for c, _ in a.candidates] == [c.steps[0].params["method"] for c, _ in b.candidates]
    assert GRAPH_CLOSURE not in {c.steps[0].params["method"] for c, _ in a.candidates}


def test_a_registered_capability_is_not_enumerated_for_a_tenant_without_a_graph():
    g = FakeGraph(tenants=("acme",))
    rt = runtime(g)
    with_graph = {c.steps[0].params["method"] for c, _ in rt.explain(Q, constraints=Constraints(tenant="acme")).candidates}
    without = {c.steps[0].params["method"] for c, _ in rt.explain(Q, constraints=Constraints(tenant="globex")).candidates}
    assert GRAPH_CLOSURE in with_graph and GRAPH_CLOSURE not in without


def test_the_rule_generator_never_enumerates_it():
    """It is a registered capability, not a rule default: the rule-based generator does not offer it even if a graph is bound."""
    g = FakeGraph()
    router = HopRouterRetriever(single_hop=InMemoryStore(list(DOCS)), graph=SimGraphRetriever(list(DOCS)), graph_closure=g)
    from context_runtime.adapters.model_stub import StubModel
    rt = ContextRuntime(models={t: StubModel(tier=t) for t in ("local", "cheap", "premium")}, retriever=router)
    assert GRAPH_CLOSURE not in {c.steps[0].params["method"] for c, _ in rt.explain(Q).candidates}


def test_the_capability_declares_nothing_about_cypher_or_gremlin():
    reg = CapabilityRegistry.from_rules()
    cap = register_graph_closure(reg, FakeGraph())
    assert cap.key == "graph.closure" and cap.kind == "retrieval" and cap.local
    assert set(cap.meta["declares"]) == {"graph.closure", "coverage", "exact"}
    assert not {"cypher", "gremlin"} & set(cap.meta["declares"])
    assert cap.meta["semantic_verification"] == "not_claimed"


# ───────────────────────────── chosen when cheaper and exact ─────────────────────────────

def test_chosen_for_a_graph_shaped_question_on_cost_and_quality_alone():
    rt = runtime(FakeGraph())
    ex = rt.explain(Q)
    assert retrieval_method(ex.chosen) == GRAPH_CLOSURE
    best_other = max(sc.total for c, sc in ex.candidates if c.steps[0].params["method"] != GRAPH_CLOSURE)
    assert ex.chosen.score.total > best_other
    assert ex.chosen.extra["graph"] == {"provider": "fake-sql", "snapshot_id": "snap-1", "query": "dependents_of", "edges": 2,
                                        "semantic_verification": "not_claimed"}


def test_not_chosen_for_a_question_that_is_not_about_connections():
    rt = runtime(FakeGraph())
    assert retrieval_method(rt.explain("how do I rotate the signing key").chosen) != GRAPH_CLOSURE


def test_it_is_the_only_candidate_when_exactness_is_required_and_it_declares_exact():
    rt = runtime(FakeGraph())
    for c in (Constraints(require_exact=True), Constraints(require_exact=True, require_complete=True)):
        ex = rt.explain(Q, constraints=c)
        assert {cand.steps[0].params["method"] for cand, _ in ex.candidates} == {GRAPH_CLOSURE}


def test_a_graph_that_does_not_declare_exact_cannot_satisfy_require_exact():
    from context_runtime.plugins.base import NoEligiblePlan
    rt = runtime(FakeGraph(declare_exact=False))
    with pytest.raises(NoEligiblePlan):
        rt.plan(Q, constraints=Constraints(require_exact=True))
    run = rt.run(Q, constraints=Constraints(require_exact=True))
    assert run.limitation.kind == "no_eligible_plan" and run.plan is None


def test_the_step_carries_what_the_cost_model_keys_on():
    step = runtime(FakeGraph()).explain(Q).chosen.chosen.steps[0].params
    assert (step["method"], step["provider"], step["query"], step["edges"]) == (GRAPH_CLOSURE, "fake-sql", "dependents_of", 2)


# ───────────────────────────── exact and complete are two different things ─────────────────────────────

def test_an_exact_but_incompletely_extracted_graph_satisfies_require_exact_and_says_it_is_incomplete():
    g = FakeGraph()
    g.complete = False
    res = runtime(g).run(Q, constraints=Constraints(require_exact=True))
    assert res.limitation is None and res.plan is not None and retrieval_method(res.plan) == GRAPH_CLOSURE
    used = graph_span(res)[-1].attrs
    assert used["outcome"] == "used" and used["exact"] is True and used["complete"] is False


def test_require_complete_refuses_an_incompletely_extracted_graph_and_the_trace_says_why():
    g = FakeGraph()
    g.complete = False
    res = runtime(g).run(Q, constraints=Constraints(require_exact=True, require_complete=True))
    assert res.limitation.kind == "incomplete_evidence" and not res.answer
    assert "incomplete" in res.limitation.reason and "graph.closure" in res.limitation.detail
    demoted = graph_span(res)[0].attrs
    assert demoted["outcome"] == "demoted" and demoted["reason"] == "incomplete"
    assert demoted["exact"] is True and demoted["complete"] is False and demoted["gaps"]
    assert demoted["semantic_verification"] == "not_claimed" and demoted["provider"] == "fake-sql"
    assert res.trace.extra["graph"]["demotions"][0]["reason"] == "incomplete" and res.trace.extra["graph"]["used"] is None


def test_a_cut_traversal_is_not_exact_and_is_refused_for_require_exact():
    g = FakeGraph()
    g.exact = False
    res = runtime(g).run(Q, constraints=Constraints(require_exact=True))
    assert res.limitation.kind == "incomplete_evidence" and graph_span(res)[0].attrs["reason"] == "not_exact"


def test_complete_evidence_is_served_and_the_flags_are_reported_separately():
    res = runtime(FakeGraph()).run(Q, constraints=Constraints(require_exact=True, require_complete=True))
    assert res.limitation is None and res.answer
    used = graph_span(res)[-1].attrs
    assert (used["exact"], used["complete"], used["outcome"]) == (True, True, "used")


class ExactSql:
    """A bound analytical provider that declares ``exact`` (so a fallback plan exists under require_exact)."""
    natural_query_methods = frozenset({"sql"})

    def search(self, query, k, method):
        return [Hit(chunk_id="sql:1", filename="warehouse", text="dependents: svc-b, svc-c", score=1.0, meta={"method": method})]

    def info(self):
        return PluginInfo(name="exact_sql", kind="retriever", capabilities=frozenset({"sql", "exact"}))


def test_refusal_falls_back_to_the_next_cheapest_feasible_plan_with_the_reason_in_the_trace():
    g = FakeGraph()
    g.complete = False
    res = runtime(g, extra_retrievers={"analytical": ExactSql()}).run(
        Q, constraints=Constraints(require_exact=True, require_complete=True))
    # the graph candidate is eligible at planning time (it declares exact + coverage), refused when its RESULT is not complete;
    # planning then runs again without it and finds the one other provider that declares exact
    assert res.limitation is None and res.answer and retrieval_method(res.plan) == "sql"
    d = graph_span(res)[0].attrs
    assert d["outcome"] == "demoted" and d["reason"] == "incomplete" and d["complete"] is False and d["exact"] is True
    assert res.trace.extra["graph"]["used"] is None and res.trace.extra["graph"]["demotions"][0]["reason"] == "incomplete"


# ───────────────────────────── a provider failure demotes, loudly ─────────────────────────────

def test_a_provider_failure_demotes_the_candidate_and_the_next_plan_runs_with_the_reason_traced():
    g = FakeGraph()
    g.fail = RuntimeError("disk I/O error")
    res = runtime(g).run(Q, constraints=Constraints(allow_approximation=True))
    assert res.plan is not None and retrieval_method(res.plan) != GRAPH_CLOSURE, "it must not stay on the plan that failed"
    assert res.answer
    d = graph_span(res)[0].attrs
    assert d["outcome"] == "demoted" and d["reason"] == "provider_error" and "disk I/O error" in d["error"]
    assert d["provider"] == "fake-sql" and d["semantic_verification"] == "not_claimed"
    assert res.trace.extra["graph"]["demotions"] and res.trace.extra["graph"]["used"] is None


def test_a_provider_failure_with_no_other_feasible_plan_is_a_typed_limitation_not_a_guess():
    g = FakeGraph()
    g.fail = RuntimeError("store is locked")
    res = runtime(g).run(Q, constraints=Constraints(require_exact=True))
    assert res.limitation.kind == "no_eligible_plan" and not res.answer and "store is locked" in res.limitation.reason
    assert graph_span(res)[0].attrs["reason"] == "provider_error"


def test_no_seed_in_the_question_demotes_the_graph_plan_instead_of_answering_from_nothing():
    class NoSeed(FakeGraph):
        def search_with_receipt(self, query, k, method="graph.closure", *, tenant=None):
            return [], receipt(exact=False, complete=False, seeds=0, hits=0, reasons=("no_seed",), gaps=("no node named",))
    res = runtime(NoSeed()).run(Q, constraints=Constraints(allow_approximation=True))
    assert retrieval_method(res.plan) != GRAPH_CLOSURE and graph_span(res)[0].attrs["reason"] == "no_seed"


# ───────────────────────────── what the trace records ─────────────────────────────

def test_the_trace_names_provider_snapshot_query_and_a_parameters_digest_not_the_parameters():
    g = FakeGraph()
    res = runtime(g).run(Q)
    used = graph_span(res)[-1].attrs
    assert used["provider"] == "fake-sql" and used["snapshot_id"] == "snap-1" and used["query"] == "dependents_of"
    assert used["parameters_digest"].startswith("sha256:") and used["semantic_verification"] == "not_claimed"
    assert used["plan_snapshot_id"] == "snap-1" and used["edges_in_graph"] == 2
    blob = json.dumps(res.trace.extra, default=str) + json.dumps([s.attrs for s in res.trace.spans], default=str)
    assert "svc-a" not in blob, "the trace must carry a digest of the parameters, never the parameters (the question's seeds)"
    assert res.trace.extra["graph"]["semantic_verification"] == "not_claimed"


def test_a_request_that_does_not_use_the_graph_has_no_graph_span():
    res = runtime(FakeGraph()).run("how do I rotate the signing key")
    assert retrieval_method(res.plan) != GRAPH_CLOSURE and graph_span(res) == [] and "graph" not in res.trace.extra


def test_the_router_hands_the_graph_strategy_the_users_own_words():
    g = FakeGraph()
    runtime(g).run(Q)
    assert g.calls and g.calls[0][0] == Q, "seeds are identifiers in the question; a sorted token set cannot carry them"
