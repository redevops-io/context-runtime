"""Adaptive execution without learning (CR_FROZEN_POLICY=default): the cost optimizer selects per request, DIVER is one
of its candidates, the evidence scope is applied on every hop, and the trace describes what ran.

The DIVER tests need redevops-rag and DuckDB and skip without them. They use no network and no model: a bag-of-words
embedder stands in for bge, and a scripted reasoner stands in for the upstream. It records every prompt it is sent, so a
test can prove that text outside the tenant's scope never reaches the rerank prompt."""
from __future__ import annotations

import hashlib
import json
import logging
import math
import re

import pytest

import context_runtime.control_plane.app as cp
from context_runtime.adapters.store_inmemory import InMemoryStore
from context_runtime.adapters.store_router import HopRouterRetriever
from context_runtime.costmodel.estimators import HeuristicEstimator
from context_runtime.integrations.adaptive_retrieval import (AdaptivePriors, AdaptiveSelector, evidence_sufficiency,
                                                             query_features)
from context_runtime.integrations.evidence_scope import DocumentPolicy, EvidenceScope, load_document_policies
from context_runtime.integrations.librechat import DEFAULT_STRATEGIES, TEMPORAL_STRATEGY, LibreChatTenant
from context_runtime.planner.intent import RuleIntentAnalyzer
from context_runtime.types import Candidate, Goal, Hit, StepSpec

DOCS = {
    "falcon.txt": "Project Falcon is a satellite imaging programme. Its principal investigator is Dr. Mara Quill.",
    "quill.txt": "Mara Quill works from the Aurora research station in Tromso, beside the fjord.",
    "heron.txt": "Project Heron is a river survey. Its principal investigator is Dr. Ivo Brandt.",
    "brandt.txt": "Ivo Brandt keeps a field office in Ghent near the old harbour.",
    "budget.txt": "The programme budget for satellite imaging grew by twelve percent this year.",
}
# another tenant's corpus: it shares words with the question, so a mis-bound store would surface it
OTHER = {
    "secret_falcon.txt": "CONFIDENTIAL other tenant: Project Falcon principal investigator city is Reykjavik.",
    "secret_quill.txt": "CONFIDENTIAL other tenant: Mara Quill research station moved to Oslo.",
}
QUESTION = "Which city hosts the base of the Project Falcon principal investigator?"
SUBQUERIES = ["Project Falcon principal investigator", "Mara Quill research station"]
SUFFICIENT = "programme budget satellite imaging grew twelve percent"
PRIORS = AdaptivePriors(diver_gain=0.5, diver_latency_s=3.0, diver_call_cost_usd=0.002, complexity_floor=0.5)


# ──────────────────────────── stand-ins ────────────────────────────

class _BagOfWords:
    """A deterministic stand-in for bge: hashed word counts, unit length. Words of four letters or more only."""
    dim = 4096
    sim_floor = 0.3
    backend = "test"

    def encode(self, texts):
        return [self._vector(t) for t in texts]

    def _vector(self, text):
        v = [0.0] * self.dim
        for w in re.findall(r"[a-z]+", text.lower()):
            if len(w) >= 4:
                v[int(hashlib.sha256(w.encode()).hexdigest(), 16) % self.dim] += 1.0
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]


class _Reasoner:
    """The reasoning upstream: decomposes into SUBQUERIES, ranks the Tromso note first. Records every prompt."""

    def __init__(self, expand: str | None = None):
        self.calls, self.prompts = [], []
        self.expand = "\n".join(SUBQUERIES) if expand is None else expand

    def __call__(self, system: str, user: str) -> str:
        self.prompts.append(system + "\n" + user)
        if system.startswith("Decompose"):
            self.calls.append("expand")
            return self.expand
        self.calls.append("rerank")
        numbered = dict(re.findall(r"\[(\d+)\] (.*)", user))
        first = [i for i, text in numbered.items() if "Mara Quill works" in text]
        return ", ".join(first + [i for i in numbered if i not in first])


def _write(dirpath, docs):
    dirpath.mkdir(parents=True, exist_ok=True)
    for name, text in docs.items():
        (dirpath / name).write_text(text, encoding="utf-8")
    return dirpath


@pytest.fixture
def diver_factory(monkeypatch):
    pytest.importorskip("duckdb")
    pytest.importorskip("redevops_rag.retrieve")
    import redevops_rag.embed

    monkeypatch.setattr(redevops_rag.embed, "make_embedder", lambda *a, **kw: _BagOfWords())
    monkeypatch.setenv("CR_DIVER", "1")
    monkeypatch.delenv("CR_DIVER_DB_DIR", raising=False)

    def make(reasoner):
        monkeypatch.setattr(cp, "_make_reason_llm", lambda: reasoner)
        return cp._maybe_diver_temporal("t")
    return make


def _tenant(tmp_path, diver, *, policy="auto", scope=None, docs=DOCS, extra_into_diver=None, **kw):
    corpus = _write(tmp_path / "corpus", docs)
    if extra_into_diver is not None:            # a mis-bound DIVER store that also holds another tenant's corpus
        diver.index(str(tmp_path))              # (indexed first: a populated store is reused, not re-embedded)
    router = HopRouterRetriever(single_hop=InMemoryStore([]), graph=None, temporal=diver)
    tenant = LibreChatTenant(retriever=router, strategies=DEFAULT_STRATEGIES + (TEMPORAL_STRATEGY,),
                             adaptive=AdaptiveSelector(diver_policy=policy, priors=PRIORS), tenant_id="t",
                             scope=scope, **kw)
    tenant.ingest(str(corpus))
    return tenant


# ──────────────────────────── the cost model and the selector ────────────────────────────

def _cand(**rp):
    return Candidate(steps=(StepSpec("retrieve", {"method": "hybrid", **rp}), StepSpec("route", {"tier": "cheap"})),
                     model_tier="cheap")


def test_the_estimator_is_unchanged_without_the_new_params_and_prices_them_when_given():
    est, goal = HeuristicEstimator(), Goal(text="what is the revenue")
    base = est.estimate(_cand(), goal)
    priced = est.estimate(_cand(upstream_calls=2, call_cost_usd=0.01, extra_latency_s=3.0), goal)
    assert priced.cost_usd == pytest.approx(base.cost_usd + 0.02)
    assert priced.latency_seconds == pytest.approx(base.latency_seconds + 3.0)
    assert priced.total < base.total
    assert est.estimate(_cand(expected_recall=0.99), goal).expected_accuracy > \
        est.estimate(_cand(expected_recall=0.2), goal).expected_accuracy


def test_features_and_sufficiency_are_deterministic_and_bounded():
    intent = RuleIntentAnalyzer().analyze(Goal(text="How did revenue change from 2021 to 2022 and why?"))
    f = query_features("How did revenue change from 2021 to 2022 and why?", intent)
    assert 0.0 < f["complexity"] <= 1.0 and "several periods" in f["complexity_signals"]
    intent = RuleIntentAnalyzer().analyze(Goal(text="revenue 2022"))
    assert evidence_sufficiency("revenue 2022", intent, [])["sufficiency"] == 0.0
    hit = Hit(chunk_id="a::0", filename="a.txt", text="Revenue in 2022 was 10 billion.")
    full = evidence_sufficiency("revenue 2022", intent, [hit])
    assert full["sufficiency"] == 1.0
    assert evidence_sufficiency("revenue 2022", intent, [hit]) == full


def test_the_selector_escalates_only_when_the_expected_improvement_pays():
    sel = AdaptiveSelector(priors=PRIORS)
    first = sel.first_pass(QUESTION, DEFAULT_STRATEGIES)
    weak = [Hit(chunk_id="falcon.txt::0", filename="falcon.txt", text=DOCS["falcon.txt"])]
    strong = [Hit(chunk_id="x::0", filename="x.txt", text="the city hosts the base of Project Falcon principal "
                                                              "investigator")]
    assert sel.escalate(QUESTION, first, weak, "hybrid:k5:norr", diver_available=True).use_diver
    assert not sel.escalate(QUESTION, first, strong, "hybrid:k5:norr", diver_available=True).use_diver
    assert not sel.with_policy("off").escalate(QUESTION, first, weak, "h", diver_available=True).use_diver
    assert not sel.escalate(QUESTION, first, weak, "h", diver_available=False, diver_unavailable_reason="x").use_diver
    assert sel.params_digest() == AdaptiveSelector(priors=PRIORS).params_digest()
    assert sel.params_digest() != AdaptiveSelector(priors=AdaptivePriors(diver_gain=0.4)).params_digest()


def test_a_request_without_complexity_signals_is_answered_from_one_pass_under_the_default_priors():
    sel = AdaptiveSelector()
    q = "What was the revenue of the company?"
    first = sel.first_pass(q, DEFAULT_STRATEGIES)
    assert query_features(q, first.intent)["complexity"] == 0.0
    assert not sel.escalate(q, first, [], "hybrid:k5:norr", diver_available=True).use_diver     # even with no evidence


def test_vector_is_not_offered_on_its_own_when_hybrid_carries_its_ranking(monkeypatch):
    q = "What does the concept of liquidity mean?"                                 # a conceptual question
    assert AdaptiveSelector(priors=AdaptivePriors(first_pass_dominated=())).first_pass(q, DEFAULT_STRATEGIES).method \
        == "vector"
    first = AdaptiveSelector().first_pass(q, DEFAULT_STRATEGIES)
    assert first.method == "hybrid"
    row = next(r for r in first.candidates if r["method"] == "vector")
    assert not row["chosen"] and "dominated" in row["reason"]
    only_vector = tuple(s for s in DEFAULT_STRATEGIES if s.method == "vector")    # no hybrid: vector stays eligible
    assert AdaptiveSelector().first_pass(q, only_vector).method == "vector"
    monkeypatch.setenv("CR_ADAPTIVE_FIRST_PASS_DOMINATED", "none")
    assert AdaptivePriors.from_env().first_pass_dominated == ()
    monkeypatch.setenv("CR_ADAPTIVE_FIRST_PASS_DOMINATED", "vector, bm25")
    assert AdaptivePriors.from_env().first_pass_dominated == ("vector", "bm25")
    monkeypatch.delenv("CR_ADAPTIVE_FIRST_PASS_DOMINATED")
    assert AdaptivePriors.from_env().first_pass_dominated == ("vector",)


# ──────────────────────────── the evidence scope ────────────────────────────

def test_the_scope_admits_only_the_tenants_documents(tmp_path):
    own = _write(tmp_path / "own", {"a.txt": "x", "b.txt": "y"})
    scope = EvidenceScope(tenant="t")
    scope.add_corpus(str(own))
    assert scope.admits_row({"document_id": str(own / "a.txt")})
    assert not scope.admits_row({"document_id": str(tmp_path / "other" / "a.txt")})      # same name, other root
    assert scope.admits_hit(Hit(chunk_id="a.txt::0", filename="a.txt", text=""))
    assert not scope.admits_hit(Hit(chunk_id="z.txt::0", filename="z.txt", text=""))
    assert scope.admits_hit(Hit(chunk_id="community::1", filename="community-1 (n=2)", text="",
                                meta={"members": ["a.txt::0", "b.txt::0"]}))
    assert not scope.admits_hit(Hit(chunk_id="community::2", filename="community-2 (n=2)", text="",
                                    meta={"members": ["a.txt::0", "z.txt::0"]}))
    assert not scope.admits_hit(Hit(chunk_id="", filename="", text=""))                   # unknown provenance
    denied = EvidenceScope(tenant="t", policy=DocumentPolicy(deny=("*b.txt",)))
    denied.add_corpus(str(own))
    assert denied.admits_row({"document_id": str(own / "a.txt")})
    assert not denied.admits_row({"document_id": str(own / "b.txt")})
    assert not denied.admits_hit(Hit(chunk_id="community::1", filename="c", text="",
                                     meta={"members": ["a.txt::0", "b.txt::0"]}))


def test_a_document_policy_file_that_cannot_be_read_stops_start_up(tmp_path):
    bad = tmp_path / "p.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(RuntimeError, match="CR_DOCUMENT_POLICY_FILE"):
        load_document_policies(str(bad))
    good = tmp_path / "q.json"
    good.write_text(json.dumps({"t": {"deny": ["*secret*"]}}), encoding="utf-8")
    assert load_document_policies(str(good))["t"].deny == ("*secret*",)
    assert load_document_policies("") == {}


# ──────────────────────────── DIVER, per hop ────────────────────────────

def test_traced_diver_matches_diver_search_and_records_every_hop(tmp_path, diver_factory):
    reasoner = _Reasoner()
    diver = diver_factory(reasoner)
    diver.index(str(_write(tmp_path / "c", DOCS)))
    legacy = diver.search(QUESTION, 2)
    reasoner.calls.clear()
    hits, trace = diver.search_traced(QUESTION, 2)
    assert [h.chunk_id for h in hits] == [h.chunk_id for h in legacy]            # the same pipeline, the same answer
    assert reasoner.calls == ["expand", "rerank"]
    kinds = [h["kind"] for h in trace["hops"]]
    assert kinds == ["expand", "retrieve", "retrieve", "retrieve", "union", "rerank"]
    rounds = [h for h in trace["hops"] if h["kind"] == "retrieve"]
    assert [r["query_kind"] for r in rounds] == ["question", "subquery", "subquery"]
    note = str(tmp_path / "c" / "quill.txt")
    assert not any(e.startswith(note) for e in rounds[0]["evidence"])           # the question alone misses the note
    assert any(e.startswith(note) for e in rounds[2]["evidence"])               # the second hop reaches it
    assert trace["upstream_calls"] == 2 and trace["rounds"] == 3 and trace["evidence"] == [h.chunk_id for h in hits]


def test_no_cross_tenant_evidence_enters_through_any_diver_hop_or_the_rerank(tmp_path, diver_factory):
    """The DIVER store is mis-bound: it also holds another tenant's corpus. The scope drops those rows on every round,
    before the union, so their text is never in the rerank prompt sent upstream, nor in any hop, the answer or the trace."""
    reasoner = _Reasoner()
    diver = diver_factory(reasoner)
    _write(tmp_path / "other", OTHER)
    tenant = _tenant(tmp_path, diver, extra_into_diver=True)
    ctx = tenant.retrieve(QUESTION)
    tr = ctx.trace
    assert tr["execution"]["engine"] == "diver", tr["selection"]
    other = str(tmp_path / "other")
    every_id = [e for h in tr["execution"]["hops"] for k in ("evidence", "input") for e in h.get(k, [])]
    assert every_id and not any(e.startswith(other) for e in every_id)
    assert not any(h.chunk_id.startswith(other) for h in ctx.hits)
    assert tr["permissions"]["dropped_by_scope"] > 0                            # the store did return them; dropped
    assert all("CONFIDENTIAL" not in p for p in reasoner.prompts)               # never sent upstream
    assert "CONFIDENTIAL" not in ctx.context


def test_a_denied_document_never_appears_in_any_hop_expansion_or_rerank(tmp_path, diver_factory):
    reasoner = _Reasoner()
    scope = EvidenceScope(tenant="t", policy=DocumentPolicy(deny=("*quill.txt",)))
    tenant = _tenant(tmp_path, diver_factory(reasoner), scope=scope)
    ctx = tenant.retrieve(QUESTION)
    hops = ctx.trace["execution"]["hops"]
    assert not any("quill.txt" in e for h in hops for k in ("evidence", "input") for e in h.get(k, []))
    assert not any("Aurora research station" in p for p in reasoner.prompts)
    assert not any(h.filename == "quill.txt" or "quill.txt" in h.chunk_id for h in ctx.hits)
    r = tenant.compare(QUESTION, strategies=["diver", "hybrid", "bm25"])
    assert not any("quill.txt" in row["chunk_id"] for rows in r["methods"].values() for row in rows)


# ──────────────────────────── the tenant: selection, fallback, traces ────────────────────────────

def test_diver_is_selected_when_the_first_pass_is_insufficient_and_feeds_the_answer(tmp_path, diver_factory):
    tenant = _tenant(tmp_path, diver_factory(_Reasoner()))
    ctx = tenant.retrieve(QUESTION)
    sel = ctx.trace["selection"]
    assert ctx.strategy == TEMPORAL_STRATEGY and sel["engine"] == "diver" and sel["learned_state_read"] is False
    assert "Tromso" in ctx.context                                             # the two-hop evidence is in the answer's context
    assert [c["stage"] for c in sel["candidates"] if c.get("key")][-2:] == ["escalation", "escalation"]
    # the union (5 documents) is not larger than k=8, so the listwise rerank is skipped: one upstream call
    assert ctx.trace["costs"]["upstream_calls"] == 1 == ctx.trace["execution"]["diver"]["upstream_calls"]
    assert ctx.trace["execution"]["hops"][0]["kind"] == "first_pass"
    assert ctx.trace["execution"]["hops"][-1]["kind"] == "rerank" and ctx.trace["execution"]["hops"][-1]["skipped"]


def test_a_sufficient_first_pass_is_served_without_diver(tmp_path, diver_factory):
    reasoner = _Reasoner()
    tenant = _tenant(tmp_path, diver_factory(reasoner))
    ctx = tenant.retrieve(SUFFICIENT)
    assert ctx.trace["selection"]["engine"] == "single_pass" and ctx.strategy.method != "temporal"
    assert reasoner.calls == [] and ctx.trace["costs"]["upstream_calls"] == 0


def test_policy_off_never_runs_diver_and_policy_always_runs_it_without_a_first_pass(tmp_path, diver_factory):
    reasoner = _Reasoner()
    off = _tenant(tmp_path / "off", diver_factory(reasoner), policy="off")
    assert off.retrieve(QUESTION).trace["selection"]["engine"] == "single_pass" and reasoner.calls == []
    always = _tenant(tmp_path / "always", diver_factory(_Reasoner()), policy="always")
    tr = always.retrieve(SUFFICIENT).trace
    assert tr["selection"]["engine"] == "diver"
    assert tr["execution"]["hops"][0]["kind"] == "expand"                       # no first pass


def test_diver_selected_but_failing_falls_back_loudly_never_silently(tmp_path, diver_factory, caplog):
    reasoner = _Reasoner(expand="")                                            # the upstream replied empty
    tenant = _tenant(tmp_path, diver_factory(reasoner))
    with caplog.at_level(logging.WARNING, logger="context_runtime.diver"):
        ctx = tenant.retrieve(QUESTION)
    sel = ctx.trace["selection"]
    assert sel["fallback"]["from"] == "diver" and sel["fallback"]["to"] == "hybrid:k5:norr"
    assert "expansion returned no sub-queries" in sel["fallback"]["reason"]
    assert ctx.strategy.key == "hybrid:k5:norr" and sel["engine"] == "single_pass"
    assert "DIVER was selected and could not run" in caplog.text


def test_the_optimizer_failing_serves_the_declared_default(tmp_path, diver_factory):
    tenant = _tenant(tmp_path, diver_factory(_Reasoner()), policy="off")

    def broken(*a, **kw):
        raise RuntimeError("boom")
    tenant.adaptive.first_pass = broken
    ctx = tenant.retrieve(QUESTION)
    assert ctx.strategy.key == "hybrid:k5:norr"
    assert ctx.trace["selection"]["fallback"]["from"] == "optimizer"


def test_adaptive_mode_reads_no_learned_state(tmp_path, diver_factory):
    tenant = _tenant(tmp_path, diver_factory(_Reasoner()))

    def forbidden(*a, **kw):
        raise AssertionError("learned state was read")
    for name in ("select", "value", "policy"):
        setattr(tenant.bandit, name, forbidden)
    tenant.runtime.plan = forbidden                                            # the shared runtime's planner is not used
    ctx = tenant.retrieve(QUESTION)
    assert ctx.trace["selection"]["learned_state_read"] is False
    tenant.compare(QUESTION)
    tenant.explain(QUESTION)
    assert tenant.policy() == {} and tenant.suggest(QUESTION).startswith("(adaptive")


def test_explain_by_execution_id_describes_that_execution_and_compare_runs_diver_only_when_asked(tmp_path,
                                                                                                diver_factory):
    reasoner = _Reasoner()
    tenant = _tenant(tmp_path, diver_factory(reasoner))
    caller = {"id": "c1", "scope": "read-only"}
    ctx = tenant.retrieve(QUESTION, caller=caller)
    xid = ctx.trace["execution_id"]
    n = len(reasoner.calls)
    ex = tenant.explain(QUESTION, caller=caller, execution_id=xid)
    assert ex["trace_source"] == "chat_turn" and ex["trace"]["trace_id"] == ctx.trace["trace_id"]
    assert ex["execution_id"] == xid and len(reasoner.calls) == n                     # described, not re-run
    assert ex["decision"]["chosen"]["key"] == ctx.strategy.key and ex["decision"]["mode"] == "adaptive"
    assert all(c["bandit"] is None for c in ex["decision"]["candidates"])
    assert list(ex["retrieval"]) == ["temporal"]
    assert tenant.explain("", caller=caller, execution_id=xid)["trace"]["trace_id"] == ctx.trace["trace_id"]
    cmp_default = tenant.compare(QUESTION, caller=caller, execution_id=xid)
    assert "temporal" not in cmp_default["methods"] and len(reasoner.calls) == n   # no invisible DIVER run
    assert cmp_default["chosen"]["learned"] is None and cmp_default["trace"]["trace_id"] == ctx.trace["trace_id"]
    assert cmp_default["chosen"]["key"] == ctx.strategy.key and cmp_default["trace_source"] == "chat_turn"
    cmp_diver = tenant.compare(QUESTION, k=2, strategies=["diver", "hybrid", "nonsense"], caller=caller,
                               execution_id=xid)
    assert reasoner.calls[n:] == ["expand", "rerank"] and set(cmp_diver["methods"]) == {"temporal", "hybrid"}
    assert cmp_diver["alternatives"]["temporal"]["trace"]["hops"] and cmp_diver["ignored_strategies"] == ["nonsense"]
    # without an execution id explain executes explicitly and returns its own trace inline, never the chat turn's
    fresh = tenant.explain(QUESTION, caller=caller)
    assert fresh["trace_source"] == "query_board" and fresh["trace"]["trace_id"] != ctx.trace["trace_id"]
    assert fresh["execution_id"] not in ("", xid)


def test_an_execution_trace_is_only_returned_to_its_own_caller_tenant_and_request(tmp_path, diver_factory):
    """The demo's visitors share one read credential through the gate: the same question never yields another
    visitor's trace. Only the execution id, returned in the originating response, reaches it, and only with the same
    credential identity and scope, tenant and request, within the TTL. Every refusal is the same."""
    from context_runtime.integrations.librechat import ExecutionNotFound
    tenant = _tenant(tmp_path, diver_factory(_Reasoner()))
    caller = {"id": "c1", "scope": "read-only"}
    ctx = tenant.retrieve(QUESTION, caller=caller)
    xid = ctx.trace["execution_id"]
    assert tenant.lookup_execution(xid, QUESTION, caller).trace["trace_id"] == ctx.trace["trace_id"]
    # the same question from another visitor, or the same visitor asking again, is a new execution, never this one
    for other_caller in (caller, {"id": "c2", "scope": "read-only"}):
        again = tenant.explain(QUESTION, caller=other_caller)
        assert again["trace_source"] == "query_board" and again["trace"]["trace_id"] != ctx.trace["trace_id"]
    refusals = []
    for args in ((xid, QUESTION, {"id": "c2", "scope": "read-only"}),      # another credential
                 (xid, QUESTION, {"id": "c1", "scope": "may-learn"}),      # another scope
                 (xid, "another question", caller),                       # another request
                 (xid[:-1], QUESTION, caller),                            # a near miss
                 ("A" * 32, QUESTION, caller), ("", QUESTION, caller), ("x" * 65, QUESTION, caller)):
        with pytest.raises(ExecutionNotFound) as err:
            tenant.lookup_execution(*args)
        refusals.append(str(err.value))
    assert len(set(refusals)) == 1
    other = _tenant(tmp_path / "b", diver_factory(_Reasoner()), docs=OTHER)
    other.tenant_id = "tb"
    with pytest.raises(ExecutionNotFound):
        other.lookup_execution(xid, QUESTION, caller)                       # another tenant
    # expiry: at most 120 s, whatever is configured
    assert LibreChatTenant(retriever=InMemoryStore([]), trace_ttl_s=3600).trace_ttl_s == 120.0
    tenant._executions[xid][2].created -= tenant.trace_ttl_s + 1
    with pytest.raises(ExecutionNotFound):
        tenant.lookup_execution(xid, QUESTION, caller)
    assert xid not in tenant._executions                                    # expired entries are dropped
    # ids: 192 random bits, distinct, not derived from the request; the registry holds no question text
    ids = {tenant.retrieve(QUESTION, caller=caller).trace["execution_id"] for _ in range(50)}
    assert len(ids) == 50 and all(len(i) >= 32 and re.fullmatch(r"[A-Za-z0-9_-]+", i) for i in ids)
    assert QUESTION not in json.dumps([[b, d] for b, d, _ in tenant._executions.values()])
    assert len(tenant._executions) <= 512


def test_a_full_registry_evicts_oldest_first_with_the_same_refusal(monkeypatch):
    from context_runtime.integrations import librechat as lc
    monkeypatch.setattr(lc, "MAX_EXECUTIONS", 4)
    tenant = LibreChatTenant(retriever=InMemoryStore([]), fixed_strategy=DEFAULT_STRATEGIES[1], tenant_id="t")
    caller = {"id": "shared", "scope": "read-only"}
    ids = [tenant.execution(f"q{i}", caller=caller).execution_id for i in range(6)]
    assert list(tenant._executions) == ids[2:]                          # oldest first
    with pytest.raises(lc.ExecutionNotFound) as evicted:
        tenant.lookup_execution(ids[0], "q0", caller)
    with pytest.raises(lc.ExecutionNotFound) as unknown:
        tenant.lookup_execution("B" * 32, "q0", caller)
    assert str(evicted.value) == str(unknown.value)
    assert tenant.lookup_execution(ids[-1], "q5", caller).execution_id == ids[-1]


def test_the_trace_is_bounded_and_says_when_it_was_cut():
    from context_runtime.integrations.librechat import MAX_TRACE_BYTES, bound_trace
    served = [f"doc{i}.txt::c0" for i in range(8)]
    hops = [{"hop": i, "kind": "retrieve", "query": "q" * 5000, "evidence": [f"e{i}-{j}" * 4 for j in range(400)]}
            for i in range(40)]
    tr = {"contract": "cr.retrieval-trace/v1", "execution": {"evidence": served, "hops": hops}}
    out = bound_trace(tr)
    assert len(json.dumps(out).encode()) <= MAX_TRACE_BYTES and out["truncated"] is True
    assert out["execution"]["evidence"] == served
    small = bound_trace({"execution": {"evidence": served, "hops": [{"hop": 0, "query": "short"}]}})
    assert small["truncated"] is False and small["execution"]["hops"][0]["query"] == "short"


def test_fixed_and_learned_modes_keep_their_selection_and_report_it(tmp_path):
    tenant = LibreChatTenant(retriever=InMemoryStore([]), fixed_strategy=DEFAULT_STRATEGIES[1])
    tenant.ingest(str(_write(tmp_path / "c", DOCS)))
    ctx = tenant.retrieve(QUESTION)
    assert ctx.strategy == DEFAULT_STRATEGIES[1] and ctx.trace["mode"] == "fixed"
    assert ctx.trace["selection"]["learned_state_read"] is False
    learned = LibreChatTenant(retriever=InMemoryStore([]))
    assert learned.retrieve(QUESTION).trace["mode"] == "learned"
    with pytest.raises(ValueError):
        LibreChatTenant(fixed_strategy=DEFAULT_STRATEGIES[1], adaptive=AdaptiveSelector())


def test_a_tenant_never_gets_another_tenants_execution(tmp_path, diver_factory):
    """Same credential, same request, two tenants (models): each describes its own execution, never the other's."""
    from context_runtime.integrations.librechat import ExecutionNotFound
    caller = {"id": "shared-gate-key-digest", "scope": "read-only"}
    ta = _tenant(tmp_path / "a", diver_factory(_Reasoner()))
    tb = _tenant(tmp_path / "b", diver_factory(_Reasoner()), docs=OTHER)
    tb.tenant_id = "tb"
    a = ta.retrieve(QUESTION, caller=caller)
    b = tb.explain(QUESTION, caller=caller)
    assert b["trace_source"] == "query_board" and b["trace"]["trace_id"] != a.trace["trace_id"]
    assert b["trace"]["tenant"] == "tb" and not any("falcon.txt" == e.split("/")[-1].split("::")[0]
                                                    for e in b["trace"]["execution"]["evidence"])
    with pytest.raises(ExecutionNotFound):
        tb.explain(QUESTION, caller=caller, execution_id=a.trace["execution_id"])


def test_the_v1_fields_the_live_query_board_reads_are_still_present(tmp_path, diver_factory):
    """The deployed Query Board client (its retrieval-compare panel) reads: compare methods rows {chunk_id, filename,
    score, snippet, text}, chosen.{key, method, bucket}, served.citations; explain decision.candidates[].{key, chosen, reason, quality.quality,
    quality.cost, cost_units}. bandit is null in adaptive mode (documented as the one breaking change)."""
    for tenant in (_tenant(tmp_path / "ad", diver_factory(_Reasoner())),
                   LibreChatTenant(retriever=InMemoryStore([]), fixed_strategy=DEFAULT_STRATEGIES[1])):
        if tenant.selection_mode == "fixed":
            tenant.ingest(str(_write(tmp_path / "fx", DOCS)))
        cmp = tenant.compare(QUESTION)
        for m in ("bm25", "vector", "hybrid", "community", "graph"):
            assert m in cmp["methods"]
        for rows in cmp["methods"].values():
            for row in rows:
                assert {"chunk_id", "filename", "score", "snippet", "text"} <= set(row)
        assert {"key", "method", "bucket", "learned"} <= set(cmp["chosen"])
        assert isinstance(cmp["served"]["citations"], list)
        ex = tenant.explain(QUESTION)
        assert ex["decision"]["candidates"]
        for c in ex["decision"]["candidates"]:
            assert {"key", "chosen", "reason", "cost_units", "quality", "bandit"} <= set(c)
            if c["quality"] is not None:
                assert {"quality", "cost"} <= set(c["quality"])
        if tenant.selection_mode == "adaptive":
            assert all(c["bandit"] is None for c in ex["decision"]["candidates"])
            assert any(c["quality"] is not None for c in ex["decision"]["candidates"])


# ──────────────────────────── through the control plane: credentials ────────────────────────────

def test_read_only_tenant_key_through_the_chat_and_query_board_routes(tmp_path, diver_factory, monkeypatch):
    """A tenant key (read-only) runs the adaptive path with DIVER end to end: the trace says read-only, no learned value
    moves, no file is written, and a tenant it is not bound to is refused."""
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    state = tmp_path / "state"
    state.mkdir()
    monkeypatch.setattr(cp.fleet, "home", state)
    monkeypatch.setenv("CONTEXT_RUNTIME_API_KEY", "admin-key-for-test")
    monkeypatch.setenv("CR_TENANT_KEYS", "reader-key-for-test=ta")
    monkeypatch.setenv("CR_LEARNING_FROZEN", "1")
    ta = _tenant(tmp_path / "a", diver_factory(_Reasoner()))
    tb = _tenant(tmp_path / "b", diver_factory(_Reasoner()), docs=OTHER)
    monkeypatch.setattr(cp, "_TENANTS", {"ta": ta, "tb": tb})
    monkeypatch.setattr(cp, "_DEFAULT_TENANT_ID", "ta")
    client = TestClient(cp.app, headers={"Authorization": "Bearer reader-key-for-test"})

    r = client.post("/v1/chat/completions", json={"model": "ta", "messages": [{"role": "user", "content": QUESTION}]})
    assert r.status_code == 200, r.text
    cr = r.json()["context_runtime"]
    cp._drain_learning()
    assert cr["engine"] == "diver" and cr["selection_mode"] == "adaptive"
    assert cr["trace"]["permissions"]["credential_scope"] == "read-only"
    assert "CONFIDENTIAL" not in json.dumps(cr)
    xid = cr["execution_id"]
    assert r.headers["X-CR-Execution-Id"] == xid == cr["trace"]["execution_id"] and len(xid) >= 32
    assert cr["contract"] == "cr.query-board/v3" and cr["trace"]["contract"] == "cr.retrieval-trace/v1"
    assert cr["trace"]["generation"]["applied"] is True and "truncated" in cr["trace"]
    ex = client.post("/librechat/explain", json={"execution_id": xid, "model": "ta"}).json()
    assert ex["trace_source"] == "chat_turn" and ex["trace"]["trace_id"] == cr["trace"]["trace_id"]
    assert ex["generation"]["applied"] is True and ex["generation"]["strategy"] == cr["trace"]["generation"]["strategy"]
    assert "reader-key-for-test" not in json.dumps(ex)
    # the same id with another credential, a guessed id, or the id with another request: one indistinguishable 404
    admin = TestClient(cp.app, headers={"Authorization": "Bearer admin-key-for-test"})
    refused = [admin.post("/librechat/explain", json={"execution_id": xid, "model": "ta"}),
               client.post("/librechat/explain", json={"execution_id": "A" * 32, "model": "ta"}),
               client.post("/librechat/compare", json={"execution_id": xid, "request": "other", "model": "ta"})]
    assert [x.status_code for x in refused] == [404] * 3 and len({x.text for x in refused}) == 1
    # the same question without the id: a separate execution, its own trace inline
    fresh = client.post("/librechat/explain", json={"request": QUESTION, "model": "ta"}).json()
    assert fresh["trace_source"] == "query_board" and fresh["trace"]["trace_id"] != cr["trace"]["trace_id"]
    assert client.post("/librechat/explain", json={"model": "ta"}).status_code == 422
    # streamed: the header, and the context_runtime block in the final chunk before [DONE]
    rs = client.post("/v1/chat/completions", json={"model": "ta", "stream": True,
                                                    "messages": [{"role": "user", "content": QUESTION}]})
    chunks = [line[6:] for line in rs.text.splitlines() if line.startswith("data: ")]
    assert chunks[-1] == "[DONE]"
    last = json.loads(chunks[-2])["context_runtime"]
    assert rs.headers["X-CR-Execution-Id"] == last["execution_id"] != xid and last["trace"]["generation"]["applied"]
    assert client.post("/librechat/compare", json={"request": QUESTION, "model": "tb"}).status_code == 403
    assert client.post("/v1/chat/completions", json={"model": "tb", "messages": [
        {"role": "user", "content": QUESTION}]}).status_code == 403
    assert sum(int(v[0]) for arms in ta.bandit.stats.values() for v in arms.values()) == 0
    assert list(state.rglob("*")) == []                                        # nothing written
