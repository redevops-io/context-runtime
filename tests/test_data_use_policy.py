"""Provider data-use policy in the Context Runtime: the shared engine, model egress, learning and persistence.

The engine (``context_runtime/policy/data_use.py``) is the same file agentic-os ships; ``tests/data/data_use_conformance.json`` is run
against both. The rest is what is specific here: hits that carry provider labels, the guard, the runtime hooks, and ways around them.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from pathlib import Path

import pytest

from context_runtime import ContextRuntime
from context_runtime.adapters.model_stub import StubModel
from context_runtime.adapters.store_inmemory import InMemoryStore
from context_runtime.integrations.chat_memory import ChatMemoryStore, Turn
from context_runtime.policy import (
    DataUseDenied, DataUseGuard, DataUseGuardedModel, ModelDestination, provenance_scope, tag_hit)
from context_runtime.policy import data_use as du
from context_runtime.policy.data_use import (
    DataUseRequest, Label, LabelError, PolicyError, PolicyRegistry, Purpose, Tagged, Tri, decide, label_for, local_label, merge_labels,
    synthetic_label)
from context_runtime.types import Hit, ModelRequest

VECTORS = json.loads((Path(__file__).parent / "data" / "data_use_conformance.json").read_text(encoding="utf-8"))
ENGINE = Path(du.__file__)


def doc(**providers):
    return {"contract_version": du.SCHEMA, "providers": providers}


def dim(value, clause="clause", conf="CONFIRMED", **kw):
    return {"value": value, "clause": clause, "confidence": conf, **kw}


def reviewed(**data_use):
    return {"legal_review": "REVIEWED", "last_reviewed": "2026-12-01", "official_url": "https://example.test/t", "data_use": data_use}


ALL_ALLOWED = reviewed(operational_use=dim("ALLOWED"), inference_with_external_models=dim("ALLOWED"),
                       external_model_provider_disclosure=dim("ALLOWED"), derived_aggregated_data=dim("ALLOWED"),
                       retention_persistent_copy=dim("ALLOWED"))
REGISTRY = PolicyRegistry.from_dict(doc(
    open_provider=ALL_ALLOWED,
    no_llm=reviewed(operational_use=dim("ALLOWED"), inference_with_external_models=dim("PROHIBITED", clause="Terms 9.1: no hosted LLMs"),
                    external_model_provider_disclosure=dim("ALLOWED"), derived_aggregated_data=dim("ALLOWED"),
                    retention_persistent_copy=dim("ALLOWED")),
    no_learn=reviewed(operational_use=dim("ALLOWED"), inference_with_external_models=dim("ALLOWED"),
                      external_model_provider_disclosure=dim("ALLOWED"), derived_aggregated_data=dim("ALLOWED"),
                      retention_persistent_copy=dim("ALLOWED"), runtime_adaptive_learning=dim("PROHIBITED", clause="Terms 4: no adaptation")),
    session_only=reviewed(operational_use=dim("ALLOWED"), inference_with_external_models=dim("ALLOWED"),
                          external_model_provider_disclosure=dim("ALLOWED"), derived_aggregated_data=dim("ALLOWED"),
                          retention_persistent_copy=dim("RESTRICTED", max_retention_class="session", clause="Terms 3")),
    no_ops=reviewed(operational_use=dim("PROHIBITED", clause="Policy 2.2.2"))))


def request_from_spec(reg: PolicyRegistry, spec: dict) -> DataUseRequest:
    """Identical to the helper in agentic-os's tests/test_provider_data_use.py."""
    if spec["leaves"] is None:
        label = None
    elif not spec["leaves"]:
        label = local_label()
    else:
        parts = []
        for lf in spec["leaves"]:
            if "synthetic" in lf:
                parts.append(synthetic_label(lf["synthetic"]))
            else:
                parts.append(label_for(reg.resolve(lf["provider"], lf["capability"]), tenant=lf.get("tenant")))
        label = merge_labels(parts, derived=spec.get("derived", False))
        if spec.get("corrupt_seal"):
            label = replace(label, seal="sha256:00")
    return DataUseRequest(
        purpose=Purpose(spec["purpose"]), label=label, point="conformance", destination_kind=spec.get("destination_kind", ""),
        retention_class=spec.get("retention_class", "transient"), scope=spec.get("scope", "single_customer"), tenant=spec.get("tenant"),
        data_form=spec.get("data_form", "content"), conditions=frozenset(spec.get("conditions", ())), channel=spec.get("channel", "direct"),
        untagged=spec.get("untagged", "deny"), produces_derived=spec.get("produces_derived", False))


@pytest.mark.parametrize("case", VECTORS["cases"], ids=lambda c: c["name"])
def test_conformance_vector(case):
    reg = PolicyRegistry.from_dict(VECTORS["registry"])
    d = decide(request_from_spec(reg, case["request"]), registry=reg)
    assert (d.allowed, d.code) == (case["allowed"], case["code"]), d.reason


def test_engine_has_only_standard_library_imports():
    import ast
    tree = ast.parse(ENGINE.read_text(encoding="utf-8"))
    mods = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    mods |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    assert mods <= {"__future__", "enum", "hashlib", "hmac", "json", "dataclasses", "typing", "re"}, mods


# ── hits ───────────────────────────────────────────────────────────────────────────────────────────────
def hit(cid="c1", text="invoice 42 is overdue", **meta):
    return Hit(chunk_id=cid, filename=cid, text=text, meta=dict(meta))


def labelled(provider, cap="c.read", *, tenant=None, key=None):
    return tag_hit(hit(f"{provider}-1"), label_for(REGISTRY.resolve(provider, cap), tenant=tenant, key=key))


class TaggedStore(InMemoryStore):
    """A retriever whose hits carry provider labels, as a connector-backed store would return them."""

    def __init__(self, docs, tags):
        super().__init__(docs)
        self.tags = tags

    def search(self, query, k=5, method="semantic"):
        out = []
        for h in super().search(query, k=k, method=method):
            t = self.tags.get(h.chunk_id)
            out.append(tag_hit(h, t) if isinstance(t, Label) else replace(h, meta={**(h.meta or {}), **(t or {})}))
        return out


DOCS = [{"chunk_id": "d1", "filename": "d1", "text": "reciprocal rank fusion blends rankings", "created_at": None}]
Q = "What is reciprocal rank fusion?"


def runtime(tags, guard=None, learning=False, models=None):
    return ContextRuntime(models=models or {t: StubModel(tier=t) for t in ("local", "cheap", "premium")}, retriever=TaggedStore(DOCS, tags),
                          learning=learning, data_use=guard)


def label(provider, **kw):
    return label_for(REGISTRY.resolve(provider, "c.read"), **kw)


# ── guard: reading provenance off hits ────────────────────────────────────────────────────────────────────
def test_hits_with_no_provider_data_are_not_gated_and_nothing_is_recorded():
    g = DataUseGuard(REGISTRY)
    assert g.check_model([hit(), hit("c2")], StubModel()) is None and g.receipts == []


def test_a_labelled_hit_is_judged_by_its_provider_policy_against_the_destination():
    g = DataUseGuard(REGISTRY)
    assert g.check_model([labelled("open_provider")], StubModel()).allowed                      # external by default; the provider allows it
    d = g.check_model([labelled("no_llm")], StubModel())
    assert not d.allowed and d.clause_ref == "Terms 9.1: no hosted LLMs" and d.code == "DENY_DIMENSION_PROHIBITED"
    # the same data is fine for a model declared inside the boundary
    local = DataUseGuard(REGISTRY, destinations={"stub_model": ModelDestination("in_boundary_model", "local-mlx")})
    assert local.check_model([labelled("no_llm")], StubModel()).allowed


def test_a_stripped_label_is_denied_where_the_hit_still_names_a_provider():
    g = DataUseGuard(REGISTRY)
    d = g.check_model([hit("c1", provider="stripe")], StubModel())
    assert d is not None and not d.allowed and d.code == "DENY_UNTAGGED"
    d = g.check_model([labelled("open_provider"), hit("c2", connector="hubspot")], StubModel())
    assert not d.allowed and d.code == "DENY_UNTAGGED"            # one stripped hit taints the whole request
    bad = tag_hit(hit(), label("open_provider"))
    bad.meta["data_use"] = {"leaves": "garbage"}                  # an unreadable label is no label
    assert not g.check_model([bad], StubModel()).allowed


def test_strict_mode_treats_a_hit_with_no_label_as_untagged():
    g = DataUseGuard(REGISTRY, strict=True)
    assert g.check_model([hit()], StubModel()).code == "DENY_UNTAGGED"
    assert g.check_model([tag_hit(hit(), local_label())], StubModel()).allowed         # declared local data passes


def test_unknown_provider_label_is_denied():
    g = DataUseGuard(REGISTRY)
    stray = tag_hit(hit(), label_for(REGISTRY.resolve("never-heard-of-it", "x")))
    d = g.check_model([stray], StubModel(), point="test")
    assert not d.allowed and d.code == "DENY_UNKNOWN_PROVIDER_OR_CAPABILITY"


def test_a_forged_hit_label_is_refused_when_a_seal_key_is_set_and_cannot_be_laundered_by_merging():
    key = b"k" * 32
    g = DataUseGuard(REGISTRY, seal_key=key)
    genuine = labelled("open_provider", key=key)
    forged = tag_hit(hit("f"), Label((du.Leaf(policy=None, synthetic=True, generator="me"),)).sealed(b"wrong-key-0000000000000000000000"))
    assert g.check_model([genuine], StubModel()).allowed
    d = g.check_model([genuine, forged], StubModel())
    assert not d.allowed and d.code == "DENY_TAG_INTEGRITY"
    # an unkeyed label where a key is configured is as good as none
    assert g.check_model([labelled("open_provider")], StubModel()).code == "DENY_TAG_INTEGRITY"


def test_synthetic_hits_are_exempt_and_the_receipt_says_so():
    g = DataUseGuard(REGISTRY)
    d = g.check_model([tag_hit(hit(), synthetic_label("fixture-gen"))], StubModel())
    assert d.allowed and d.synthetic_exempt and d.receipt()["synthetic_note"]
    d = g.check_model([tag_hit(hit(), synthetic_label("fixture-gen")), labelled("no_llm")], StubModel())
    assert not d.allowed and not d.synthetic_exempt


# ── runtime: model egress ──────────────────────────────────────────────────────────────────────────────────
class CountingModel(StubModel):
    calls = 0

    def complete(self, req):
        type(self).calls += 1
        return super().complete(req)


def test_runtime_sends_no_prompt_to_a_model_the_providers_terms_forbid():
    CountingModel.calls = 0
    guard = DataUseGuard(REGISTRY)
    rt = runtime({"d1": label("no_llm")}, guard, models=CountingModel(tier="local"))
    res = rt.run(Q)
    assert res.answer == "" and res.limitation.kind == "data_use_denied" and CountingModel.calls == 0
    assert "Terms 9.1" in res.limitation.detail[2] and res.provenance is None
    span = next(s for s in res.trace.spans if s.name == "data_use")
    assert span.attrs["allowed"] is False and span.attrs["code"] == "DENY_DIMENSION_PROHIBITED"
    assert "reciprocal" not in json.dumps(span.attrs)                       # the trace says what was decided, never what the data was


def test_runtime_serves_when_the_provider_allows_and_the_answer_carries_a_derived_label():
    guard = DataUseGuard(REGISTRY)
    res = runtime({"d1": label("open_provider")}, guard).run(Q)
    assert res.answer and res.limitation is None
    assert res.provenance.derived and [lf.provider for lf in res.provenance.leaves] == ["open_provider"]
    assert "model:answer" in res.provenance.transforms and res.provenance.verify(None)


def test_the_answer_inherits_the_strictest_of_every_hit_label():
    guard = DataUseGuard(REGISTRY, default_destination=ModelDestination("in_boundary_model"))
    docs = DOCS + [{"chunk_id": "d2", "filename": "d2", "text": "reciprocal rank fusion also appears here", "created_at": None}]
    rt = ContextRuntime(models={t: StubModel(tier=t) for t in ("local", "cheap", "premium")},
                        retriever=TaggedStore(docs, {"d1": label("open_provider"), "d2": label("no_llm")}), data_use=guard)
    res = rt.run(Q)
    assert {lf.provider for lf in res.provenance.leaves} == {"open_provider", "no_llm"}
    # persisting that answer needs BOTH providers' terms; session_only-style limits apply through inheritance
    d = guard.check_persist(res.provenance, retention_class="persistent", store_id="notes")
    assert d.allowed                                                    # both of these permit it
    mixed = merge_labels([res.provenance, label("session_only")], derived=True, transform="memo")
    assert not guard.check_persist(mixed, retention_class="persistent").allowed
    assert guard.check_persist(mixed, retention_class="session").allowed


def test_a_model_call_inside_a_scope_is_checked_at_the_call():
    guard = DataUseGuard(REGISTRY)
    CountingModel.calls = 0
    wrapped = DataUseGuardedModel(CountingModel(tier="local"), guard)
    req = ModelRequest(messages=({"role": "user", "content": "hi"},))
    wrapped.complete(req)                                                # no scope: passes (not strict)
    with provenance_scope(label("open_provider")):
        wrapped.complete(req)
    n = CountingModel.calls
    with provenance_scope(label("no_llm")):
        with pytest.raises(DataUseDenied) as e:
            wrapped.complete(req)
    assert e.value.decision.code == "DENY_DIMENSION_PROHIBITED" and CountingModel.calls == n
    with provenance_scope(None):                                         # untagged data in scope
        with pytest.raises(DataUseDenied):
            wrapped.complete(req)
    assert wrapped.info().name == "data_use:" + CountingModel(tier="local").info().name


def test_a_strict_guard_denies_a_model_call_made_outside_any_declared_scope():
    wrapped = DataUseGuardedModel(StubModel(), DataUseGuard(REGISTRY, strict=True))
    with pytest.raises(DataUseDenied):
        wrapped.complete(ModelRequest(messages=({"role": "user", "content": "hi"},)))
    with provenance_scope(local_label()):
        wrapped.complete(ModelRequest(messages=({"role": "user", "content": "hi"},)))


def test_runtime_without_a_guard_or_with_unlabelled_data_behaves_as_before():
    base = runtime({}, None).run(Q)
    guarded = runtime({}, DataUseGuard(REGISTRY)).run(Q)
    assert base.answer == guarded.answer and guarded.provenance is None and base.limitation is None
    assert not any(s.name == "data_use" for s in guarded.trace.spans)


# ── runtime: learning and telemetry ───────────────────────────────────────────────────────────────────────
def test_runtime_adaptive_learning_on_provider_data_needs_the_providers_terms():
    guard = DataUseGuard(REGISTRY)
    rt = runtime({"d1": label("no_learn")}, guard, learning=True)
    res = rt.run(Q)
    assert res.answer                                                           # answering is allowed...
    arm, ctx = res.plan.extra["bandit"]["arm"], res.plan.extra["bandit"]["context"]
    assert rt.optimizer.bandit.value(ctx, arm)[0] == 0                          # ...learning from it is not
    assert res.trace.extra["data_use"]["learning"]["allowed"] is False
    assert any(r["purpose"] == "ADAPTIVE_LEARNING" and r["allowed"] is False for r in guard.receipts)


def test_learning_still_happens_for_data_with_no_provider_and_for_synthetic_data():
    for tag in ({}, {"d1": synthetic_label("fixture-gen")}):
        rt = runtime(tag, DataUseGuard(REGISTRY), learning=True)
        res = rt.run(Q)
        arm, ctx = res.plan.extra["bandit"]["arm"], res.plan.extra["bandit"]["context"]
        assert rt.optimizer.bandit.value(ctx, arm)[0] >= 1


def test_learning_from_provider_data_whose_terms_allow_it_is_unchanged():
    allowed = {k: dim("ALLOWED") for k in ("operational_use", "inference_with_external_models", "external_model_provider_disclosure",
                                           "derived_aggregated_data", "retention_persistent_copy", "runtime_adaptive_learning")}
    reg = PolicyRegistry.from_dict(doc(p={"legal_review": "CLARIFIED_IN_WRITING", "last_reviewed": "2026-12-02",
                                          "official_url": "https://example.test/t", "data_use": allowed}))
    rt = runtime({"d1": label_for(reg.resolve("p", "c"))}, DataUseGuard(reg), learning=True)
    res = rt.run(Q)
    arm, ctx = res.plan.extra["bandit"]["arm"], res.plan.extra["bandit"]["context"]
    assert rt.optimizer.bandit.value(ctx, arm)[0] >= 1 and res.trace.extra["data_use"]["learning"]["allowed"] is True


def test_cost_statistics_are_telemetry_and_follow_operational_use_only():
    from context_runtime.costmodel.estimators import HeuristicEstimator
    seen = []
    est = HeuristicEstimator()
    real = est.observe
    est.observe = lambda plan, trace: (seen.append(1), real(plan, trace))[1]
    guard = DataUseGuard(REGISTRY, default_destination=ModelDestination("in_boundary_model"))
    ContextRuntime(models={t: StubModel(tier=t) for t in ("local", "cheap", "premium")}, retriever=TaggedStore(DOCS, {"d1": label("open_provider")}),
                   estimator=est, data_use=guard).run(Q)
    assert seen == [1]                                                  # operational use allowed: content-free statistics are recorded
    seen.clear()
    ContextRuntime(models={t: StubModel(tier=t) for t in ("local", "cheap", "premium")}, retriever=TaggedStore(DOCS, {"d1": label("no_ops")}),
                   estimator=est, data_use=guard).run(Q)
    assert seen == []                                                   # nothing allowed at all: not even the statistics, and no model call either


# ── persistence ──────────────────────────────────────────────────────────────────────────────────────────
def test_chat_memory_refuses_to_keep_an_answer_the_providers_terms_do_not_let_it_keep():
    guard = DataUseGuard(REGISTRY)
    store = ChatMemoryStore(data_use=guard)
    res = runtime({"d1": label("session_only")}, DataUseGuard(REGISTRY)).run(Q)
    store.add(Turn("t1", "assistant", res.answer, 1.0), provenance=res.provenance)                 # a session copy is within the limit
    assert len(store.turns) == 1
    over = PolicyRegistry.from_dict(doc(p=reviewed(operational_use=dim("ALLOWED"), retention_persistent_copy=dim("PROHIBITED", clause="no copies"))))
    store2 = ChatMemoryStore(data_use=DataUseGuard(over))
    with pytest.raises(DataUseDenied) as e:
        store2.add(Turn("t2", "assistant", "x", 2.0), provenance=merge_labels([label_for(over.resolve("p", "c"))], derived=True, transform="m"))
    assert e.value.decision.clause_ref == "no copies" and store2.turns == []


def test_chat_memory_is_unchanged_without_a_guard_and_a_strict_guard_refuses_untagged_turns():
    plain = ChatMemoryStore()
    plain.add(Turn("t", "user", "hello", 1.0))
    assert len(plain.turns) == 1
    strict = ChatMemoryStore(data_use=DataUseGuard(REGISTRY, strict=True))
    with pytest.raises(DataUseDenied) as e:
        strict.add(Turn("t", "assistant", "an answer built from who knows what", 1.0))
    assert e.value.decision.code == "DENY_UNTAGGED"


def test_check_persist_treats_a_bare_value_as_untagged():
    g = DataUseGuard(REGISTRY)
    assert g.check_persist("just text", retention_class="session").code == "DENY_UNTAGGED"
    assert g.check_persist(Tagged("t", local_label()), retention_class="persistent").allowed


# ── the shared policy file format also loads here ────────────────────────────────────────────────────────────
def test_this_runtime_enforces_the_same_load_rules_as_agentic_os():
    with pytest.raises(PolicyError, match="ALLOWED needs REVIEWED"):
        PolicyRegistry.from_dict(doc(p={"official_url": "https://x.test", "data_use": {"operational_use": dim("ALLOWED")}}))
    reg = PolicyRegistry.from_dict(doc(p={"agent_registration": {"required": False, "status": "NOT_APPLICABLE"}}))
    assert reg.provider_policy("p").agent_registration.required.value == "NO"
    assert not reg.resolve("p", "c").dim("model_training_fine_tuning").value is Tri.ALLOWED


# The engine is one file kept byte-identical in agentic-os (agentic_os/integrations/business/data_use.py) and context-runtime
# (context_runtime/policy/data_use.py). Change both together and update this pin in both repos' tests.
ENGINE_SHA256 = "c1208edaa9c4f3e7c2fc48044970c87e8c872a0ed2ccf3fa5b838be905864fcb"


def test_the_engine_file_is_the_one_both_repositories_pin():
    import hashlib
    assert hashlib.sha256(ENGINE.read_bytes()).hexdigest() == ENGINE_SHA256, "data_use.py changed: update the sibling copy and both pins"


def test_condition_vocabulary_matches_the_one_agentic_os_pins():
    assert {"associated_user_consent", "provider_use_case_approved", "customer_authorised_connection", "metering_acknowledged"} <= du.CONDITIONS
