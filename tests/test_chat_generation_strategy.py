"""The chat answer in standard mode is written with the generation strategy the selection picked, on the same grounded
base as the fixed prompt; the fixed grounded prompt is the baseline and the fallback, and the trace says which ran."""
from __future__ import annotations

import logging

import pytest

import context_runtime.control_plane.app as cp
from context_runtime.adapters.store_inmemory import InMemoryStore
from context_runtime.integrations import generation as gen
from context_runtime.integrations.adaptive_retrieval import AdaptiveSelector
from context_runtime.integrations.librechat import DEFAULT_STRATEGIES, LibreChatTenant
from context_runtime.reasoner import strategies as genstrat

DOCS = {
    "falcon.txt": "Project Falcon is a satellite imaging programme. Its principal investigator is Dr. Mara Quill.",
    "budget.txt": "The programme budget for satellite imaging grew by twelve percent in 2023 and eight percent in 2022.",
}
QUESTION = "How did the satellite imaging budget change between 2022 and 2023?"
OLD_SHIM_PROMPT = ("You are a helpful assistant. Answer using the RETRIEVED CONTEXT below when "
                   "relevant, citing [n]. If it is insufficient, say so.\n\n"
                   "RETRIEVED CONTEXT:\n{ctx}")


def _corpus(tmp_path):
    d = tmp_path / "corpus"
    d.mkdir(parents=True, exist_ok=True)
    for name, text in DOCS.items():
        (d / name).write_text(text, encoding="utf-8")
    return d


@pytest.fixture
def chat(tmp_path, monkeypatch):
    """A TestClient on one in-memory tenant, with the upstream replaced by a recorder."""
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    state = tmp_path / "state"
    state.mkdir()
    monkeypatch.setattr(cp.fleet, "home", state)
    monkeypatch.setenv("CONTEXT_RUNTIME_API_KEY", "admin-key-for-test")
    monkeypatch.setenv("CR_TENANT_KEYS", "reader-key-for-test=t")
    monkeypatch.setenv("CR_LEARNING_FROZEN", "1")
    monkeypatch.setenv("CR_GENSTRATEGY", "1")
    calls: list[dict] = []
    behaviour = {"fail_styles": False, "empty_styles": False}

    def upstream(messages, req):
        system = messages[0]["content"]
        calls.append({"system": system, "messages": messages})
        styled = "ANSWER STYLE" in system
        if styled and behaviour["fail_styles"]:
            raise RuntimeError("upstream 500")
        if styled and behaviour["empty_styles"]:
            return "", {"prompt_tokens": 50, "completion_tokens": 0, "total_tokens": 50}, "m"
        return "It grew [1].", {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110}, "m"

    monkeypatch.setattr(cp, "_forward_to_upstream", upstream)

    def make(**kw):
        tenant = LibreChatTenant(retriever=InMemoryStore([]), tenant_id="t", **kw)
        tenant.ingest(str(_corpus(tmp_path)))
        monkeypatch.setattr(cp, "_TENANTS", {"t": tenant})
        monkeypatch.setattr(cp, "_DEFAULT_TENANT_ID", "t")
        client = TestClient(cp.app, headers={"Authorization": "Bearer reader-key-for-test"})

        def ask(question=QUESTION):
            r = client.post("/v1/chat/completions", json={"model": "t", "messages": [
                {"role": "user", "content": question}]})
            assert r.status_code == 200, r.text
            cp._drain_learning()
            return r.json()
        return tenant, client, ask
    return make, calls, behaviour


# ──────────────────────────── composition: no strategy weakens grounding ────────────────────────────

def test_the_fixed_prompt_is_byte_identical_to_the_baseline_shim_prompt():
    ctx = "[1] alpha\n\n[2] beta"
    assert gen.compose_system(ctx, gen.FIXED) == OLD_SHIM_PROMPT.format(ctx=ctx)
    long = "x" * 9000
    assert gen.compose_system(long, gen.FIXED) == OLD_SHIM_PROMPT.format(ctx=long[:6000])


@pytest.mark.parametrize("name", sorted(genstrat.STRATEGIES))
def test_every_strategy_keeps_the_grounding_citation_rules_and_the_same_evidence(name):
    ctx = "[1] alpha fact\n\n[2] beta fact"
    system = gen.compose_system(ctx, name)
    fixed = gen.compose_system(ctx, gen.FIXED)
    assert system.startswith(gen.FIXED_PREAMBLE)                         # the baseline's instructions, verbatim
    assert gen.GROUNDING_RULE in system                                  # the same citation/grounding rule for all
    assert gen.FORMAT_RULE in system                                     # the client's output format wins
    assert system.endswith("RETRIEVED CONTEXT:\n" + ctx)                 # exactly the same scoped evidence, last
    assert system.count("RETRIEVED CONTEXT:\n") == fixed.count("RETRIEVED CONTEXT:\n") == 1
    assert "cite every fact with its [n]" in system and "never cite a source" in system
    style = system.split(gen.GROUNDING_RULE, 1)[1].split("RETRIEVED CONTEXT:", 1)[0]
    assert "[1] alpha" not in style                                      # no evidence outside the context block
    with pytest.raises(KeyError):
        gen.compose_system(ctx, "made_up")


def test_selection_is_deterministic_and_falls_back_to_the_fixed_prompt_when_it_cannot_decide(monkeypatch):
    monkeypatch.setenv("CR_GENSTRATEGY", "1")
    assert gen.choose("temporal", ["mapreduce", "reason"], "adaptive").selected == "mapreduce"
    assert gen.choose("temporal", ["mapreduce", "reason"], "fixed") == gen.GenerationChoice(
        gen.FIXED, "pinned to the fixed grounded prompt (CR_ADAPTIVE_GENERATION=fixed)", None)
    assert gen.choose("x", [], "adaptive").fallback["to"] == gen.FIXED
    assert gen.choose("x", ["nope"], "adaptive").fallback == {"from": "nope", "to": gen.FIXED,
                                                              "reason": "strategy 'nope' is not defined"}
    monkeypatch.setenv("CR_GENSTRATEGY", "0")
    assert gen.choose("temporal", ["mapreduce"], "adaptive").selected == gen.FIXED
    monkeypatch.setenv("CR_ADAPTIVE_GENERATION", "fixed")
    assert gen.policy_from_env() == "fixed" and AdaptiveSelector.from_env().generation_policy == "fixed"
    monkeypatch.setenv("CR_ADAPTIVE_GENERATION", "bogus")
    with pytest.raises(RuntimeError):
        AdaptiveSelector.from_env()


def test_usage_cost_needs_both_prices(monkeypatch):
    usage = {"prompt_tokens": 1_000_000, "completion_tokens": 500_000}
    assert gen.usage_cost(usage) is None
    monkeypatch.setenv("CR_PRICE_PROMPT_PER_MTOK", "0.5")
    monkeypatch.setenv("CR_PRICE_COMPLETION_PER_MTOK", "2")
    assert gen.usage_cost(usage) == pytest.approx(1.5)


# ──────────────────────────── the chat turn ────────────────────────────

def test_standard_mode_applies_the_selected_strategy_to_the_answer(chat, monkeypatch):
    make, calls, _ = chat
    monkeypatch.setenv("CR_PRICE_PROMPT_PER_MTOK", "1")
    monkeypatch.setenv("CR_PRICE_COMPLETION_PER_MTOK", "4")
    tenant, client, ask = make(adaptive=AdaptiveSelector(diver_policy="off"))
    out = ask()
    g = out["context_runtime"]["trace"]["generation"]
    assert g["selected"] not in (None, gen.FIXED) and g["strategy"] == g["selected"]
    assert g["applied"] is True and g["fallback"] is None and len(calls) == 1      # no extra call to choose
    assert calls[0]["system"] == gen.compose_system(_served_context(tenant, out), g["strategy"])
    costs = out["context_runtime"]["trace"]["costs"]
    assert costs["generation"] == {"calls": 1, "prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110,
                                   "cost_usd": pytest.approx(0.00014), "usage_complete": True}
    assert costs["inference"]["upstream_calls"] == 1 and costs["inference"]["total_tokens"] == 110
    assert costs["inference"]["usage_complete"] is True and costs["latency_ms"]["generation"] >= 0.0
    assert g["selection_ms"] >= 0.0
    # explain by execution id reports the generation that actually ran
    ex = client.post("/librechat/explain", json={"execution_id": out["context_runtime"]["execution_id"],
                                                 "model": "t"}).json()
    assert ex["generation"]["applied"] is True and ex["generation"]["strategy"] == g["strategy"]
    # a Query Board execution produces no answer: its generation is selected, not applied
    qb = client.post("/librechat/explain", json={"request": QUESTION, "model": "t"}).json()
    assert qb["trace_source"] == "query_board" and qb["generation"]["applied"] is False


def _served_context(tenant, out):
    hits = out["context_runtime"]["citations"]
    texts = {h.chunk_id: h.text for h in tenant.retriever.search(QUESTION, k=50, method="bm25")}
    texts.update({h.chunk_id: h.text for h in tenant.retriever.search(QUESTION, k=50, method="hybrid")})
    return "\n\n".join(f"[{i + 1}] {texts[c]}" for i, c in enumerate(hits))


@pytest.mark.parametrize("mode", ["fail_styles", "empty_styles"])
def test_a_failed_strategy_falls_back_to_the_fixed_prompt_loudly_and_counted(chat, mode, caplog):
    make, calls, behaviour = chat
    behaviour[mode] = True
    tenant, _, ask = make(adaptive=AdaptiveSelector(diver_policy="off"))
    with caplog.at_level(logging.WARNING, logger="context_runtime.generation"):
        out = ask()
    g = out["context_runtime"]["trace"]["generation"]
    assert out["choices"][0]["message"]["content"] == "It grew [1]."
    assert g["strategy"] == gen.FIXED and g["applied"] is True and g["selected"] != gen.FIXED
    assert g["fallback"]["from"] == g["selected"] and g["fallback"]["to"] == gen.FIXED and g["fallback"]["reason"]
    assert [a["strategy"] for a in g["attempts"]] == [g["selected"], gen.FIXED] and len(calls) == 2
    assert calls[1]["system"].startswith(gen.FIXED_PREAMBLE) and "ANSWER STYLE" not in calls[1]["system"]
    assert out["context_runtime"]["trace"]["costs"]["generation"]["calls"] == 2
    assert out["context_runtime"]["trace"]["costs"]["generation"]["usage_complete"] is (mode == "empty_styles")
    assert all("latency_ms" in a for a in g["attempts"])
    assert any("fell back to the fixed grounded prompt" in r.getMessage() for r in caplog.records)


def test_pinned_generation_and_the_fixed_mode_use_the_baseline_prompt(chat):
    make, calls, _ = chat
    _, _, ask = make(adaptive=AdaptiveSelector(diver_policy="off", generation_policy="fixed"))
    g = ask()["context_runtime"]["trace"]["generation"]
    assert g["strategy"] == g["selected"] == gen.FIXED and g["applied"] is True and g["fallback"] is None
    assert "ANSWER STYLE" not in calls[-1]["system"]
    _, _, ask = make(fixed_strategy=DEFAULT_STRATEGIES[1])
    g = ask()["context_runtime"]["trace"]["generation"]
    assert g["strategy"] == gen.FIXED and g["applied"] is True and "ANSWER STYLE" not in calls[-1]["system"]


def test_generation_reads_and_writes_no_learned_state(chat):
    make, _, _ = chat
    tenant, _, ask = make(adaptive=AdaptiveSelector(diver_policy="off"))
    before = repr(tenant.bandit.stats)
    for _ in range(3):
        ask()
    assert repr(tenant.bandit.stats) == before and tenant.policy() == {}


def test_a_client_system_message_is_merged_into_the_one_leading_system_message(chat):
    """Upstream chat templates (Qwen, Llama) reject a second system message: the client's own instructions follow the
    runtime's grounding instructions and context inside the single leading system message."""
    make, calls, _ = chat
    _, client, _ = make(adaptive=AdaptiveSelector(diver_policy="off"))
    r = client.post("/v1/chat/completions", json={"model": "t", "messages": [
        {"role": "system", "content": "End with one line FINAL: <answer>."}, {"role": "user", "content": QUESTION}]})
    assert r.status_code == 200, r.text
    msgs = calls[-1]["messages"]
    assert [m["role"] for m in msgs] == ["system", "user"] and msgs[1]["content"] == QUESTION
    assert msgs[0]["content"].startswith(gen.FIXED_PREAMBLE)
    assert msgs[0]["content"].endswith("\n\nEnd with one line FINAL: <answer>.")
