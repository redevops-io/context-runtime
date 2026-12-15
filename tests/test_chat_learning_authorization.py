"""A read-only credential never changes learned state, whatever the learning switches say.

The learning switches (CR_LEARNING_FROZEN, CR_QUALITY_ROUTING, CR_CALIBRATE, ...) say whether the deployment learns. The
credential says whether a given request may: only the control-plane key and keys listed in CR_LEARNING_KEYS may. A
request made with a tenant key runs as if learning were frozen - no bandit update, no quality-ledger or cost-model
observation, no calibration row, no passage judge - and so does the learning it queues for the background pool.
Evaluation records (CR_DECISION_LOG) are not learned state and are still written.
"""
from __future__ import annotations

import json
import threading

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from context_runtime.adapters.store_inmemory import InMemoryStore  # noqa: E402
from context_runtime.control_plane import app as cp  # noqa: E402
from context_runtime.control_plane import security  # noqa: E402
from context_runtime.integrations import bandit as bandit_mod  # noqa: E402
from context_runtime.integrations.librechat import DEFAULT_STRATEGIES  # noqa: E402
from context_runtime.types import Goal  # noqa: E402

ADMIN = "learning-auth-control-plane-key"
READER = "learning-auth-tenant-key"
RESEARCHER = "learning-auth-research-key"
TENANT = "t"
DOCS = {
    "steroid.txt": "Steroid profile: testosterone, cortisol and DHEA measured by LC-MS/MS.",
    "lipid.txt": "Lipid profile: total cholesterol, LDL, HDL and triglycerides panel.",
    "hormones.txt": "Reproductive hormones: FSH, LH and prolactin reference ranges.",
}
Q1 = "what were the steroid profile testosterone results"
Q2 = "lipid profile cholesterol LDL values"
Q3 = "reproductive hormones FSH LH ranges"
OFF = ("CR_QUALITY_ROUTING", "CR_QUALITY", "CR_LLM_JUDGE", "CR_LEARNING_FROZEN", "CR_FROZEN_POLICY", "CR_DECISION_LOG",
       "CR_DECISION_LOG_SALT", "CR_DECISION_LOG_MAX_AGE_DAYS", "CR_CALIBRATE", "CR_DECISION_LOG_RETENTION_AUTHORIZED_BY",
       "CR_DECISION_LOG_RETENTION_AUTHORIZED_AT", "CR_DECISION_LOG_RETENTION_REASON", "CR_LEARNING_KEYS",
       "CR_ALLOW_ANONYMOUS_TENANTS", "AGENTIC_OS_API_KEY")
# adaptive research: every learner on, calibration rows too
RESEARCH = {"CR_QUALITY_ROUTING": "1", "CR_LEARNING_FROZEN": "0", "CR_CALIBRATE": "1"}


def _bucket(text: str) -> str:
    return cp.fleet.runtime.plan(Goal(text=text)).intent.bucket


def _seed(state) -> None:
    """Learned state from an earlier research period, so there is something to protect."""
    buckets = {_bucket(q) for q in (Q1, Q2, Q3)}
    bandit = {b: {s.key: [5, 0.5] for s in DEFAULT_STRATEGIES} for b in buckets}
    ledger = {b: {s.key: [5, 0.5, 0.1] for s in DEFAULT_STRATEGIES} for b in buckets}
    _approved(state / f"librechat_bandit_{TENANT}.json", "bandit-policy", "EpsilonGreedyBandit", bandit)
    _approved(state / f"librechat_quality_{TENANT}.json", "quality-ledger", "QualityLedger", ledger)


def _approved(path, kind: str, learner: str, data: dict) -> None:
    """A versioned learned-state file for this tenant, approved by an operator (the only kind the service loads)."""
    from context_runtime.learning import state as learned_state
    path.write_text(learned_state.dumps(learned_state.header(kind, {"learner": learner, "tenant": TENANT}), json.dumps(data)),
                    encoding="utf-8")
    learned_state.approve(path, by="test operator")


def _files(root) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def _estimator():
    stats = cp.fleet.runtime.estimator.stats
    on_disk = stats.path.read_bytes() if stats.path and stats.path.exists() else None
    return stats.samples(), {f: a.n for f, a in stats._accum.items()}, on_disk


def _observations(tenant) -> int:
    return sum(int(v[0]) for arms in tenant.bandit.stats.values() for v in arms.values())


@pytest.fixture
def chat(monkeypatch, tmp_path):
    """The control plane's own tenant for a mode, over a state directory of its own; returns (tenant, client for a
    credential, state directory)."""
    cp._drain_learning()
    state = tmp_path / "state"
    state.mkdir()
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    for name, text in DOCS.items():
        (corpus / name).write_text(text, encoding="utf-8")
    monkeypatch.setattr(cp.fleet, "home", state)
    monkeypatch.setattr(cp, "_shim_seen", {})

    def build(env: dict[str, str]):
        for name in OFF:
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setenv("CONTEXT_RUNTIME_API_KEY", ADMIN)
        monkeypatch.setenv("CR_TENANT_KEYS", f"{READER}={cp._DEFAULT_TENANT_ID};{RESEARCHER}={cp._DEFAULT_TENANT_ID}")
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        monkeypatch.setattr(cp, "_quality_routing", env.get("CR_QUALITY_ROUTING") == "1")
        _seed(state)
        tenant = cp._make_tenant(InMemoryStore([]), tenant_id=TENANT)
        tenant.ingest(str(corpus))
        passages = []
        tenant.passage_judge = lambda request, hits: passages.append(request) or [1.0] * len(hits)
        monkeypatch.setitem(cp._TENANTS, cp._DEFAULT_TENANT_ID, tenant)
        return tenant, (lambda cred, **h: TestClient(cp.app, headers={"X-API-Key": cred, **h})), state, passages
    return build


def _turn(client, messages) -> dict:
    r = client.post("/v1/chat/completions", json={"messages": messages})
    assert r.status_code == 200, r.text
    cp._drain_learning()
    return r.json()


def _converse(client) -> None:
    """A question, a follow-up (implicit `kept`), an identical resend (`regenerated`), and the panel's reads."""
    u = lambda text: {"role": "user", "content": text}                       # noqa: E731
    a = lambda reply: {"role": "assistant", "content": reply["choices"][0]["message"]["content"]}   # noqa: E731
    r1 = _turn(client, [u(Q1)])
    second = [u(Q1), a(r1), u(Q2)]
    _turn(client, second)
    _turn(client, second)
    _turn(client, second + [{"role": "assistant", "content": "x"}, u(Q3)])
    for path in ("/librechat/retrieve", "/librechat/compare", "/librechat/explain"):
        assert client.post(path, json={"request": Q2}).status_code == 200
    cp._drain_learning()


def _snapshot(tenant, state):
    return (_files(state), _estimator(), _observations(tenant), json.dumps(tenant.bandit.stats, sort_keys=True),
            json.dumps(tenant.quality_ledger.to_dict(), sort_keys=True))


def test_a_reader_request_changes_no_learned_state_with_every_research_switch_on(chat):
    tenant, client_for, state, passages = chat(RESEARCH)
    assert tenant.quality_ledger is not None and tenant.bandit.persist_path and tenant.calib_log is not None
    before = _snapshot(tenant, state)

    _converse(client_for(READER))

    assert _snapshot(tenant, state) == before          # bandit, ledger, cost-model statistics, every file byte-identical
    assert not (state / f"librechat_calib_log_{TENANT}.jsonl").exists()   # no calibration row
    assert passages == []                              # no passage judge was asked for calibration labels


def test_the_same_conversation_with_the_control_plane_key_adapts_as_before(chat):
    tenant, client_for, state, passages = chat(RESEARCH)
    files_before, estimator_before, observed_before, *_ = _snapshot(tenant, state)

    _converse(client_for(ADMIN))

    assert _observations(tenant) > observed_before
    assert _estimator()[0] > estimator_before[0]
    after = _files(state)
    assert after[f"librechat_bandit_{TENANT}.json"] != files_before[f"librechat_bandit_{TENANT}.json"]
    assert after[f"librechat_quality_{TENANT}.json"] != files_before[f"librechat_quality_{TENANT}.json"]
    assert f"librechat_calib_log_{TENANT}.jsonl" in after and passages


def test_a_key_listed_in_cr_learning_keys_adapts_and_keeps_its_tenant_binding(chat):
    tenant, client_for, state, _passages = chat({**RESEARCH, "CR_LEARNING_KEYS": f" ;{RESEARCHER}; "})
    observed = _observations(tenant)
    _converse(client_for(RESEARCHER))
    assert _observations(tenant) > observed
    # still a tenant key: an admin route stays closed to it
    assert client_for(RESEARCHER).post("/librechat/feedback", json={"request": Q1, "signal": "kept"}).status_code == 401


@pytest.mark.parametrize("extra", [{"Authorization": f"Bearer {ADMIN}"}, {"authorization": f"Bearer {ADMIN}"},
                                   {"X-Learn": "1", "X-CR-Learning": "on"}])
def test_a_second_header_does_not_lift_a_reader_into_a_learner(chat, extra):
    """X-API-Key is the credential when present; another header does not add the control-plane key's rights to it."""
    tenant, client_for, state, _passages = chat(RESEARCH)
    before = _snapshot(tenant, state)
    _converse(client_for(READER, **extra))
    assert _snapshot(tenant, state) == before


def test_evaluation_records_are_still_written_for_a_reader(chat):
    tenant, client_for, state, _passages = chat({**RESEARCH, "CR_DECISION_LOG": "1", "CR_DECISION_LOG_SALT": "s"})
    learned = {k: v for k, v in _files(state).items() if not k.startswith("librechat_decisions")}
    observed = _observations(tenant)

    _converse(client_for(READER))

    after = _files(state)
    assert {k: after[k] for k in learned} == learned and _observations(tenant) == observed
    records = [json.loads(line) for line in after[f"librechat_decisions_{TENANT}.jsonl"].decode().splitlines()]
    decisions = [r for r in records if r["kind"] == "decision"]
    assert decisions and all(d["frozen"] and d["mode"] in ("exploit", "quality") and d["p"] == 1.0 for d in decisions)
    assert any(r["kind"] == "outcome" for r in records)


def test_a_reader_without_evaluation_records_costs_no_judge_call(chat):
    tenant, client_for, _state, _passages = chat(RESEARCH)
    judged = []
    tenant.judge = lambda request, context, hits: judged.append(request) or 0.5
    _converse(client_for(READER))
    assert judged == []
    _converse(client_for(ADMIN))
    assert judged


def test_queued_learning_carries_the_authorization_of_the_request_that_queued_it():
    seen = []
    with bandit_mod.request_learning(False):
        cp._submit_learn(lambda: seen.append(("reader", bandit_mod.request_may_learn(), bandit_mod.learning_frozen())))
    with bandit_mod.request_learning(True):
        cp._submit_learn(lambda: seen.append(("learner", bandit_mod.request_may_learn(), bandit_mod.learning_frozen())))
    cp._drain_learning()
    assert sorted(seen) == [("learner", True, False), ("reader", False, True)]
    # a pool thread does not inherit the request's context: without the capture, the reader's job would have learned
    raw = []
    with bandit_mod.request_learning(False):
        cp._LEARN_POOL.submit(lambda: raw.append(bandit_mod.request_may_learn())).result(5)
    assert raw == [True]


def test_request_learning_is_scoped_to_its_block_and_thread():
    assert bandit_mod.request_may_learn() is True
    inner = []
    with bandit_mod.request_learning(False):
        assert bandit_mod.learning_frozen() is True
        t = threading.Thread(target=lambda: inner.append(bandit_mod.request_may_learn()))
        t.start()
        t.join()
    assert bandit_mod.request_may_learn() is True and inner == [True]


def test_may_learn_names_only_the_control_plane_key_and_listed_keys(monkeypatch):
    for name in ("AGENTIC_OS_API_KEY", "CR_LEARNING_KEYS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("CONTEXT_RUNTIME_API_KEY", ADMIN)
    monkeypatch.setenv("CR_TENANT_KEYS", f"{READER}=*")
    assert security.may_learn(ADMIN) and not security.may_learn(READER)
    assert not security.may_learn(None) and not security.may_learn("") and not security.may_learn(ADMIN + "x")
    monkeypatch.setenv("CR_LEARNING_KEYS", f"{RESEARCHER};;  ")
    assert security.may_learn(RESEARCHER) and not security.may_learn(READER) and not security.may_learn(" ")
    monkeypatch.delenv("CONTEXT_RUNTIME_API_KEY")
    assert not security.may_learn(ADMIN)
