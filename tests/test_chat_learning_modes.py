"""The chat tenants' learning modes (docs/chat-demo-learning-modes.md), through the control plane's real chat path.

* standard (CR_LEARNING_FROZEN=1, CR_FROZEN_POLICY=default, CR_QUALITY_ROUTING=0, CR_LLM_JUDGE=0): a fixed declared
  strategy is served; learned files already in the state directory are neither read nor changed; no learned value moves.
* frozen on learned state (CR_FROZEN_POLICY=learned): the saved policy decides, and still nothing is written.
* shadow evaluation (standard + CR_DECISION_LOG=1): decision and outcome records are written, no learned value moves.
* adaptive research (CR_QUALITY_ROUTING=1, CR_LEARNING_FROZEN=0): the policy, the quality ledger and the cost-model
  statistics learn and persist, as before.

Each conversation goes through /v1/chat/completions, so LibreChat's implicit signals (a follow-up question marks the
previous answer kept, an identical resend marks it regenerated) and the background judge all run. Offline: the judge is
the heuristic one and there is no upstream model.
"""
from __future__ import annotations

import json

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from context_runtime.adapters.store_inmemory import InMemoryStore  # noqa: E402
from context_runtime.control_plane import app as cp  # noqa: E402
from context_runtime.integrations.librechat import DEFAULT_STRATEGIES, RetrievalStrategy  # noqa: E402
from context_runtime.optimizer.decision_log import context_digest  # noqa: E402
from context_runtime.types import Goal  # noqa: E402

KEY = "learning-modes-test-key"
TENANT = "t"
DOCS = {
    "steroid.txt": "Steroid profile: testosterone, cortisol and DHEA measured by LC-MS/MS.",
    "lipid.txt": "Lipid profile: total cholesterol, LDL, HDL and triglycerides panel.",
    "hormones.txt": "Reproductive hormones: FSH, LH and prolactin reference ranges.",
}
Q1 = "what were the steroid profile testosterone results"
Q2 = "lipid profile cholesterol LDL values"
Q3 = "reproductive hormones FSH LH ranges"
FAVOURED = DEFAULT_STRATEGIES[0]            # what the learned state left in the state directory prefers (bm25:k3)
DEFAULT = RetrievalStrategy()               # the declared default (hybrid:k5:norr)
LEARNED_FILES = (f"librechat_bandit_{TENANT}.json", f"librechat_quality_{TENANT}.json",
                 f"librechat_calibration_{TENANT}.json")
OFF = ("CR_QUALITY_ROUTING", "CR_QUALITY", "CR_LLM_JUDGE", "CR_LEARNING_FROZEN", "CR_FROZEN_POLICY", "CR_DECISION_LOG",
       "CR_DECISION_LOG_SALT", "CR_DECISION_LOG_MAX_AGE_DAYS", "CR_CALIBRATE", "CR_DECISION_LOG_RETENTION_AUTHORIZED_BY",
       "CR_DECISION_LOG_RETENTION_AUTHORIZED_AT", "CR_DECISION_LOG_RETENTION_REASON", "CR_LEARNING_MAX_AGE_DAYS",
       "CR_LEARNING_MODEL_FINGERPRINT", "CR_CORPUS_VERSION")
STANDARD = {"CR_QUALITY_ROUTING": "0", "CR_LLM_JUDGE": "0", "CR_LEARNING_FROZEN": "1", "CR_FROZEN_POLICY": "default"}
# the three flags set back for research; CR_FROZEN_POLICY keeps the compose default, which has no effect while learning is on
RESEARCH = {"CR_QUALITY_ROUTING": "1", "CR_LEARNING_FROZEN": "0", "CR_FROZEN_POLICY": "default"}


def _bucket(text: str) -> str:
    return cp.fleet.runtime.plan(Goal(text=text)).intent.bucket


_KINDS = (("bandit-policy", {"learner": "EpsilonGreedyBandit", "tenant": TENANT}),
          ("quality-ledger", {"learner": "QualityLedger", "tenant": TENANT}),
          ("calibration-map", {"learner": "CalibrationMap", "tenant": TENANT}))
LEGACY_FAVOURED = DEFAULT_STRATEGIES[2]     # what unscoped (pre-scope) state prefers when a scoped state is also seeded


def _seed_learned_state(state, scope_ref: str | None = None, *, legacy: bool = False, approved: bool = True) -> None:
    """Files an earlier learning period left behind: every one of them prefers FAVOURED, and the calibration map would
    turn every score into a confidence of 0.01. By default they are versioned and approved by an operator (the only
    state the service loads); ``legacy`` writes them as before the versioned header existed, ``approved=False`` leaves
    them unapproved. With ``scope_ref`` the bandit and the quality ledger hold that scope's contexts (preferring
    FAVOURED) beside unscoped ones from before scoping (preferring LEGACY_FAVOURED)."""
    buckets = {_bucket(q) for q in (Q1, Q2, Q3)}
    bandit = {b: {s.key: [50, 0.99 if s == FAVOURED else 0.1] for s in DEFAULT_STRATEGIES} for b in buckets}
    ledger = {b: {s.key: [50, 0.99 if s == FAVOURED else 0.1, 0.0] for s in DEFAULT_STRATEGIES} for b in buckets}
    if scope_ref is not None:
        legacy_b = {b: {s.key: [50, 0.99 if s == LEGACY_FAVOURED else 0.1] for s in DEFAULT_STRATEGIES} for b in buckets}
        legacy_q = {b: {s.key: [50, 0.99 if s == LEGACY_FAVOURED else 0.1, 0.0] for s in DEFAULT_STRATEGIES} for b in buckets}
        bandit = {**legacy_b, **{f"{scope_ref}|{b}": v for b, v in bandit.items()}}
        ledger = {**legacy_q, **{f"{scope_ref}|{b}": v for b, v in ledger.items()}}
    calib = {s.method: {"breakpoints": [[0.0, 0.01]], "n": 50} for s in DEFAULT_STRATEGIES}
    from context_runtime.learning import state as learned_state
    for name, data, (kind, scope) in zip(LEARNED_FILES, (bandit, ledger, calib), _KINDS, strict=True):
        if legacy:
            (state / name).write_text(json.dumps(data), encoding="utf-8")
            continue
        (state / name).write_text(learned_state.dumps(learned_state.header(kind, scope), json.dumps(data)), encoding="utf-8")
        if approved:
            learned_state.approve(state / name, by="test operator")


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
    """Build the control plane's tenant for a mode (the same _make_tenant the service uses at start-up) over a state
    directory of its own, and return (tenant, client, state directory)."""
    cp._drain_learning()                                   # nothing from an earlier test may still be learning
    state = tmp_path / "state"
    state.mkdir()
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    for name, text in DOCS.items():
        (corpus / name).write_text(text, encoding="utf-8")
    monkeypatch.setenv("CONTEXT_RUNTIME_API_KEY", KEY)
    monkeypatch.setattr(cp.fleet, "home", state)
    monkeypatch.setattr(cp, "_shim_seen", {})              # resend detection starts empty

    def build(env: dict[str, str], *, seed: bool = True):
        for name in OFF:
            monkeypatch.delenv(name, raising=False)
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        monkeypatch.setattr(cp, "_quality_routing", env.get("CR_QUALITY_ROUTING") == "1")   # as read at start-up
        if seed:
            _seed_learned_state(state)
        tenant = cp._make_tenant(InMemoryStore([]), tenant_id=TENANT)
        tenant.ingest(str(corpus))
        monkeypatch.setitem(cp._TENANTS, cp._DEFAULT_TENANT_ID, tenant)
        return tenant, TestClient(cp.app, headers={"X-API-Key": KEY}), state
    return build


def _turn(client, messages) -> dict:
    r = client.post("/v1/chat/completions", json={"messages": messages})
    assert r.status_code == 200, r.text
    cp._drain_learning()
    return r.json()


def _converse(client) -> list[str]:
    """Five turns: a question, a follow-up (the first answer was kept), an identical resend (regenerated), another
    follow-up and a resend of the first question. Returns the strategy served on each."""
    u = lambda text: {"role": "user", "content": text}               # noqa: E731
    a = lambda reply: {"role": "assistant", "content": reply["choices"][0]["message"]["content"]}   # noqa: E731
    served = []
    r1 = _turn(client, [u(Q1)])
    served.append(r1["context_runtime"]["strategy"])
    second = [u(Q1), a(r1), u(Q2)]
    r2 = _turn(client, second)
    served.append(r2["context_runtime"]["strategy"])
    served.append(_turn(client, second)["context_runtime"]["strategy"])          # Regenerate
    served.append(_turn(client, second + [a(r2), u(Q3)])["context_runtime"]["strategy"])
    served.append(_turn(client, [u(Q1)])["context_runtime"]["strategy"])         # Regenerate of the first turn
    return served


def test_standard_mode_serves_the_default_strategy_and_adapts_nothing(chat):
    tenant, client, state = chat(STANDARD)
    before_files, before_estimator = _files(state), _estimator()
    assert tenant.bandit.persist_path is None and tenant.quality_ledger is None and tenant.calibration is None

    served = _converse(client)

    assert served == [DEFAULT.key] * len(served), served          # not FAVOURED, which the files on disk prefer
    assert _observations(tenant) == 0                              # the policy learned nothing
    assert tenant.bandit.refused_while_frozen == 0                 # frozen, no evaluation records: no background learning
                                                                   # job ran, so no feedback or judgment reached the bandit
    assert _estimator() == before_estimator                        # the cost-model statistics did not move
    assert _files(state) == before_files                           # no learned file written, the old ones byte-identical
    r = client.post("/librechat/explain", json={"request": Q1}).json()
    assert r["decision"]["chosen"]["key"] == DEFAULT.key
    assert r["reward"]["learning_frozen"] is True and r["reward"]["fixed_strategy"] == DEFAULT.key
    assert client.get("/librechat/policy").json()["policy"] == {}
    assert _files(state) == before_files


def test_standard_mode_is_not_influenced_by_learned_state_even_with_quality_routing_on(chat):
    tenant, client, state = chat({**STANDARD, "CR_QUALITY_ROUTING": "1"})
    before_files, before_estimator = _files(state), _estimator()
    assert tenant.quality_ledger is not None and tenant.quality_ledger.path is None    # in memory: nothing loaded
    served = _converse(client)
    assert served == [DEFAULT.key] * len(served)
    assert tenant.quality_ledger.to_dict() == {} and tenant.quality_ledger.refused_while_frozen == 0  # never reached
    assert _observations(tenant) == 0 and _estimator() == before_estimator and _files(state) == before_files


def test_frozen_on_learned_state_serves_the_saved_policy_and_writes_nothing(chat):
    """CR_FROZEN_POLICY=learned (the code default): what an earlier learning period saved decides, through the ledger
    and the bandit, but nothing is learned or written. Only state learned in the tenant's own scope decides: unscoped
    state from before scoping is never read."""
    env = {**STANDARD, "CR_FROZEN_POLICY": "learned", "CR_QUALITY_ROUTING": "1"}
    tenant, _, state = chat(env)
    ref = tenant.learning_scope().ref
    _seed_learned_state(state, scope_ref=ref)
    tenant, client, state = chat(env, seed=False)
    assert tenant.learning_scope().ref == ref
    before_files, before_estimator = _files(state), _estimator()
    ledger_before = tenant.quality_ledger.to_dict()
    bandit_before = json.dumps(tenant.bandit.stats, sort_keys=True)

    served = _converse(client)

    assert served == [FAVOURED.key] * len(served), served          # the saved state decides
    assert tenant.quality_ledger.to_dict() == ledger_before        # the ledger did not learn ...
    assert tenant.quality_ledger.refused_while_frozen == 0         # ... because the tenant stopped before reaching it
    assert json.dumps(tenant.bandit.stats, sort_keys=True) == bandit_before
    assert _estimator() == before_estimator
    assert _files(state) == before_files



def test_frozen_learned_policy_with_nothing_in_the_tenants_scope_serves_the_fixed_default(chat, fresh_quarantine, caplog):
    """An approved, loaded policy file that holds only contexts from before scoping (or from another scope) has no
    evidence for any of this tenant's contexts: missing evidence is not a match. The tenant serves the fixed default in
    each of them, not the declared strategy order and not what the unscoped state prefers, logs why once per scope, and
    reads and writes nothing else."""
    import logging
    env = {**STANDARD, "CR_FROZEN_POLICY": "learned", "CR_QUALITY_ROUTING": "1"}
    with caplog.at_level(logging.WARNING, logger="context_runtime.learning"):
        tenant, client, state = chat(env)                           # approved, versioned files with unscoped contexts only
        assert tenant.bandit.loaded and tenant.quality_ledger.loaded and not tenant.bandit.quarantined
        assert tenant.bandit.has_evidence() and not tenant.bandit.has_evidence(tenant.learning_scope().ref)
        before, observations = _files(state), _observations(tenant)
        served = _converse(client)
    assert served == [DEFAULT.key] * len(served), served          # never FAVOURED (the unscoped state), never strategies[0]
    assert DEFAULT != DEFAULT_STRATEGIES[0] and DEFAULT != FAVOURED
    assert tenant.fixed_strategy is None and tenant.unscoped_fallback == DEFAULT   # decided per context, not fixed
    reasons = [r.message for r in caplog.records if "holds no learned evidence" in r.message]
    assert len(reasons) == 1 and tenant.learning_scope().ref in reasons[0] and DEFAULT.key in reasons[0]
    assert _files(state) == before and _observations(tenant) == observations    # nothing learned, nothing written
    status = client.get("/learning/status").json()["tenants"][cp._DEFAULT_TENANT_ID]
    assert status["fallback_strategy"] == DEFAULT.key and status["in_scope"] is False
    assert status["scope_ref"] == tenant.learning_scope().ref
    assert status["learners"]["bandit"]["loaded"] and status["learners"]["quality_ledger"]["loaded"]
    explain = client.post("/librechat/explain", json={"request": Q1}).json()
    assert explain["decision"]["selection"] == "fixed" and explain["reward"]["fixed_strategy"] == DEFAULT.key
    assert explain["reward"]["learned_state"]["evidence_here"] is False



@pytest.mark.parametrize("learner, n", [("quality-ledger", 0.5), ("quality-ledger", 1), ("bandit", 0.5), ("bandit", 1)])
def test_learning_status_counts_an_observation_as_the_tenant_does(chat, fresh_quarantine, learner, n):
    """/learning/status ``in_scope`` uses the one rule for an observation (a count of at least 1), as serving and EXPLAIN
    do: approved state whose only in-scope rows have a count below 1 is not evidence. The status says in_scope false,
    the fixed default is served and EXPLAIN says evidence_here false; with one whole observation all three say it decides."""
    from context_runtime.learning import state as learned_state
    env = {**STANDARD, "CR_FROZEN_POLICY": "learned", "CR_QUALITY_ROUTING": "1"}
    tenant, client, state = chat(env, seed=False)
    ref = tenant.learning_scope().ref
    row = [n, 0.99, 0.0] if learner == "quality-ledger" else [n, 0.99]
    data = {f"{ref}|{_bucket(q)}": {FAVOURED.key: row} for q in (Q1, Q2, Q3)}
    i = 1 if learner == "quality-ledger" else 0
    (state / LEARNED_FILES[i]).write_text(learned_state.dumps(learned_state.header(*_KINDS[i]), json.dumps(data)),
                                          encoding="utf-8")
    learned_state.approve(state / LEARNED_FILES[i], by="test operator")
    tenant, client, state = chat(env, seed=False)
    evidence = n >= 1
    status = client.get("/learning/status").json()["tenants"][cp._DEFAULT_TENANT_ID]
    assert status["in_scope"] is evidence
    assert _converse(client) == [FAVOURED.key if evidence else DEFAULT.key] * 5
    explain = client.post("/librechat/explain", json={"request": Q1}).json()
    assert explain["reward"]["learned_state"]["evidence_here"] is evidence
    assert (explain["decision"]["selection"] == "fixed") is not evidence

@pytest.mark.parametrize("env", [STANDARD, {"CR_LEARNING_FROZEN": "1"}, RESEARCH], ids=["standard", "unset", "research"])
def test_the_scope_fallback_is_off_outside_the_frozen_learned_policy(chat, env):
    """The fallback exists only for CR_FROZEN_POLICY=learned. The demo's standard mode keeps its fixed default (set at
    start-up, reading no learned state), and research mode learns."""
    tenant, _, _ = chat(env)
    assert tenant.unscoped_fallback is None
    assert tenant.fixed_strategy == (None if env is RESEARCH else DEFAULT)


def test_approving_a_calibration_map_after_learning_starts_a_new_scope_and_status_says_so(chat, fresh_quarantine):
    """The calibration map is part of the reward definition, so a policy learned before its map was approved is evidence
    for another scope: the files load, but nothing in them is in the tenant's scope now. /learning/status shows each
    learner loaded, no stale quarantine entries, and in_scope false; the fixed default is served."""
    from context_runtime.learning import state as learned_state
    env = {**STANDARD, "CR_FROZEN_POLICY": "learned", "CR_QUALITY_ROUTING": "1"}
    tenant, client, state = chat(env, seed=False)
    ref = tenant.learning_scope().ref                               # no calibration map loaded
    _seed_learned_state(state, scope_ref=ref, approved=False)
    tenant, client, state = chat(env, seed=False)                   # all three quarantined: unapproved
    assert fresh_quarantine.quarantined() and not tenant.bandit.loaded
    for name in LEARNED_FILES[:2]:
        learned_state.approve(state / name, by="test operator")
    tenant, client, state = chat(env, seed=False)                   # bandit and ledger approved: the same scope, it decides
    assert tenant.learning_scope().ref == ref and _converse(client) == [FAVOURED.key] * 5
    status = client.get("/learning/status").json()
    assert [f["path"] for f in status["quarantined_files"]] == [str(state / LEARNED_FILES[2])]   # loaded ones dropped
    learned_state.approve(state / LEARNED_FILES[2], by="test operator")
    tenant, client, state = chat(env, seed=False)                   # now the map loads too: a new reward definition
    assert tenant.calibration is not None and tenant.learning_scope().ref != ref
    status = client.get("/learning/status").json()
    assert status["quarantined"] == 0
    mine = status["tenants"][cp._DEFAULT_TENANT_ID]
    assert mine["learners"]["bandit"]["loaded"] and mine["learners"]["quality_ledger"]["loaded"]
    assert mine["learners"]["calibration"]["loaded"] and mine["in_scope"] is False
    assert _converse(client) == [DEFAULT.key] * 5

def test_shadow_evaluation_records_decisions_and_outcomes_without_learning(chat):
    salt = "test-salt-not-a-secret"
    tenant, client, state = chat({**STANDARD, "CR_DECISION_LOG": "1", "CR_DECISION_LOG_SALT": salt})
    before_files, before_estimator = _files(state), _estimator()

    served = _converse(client)

    assert served == [DEFAULT.key] * len(served)
    assert _observations(tenant) == 0 and _estimator() == before_estimator
    after = _files(state)
    log_name = f"librechat_decisions_{TENANT}.jsonl"
    assert set(after) - {f"{log_name}.lock"} == set(before_files) | {log_name}   # the only new file is the record (+ its lock)
    assert {k: after[k] for k in before_files} == before_files     # learned files byte-identical
    raw = after[log_name].decode("utf-8")
    for word in ("testosterone", "cholesterol", "prolactin", "steroid", "lipid", "hormones"):
        assert word not in raw.lower()                             # no request or retrieved text
    records = [json.loads(line) for line in raw.splitlines()]
    decisions = [r for r in records if r["kind"] == "decision"]
    outcomes = [r for r in records if r["kind"] == "outcome"]
    assert len(decisions) == len(served)
    assert all(d["arm"] == DEFAULT.key and d["mode"] == "fixed" and d["p"] == 1.0 and d["frozen"] for d in decisions)
    assert all(d["tenant"] == TENANT for d in decisions)
    assert {d["context_digest"] for d in decisions} <= {context_digest(_bucket(q), salt) for q in (Q1, Q2, Q3)}
    ids = {d["decision_id"] for d in decisions}
    assert outcomes and all(o["decision_id"] in ids and o["status"] == "UNVERIFIED" for o in outcomes)
    reasons = {o["reason"] for o in outcomes}
    assert {"librechat-judgment", "librechat-feedback:kept", "librechat-feedback:regenerated"} <= reasons, reasons
    assert all(isinstance(o["reward"], float) for o in outcomes)


def test_shadow_evaluation_refuses_to_start_without_a_salt(chat, monkeypatch):
    with pytest.raises(RuntimeError, match="CR_DECISION_LOG_SALT"):
        chat({**STANDARD, "CR_DECISION_LOG": "1"})


def test_an_unknown_frozen_policy_is_refused(chat):
    with pytest.raises(RuntimeError, match="CR_FROZEN_POLICY"):
        chat({**STANDARD, "CR_FROZEN_POLICY": "baseline"})


def test_research_mode_learns_and_persists_as_before(chat):
    tenant, client, state = chat(RESEARCH, seed=False)
    samples_before = _estimator()[0]
    assert getattr(tenant, "fixed_strategy", None) is None
    assert tenant.quality_ledger is not None and tenant.bandit.persist_path

    _converse(client)

    assert _observations(tenant) > 0
    files = _files(state)
    policy = json.loads(files[f"librechat_bandit_{TENANT}.json"])["state"]
    assert sum(v[0] for arms in policy.values() for v in arms.values()) == _observations(tenant)
    assert f"librechat_bandit_{TENANT}.json.ledger.jsonl" in files
    ledger = json.loads(files[f"librechat_quality_{TENANT}.json"])["state"]
    assert sum(row[0] for rows in ledger.values() for row in rows.values()) > 0
    assert _estimator()[0] > samples_before                        # the cost-model statistics learned too


def test_research_mode_continues_from_the_saved_state(chat):
    """With learning on, approved files already in the state directory are loaded and extended, as before; what is
    written back is new learning, so it is no longer marked approved."""
    tenant, client, state = chat(RESEARCH)
    assert _observations(tenant) == 50 * len(DEFAULT_STRATEGIES) * len({_bucket(q) for q in (Q1, Q2, Q3)})
    before = _observations(tenant)
    _converse(client)
    assert _observations(tenant) > before
    saved = json.loads((state / f"librechat_bandit_{TENANT}.json").read_text(encoding="utf-8"))
    assert saved["state"] == tenant.bandit.stats and saved["cr_learned_state"]["approval"] == {"status": "unapproved"}


def test_a_frozen_tenant_writes_no_learned_state(tmp_path, monkeypatch):
    """The kill switch on a chat tenant built directly (no control plane): its bandit, quality ledger and cost-model
    statistics all live in files, and none of them changes while frozen, whatever feedback and judgments arrive."""
    from context_runtime.costmodel.estimators import HeuristicEstimator
    from context_runtime.integrations.librechat import LibreChatTenant
    from context_runtime.quality import QualityLedger
    from context_runtime.runtime.runtime import ContextRuntime
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    for name, text in DOCS.items():
        (corpus / name).write_text(text, encoding="utf-8")
    state = tmp_path / "state"
    state.mkdir()

    def build():
        runtime = ContextRuntime.default([], estimator=HeuristicEstimator(stats_path=str(state / "costmodel_stats.json")))
        return LibreChatTenant(corpus_dir=str(corpus), runtime=runtime, persist_path=str(state / "bandit.json"),
                               quality_ledger=QualityLedger(path=state / "quality.json"), quality_routing=True)
    learning = build()                                     # learn a little first, so there is state to protect
    for q in (Q1, Q2, Q3):
        learning.retrieve(q)
        learning.record_judgment(q, 0.8)
    before = _files(state)
    assert {"bandit.json", "quality.json", "costmodel_stats.json"} <= set(before)

    monkeypatch.setenv("CR_LEARNING_FROZEN", "1")
    tenant = build()
    for q in (Q1, Q2, Q3, Q1):
        tenant.retrieve(q)
        tenant.record_feedback(q, "kept")
        tenant.record_feedback(q, "regenerated")
        tenant.record_judgment(q, 0.1)
    assert _files(state) == before
    assert tenant.bandit.refused_while_frozen == 12


def test_the_quality_ledger_honours_the_kill_switch(tmp_path, monkeypatch):
    from context_runtime.quality import QualityLedger
    path = tmp_path / "q.json"
    ledger = QualityLedger(path=path)
    monkeypatch.setenv("CR_LEARNING_FROZEN", "1")
    ledger.observe("ctx", "a", 0.9, 0.1)
    assert ledger.to_dict() == {} and not path.exists() and ledger.refused_while_frozen == 1
    monkeypatch.delenv("CR_LEARNING_FROZEN")
    ledger.observe("ctx", "a", 0.9, 0.1)
    assert ledger.stat("ctx", "a").n == 1 and path.exists()


# ── shadow evaluation turns on nothing but the salted records ──────────────────────────────────────────────────────────

DECISION_KEYS = {"schema", "kind", "decision_id", "at", "tenant", "context_digest", "eligible", "m", "arm", "mode", "p",
                 "p_candidate", "p_basis", "propensity_status", "epsilon", "discount", "frozen", "policy_version",
                 "scope_ref"}
OUTCOME_KEYS = {"schema", "kind", "decision_id", "at", "tenant", "status", "reward", "abstained", "reason", "outcome_kind", "event",
                "event_kind"}
SIGNALS = {"librechat-judgment", "librechat-feedback:kept", "librechat-feedback:regenerated"}


def test_shadow_evaluation_turns_on_no_judge_no_network_and_no_other_processing(chat, monkeypatch):
    """CR_DECISION_LOG=1 with the LLM judge off: the judge stays the local heuristic, there is no passage judge and no
    calibration log, nothing goes over the network, outcomes are still recorded (from the heuristic judgment and the
    implicit signals), and the records hold exactly the documented fields and no text."""
    import socket

    import httpx

    from context_runtime.integrations.librechat import heuristic_judge
    opened = []

    def no_network(*a, **k):
        opened.append(1)
        raise AssertionError("shadow evaluation must not reach the network")
    # the real transports (the test client has its own, in-process one); and any raw socket
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", no_network)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", no_network)
    monkeypatch.setattr(socket, "create_connection", no_network)
    tenant, client, state = chat({**STANDARD, "CR_DECISION_LOG": "1", "CR_DECISION_LOG_SALT": "s"})
    assert tenant.judge is heuristic_judge and tenant.passage_judge is None
    assert tenant.calib_log is None and tenant.quality_ledger is None
    sink = tenant.decision_log.sink
    assert getattr(sink, "store", sink).max_age_s == 30 * 86400          # the default retention, not extended

    _converse(client)

    assert opened == []
    records = [json.loads(line) for line in
               (state / f"librechat_decisions_{TENANT}.jsonl").read_text(encoding="utf-8").splitlines()]
    decisions = [r for r in records if r["kind"] == "decision"]
    outcomes = [r for r in records if r["kind"] == "outcome"]
    assert decisions and all(set(d) == DECISION_KEYS for d in decisions)
    assert outcomes and all(set(o) == OUTCOME_KEYS for o in outcomes)
    assert {o["reason"] for o in outcomes} == SIGNALS                     # judge off: outcomes still recorded
    raw = json.dumps(records).lower()
    for text in (*DOCS, *(w for q in (Q1, Q2, Q3) for w in q.lower().split() if len(w) > 4)):
        assert text.lower() not in raw, text                               # no request text, no document names


def test_decision_records_past_retention_are_purged_while_the_service_runs(tmp_path):
    from context_runtime.optimizer.decision_log import JsonlDecisionStore
    now = [1_000_000.0]
    store = JsonlDecisionStore(str(tmp_path / "d.jsonl"), max_age_s=7200, clock=lambda: now[0])
    sink = cp._RetainedDecisionStore(store, every_s=3600, clock=lambda: now[0], start=False)
    sink({"kind": "decision", "decision_id": "d-old", "at": now[0]})
    now[0] += 7200 + 3600 + 1                                              # past retention, a purge interval later
    sink({"kind": "decision", "decision_id": "d-new", "at": now[0]})       # a write purges what expired
    assert [r["decision_id"] for r in store.records()] == ["d-new"]
    now[0] += 7200 + 3600 + 1                                              # an idle service: the periodic purge
    assert sink.purge_if_due() is True and store.records() == []
    assert sink.purge_if_due() is False                                    # not again before the interval


SHADOW = {**STANDARD, "CR_DECISION_LOG": "1", "CR_DECISION_LOG_SALT": "s"}
AUTHORIZED = {"CR_DECISION_LOG_RETENTION_AUTHORIZED_BY": "role:data-protection-lead (ticket DP-12)",
              "CR_DECISION_LOG_RETENTION_AUTHORIZED_AT": "2026-12-01T09:00:00Z",
              "CR_DECISION_LOG_RETENTION_REASON": "a 60-day shadow comparison across two release cycles"}


def _retention_days(tenant) -> float:
    return tenant.decision_log.sink.store.max_age_s / 86400


def test_retention_defaults_to_30_days_and_is_shown(chat, caplog):
    with caplog.at_level("WARNING", logger="context_runtime.decision_log"):
        tenant, client, _ = chat({**SHADOW, "CR_DECISION_LOG_SALT": "salt-value-never-logged"})
    assert _retention_days(tenant) == 30
    shown = client.post("/librechat/explain", json={"request": Q1}).json()
    assert shown["reward"]["decision_log"] == {"on": True, "retention_days": 30, "authorization": None}
    assert "kept 30 days" in caplog.text and "salt-value-never-logged" not in caplog.text + json.dumps(shown)
    _, client, _ = chat(STANDARD)
    shown = client.post("/librechat/explain", json={"request": Q1}).json()
    assert shown["reward"]["decision_log"] is None


@pytest.mark.parametrize("days", ["31", "60", "90"])
def test_retention_over_30_days_without_a_complete_authorization_is_refused(chat, days):
    with pytest.raises(RuntimeError, match="needs a complete authorization"):
        chat({**SHADOW, "CR_DECISION_LOG_MAX_AGE_DAYS": days})
    for missing in AUTHORIZED:                                                # each of who, when, why is required
        partial = {k: v for k, v in AUTHORIZED.items() if k != missing}
        with pytest.raises(RuntimeError, match=missing):
            chat({**SHADOW, **partial, "CR_DECISION_LOG_MAX_AGE_DAYS": days})
    with pytest.raises(RuntimeError, match="ISO-8601"):
        chat({**SHADOW, **AUTHORIZED, "CR_DECISION_LOG_RETENTION_AUTHORIZED_AT": "last tuesday",
              "CR_DECISION_LOG_MAX_AGE_DAYS": days})
    with pytest.raises(RuntimeError, match="one line"):
        chat({**SHADOW, **AUTHORIZED, "CR_DECISION_LOG_RETENTION_REASON": "two\nlines", "CR_DECISION_LOG_MAX_AGE_DAYS": days})


@pytest.mark.parametrize("days", ["31", "90"])
def test_retention_up_to_90_days_with_a_complete_authorization_is_accepted(chat, caplog, days):
    with caplog.at_level("WARNING", logger="context_runtime.decision_log"):
        tenant, client, _ = chat({**SHADOW, **AUTHORIZED, "CR_DECISION_LOG_MAX_AGE_DAYS": days})
    assert _retention_days(tenant) == int(days)
    shown = client.post("/librechat/explain", json={"request": Q1}).json()
    assert shown["reward"]["decision_log"] == {
        "on": True, "retention_days": int(days),
        "authorization": {"authorized_by": AUTHORIZED["CR_DECISION_LOG_RETENTION_AUTHORIZED_BY"],
                          "authorized_at": AUTHORIZED["CR_DECISION_LOG_RETENTION_AUTHORIZED_AT"],
                          "reason": AUTHORIZED["CR_DECISION_LOG_RETENTION_REASON"]}}
    assert f"kept {days} days" in caplog.text and "role:data-protection-lead" in caplog.text


@pytest.mark.parametrize("days", ["91", "365", "inf", "nan", "0", "-5", "1.5", "thirty"])
def test_retention_over_90_days_or_not_a_whole_positive_number_is_refused(chat, days):
    with pytest.raises(RuntimeError, match="from 1 to 90"):
        chat({**SHADOW, **AUTHORIZED, "CR_DECISION_LOG_MAX_AGE_DAYS": days})   # an authorization does not lift the cap


# ── legacy learned state is quarantined; missing configuration fails closed ──

@pytest.fixture
def fresh_quarantine(monkeypatch):
    from context_runtime.learning import state as learned_state
    monkeypatch.setattr(learned_state, "_quarantined", {})
    return learned_state


def test_an_unset_frozen_policy_serves_the_fixed_default_and_reads_nothing(chat, fresh_quarantine):
    """CR_FROZEN_POLICY unset while frozen used to mean `learned`. A missing setting now fails closed."""
    tenant, client, state = chat({"CR_LEARNING_FROZEN": "1"})
    before = _files(state)
    assert tenant.bandit.persist_path is None and tenant.fixed_strategy == DEFAULT
    assert _converse(client) == [DEFAULT.key] * 5
    assert _files(state) == before and fresh_quarantine.quarantined() == []          # not even opened


@pytest.mark.parametrize("seed", [{"legacy": True}, {"approved": False}], ids=["legacy", "unapproved"])
def test_learned_policy_without_approved_state_falls_back_to_the_fixed_default(chat, fresh_quarantine, caplog, seed):
    """CR_FROZEN_POLICY=learned asks learned state to decide; files written before the versioned header existed, or never
    approved, are quarantined and the fixed default decides."""
    import logging
    with caplog.at_level(logging.WARNING, logger="context_runtime.learning"):
        tenant, client, state = chat({**STANDARD, "CR_FROZEN_POLICY": "learned", "CR_QUALITY_ROUTING": "1"}, seed=False)
        _seed_learned_state(state, **seed)
        before = _files(state)
        tenant, client, state = chat({**STANDARD, "CR_FROZEN_POLICY": "learned", "CR_QUALITY_ROUTING": "1"}, seed=False)
    assert tenant.fixed_strategy == DEFAULT and not tenant.bandit.loaded and tenant.bandit.quarantined
    assert tenant.calibration is None and tenant.quality_ledger.to_dict() == {}
    assert any("serving the fixed default strategy" in r.message for r in caplog.records)
    assert _converse(client) == [DEFAULT.key] * 5                   # never FAVOURED, which the files prefer
    assert _files(state) == before                                  # every file still there, byte for byte
    status = client.get("/learning/status").json()
    assert status["quarantined"] == 3 and {f["path"] for f in status["quarantined_files"]} == {str(state / n) for n in LEARNED_FILES}
    assert status["tenants"][cp._DEFAULT_TENANT_ID]["fixed_strategy"] == DEFAULT.key
    explain = client.post("/librechat/explain", json={"request": Q1}).json()["reward"]["learned_state"]
    assert explain == {"loaded": False, "quarantined": True, "quality_ledger": {"loaded": False, "quarantined": True},
                       "evidence_here": False}


def test_research_mode_never_learns_on_top_of_legacy_state_and_never_overwrites_it(chat, fresh_quarantine):
    tenant, client, state = chat(RESEARCH, seed=False)
    _seed_learned_state(state, legacy=True)
    before = _files(state)
    tenant, client, state = chat(RESEARCH, seed=False)
    assert tenant.bandit.quarantined == "legacy: no versioned header" and _observations(tenant) == 0
    _converse(client)
    assert _observations(tenant) > 0                                # learning starts blank, in memory
    after = _files(state)
    assert {k: v for k, v in after.items() if k in before} == before    # the legacy files are untouched
    assert not any(k.startswith(f"librechat_bandit_{TENANT}.json.") for k in after)   # not even a ledger beside them


def test_learning_status_is_admin_only(chat):
    _, _, _ = chat(STANDARD)
    assert TestClient(cp.app).get("/learning/status").status_code in (401, 403)


# ── CR_LEARNING_FROZEN fails closed in the service: it learns only when told to ─────────────────────────────────────────
@pytest.fixture
def reads(monkeypatch):
    """Every learned-state file the code under test tries to read."""
    from context_runtime.learning import state as learned_state
    seen, real = [], learned_state.read

    def spy(path, **kw):
        seen.append(str(path))
        return real(path, **kw)
    monkeypatch.setattr(learned_state, "read", spy)
    return seen


def _calibration_rows(state) -> int:
    log = state / f"librechat_calib_log_{TENANT}.jsonl"
    return len(log.read_text(encoding="utf-8").splitlines()) if log.exists() else 0


@pytest.mark.parametrize("value", [None, "", "maybe", "2", "no"], ids=["unset", "empty", "garbage", "two", "no"])
def test_learning_switch_unset_or_unrecognised_means_frozen(chat, fresh_quarantine, reads, value):
    """The service learns only when CR_LEARNING_FROZEN is explicitly 0, false or off. Unset, or any other value, is frozen:
    no learned file read, no calibration row, nothing persisted, even for a caller that may learn."""
    env = {"CR_CALIBRATE": "1", "CR_QUALITY": "1"} | ({} if value is None else {"CR_LEARNING_FROZEN": value})
    tenant, client, state = chat(env)                               # learned files on disk that would be read otherwise
    before, before_estimator = _files(state), _estimator()
    assert tenant.bandit.frozen is True and tenant.bandit.persist_path is None and tenant.fixed_strategy == DEFAULT
    assert tenant.quality_ledger.frozen is True                     # the service passes its mode to the ledger too
    served = _converse(client)                                      # the test key may learn: the mode alone stops it
    tenant.record_judgment(Q1, 0.9)                                 # a direct call is frozen too, not only requests
    assert served == [DEFAULT.key] * 5
    assert reads == [] and fresh_quarantine.quarantined() == []     # no learned file was even opened
    assert _calibration_rows(state) == 0 and _observations(tenant) == 0
    assert _files(state) == before and _estimator() == before_estimator
    status = client.get("/learning/status").json()
    assert status["learning_frozen"] is True and status["learning_mode"] == "frozen"
    assert status["learning_mode_reason"].endswith("-> frozen (fail-closed)")


@pytest.mark.parametrize("value", ["0", "false", "off", " OFF "])
def test_learning_switch_explicitly_off_means_learning(chat, value):
    tenant, client, state = chat({"CR_LEARNING_FROZEN": value, "CR_CALIBRATE": "1", "CR_QUALITY": "1"}, seed=False)
    assert tenant.bandit.frozen is False and tenant.fixed_strategy is None and tenant.bandit.persist_path
    assert tenant.quality_ledger.frozen is False
    _converse(client)
    assert _observations(tenant) > 0 and _calibration_rows(state) > 0
    assert f"librechat_bandit_{TENANT}.json" in _files(state)       # persisted
    status = client.get("/learning/status").json()
    assert status["learning_frozen"] is False and status["learning_mode"] == "learning"
    assert status["learning_mode_reason"] == f"CR_LEARNING_FROZEN={value.strip().lower()} -> learning"


@pytest.mark.parametrize("value, reason", [
    (None, "learning mode: frozen (CR_LEARNING_FROZEN unset -> frozen (fail-closed))"),
    ("maybe", "learning mode: frozen (CR_LEARNING_FROZEN='maybe' is not recognised -> frozen (fail-closed))"),
    ("0", "learning mode: learning (CR_LEARNING_FROZEN=0 -> learning)")])
def test_the_learning_mode_is_logged_with_its_reason(monkeypatch, caplog, value, reason):
    import logging
    if value is None:
        monkeypatch.delenv("CR_LEARNING_FROZEN", raising=False)
    else:
        monkeypatch.setenv("CR_LEARNING_FROZEN", value)
    with caplog.at_level(logging.WARNING, logger="context_runtime.learning"):
        cp._log_learning_mode()
    assert [r.getMessage() for r in caplog.records if r.name == "context_runtime.learning"] == [reason]


def test_the_module_fleet_and_vibexgen_follow_the_service_mode(monkeypatch):
    """Every learner the service builds is given the mode explicitly, not left to the library's permissive default."""
    import inspect
    src = inspect.getsource(cp)
    assert "frozen=_learning_mode()[0]" in src and "fleet.learning_frozen = _learning_mode()[0]" in src
    from context_runtime.integrations.bandit import EpsilonGreedyBandit
    monkeypatch.delenv("CR_LEARNING_FROZEN", raising=False)
    assert cp._bandit_for(DEFAULT_STRATEGIES, "x.json", tenant="t").is_frozen               # service: fail closed
    assert not EpsilonGreedyBandit(DEFAULT_STRATEGIES).is_frozen                           # library: as before
    assert EpsilonGreedyBandit(DEFAULT_STRATEGIES, frozen=True).is_frozen                   # library: opt in


# ── decision ids, one outcome per decision, learned-state retention ───────────────────────────────────────────────────

def test_standard_mode_retrieval_names_no_decision(chat):
    """In the shipped default nothing can be learned or recorded, so the response is exactly as before."""
    _, client, _ = chat(STANDARD)
    r = client.post("/librechat/retrieve", json={"request": Q1}).json()
    assert "decision_id" not in r


def test_feedback_for_one_decision_counts_once(chat):
    tenant, client, _ = chat(RESEARCH, seed=False)
    did = client.post("/librechat/retrieve", json={"request": Q1}).json()["decision_id"]
    other = client.post("/librechat/retrieve", json={"request": Q1}).json()["decision_id"]
    assert did != other
    client.post("/librechat/judge", json={"request": Q1, "score": 0.6, "decision_id": did})
    for _ in range(2):
        assert client.post("/librechat/feedback", json={"request": Q1, "signal": "kept", "decision_id": did}).status_code == 200
    assert _observations(tenant) == 1                                 # not three: one decision, one reward
    with tenant.outcomes.hold(other) as entry:
        assert entry is not None and entry.applied is None           # the other decision is still pending


def test_learned_contexts_are_scoped_by_the_tenant_learning_scope(chat, monkeypatch):
    tenant, client, _ = chat(RESEARCH, seed=False)
    _converse(client)
    ref = tenant.learning_scope().ref
    assert tenant.bandit.stats and all(k.startswith(f"{ref}|") for k in tenant.bandit.stats)
    before = cp._learning_scope_for(TENANT)
    monkeypatch.setenv("CR_LEARNING_MODEL_FINGERPRINT", "model:other@1")
    after = cp._learning_scope_for(TENANT)
    assert after.model == "model:other@1" and after.ref != before.ref
    assert cp._learning_scope_for("another").ref != after.ref           # another tenant is another scope


@pytest.mark.parametrize("days", ["0", "366", "1.5", "inf", "thirty"])
def test_learned_retention_must_be_a_whole_number_of_days_up_to_a_year(chat, days):
    with pytest.raises(RuntimeError, match="CR_LEARNING_MAX_AGE_DAYS"):
        chat({**RESEARCH, "CR_LEARNING_MAX_AGE_DAYS": days}, seed=False)


def test_learned_retention_defaults_to_90_days(chat):
    tenant, _, _ = chat(RESEARCH, seed=False)
    assert tenant.bandit.max_age_s == 90 * 86400


def test_explain_keeps_the_context_key_and_shows_the_scope_beside_it(chat):
    """EXPLAIN's context_key is the context label exactly as before scoping; the learning scope is a field of its own."""
    tenant, client, _ = chat(STANDARD)
    r = client.post("/librechat/explain", json={"request": Q1}).json()
    plan = tenant.runtime.plan(Goal(text=Q1))
    assert r["context_key"] == tenant._context_label(plan, Q1) and not r["context_key"].startswith("scope:")
    assert r["scope_ref"] == tenant.learning_scope().ref
