"""The learning kill switch (CR_LEARNING_FROZEN=1) stops every learning path, each tested with the switch on and off.

Before this, calibration rows and the chat tenant's passage judge were gated by the caller's credential only, so a frozen
tenant serving the control-plane key still wrote learning input; the cost-model statistics kept learning on
ContextRuntime.execute; a frozen bandit could still write its policy and ledger; the background job still ran the judge
for nothing; and with CR_FROZEN_POLICY=default the vibexgen planner and the module fleet still read their learned files.
"""
from __future__ import annotations

import json

import pytest

from context_runtime import ContextRuntime
from context_runtime.adapters.store_inmemory import InMemoryStore
from context_runtime.costmodel.estimators import HeuristicEstimator
from context_runtime.integrations.bandit import EpsilonGreedyBandit
from context_runtime.integrations.calibration import CalibrationLog
from context_runtime.integrations.librechat import DEFAULT_STRATEGIES, LibreChatTenant
from context_runtime.integrations.vibexgen import VibexgenPlanner

DOCS = [{"chunk_id": "d::0", "filename": "d.md", "text": "a contextual bandit balances exploration and exploitation",
         "created_at": None}]
Q = "What is a contextual bandit?"


@pytest.fixture(params=[True, False], ids=["frozen", "learning"])
def frozen(request, monkeypatch):
    if request.param:
        monkeypatch.setenv("CR_LEARNING_FROZEN", "1")
    else:
        monkeypatch.delenv("CR_LEARNING_FROZEN", raising=False)
    return request.param


def _rows(path) -> int:
    return len(path.read_text(encoding="utf-8").splitlines()) if path.exists() else 0


def test_calibration_rows_follow_the_kill_switch(tmp_path, frozen):
    """Before: a frozen tenant refused the bandit update but still wrote a calibration row."""
    log = tmp_path / "calib.jsonl"
    judged = []

    def passage_judge(request, hits):
        judged.append(request)
        return [1.0 for _ in hits]

    t = LibreChatTenant(retriever=InMemoryStore(DOCS), strategies=DEFAULT_STRATEGIES, calib_log=CalibrationLog(log),
                        passage_judge=passage_judge)
    ctx = t.retrieve(Q)
    t.annotate_relevance(Q, ctx.hits)
    t.record_judgment(Q, 0.8)
    assert _rows(log) == (0 if frozen else 1)
    assert len(judged) == (0 if frozen else 1)                       # no passage-judge model call while frozen
    assert t.bandit.refused_while_frozen == (1 if frozen else 0)


def test_calibration_log_refuses_any_caller_while_frozen(tmp_path, frozen):
    log = CalibrationLog(tmp_path / "calib.jsonl")
    log.append("hybrid", "conceptual", 0.9, [{"chunk_id": "c", "score": 0.5, "rel": None}])
    assert _rows(tmp_path / "calib.jsonl") == (0 if frozen else 1)
    assert log.refused_while_frozen == (1 if frozen else 0)


def test_cost_model_statistics_follow_the_kill_switch_on_execute(tmp_path, frozen):
    est = HeuristicEstimator(stats_path=str(tmp_path / "costmodel_stats.json"))
    rt = ContextRuntime.default(DOCS, estimator=est, learning=True)
    rt.run(Q)
    assert est.stats.samples() == (0 if frozen else 1)
    assert (tmp_path / "costmodel_stats.json").exists() is (not frozen)
    observed = sum(int(v[0]) for arms in rt.optimizer.bandit.stats.values() for v in arms.values())
    assert observed == (0 if frozen else 1)


def _legacy_policy(path) -> bytes:
    """A policy learned before the ledger existed: the first unfrozen open writes its baseline."""
    from context_runtime.learning import state
    data = state.dumps(state.header("bandit-policy", {"learner": "EpsilonGreedyBandit"}),
                       json.dumps({"conceptual": {s.key: [5, 0.5] for s in DEFAULT_STRATEGIES}})).encode()
    path.write_bytes(data)
    return data


def test_a_frozen_bandit_writes_nothing_at_start_up_or_on_save(tmp_path, frozen):
    policy = tmp_path / "policy.json"
    data = _legacy_policy(policy)
    b = EpsilonGreedyBandit(DEFAULT_STRATEGIES, persist_path=str(policy))
    b.save()
    b.update("conceptual", DEFAULT_STRATEGIES[0], 0.9)
    ledger = tmp_path / "policy.json.ledger.jsonl"
    if frozen:
        assert policy.read_bytes() == data and not ledger.exists()
        assert b.refused_while_frozen == 1
    else:
        assert policy.read_bytes() != data and [json.loads(x)["op"] for x in ledger.read_text(encoding="utf-8").splitlines()] == ["baseline", "update"]


def test_reading_and_selection_still_work_while_frozen(tmp_path, frozen):
    """Frozen mode still serves: what was learned decides, without exploring."""
    policy = tmp_path / "policy.json"
    _legacy_policy(policy)
    b = EpsilonGreedyBandit(DEFAULT_STRATEGIES, epsilon=1.0, persist_path=str(policy))
    picks = {b.select("conceptual").key for _ in range(20)}
    assert (picks == {DEFAULT_STRATEGIES[0].key}) is frozen           # frozen: the greedy arm every time


# ── the control plane ──

pytest.importorskip("fastapi")
from context_runtime.control_plane import app as cp  # noqa: E402
from context_runtime.optimizer.decision_log import DecisionLog, MemoryDecisionStore  # noqa: E402


class _Req:
    def __init__(self, *texts):
        from context_runtime.control_plane.app import ChatMessage
        self.model = "t"
        self.messages = [ChatMessage(role="user", content=x) for x in texts]


def _tenant_with_counting_judge(decision_log=None):
    calls = []

    def judge(request, context, hits):
        calls.append(request)
        return 0.7

    t = LibreChatTenant(retriever=InMemoryStore(DOCS), strategies=DEFAULT_STRATEGIES, judge=judge, decision_log=decision_log)
    return t, calls


def test_background_learning_does_nothing_while_frozen_without_records(frozen, monkeypatch):
    monkeypatch.setattr(cp, "_shim_seen", {})
    t, calls = _tenant_with_counting_judge()
    ctx = t.retrieve(Q)
    cp._learn_in_background(t, _Req(Q), Q, ctx)
    assert len(calls) == (0 if frozen else 1)                        # no judge call while frozen
    assert t.bandit.refused_while_frozen == 0                        # nothing even reached the learner
    assert sum(int(v[0]) for arms in t.bandit.stats.values() for v in arms.values()) == (0 if frozen else 1)


def test_background_learning_keeps_evaluation_records_while_frozen(frozen, monkeypatch):
    """Evaluation records are the documented exception: the judged outcome is recorded, nothing is learned."""
    monkeypatch.setattr(cp, "_shim_seen", {})
    store = MemoryDecisionStore()
    t, calls = _tenant_with_counting_judge(DecisionLog(store))
    ctx = t.retrieve(Q)
    cp._learn_in_background(t, _Req(Q), Q, ctx)
    assert len(calls) == 1
    assert [r["kind"] for r in store.records()] == ["decision", "outcome"]
    observed = sum(int(v[0]) for arms in t.bandit.stats.values() for v in arms.values())
    assert observed == (0 if frozen else 1) and t.bandit.refused_while_frozen == (1 if frozen else 0)


STANDARD = {"CR_LEARNING_FROZEN": "1", "CR_FROZEN_POLICY": "default"}


@pytest.mark.parametrize("env", [STANDARD, {**STANDARD, "CR_FROZEN_POLICY": "learned"}, {"CR_LEARNING_FROZEN": "0"}],
                         ids=["frozen-default", "frozen-learned", "learning"])
def test_vibex_and_fleet_read_learned_files_only_when_the_mode_allows(env, monkeypatch, tmp_path):
    for name in ("CR_LEARNING_FROZEN", "CR_FROZEN_POLICY"):
        monkeypatch.delenv(name, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(cp.fleet, "home", tmp_path)
    reads = not (env == STANDARD)
    from context_runtime.learning import state
    (tmp_path / "vibex_bandit.json").write_text(
        state.dumps(state.header("bandit-policy", {"learner": "EpsilonGreedyBandit"}), json.dumps({"ctx": {"x": [9, 0.9]}})),
        encoding="utf-8")
    path = cp._learned_state_file("vibex_bandit.json")
    assert (path is not None) is reads
    planner = VibexgenPlanner(runtime=cp.fleet.runtime, persist_path=path)
    assert (planner.bandit.stats != {}) is reads

    from context_runtime.control_plane.fleet import Fleet
    from context_runtime.control_plane.registry import Registry
    from context_runtime.tools.base import local_trusted_authorizer, set_default_authorizer
    set_default_authorizer(local_trusted_authorizer(plane="test_kill_switch_everywhere"))   # reset by the conftest
    fleet = Fleet(Registry.load(), home=str(tmp_path), runtime=cp.fleet.runtime, privileged=True)
    fleet.learned_state = not cp._frozen_serves_default()
    name = next(iter(fleet._names()))
    fleet.up(name)
    assert (fleet.tenants[name].bandit.persist_path is not None) is reads


def test_the_module_level_learners_use_the_mode_helpers():
    """The service builds vibex and the fleet flag from the same helpers the chat tenants use."""
    import inspect
    src = inspect.getsource(cp)
    assert 'bandit=_bandit_for(_VIBEX_CHAINS, "vibex_bandit.json"' in src and "_learned_state_file(name)" in src
    assert "fleet.learned_state = not _frozen_serves_default()" in src


# ── the service as deployed: the mode is decided before any module tenant is stood up ──────────────────────────────────
_IMPORT_AS_DEPLOYED = r"""
import json, sys
from context_runtime.tools.base import local_trusted_authorizer, set_default_authorizer
set_default_authorizer(local_trusted_authorizer(plane="test-import-as-deployed"))   # the plane a deployment installs
import context_runtime.control_plane.app as cp
seen = {n: {"persist_path": t.bandit.persist_path, "learned": bool(t.bandit.stats)} for n, t in cp.fleet.tenants.items()}
for n, t in cp.fleet.tenants.items():       # outside any request, as the chatops gateway or a background dispatch would
    picks = set()
    for _ in range(20):
        arm = t.bandit.select("ctx")
        picks.add(arm.key)
        t.bandit.update("ctx", arm, 1.0)
    seen[n]["picks"] = len(picks)
    seen[n]["after"] = {k: v for k, v in t.bandit.stats.get("ctx", {}).items() if v[0]}
print(json.dumps({"tenants": seen, "privileged": cp.fleet.privileged}))
"""


def _import_as_deployed(tmp_path, env: dict[str, str]) -> dict:
    """Import the control plane in a fresh process with ``env`` and a state directory of its own, as a deployment does."""
    import os
    import subprocess
    import sys
    from pathlib import Path
    repo = str(Path(__file__).resolve().parent.parent)
    # what the interpreter itself needs on each platform (Windows finds the home directory through USERPROFILE)
    keep = {k: os.environ[k] for k in ("PATH", "HOME", "TMPDIR", "SYSTEMROOT", "USERPROFILE", "HOMEDRIVE", "HOMEPATH",
                                       "APPDATA", "LOCALAPPDATA", "TEMP", "TMP") if k in os.environ}
    proc = subprocess.run([sys.executable, "-c", _IMPORT_AS_DEPLOYED], capture_output=True, text=True, encoding="utf-8",
                          env={**keep, "PYTHONPATH": repo, "CONTEXT_RUNTIME_HOME": str(tmp_path), **env}, timeout=300,
                          check=False)
    assert proc.returncode == 0, proc.stderr[-3000:]
    return json.loads(proc.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("env, reads", [
    (STANDARD, False),                                              # the deployed demo
    ({}, False),                                                    # nothing set: frozen, fixed default (fail closed)
    ({"CR_LEARNING_FROZEN": "1", "CR_FROZEN_POLICY": "learned"}, True),
    ({"CR_LEARNING_FROZEN": "garbage", "CR_FROZEN_POLICY": "learned"}, True),
], ids=["standard", "unset", "frozen-learned", "garbage-learned"])
def test_the_service_imported_as_deployed_reads_and_writes_no_module_policy(tmp_path, env, reads):
    """The module fleet is stood up at import, and it must already know the mode then. An unapproved, versioned policy for
    every module on disk is not loaded and not written, at import or when the bandits are driven outside a request (as
    the chatops gateway and background dispatches do): frozen bandits do not explore and learn nothing."""
    from context_runtime.control_plane.registry import Registry
    from context_runtime.learning import state
    names = [m.name for m in Registry.load()]
    bandits = tmp_path / "bandits"
    bandits.mkdir()
    for n in names:
        (bandits / f"{n}.json").write_text(state.dumps(state.header("bandit-policy", {"learner": "EpsilonGreedyBandit",
                                                                                      "tenant": n}),
                                                       json.dumps({"ctx": {"x": [9, 0.9]}})), encoding="utf-8")
    before = {p.name: p.read_bytes() for p in bandits.iterdir()}

    got = _import_as_deployed(tmp_path, env)

    assert got["privileged"] and set(got["tenants"]) == set(names)
    for name, t in got["tenants"].items():
        assert (t["persist_path"] is not None) is reads, name     # a learned file only where CR_FROZEN_POLICY=learned
        assert t["learned"] is False, name                       # never loaded: unapproved
        assert t["after"] == {}, name                            # frozen outside a request too: nothing learned
        assert t["picks"] == 1, name                             # and no exploration: the same arm every time
    assert {p.name: p.read_bytes() for p in bandits.iterdir()} == before     # no file written, no ledger beside them
