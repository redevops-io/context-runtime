"""Inspection is read only: EXPLAIN, plan and simulate never change what a learner holds or what it will do next.

Before this, ``ContextRuntime.explain``/``plan``/``simulate`` called the online optimizer's ``select``: each call drew from
its random generator (so the next real decision changed), could come back as an exploratory pick labelled as the plan, and
logged a decision for a plan nobody executed. ``LibreChatTenant.explain`` did the same through its bandit, and reading a
learned value created the context it read. EXPLAIN ANALYZE fed its measuring run back into the learner.

Each test takes a byte-for-byte picture of every piece of learner state (random generators, learned values, registered
arms, counters, cost-model statistics, decision records, calibration rows, files on disk), inspects many times, and
checks the picture is unchanged and that the next real decisions are exactly those of an identical twin that was never
inspected.
"""
from __future__ import annotations

import json

from context_runtime import ContextRuntime
from context_runtime.adapters.store_inmemory import InMemoryStore
from context_runtime.costmodel.estimators import HeuristicEstimator
from context_runtime.integrations.bandit import EpsilonGreedyBandit
from context_runtime.integrations.calibration import CalibrationLog
from context_runtime.integrations.librechat import DEFAULT_STRATEGIES, LibreChatTenant
from context_runtime.optimizer.decision_log import DecisionLog, MemoryDecisionStore
from context_runtime.optimizer.online import BanditOptimizer, propensity_status
from context_runtime.quality import QualityLedger

DOCS = [
    {"chunk_id": "d1", "filename": "d1.md", "text": "reciprocal rank fusion blends rankings from several retrievers",
     "created_at": None},
    {"chunk_id": "d2", "filename": "d2.md", "text": "the deploy failed after the migration because the schema changed",
     "created_at": "2026-01-02T00:00:00Z"},
    {"chunk_id": "d3", "filename": "d3.md", "text": "a contextual bandit balances exploration and exploitation",
     "created_at": None},
]
GOALS = ("What is reciprocal rank fusion?", "Why did the deploy fail after the migration?",
         "What is a contextual bandit?", "Summarize and compare the rollback and the root cause")


def _runtime(tmp_path, name: str):
    home = tmp_path / name
    home.mkdir()
    est = HeuristicEstimator(stats_path=str(home / "costmodel_stats.json"))
    store = MemoryDecisionStore()
    bandit = EpsilonGreedyBandit(arms=(), epsilon=0.3, persist_path=str(home / "policy.json"))
    opt = BanditOptimizer(est, bandit=bandit, decision_log=DecisionLog(store, shadow=[{"name": "eps-0.05", "epsilon": 0.05}]))
    rt = ContextRuntime.default(DOCS, estimator=est, optimizer=opt, learning=True)
    return rt, store, home


def _files(home) -> dict:
    return {p.name: p.read_bytes() for p in sorted(home.iterdir()) if p.is_file()}


def _runtime_state(rt, store, home) -> str:
    """Every piece of state a learner keeps, serialized: a difference in any of it is a difference in the string."""
    opt, b = rt.optimizer, rt.optimizer.bandit
    return json.dumps({
        "stats": b.stats, "bandit_rng": b._rng, "optimizer_rng": opt._rng, "arms": [a.key for a in b.arms],
        "known": sorted(opt._known), "refused": b.refused_while_frozen, "ledger_seq": b._seq,
        "costmodel": {f: vars(a) for f, a in rt.estimator.stats._accum.items()},
        "decision_records": store.records(), "shadow_rng": repr(opt.decision_log._shadow_rng.getstate()),
        "files": {k: v.decode("utf-8", "replace") for k, v in _files(home).items()},
    }, sort_keys=True, default=str)


def _inspect_runtime(rt, times: int = 15) -> list:
    plans = []
    for _ in range(times):
        for g in GOALS:
            plans.append(rt.explain(g).chosen)
            plans.append(rt.plan(g))
            rt.simulate(g)
    plans.append(rt.explain(GOALS[0], analyze=True).chosen)      # EXPLAIN ANALYZE executes, and learns nothing from it
    return plans


def _decisions(rt, n: int) -> list:
    out = []
    for i in range(n):
        b = rt.run(GOALS[i % len(GOALS)]).plan.extra["bandit"]
        out.append((b["context"], b["arm"], b["mode"], b["p"], b["p_candidate"]))
    return out


def test_runtime_inspection_leaves_every_learner_byte_identical(tmp_path):
    rt, store, home = _runtime(tmp_path, "inspected")
    _decisions(rt, 12)                                            # learned state worth protecting
    before = _runtime_state(rt, store, home)
    _inspect_runtime(rt)
    assert _runtime_state(rt, store, home) == before


def test_runtime_next_real_decisions_are_unchanged_by_inspection(tmp_path):
    rt, store, home = _runtime(tmp_path, "inspected")
    twin, twin_store, twin_home = _runtime(tmp_path, "never-inspected")
    assert _decisions(rt, 12) == _decisions(twin, 12)
    _inspect_runtime(rt)
    after = _decisions(rt, 40)
    assert after == _decisions(twin, 40)
    assert any(mode == "explore" for _, _, mode, _, _ in after)   # the real path still explores
    assert rt.optimizer.bandit.stats == twin.optimizer.bandit.stats
    assert len(store.records()) == len(twin_store.records())


def test_runtime_inspection_is_labelled_and_never_an_exploratory_draw(tmp_path):
    rt, _, _ = _runtime(tmp_path, "labels")
    _decisions(rt, 12)
    for plan in _inspect_runtime(rt, times=10):
        b = plan.extra["bandit"]
        assert b["mode"] == "inspect" and b["executed"] is False
        assert b["explores"] is True                               # learning is on: a real decision could explore
        assert propensity_status(b) == "missing"                   # never usable as a logged decision
        assert "decision_id" not in b
        assert all(why.startswith("not executed") or not why.startswith("not selected") for _, why in plan.rejected)
    # what inspection shows is the greedy candidate: the one a non-exploring decision serves
    greedy = rt.plan(GOALS[0]).chosen
    rt.optimizer.bandit.epsilon = 0.0
    assert rt.decide(GOALS[0]).chosen == greedy


def test_frozen_runtime_inspection_says_it_would_not_explore(tmp_path, monkeypatch):
    rt, _, _ = _runtime(tmp_path, "frozen")
    _decisions(rt, 8)
    monkeypatch.setenv("CR_LEARNING_FROZEN", "1")
    b = rt.plan(GOALS[1]).extra["bandit"]
    assert b["frozen"] is True and b["explores"] is False
    assert rt.decide(GOALS[1]).chosen == rt.plan(GOALS[1]).chosen  # frozen: what is shown is what is served


def test_static_optimizer_inspection_writes_no_plan_cache_entry():
    """The default (knapsack) runtime has no learner, so plan() shows what decide() serves. Inspection still writes
    nothing: only a decision is cached, and an inspection may read what a decision cached."""
    rt = ContextRuntime.default(DOCS)
    for g in GOALS:
        first = rt.plan(g)
        rt.explain(g)
        rt.simulate(g)
        assert rt.plan(g).cache != "hit" and "bandit" not in first.extra
    assert rt.plan_cache._store == {}
    shown = rt.plan(GOALS[0])
    assert rt.decide(GOALS[0]).chosen == shown.chosen               # no learner: what is shown is what is served
    assert len(rt.plan_cache._store) == 1 and rt.plan(GOALS[0]).cache == "hit"
    store = dict(rt.plan_cache._store)
    rt.plan(GOALS[0]), rt.explain(GOALS[0]), rt.simulate(GOALS[0])
    assert rt.plan_cache._store == store


def test_learning_from_an_inspection_plan_is_refused(tmp_path):
    """plan() -> build_context -> execute on a learning runtime would credit a reward to an arm the policy never drew.
    It is refused before anything runs; a plan from decide() learns as before."""
    import pytest

    from context_runtime.optimizer.online import NotADecision
    rt, store, home = _runtime(tmp_path, "rt")
    goal = GOALS[0]
    inspected = rt.plan(goal)
    before = _runtime_state(rt, store, home)
    with pytest.raises(NotADecision):
        rt.execute(rt.build_context(inspected, rt._coerce_goal(goal, None, None)))
    with pytest.raises(NotADecision):
        rt.optimizer.learn_from_plan(inspected, 1.0)
    assert _runtime_state(rt, store, home) == before
    rt.execute(rt.build_context(inspected, rt._coerce_goal(goal, None, None)), learn=False)   # measuring only: allowed
    assert _runtime_state(rt, store, home) == before
    decided = rt.decide(goal)
    rt.execute(rt.build_context(decided, rt._coerce_goal(goal, None, None)))
    assert _runtime_state(rt, store, home) != before


def test_bandit_reads_create_nothing():
    b = EpsilonGreedyBandit(DEFAULT_STRATEGIES, epsilon=0.5)
    b.update("known", DEFAULT_STRATEGIES[2], 0.9)
    stats, rng = json.dumps(b.stats), b._rng
    assert b.value("never-seen", DEFAULT_STRATEGIES[0].key) == (0, b.optimistic)
    assert b.greedy("never-seen") == DEFAULT_STRATEGIES[0]
    assert b.greedy("known") == DEFAULT_STRATEGIES[0]               # unseen arms are optimistic (1.0 > 0.9)
    assert json.dumps(b.stats) == stats and b._rng == rng
    try:
        b.value("known", "not-an-arm")
        raise AssertionError("an undeclared arm must raise KeyError")
    except KeyError:
        pass


def test_greedy_is_the_arm_select_exploits():
    import random
    rnd = random.Random(3)
    b = EpsilonGreedyBandit(DEFAULT_STRATEGIES, epsilon=0.0)
    for _ in range(200):
        ctx = f"c{rnd.randrange(4)}"
        b.update(ctx, DEFAULT_STRATEGIES[rnd.randrange(len(DEFAULT_STRATEGIES))], rnd.random())
        assert b.greedy(ctx) == b.select(ctx)


# ── the chat tenant ──

def _tenant(tmp_path, name: str) -> tuple[LibreChatTenant, dict]:
    home = tmp_path / name
    home.mkdir()
    store = MemoryDecisionStore()
    t = LibreChatTenant(retriever=InMemoryStore(DOCS), strategies=DEFAULT_STRATEGIES,
                        persist_path=str(home / "librechat_bandit.json"),
                        calib_log=CalibrationLog(str(home / "calib.jsonl")),
                        quality_ledger=QualityLedger(path=str(home / "quality.json")),
                        decision_log=DecisionLog(store))
    return t, {"home": home, "store": store}


def _tenant_state(t: LibreChatTenant, extra: dict) -> str:
    q = t.quality_ledger
    return json.dumps({
        "stats": t.bandit.stats, "rng": t.bandit._rng, "refused": t.bandit.refused_while_frozen, "seq": t.bandit._seq,
        "quality": q._m, "quality_gen": q._gen, "decisions": extra["store"].records(),
        # the decisions still open for an outcome, what each has received and applied, and the text -> decision map
        "open_outcomes": {d: [p.at, p.outcomes, p.applied, p.observed_once] for d, p in t.outcomes._open.items()},
        "by_text": dict(t._by_text),
        # the observations a retraction can still take out, and each context's age for retention
        "live": list(t.bandit._live.items()), "touched": t.bandit._touched, "stale": t.bandit.stale_retractions,
        "plan_cache": sorted(repr(k) for k in getattr(t.runtime.plan_cache, "_store", {})),
        "files": {k: v.decode("utf-8", "replace") for k, v in _files(extra["home"]).items()},
    }, sort_keys=True, default=str)


def _chat(t: LibreChatTenant, n: int) -> list:
    out = []
    for i in range(n):
        q = GOALS[i % len(GOALS)]
        ctx = t.retrieve(q)
        t.record_judgment(q, 0.2 + 0.6 * ((i * 7) % 5) / 4)
        out.append(ctx.strategy.key)
    return out


def _inspect_tenant(t: LibreChatTenant, times: int = 10) -> list:
    out = []
    for _ in range(times):
        for g in (*GOALS, "Which schema change was never asked about?"):     # also a goal no turn has served
            out.append(t.explain(g))
            t.compare(g)
            t.suggest(g)
            t.policy()
    return out


def test_chat_explain_leaves_the_tenant_byte_identical(tmp_path):
    t, extra = _tenant(tmp_path, "inspected")
    _chat(t, 12)
    before = _tenant_state(t, extra)
    _inspect_tenant(t)
    assert _tenant_state(t, extra) == before


def test_chat_next_real_selections_are_unchanged_by_explain(tmp_path):
    t, _ = _tenant(tmp_path, "inspected")
    twin, _ = _tenant(tmp_path, "never-inspected")
    assert _chat(t, 12) == _chat(twin, 12)
    _inspect_tenant(t)
    assert _chat(t, 40) == _chat(twin, 40)
    assert t.bandit.stats == twin.bandit.stats and t.bandit._rng == twin.bandit._rng


def test_chat_explain_shows_what_would_be_served_not_a_draw(tmp_path):
    t, _ = _tenant(tmp_path, "labels")
    _chat(t, 12)
    for ex in _inspect_tenant(t, times=5):
        d = ex["decision"]
        assert d["executed"] is False and d["selection"] == "greedy" and d["explores"] is True
        assert d["chosen"]["key"] == t.bandit.greedy(ex["context_key"]).key
        assert [c["status"] for c in d["candidates"]].count("would be served") == 1
        assert all(c["status"] == "not executed" for c in d["candidates"] if not c["chosen"])


def test_chat_explain_while_frozen_or_fixed(tmp_path, monkeypatch):
    t, extra = _tenant(tmp_path, "frozen")
    _chat(t, 8)
    monkeypatch.setenv("CR_LEARNING_FROZEN", "1")
    before = _tenant_state(t, extra)
    d = t.explain(GOALS[0])["decision"]
    assert _tenant_state(t, extra) == before
    assert d["explores"] is False and d["chosen"]["key"] == t.retrieve(GOALS[0]).strategy.key   # shown == served
    fixed = LibreChatTenant(retriever=InMemoryStore(DOCS), strategies=DEFAULT_STRATEGIES,
                            fixed_strategy=DEFAULT_STRATEGIES[2])
    d = fixed.explain(GOALS[0])["decision"]
    assert d["selection"] == "fixed" and d["explores"] is False and d["chosen"]["key"] == DEFAULT_STRATEGIES[2].key
