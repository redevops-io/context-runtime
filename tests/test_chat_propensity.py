"""The chat tenant's ε-greedy path logs the exact probability it served with, and off-policy estimates use only rows whose
probability is known to be right.

``EpsilonGreedyBandit`` explores uniformly over ALL its arms, the greedy one included, so with m arms the greedy arm is
served with probability 1-ε+ε/m and each other arm with ε/m (0.90 / 0.02 for ε=0.12, m=6). Chat decisions recorded before
this change carry ``p: null``: they stay unusable, and nothing reconstructs their probability.
"""
from __future__ import annotations

from collections import Counter

import pytest

from context_runtime.integrations.bandit import EpsilonGreedyBandit
from context_runtime.integrations.librechat import DEFAULT_STRATEGIES, LibreChatTenant
from context_runtime.optimizer.decision_log import DecisionLog, MemoryDecisionStore
from context_runtime.optimizer.online import (
    EXACT,
    INVALID,
    P_BASIS,
    UNAVAILABLE,
    IneligiblePropensity,
    offpolicy_estimate,
    propensity_status,
)


class _A:
    def __init__(self, key: str):
        self.key = key


ARMS = tuple(_A(k) for k in ("a", "b", "c", "d", "e", "f"))


@pytest.fixture(autouse=True)
def _learning_on(monkeypatch):
    monkeypatch.delenv("CR_LEARNING_FROZEN", raising=False)


def _old_select(b: EpsilonGreedyBandit, ctx: str):
    """``select`` as it was before ``choose`` existed, to prove the random stream is consumed identically."""
    with b._lock:
        arms = b._ctx(ctx)
        if not b.is_frozen and b._rand() < b.epsilon:
            return b.arms[int(b._rand() * len(b.arms)) % len(b.arms)]
        declared = {a.key for a in b.arms}
        best = max((k for k in arms if k in declared), key=lambda k: arms[k][1])
        return next(a for a in b.arms if a.key == best)


def _trained(seed: int = 11) -> EpsilonGreedyBandit:
    b = EpsilonGreedyBandit(ARMS, epsilon=0.12, seed=seed)
    for a, r in zip(ARMS, (0.2, 0.9, 0.3, 0.1, 0.4, 0.5), strict=True):
        b.update("ctx", a, r)                                # every arm seen once: "b" is greedy
    return b


def test_choose_draws_exactly_like_select_did():
    old, new = _trained(), _trained()
    for i in range(2000):
        ctx = "ctx" if i % 3 else "other"
        assert _old_select(old, ctx).key == new.select(ctx).key
    assert old._rng == new._rng


def test_logged_probabilities_are_the_sampling_rule_and_match_frequencies():
    b = _trained()
    seen, probs = Counter(), {}
    n = 20000
    for _ in range(n):
        c = b.choose("ctx")
        seen[c.arm.key] += 1
        assert probs.setdefault(c.arm.key, c.p) == c.p          # the same state gives the same probability every time
        assert c.greedy.key == "b"
    assert probs["b"] == pytest.approx(1 - 0.12 + 0.12 / 6)
    assert all(probs[k] == pytest.approx(0.12 / 6) for k in probs if k != "b")
    for k, p in probs.items():                                 # seeded, so deterministic; tolerance ~5 standard errors
        assert seen[k] / n == pytest.approx(p, abs=5 * (p * (1 - p) / n) ** 0.5)


def test_an_exploring_draw_that_lands_on_the_greedy_arm_still_logs_the_marginal():
    b = _trained()
    hits = [c for c in (b.choose("ctx") for _ in range(5000)) if c.mode == "explore" and c.arm.key == "b"]
    assert hits and all(c.p == pytest.approx(0.88 + 0.02) for c in hits)


def test_two_arms_sharing_a_key_split_p_candidate_but_not_p():
    arms = (_A("x"), _A("x"), _A("y"))
    b = EpsilonGreedyBandit(arms, epsilon=0.3, seed=5)
    b.update("c", arms[2], 0.1)
    b.update("c", arms[0], 0.9)
    draws = [b.choose("c") for _ in range(3000)]
    second = [c for c in draws if c.arm is arms[1]]
    assert second and all(c.p == pytest.approx(0.7 + 0.2) and c.p_candidate == pytest.approx(0.1) for c in second)
    assert all(c.p == pytest.approx(0.1) for c in draws if c.arm.key == "y")


def test_frozen_draws_nothing_and_is_certain(monkeypatch):
    b = _trained()
    rng = b._rng
    monkeypatch.setenv("CR_LEARNING_FROZEN", "1")
    c = b.choose("ctx")
    assert (c.arm.key, c.mode, c.p, c.p_candidate) == ("b", "exploit", 1.0, 1.0) and b._rng == rng


# ── the tenant's decision records ─────────────────────────────────────────────────────────────────────────────────────

def _tenant(tmp_path, **kw):
    (tmp_path / "doc.txt").write_text("Steroid profile: testosterone and cortisol measured by LC-MS/MS.", encoding="utf-8")
    store = MemoryDecisionStore()
    t = LibreChatTenant(corpus_dir=str(tmp_path), decision_log=DecisionLog(store, tenant="t", salt="s"), **kw)
    return t, store


def test_learning_mode_records_the_exact_probability(tmp_path):
    t, store = _tenant(tmp_path, bandit=EpsilonGreedyBandit(DEFAULT_STRATEGIES, epsilon=0.12, seed=3))
    q = "steroid profile testosterone results"
    served = []
    for _ in range(600):
        ctx = t.retrieve(q)
        served.append(ctx.strategy.key)
    decisions = [r for r in store.records() if r["kind"] == "decision"]
    assert len(decisions) == 600
    m = len(DEFAULT_STRATEGIES)
    for d in decisions:
        assert d["propensity_status"] == EXACT and d["p_basis"] == P_BASIS and propensity_status(d) == "valid"
        assert d["mode"] in ("explore", "exploit") and d["p"] == d["p_candidate"]
        assert d["p"] in (pytest.approx(1 - 0.12 + 0.12 / m, abs=1e-6), pytest.approx(0.12 / m, abs=1e-6))
    # nothing was learned, so the greedy arm never moved: its logged p and its served share agree
    greedy = {d["arm"] for d in decisions if d["p"] > 0.5}
    assert len(greedy) == 1
    share = served.count(greedy.pop()) / len(served)
    assert share == pytest.approx(1 - 0.12 + 0.12 / m, abs=0.05)


def test_fixed_and_frozen_records_are_exact_and_certain(tmp_path, monkeypatch):
    t, store = _tenant(tmp_path, fixed_strategy=DEFAULT_STRATEGIES[1])
    t.retrieve("steroid profile")
    monkeypatch.setenv("CR_LEARNING_FROZEN", "1")
    t2, store2 = _tenant(tmp_path)
    t2.retrieve("steroid profile")
    for st, mode in ((store, "fixed"), (store2, "exploit")):
        (d,) = [r for r in st.records() if r["kind"] == "decision"]
        assert (d["mode"], d["p"], d["propensity_status"], propensity_status(d)) == (mode, 1.0, EXACT, "valid")


# ── ineligible rows are refused by the estimator ──────────────────────────────────────────────────────────────────────

HISTORICAL_CHAT = {"context": "c", "arm": "bm25:k3:norr", "reward": 0.8, "mode": "bandit", "p": None, "p_basis": None}


@pytest.mark.parametrize("row, status", [
    (HISTORICAL_CHAT, "missing"),                                                         # chat before this change
    ({"context": "c", "arm": "x", "reward": 1, "p": 0.5, "p_basis": P_BASIS, "propensity_status": UNAVAILABLE}, "missing"),
    ({"context": "c", "arm": "x", "reward": 1, "p": 0.5, "p_basis": P_BASIS, "propensity_status": INVALID}, "invalid"),
    ({"context": "c", "arm": "x", "reward": 1, "p": 0.5, "p_basis": P_BASIS, "propensity_status": "ESTIMATED"}, "invalid"),
    ({"context": "c", "arm": "x", "reward": 1, "p": 0.5, "propensity_status": EXACT}, "invalid"),   # no basis: per what?
    ({"context": "c", "arm": "x", "reward": 1, "p": 0.0, "p_basis": P_BASIS}, "invalid"),
    ({"context": "c", "arm": "x", "reward": 1, "p": 1.5, "p_basis": P_BASIS}, "invalid"),
    ({"context": "c", "arm": "x", "reward": 1, "p": float("nan"), "p_basis": P_BASIS}, "invalid"),
    ({"context": "c", "arm": "x", "reward": 1, "p": 0.5, "p_basis": P_BASIS, "propensity_status": EXACT}, "valid"),
    ({"context": "c", "arm": "x", "reward": 1, "p": 0.5, "p_basis": P_BASIS, "propensity_status": ""}, "valid"),
])
def test_propensity_status_of_recorded_rows(row, status):
    assert propensity_status(row) == status


def test_ips_and_snips_refuse_or_exclude_ineligible_rows():
    good = [{"context": "c", "arm": "x", "reward": 0.4, "p": 0.9, "p_basis": P_BASIS, "propensity_status": EXACT},
            {"context": "c", "arm": "y", "reward": 0.8, "p": 0.1, "p_basis": P_BASIS, "propensity_status": EXACT}]
    bad = [HISTORICAL_CHAT,
           {"context": "c", "arm": "y", "reward": 0.0, "p": 0.1, "p_basis": P_BASIS, "propensity_status": INVALID}]
    est = offpolicy_estimate(good + bad)                                  # default: excluded and counted
    assert est.used == 2 and est.skipped == {"invalid": 1, "missing": 1}
    assert est.values["c"]["y"][1] == pytest.approx(0.8)                  # the INVALID 0.0 did not pull it down
    with pytest.raises(IneligiblePropensity) as e:
        offpolicy_estimate(good + bad, on_ineligible="refuse")
    assert e.value.skipped == {"invalid": 1, "missing": 1}
    assert offpolicy_estimate(good, on_ineligible="refuse").used == 2    # a clean log is estimated
    with pytest.raises(ValueError):
        offpolicy_estimate(good, include="all", on_ineligible="refuse")
    with pytest.raises(ValueError):
        offpolicy_estimate(good, on_ineligible="ignore")


def test_chat_records_feed_snips_and_recover_the_arm_values(tmp_path):
    """Join the tenant's own decision records with per-arm rewards: SNIPS over EXACT rows gives back each arm's value,
    and the pre-change form of the same records (p: null) is refused outright."""
    t, store = _tenant(tmp_path, bandit=EpsilonGreedyBandit(DEFAULT_STRATEGIES, epsilon=0.5, seed=9))
    value = {s.key: round(0.1 + 0.12 * i, 2) for i, s in enumerate(DEFAULT_STRATEGIES)}
    for _ in range(400):
        t.retrieve("steroid profile testosterone results")
    rows = [{"context": "c", "arm": d["arm"], "reward": value[d["arm"]], "p": d["p"], "p_basis": d["p_basis"],
             "propensity_status": d["propensity_status"]} for d in store.records() if d["kind"] == "decision"]
    est = offpolicy_estimate(rows, on_ineligible="refuse")
    assert est.used == 400
    for arm, (_, v) in est.values["c"].items():
        assert v == pytest.approx(value[arm])
    legacy = [{**r, "p": None, "p_basis": None, "propensity_status": None, "mode": "bandit"} for r in rows]
    with pytest.raises(IneligiblePropensity):
        offpolicy_estimate(legacy, on_ineligible="refuse")
