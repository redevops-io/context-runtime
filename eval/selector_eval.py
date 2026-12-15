#!/usr/bin/env python3
"""Plan-selector evaluation on synthetic bandit feedback, driving the REAL ``BanditOptimizer``.

The existing selector is exercised only through ``BanditOptimizer.select`` and ``BanditOptimizer.learn`` (which updates the
shared ``EpsilonGreedyBandit``): nothing here re-implements its exploration, tie-breaking, priors or update rule. Other
policies can be compared under the same conditions through the small ``Policy`` interface below.

What a run is
  * ``K`` plans, ``T`` decisions. Each plan has a true mean value path ``mu[t, k]`` in [0, 1] (the scenario); a decision
    observes only the served plan's reward, ``clip(mu + noise * z, 0, 1)``.
  * Every policy sees the same ``mu``, the same reward draws, the same eligible sets and the same feedback schedule for a
    given seed (paired comparison).
  * Plans the policy has never observed are valued by the optimizer at the cost model's estimate (``PlanScore.total``).
    ``prior="measured"`` draws those estimates uniformly from [0.19, 0.49], the range measured on the real planning path
    (ContextRuntime(learning=True), default estimator and candidate generator), independently of the true values: the cost
    model is not told which plan is best. ``prior="optimistic"`` sets every estimate to 1.0 (an optimistic start).

Scenarios (base): stationary; recurring (3 regimes, switching with probability 0.005 per decision); drifting (reflected
random walk); novel (a fresh draw of plan values every 500 decisions, never recurring); many_plans (recurring, 20 plans).
Stressors, applied to the recurring scenario: subsets (each plan eligible with probability 0.7 per decision); delayed
(30% of decisions ever get feedback, after a geometric delay with mean 50); noisy (reward noise 0.3 instead of 0.1).

Measures, per sequence: regret per decision against the best ELIGIBLE plan (needs the true values, so synthetic only),
the same over the first 200 decisions (cold start), realized reward per decision, and the share of decisions logged with a
selection probability below 1.

    PYTHONPATH=. python eval/selector_eval.py --smoke
    PYTHONPATH=. python eval/selector_eval.py tune --out <dir>          # development seeds only; writes the frozen spec
    PYTHONPATH=. python eval/selector_eval.py evaluate --spec <spec> --out <dir>   # fresh seeds, after the spec is committed
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import resource
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from context_runtime.optimizer.online import BanditOptimizer
from context_runtime.types import Candidate, Goal, PlanScore, StepSpec

T_DEC = 2000
COLD = 200
BASE = ("stationary", "recurring", "drifting", "novel", "many_plans")
STRESS = ("subsets", "delayed", "noisy")
TUNE_SCENARIOS = ("stationary", "recurring")
PRIOR_RANGE = (0.19, 0.49)          # PlanScore.total on the real planning path (see the module docstring)
GOAL = Goal(text="q")

# the existing selector's settings: what the runtime constructs today, the externally proposed candidate, and the sweep
DEFAULT = {"epsilon": 0.15, "discount": 0.0}
CANDIDATE = {"epsilon": 0.02, "discount": 0.1}
SWEEP = [{"epsilon": e, "discount": d} for e in (0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3) for d in (0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0)]


# ── scenarios ───────────────────────────────────────────────────────────────────────────────────────────────────────────
def _seed(*parts) -> int:
    return zlib.crc32(json.dumps(parts).encode()) & 0x7FFFFFFF


def _regime_values(rng, regimes: int, k: int) -> np.ndarray:
    """Plan values per regime: uniform in [0.3, 0.6], one plan (a different one per regime) 0.15 above the rest."""
    v = rng.uniform(0.3, 0.6, (regimes, k))
    best = rng.permutation(k)[:regimes] if regimes <= k else rng.integers(0, k, regimes)
    for r in range(regimes):
        v[r, best[r]] = v[r].max() + 0.15
    return np.clip(v, 0.0, 1.0)


def _switching(rng, regimes: int, t: int, stay: float = 0.995) -> np.ndarray:
    reg = np.zeros(t, int)
    for i in range(1, t):
        reg[i] = reg[i - 1] if rng.random() < stay else int(rng.integers(regimes))
    return reg


@dataclass
class World:
    mu: np.ndarray                 # (T, K) true values
    rewards: np.ndarray            # (T, K) the reward a decision would observe for each plan
    eligible: list                 # per decision, the eligible plan indices
    feedback_at: np.ndarray        # (T,) decision index at which the served plan's reward arrives; -1 = never
    prior: np.ndarray              # (K,) the cost model's estimate of each plan


def world(scenario: str, seed: int, prior: str = "measured") -> World:
    rng = np.random.default_rng(seed)
    base = "recurring" if scenario in STRESS else scenario
    if base in ("stationary", "recurring", "many_plans"):
        regimes = 1 if base == "stationary" else 3
        k = 20 if base == "many_plans" else 6
        mu = _regime_values(rng, regimes, k)[_switching(rng, regimes, T_DEC)]
    elif base == "drifting":
        k = 6
        mu = np.empty((T_DEC, k))
        mu[0] = rng.uniform(0.2, 0.8, k)
        for t in range(1, T_DEC):
            x = mu[t - 1] + rng.normal(0.0, 0.01, k)
            x = np.where(x > 0.8, 1.6 - x, x)
            mu[t] = np.where(x < 0.2, 0.4 - x, x)
    elif base == "novel":
        k = 6
        mu = np.concatenate([np.repeat(_regime_values(rng, 1, k), 500, axis=0) for _ in range(T_DEC // 500)])
    else:
        raise ValueError(scenario)
    noise = 0.3 if scenario == "noisy" else 0.1
    rewards = np.clip(mu + noise * rng.standard_normal(mu.shape), 0.0, 1.0)
    if scenario == "subsets":
        mask = rng.random(mu.shape) < 0.7
        eligible = []
        for t in range(T_DEC):
            idx = np.flatnonzero(mask[t])
            eligible.append(list(idx) if len(idx) else [int(rng.integers(k))])
    else:
        eligible = [list(range(k))] * T_DEC
    feedback_at = np.arange(T_DEC)
    if scenario == "delayed":
        gets = rng.random(T_DEC) < 0.3
        delay = rng.geometric(1 / 50, T_DEC)
        feedback_at = np.where(gets, np.arange(T_DEC) + delay, -1)
    pri = np.full(k, 1.0) if prior == "optimistic" else rng.uniform(*PRIOR_RANGE, k)
    return World(mu, rewards, eligible, feedback_at, pri)


# ── policies ────────────────────────────────────────────────────────────────────────────────────────────────────────────
class Policy:
    """choose(eligible indices) -> (plan index, logged selection probability or None); feedback(plan index, reward)."""

    def choose(self, eligible: list) -> tuple[int, float | None]:
        raise NotImplementedError

    def feedback(self, k: int, reward: float) -> None:
        raise NotImplementedError


class ExistingSelector(Policy):
    """The runtime's own selector: BanditOptimizer.select / .learn, unchanged, with the plan priors as PlanScore.total."""

    def __init__(self, w: World, seed: int, epsilon: float, discount: float):
        self.opt = BanditOptimizer(None, epsilon=epsilon, discount=discount, seed=seed)
        k = w.mu.shape[1]
        self.cands = [Candidate(steps=(StepSpec(type="retrieve", params={"method": f"plan{i}"}),), model_tier="t") for i in range(k)]
        self.scores = [PlanScore(total=float(w.prior[i]), feasible=True) for i in range(k)]
        self.index = {id(c): i for i, c in enumerate(self.cands)}

    def choose(self, eligible):
        plan = self.opt.select([(self.cands[i], self.scores[i]) for i in eligible], GOAL, context="c")
        return self.index[id(plan.chosen)], plan.extra["bandit"]["p"]

    def feedback(self, k, reward):
        self.opt.learn("c", self.cands[k], float(reward))


def existing(params: dict):
    return lambda w, seed: ExistingSelector(w, seed, params["epsilon"], params["discount"])


# ── one sequence ────────────────────────────────────────────────────────────────────────────────────────────────────────
def run(factory, scenario: str, seed: int, prior: str = "measured") -> dict:
    w = world(scenario, seed, prior)
    pol = factory(w, _seed("policy", seed))
    pending: dict[int, list] = {}
    regret = np.empty(T_DEC)
    got = np.empty(T_DEC)
    p_below_one = 0
    p_missing = 0
    for t in range(T_DEC):
        for k, r in pending.pop(t, ()):
            pol.feedback(k, r)
        el = w.eligible[t]
        a, p = pol.choose(el)
        assert a in el, "a policy served an ineligible plan"
        regret[t] = w.mu[t, el].max() - w.mu[t, a]
        got[t] = w.rewards[t, a]
        if p is None:
            p_missing += 1
        elif p < 1.0:
            p_below_one += 1
        due = int(w.feedback_at[t])
        if due >= 0:
            if due == t:
                pol.feedback(a, w.rewards[t, a])
            else:
                pending.setdefault(due, []).append((a, w.rewards[t, a]))
    return {"regret": float(regret.mean()), "regret_cold": float(regret[:COLD].mean()), "reward": float(got.mean()),
            "p_below_one": p_below_one / T_DEC, "p_missing": p_missing / T_DEC}


def _job(args):
    name, params, scenario, seed, prior = args
    return name, scenario, seed, run(existing(params), scenario, seed, prior)


def run_grid(configs: dict, scenarios, seeds, prior: str, workers: int) -> dict:
    """{config name: {scenario: [per-seed result]}}, seeds in order."""
    jobs = [(n, p, s, sd, prior) for n, p in configs.items() for s in scenarios for sd in seeds]
    out: dict = {n: {s: {} for s in scenarios} for n in configs}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for n, s, sd, res in ex.map(_job, jobs, chunksize=8):
            out[n][s][sd] = res
    return {n: {s: [v[sd] for sd in seeds] for s, v in d.items()} for n, d in out.items()}


# ── statistics ──────────────────────────────────────────────────────────────────────────────────────────────────────────
def _phi(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def paired(a: list, b: list, key: str) -> dict:
    """Mean of (a - b) per sequence, a 95% interval and one-sided p-values (normal approximation to the paired t-test; with
    the 100-300 paired sequences used here it differs from Student's t in the third decimal at most)."""
    d = np.array([x[key] for x in a]) - np.array([y[key] for y in b])
    n = len(d)
    m = float(d.mean())
    se = float(d.std(ddof=1)) / math.sqrt(n) if n > 1 else float("nan")
    if not se or se != se:
        z = 0.0 if m == 0 else math.copysign(math.inf, m)
        half = 0.0
    else:
        z, half = m / se, 1.959964 * se
    return {"mean_diff": m, "ci95": [m - half, m + half], "p_lower": _phi(z), "p_higher": 1.0 - _phi(z), "n": n}


def summary(res: list, key: str) -> dict:
    v = np.array([x[key] for x in res])
    return {"mean": float(v.mean()), "se": float(v.std(ddof=1) / math.sqrt(len(v))) if len(v) > 1 else float("nan")}


def _usage() -> dict:
    self_ = resource.getrusage(resource.RUSAGE_SELF)
    kids = resource.getrusage(resource.RUSAGE_CHILDREN)
    return {"cpu_seconds": round(self_.ru_utime + self_.ru_stime + kids.ru_utime + kids.ru_stime, 1)}


def _env() -> dict:
    import subprocess
    here = Path(__file__).resolve().parent.parent
    try:
        rev = subprocess.run(["git", "-C", str(here), "rev-parse", "HEAD"], capture_output=True, text=True, encoding="utf-8", check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        rev = "unknown"
    src = (here / "context_runtime" / "optimizer" / "online.py").read_bytes()
    return {"context_runtime_rev": rev, "online_py_sha256": hashlib.sha256(src).hexdigest(), "python": platform.python_version(),
            "numpy": np.__version__, "machine": platform.machine(), "cpus": os.cpu_count()}


# ── tune: development seeds only ────────────────────────────────────────────────────────────────────────────────────────
def tune(out: Path, n_dev: int, workers: int) -> Path:
    t0 = time.time()
    seeds = [_seed("dev", i) for i in range(n_dev)]
    configs = {f"eps={c['epsilon']},disc={c['discount']}": c for c in SWEEP}
    res = run_grid(configs, TUNE_SCENARIOS, seeds, "measured", workers)
    score = {n: float(np.mean([summary(res[n][s], "regret")["mean"] for s in TUNE_SCENARIOS])) for n in configs}
    best = min(score, key=score.get)
    dname = f"eps={DEFAULT['epsilon']},disc={DEFAULT['discount']}"
    # the non-inferiority margin for the cold-start guardrail: 10% of the default's development cold-start regret
    cold_default = float(np.mean([summary(res[dname][s], "regret_cold")["mean"] for s in TUNE_SCENARIOS]))
    out.mkdir(parents=True, exist_ok=True)
    (out / "dev_results.json").write_text(json.dumps({"score": score, "results": res}, indent=1), encoding="utf-8")
    spec = {
        "version": "selector-eval/1",
        "frozen_before_evaluation": True,
        "environment": _env(),
        "decisions_per_sequence": T_DEC, "cold_start_window": COLD,
        "development": {"seeds": f"_seed('dev', i) for i < {n_dev}", "scenarios": list(TUNE_SCENARIOS), "prior": "measured",
                        "objective": "mean regret per decision, averaged over the development scenarios",
                        "grid": SWEEP, "scores": score},
        "policies": {"default": DEFAULT, "candidate": CANDIDATE, "tuned": configs[best], "tuned_name": best},
        "evaluation": {"seeds": "_seed('eval', i) for i < n_eval (never used in development)", "n_eval": 300,
                       "base_scenarios": list(BASE), "stressors": list(STRESS), "priors": ["measured", "optimistic"]},
        "criterion": {
            "comparison": "each challenger (candidate, tuned) against default, paired by seed, on the measured prior",
            "better": "lower regret, one-sided paired t-test p < 0.05 / 16 (Bonferroni: 2 challengers x 8 scenarios)",
            "worse": "higher regret, one-sided paired t-test p < 0.05 (no correction: guarding against harm)",
            "promote_if": "better in at least 3 of the 5 base scenarios, including one of drifting, novel, many_plans "
                          "(not used in development), and worse in none of the 8 scenarios",
            "cold_start_guardrail": {"metric": "regret over the first decisions (cold start window), measured prior",
                                     "non_inferiority_margin": round(0.1 * cold_default, 6),
                                     "rule": "challenger minus default must have a 95% upper bound below the margin in "
                                             "every scenario"},
            "reported_not_decisive": ["optimistic-prior results", "realized reward", "share of logged p < 1"],
        },
        "limits": ["synthetic environments: true plan values are known only because they are simulated",
                   "one selection context; real use has one per intent bucket",
                   "priors carry no information about the true values (a pessimistic case for the cost model)"],
    }
    path = out / "SPEC.json"
    path.write_text(json.dumps(spec, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    (out / "tune_usage.json").write_text(json.dumps({"wall_seconds": round(time.time() - t0, 1), **_usage(),
                                                     "sequences": len(seeds) * len(TUNE_SCENARIOS) * len(configs)}, indent=1),
                                            encoding="utf-8")
    return path


# ── evaluate: fresh seeds, after the spec is frozen ─────────────────────────────────────────────────────────────────────
def evaluate(spec_path: Path, out: Path, workers: int, extra: dict | None = None) -> dict:
    """Run the frozen comparison. ``extra`` adds named policy FACTORIES (e.g. a private comparator) under the same worlds;
    they are reported beside the existing policies and are not part of the promotion criterion."""
    t0 = time.time()
    spec_bytes = check_frozen(spec_path)
    spec = json.loads(spec_bytes)
    pol = spec["policies"]
    configs = {"default": pol["default"], "candidate": pol["candidate"], "tuned": pol["tuned"]}
    seeds = [_seed("eval", i) for i in range(spec["evaluation"]["n_eval"])]
    scen = list(spec["evaluation"]["base_scenarios"]) + list(spec["evaluation"]["stressors"])
    results = {pr: run_grid(configs, scen, seeds, pr, workers) for pr in spec["evaluation"]["priors"]}
    if extra:
        for pr in spec["evaluation"]["priors"]:
            for name, factory in extra.items():
                results[pr][name] = {s: [run(factory, s, sd, pr) for sd in seeds] for s in scen}
    crit = spec["criterion"]
    m = crit["cold_start_guardrail"]["non_inferiority_margin"]
    n_tests = 2 * len(scen)
    report: dict = {"spec_sha256": hashlib.sha256(spec_bytes).hexdigest(), "environment": _env(), "tables": {}, "decision": {}}
    for pr, res in results.items():
        tab = {}
        for s in scen:
            row = {n: {"regret": summary(res[n][s], "regret"), "regret_cold": summary(res[n][s], "regret_cold"),
                       "reward": summary(res[n][s], "reward"), "p_below_one": summary(res[n][s], "p_below_one")["mean"]}
                   for n in res}
            for n in res:
                if n != "default":
                    row[n]["vs_default"] = {"regret": paired(res[n][s], res["default"][s], "regret"),
                                            "regret_cold": paired(res[n][s], res["default"][s], "regret_cold")}
            tab[s] = row
        report["tables"][pr] = tab
    tab = report["tables"]["measured"]
    for ch in ("candidate", "tuned"):
        better = [s for s in BASE if tab[s][ch]["vs_default"]["regret"]["p_lower"] < 0.05 / n_tests]
        worse = [s for s in scen if tab[s][ch]["vs_default"]["regret"]["p_higher"] < 0.05]
        cold_fail = [s for s in scen if tab[s][ch]["vs_default"]["regret_cold"]["ci95"][1] >= m]
        unseen = any(s in better for s in ("drifting", "novel", "many_plans"))
        report["decision"][ch] = {"better_in": better, "worse_in": worse, "cold_start_guardrail_failed_in": cold_fail,
                                  "meets_criterion": len(better) >= 3 and unseen and not worse and not cold_fail}
    report["usage"] = {"wall_seconds": round(time.time() - t0, 1), **_usage(),
                       "sequences": sum(len(v) for r in results.values() for d in r.values() for v in d.values())}
    out.mkdir(parents=True, exist_ok=True)
    (out / "eval_results.json").write_text(json.dumps({"results": results}, indent=1), encoding="utf-8")
    (out / "REPORT.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return report


def check_frozen(spec_path: Path) -> bytes:
    """Return the spec's bytes after checking them against the SHA-256 committed beside it (``<spec>.sha256``), so a spec
    edited after it was frozen cannot be evaluated by mistake. A spec without that file is refused."""
    spec_bytes = spec_path.read_bytes()
    pin = spec_path.with_name(spec_path.name + ".sha256")
    if not pin.exists():
        raise SystemExit(f"{spec_path}: no committed {pin.name}; freeze the spec (commit its SHA-256) before evaluating")
    want = pin.read_text(encoding="utf-8").split()[0]
    got = hashlib.sha256(spec_bytes).hexdigest()
    if got != want:
        raise SystemExit(f"{spec_path}: SHA-256 {got} does not match the frozen {want} in {pin.name}")
    return spec_bytes


def smoke() -> None:
    check_frozen(Path(__file__).resolve().parent / "selector" / "SPEC.json")
    for s in BASE + STRESS:
        r = run(existing(DEFAULT), s, _seed("smoke", s))
        assert 0.0 <= r["regret"] <= 1.0, (s, r)
        print(f"{s:12s} regret={r['regret']:.4f} cold={r['regret_cold']:.4f} reward={r['reward']:.3f} p<1={r['p_below_one']:.2f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("phase", nargs="?", choices=("tune", "evaluate"))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--spec", type=Path)
    ap.add_argument("--dev", type=int, default=100)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args()
    if a.smoke or not a.phase:
        smoke()
    elif a.phase == "tune":
        print(tune(a.out, a.dev, a.workers))
    else:
        rep = evaluate(a.spec, a.out, a.workers)
        print(json.dumps(rep["decision"], indent=1))


if __name__ == "__main__":
    main()
