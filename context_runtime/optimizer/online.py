"""Online-learning optimizer — Generation 4 (Whitepaper v3).

Generations 1-2 pick the plan with the best *estimated* cost/quality. But estimates go stale, so a
Gen-4 planner must **explore**: it treats plan selection as a tabular bandit keyed by the intent-bucket string,
refined by measured reward. Selection balances exploitation (the best learned plan) against exploration (trying
alternatives), and every choice records its selection probability so alternatives can be evaluated off-policy — the
cheapest exploration tier.

Unseen plans and learned values are never compared on one axis. The cost model's ``PlanScore.total`` is a utility on
its own scale (roughly -3.4 to 1.7), and it is not an optimistic prior; a learned value is a mean reward
(``DefaultReward`` is in [0, 1]). Comparing them made the first plan observed beat every unseen one, so greedy locked
onto it. The greedy rule (``_arm_value``) is therefore lexicographic:

  • learning: **forced initial exploration**. A plan without a reward that has been served fewer than
    ``forced_attempts`` times in the context (default ``FORCED_ATTEMPTS``) is tried before any other, best cost-model
    score first. A plan with a reward is ranked by its learned mean. A plan served ``forced_attempts`` times without a
    reward (its execution failed, its reward was not recorded, or the rewards have not arrived) ranks below both, by
    cost-model score, so a plan that never yields a reward is not served greedily forever; when a reward arrives it is
    ranked by it. The cost model orders untried plans; rewards alone order rewarded ones.
  • frozen (the kill switch): nothing more will be learned, so trying an unseen plan teaches nothing.
    Plans with a reward rank above plans without, by learned mean; with no reward at all the cost model decides,
    exactly as before. A frozen selection counts no attempt.

The greedy plan is a deterministic function of the state (rewards and attempts), so the logged probabilities (1-ε for
it, ε/(m-1) for each other eligible plan) stay exact. Attempts are counted in memory, per context and plan.

Layered exploration (paper's "cheapest form that answers the question"):
  • Tier 1 — off-policy evaluation: score alternative plans from executions already observed, using the
    logged selection probabilities (``offpolicy_values``). Zero user-facing latency.
  • Tier 2 — shadow execution: ``select(..., shadow=True)`` only labels an exploratory pick ``mode="shadow"``.
    Nothing here executes it; a caller would have to run it off the serving path and feed the reward back via
    ``learn``. No such executor exists in this package.
  • Tier 3 — live exploration: the ε-greedy branch actually serves an exploratory plan.

Decision logging (``decision_log=``, off by default; ``optimizer.decision_log``) records each decision and the state it
was made on before the plan is served, for evidence collection. It is not Tier 2: it serves the production choice and,
optionally, records what other configurations would have chosen. It never changes a choice.

Reuses the fleet's ``EpsilonGreedyBandit`` as the shared per-(context, arm) value store, and composes
with the Phase-0 governance seam: a PolicyProvider still filters the feasible space *before* any
exploration (you never explore an infeasible plan), and a TrustProvider breaks ties.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

from ..constraints.hard import feasible as _hard_feasible
from ..integrations.bandit import EpsilonGreedyBandit
from ..learning.ledger import is_observed
from ..plugins.base import CostEstimator, PolicyProvider, TrustProvider, policy_permitted
from ..types import Candidate, Goal, Intent, Plan, PlanScore


#: Marks a logged selection probability as the marginal probability of the logged arm, given the eligible pool and the state
#: before the decision. Records without it come from earlier revisions, whose `p` used a different formula: see
#: `propensity_status`.
P_BASIS = "arm-marginal/1"

#: What a logged ``p`` is, recorded beside it as ``propensity_status``. Only ``EXACT`` rows can be used by a
#: propensity-dependent estimate (IPS / SNIPS):
#:   EXACT        computed from the selector's own sampling rule and the state the draw saw, when the choice was made
#:   UNAVAILABLE  the selector did not record its probability; it is unknown and is never filled in afterwards
#:   INVALID      a number was recorded, but it is not the probability the selector used (an earlier wrong formula, or a
#:                value made up for a deterministic selector)
EXACT = "EXACT"
UNAVAILABLE = "UNAVAILABLE"
INVALID = "INVALID"
PROPENSITY_STATUSES = (EXACT, UNAVAILABLE, INVALID)


# How many times a plan with no reward is served by forced exploration before it ranks below the plans that have one.
# A reward that is late cannot be told from one that will never come (execution failed, learning skipped by the data-use
# guard, feedback that is never given); one attempt gives up on a plan whose only outcome is still pending, and no limit
# keeps serving a plan that never yields a reward. 10 was chosen on the selector benchmark (eval/selector, synthetic) from
# 1, 3, 5 and 10: in its delayed scenario only 30% of decisions ever get feedback, and fewer attempts gave up on good
# plans there, while 10 is worse than the earlier rule in no scenario under either prior.
FORCED_ATTEMPTS = 10

class _Arm:
    """Minimal Arm (exposes ``.key``) so plan shapes can be registered into the shared bandit."""
    __slots__ = ("key",)

    def __init__(self, key: str):
        self.key = key


def plan_key(candidate: Candidate) -> str:
    """The bandit arm for a candidate: retrieval method × generation strategy × model tier — the
    decisions that matter. The generation strategy is folded in only when the layer selected one
    (anything but the legacy ``single_shot``), so existing arms keep their exact keys and learned
    values when CR_GENSTRATEGY is off."""
    method = next((s.params.get("method", "") for s in candidate.steps if s.type == "retrieve"), "")
    rstep = next((s for s in candidate.steps if s.type == "reason"), None)
    strat = (rstep.params.get("strategy", "") if rstep else "")
    if strat and strat != "single_shot":
        # +sc (self-consistency) and +v (self-check) are distinct arms, so the bandit learns per class
        # where Best@k and where verification pay off.
        seg = strat
        if rstep and (rstep.params.get("self_consistency") or 0) > 1:
            seg += "+sc"
        if rstep and rstep.params.get("verify"):
            seg += "+v"
        return f"{method}:{seg}:{candidate.model_tier}"
    return f"{method}:{candidate.model_tier}"


class NotADecision(ValueError):
    """Learning was asked of a plan that was only inspected (``plan``/``explain``/``simulate``), not decided."""


def is_inspection(plan: Plan) -> bool:
    """True for a plan an online optimizer previewed (``extra["bandit"]["executed"] is False``): it shows what would be
    served and records no decision, so nothing may be learned from it."""
    b = (getattr(plan, "extra", None) or {}).get("bandit")
    return isinstance(b, dict) and b.get("executed") is False


class BanditOptimizer:
    """A CostOptimizer that selects online. ``score`` is identical to the cost optimizer (estimate +
    hard/policy feasibility); ``select`` runs a subset-aware ε-greedy over the *feasible* candidates."""

    def __init__(
        self,
        estimator: CostEstimator,
        *,
        bandit: EpsilonGreedyBandit | None = None,
        epsilon: float = 0.15,
        discount: float = 0.0,
        policy: PolicyProvider | None = None,
        trust: TrustProvider | None = None,
        trust_weight: float = 0.0,
        abstain_gate=None,
        context_of=None,
        seed: int = 0x1234567,
        decision_log=None,
        forced_attempts: int = FORCED_ATTEMPTS,
    ):
        if isinstance(forced_attempts, bool) or not isinstance(forced_attempts, int) or forced_attempts < 1:
            raise ValueError("forced_attempts must be a whole number of at least 1")
        self.forced_attempts = forced_attempts
        self.estimator = estimator
        # discount > 0 → recency-weighted learning (tracks a drifting best arm); see EpsilonGreedyBandit.
        self.bandit = bandit or EpsilonGreedyBandit(arms=(), epsilon=epsilon, discount=discount)
        self.policy = policy
        self.trust = trust
        # Gen-5: when > 0, trust is a weighted OBJECTIVE term in ranking, not just a tie-breaker.
        self.trust_weight = trust_weight
        # Gen-5: an optional AbstentionGate — records serve/escalate/abstain in Plan.extra.
        self.abstain_gate = abstain_gate
        self.context_of = context_of          # goal -> context str; else the caller passes context=
        self._rng = seed & 0xFFFFFFFF
        self._seed = seed
        # Opt-in decision logging (optimizer.decision_log.DecisionLog): records each decision before it is served, for
        # evidence collection. None (the default) logs nothing; it never changes a choice either way.
        self.decision_log = decision_log
        self._known: set[str] = {a.key for a in self.bandit.arms}
        # times each plan was served while learning, per context: forced_attempts of them without a reward end its forced
        # exploration (see the module docstring)
        self._attempts: dict[str, dict[str, int]] = {}

    # ── deterministic rng (xorshift), independent of the bandit's own ──
    def _rand(self) -> float:
        x = self._rng
        x ^= (x << 13) & 0xFFFFFFFF
        x ^= x >> 17
        x ^= (x << 5) & 0xFFFFFFFF
        self._rng = x & 0xFFFFFFFF
        return self._rng / 0x100000000

    def _ensure_arm(self, key: str) -> None:
        """Register a newly-seen plan shape into the shared bandit so value()/update() don't KeyError."""
        if key not in self._known:
            self.bandit.arms = tuple(self.bandit.arms) + (_Arm(key),)
            self._known.add(key)

    def _context(self, goal: Goal, context: str) -> str:
        if context:
            return context
        if self.context_of:
            return self.context_of(goal)
        return "default"

    def _policy_reject(self, cand: Candidate, goal: Goal, sc: PlanScore) -> str | None:
        return self.policy.feasible(cand, goal, sc) if self.policy is not None else None

    def score(self, candidate: Candidate, goal: Goal) -> PlanScore:
        s = self.estimator.estimate(candidate, goal)
        ok, _ = _hard_feasible(candidate, s, goal.constraints)
        if ok and self._policy_reject(candidate, goal, s) is not None:
            ok = False
        return replace(s, feasible=ok)

    def _arm_value(self, ctx: str, cand: Candidate, sc: PlanScore, goal: Goal,
                   frozen: bool | None = None) -> tuple[int, float, float]:
        """The greedy rank key ``(tier, value, trust)``, compared lexicographically (see the module docstring).

        ``value`` is the learned mean for an observed plan and the cost-model total for an unseen one; ``tier`` keeps
        the two apart, so they are never compared with each other. Learning: plans never served in the context are tier
        2 (tried first, in cost-model order), plans with a reward tier 1, plans served without a reward yet tier 0.
        Frozen: plans with a reward are tier 1, the others tier 0. With ``trust_weight`` (Gen 5) trust is folded into
        ``value``; it is also the last tie-breaker (the Phase-0 seam shape)."""
        key = plan_key(cand)
        if frozen is None:
            frozen = self.bandit.is_frozen
        try:
            n, mean = self.bandit.value(ctx, key)      # read only: registering an arm is select()'s job
        except KeyError:
            n, mean = 0, 0.0                           # an arm never registered has no observations
        seen = is_observed(n)                         # the one rule for an observation (a count of at least 1)
        base = mean if seen else sc.total
        t = self.trust.score(cand, goal) if self.trust is not None else 0.0
        if self.trust_weight > 0.0 and self.trust is not None:
            base = (1.0 - self.trust_weight) * base + self.trust_weight * t
        if frozen or seen:
            tier = int(seen)
        else:
            tier = 0 if self._attempts.get(ctx, {}).get(key, 0) >= self.forced_attempts else 2
        return (tier, base, t)

    def _eligible(self, scored, goal: Goal):
        """(eligible pool, rejected): the candidates a decision may choose among, and the others with why. Shared by
        ``select`` and ``preview``, so an inspection sees exactly the pool a real decision would."""
        rejected: list[tuple[Candidate, str]] = []
        pool: list[tuple[Candidate, PlanScore]] = []
        for cand, sc in scored:
            ok, reason = _hard_feasible(cand, sc, goal.constraints)
            if ok:
                pr = self._policy_reject(cand, goal, sc)
                if pr is not None:
                    ok, reason = False, f"policy: {pr}"
            (pool if ok else rejected).append((cand, sc) if ok else (cand, reason or "infeasible"))

        # never fail to produce a plan for a cost or latency limit (it is marked infeasible) - but exploration and
        # exploitation both stay inside what policy permits
        eff_pool = pool or [(c, replace(s, feasible=False)) for c, s in policy_permitted(scored, self.policy, goal)]
        return eff_pool, rejected

    def preview(self, scored, goal: Goal, context: str = "") -> Plan:
        """What ``select`` would serve if it exploited now, for EXPLAIN, ``ContextRuntime.plan`` and simulation. A pure
        read: no random draw, no arm registered, no decision logged, nothing learned. The plan is labelled as not executed
        (``extra["bandit"]["mode"] == "inspect"``, ``executed: False``) and carries no selection probability, so it can
        never be mistaken for a logged decision. While learning is on, a real decision serves this candidate with
        probability 1-ε and an exploratory alternative otherwise; ``epsilon`` says how much."""
        ctx = self._context(goal, context)
        eff_pool, rejected = self._eligible(scored, goal)
        m = len(eff_pool)
        frozen = self.bandit.is_frozen
        # the same rank key select() uses, with the same frozen flag, so "would be served" is select's greedy plan
        greedy_i = max(range(m), key=lambda i: self._arm_value(ctx, eff_pool[i][0], eff_pool[i][1], goal, frozen))
        chosen, chosen_sc = eff_pool[greedy_i]
        for i, (cand, _) in enumerate(eff_pool):
            if i != greedy_i:
                rejected.append((cand, "not executed: a lower-ranked alternative (inspection)"))
        extra = {"bandit": {"context": ctx, "arm": plan_key(chosen), "mode": "inspect", "executed": False,
                            "eligible": m, "epsilon": self.bandit.epsilon, "explores": (not frozen) and m > 1
                            and self.bandit.epsilon > 0.0}}
        if frozen:
            extra["bandit"]["frozen"] = True
        if self.abstain_gate is not None:
            v = self.abstain_gate.evaluate(chosen_sc, goal)
            extra["abstention"] = {"action": v.action, "confidence": round(v.confidence, 6), "reason": v.reason}
        return Plan(intent=Intent(bucket="unknown"), chosen=chosen, score=chosen_sc, rejected=tuple(rejected), extra=extra)

    def select(self, scored, goal: Goal, context: str = "", *, shadow: bool = False) -> Plan:
        ctx = self._context(goal, context)
        eff_pool, rejected = self._eligible(scored, goal)
        m = len(eff_pool)
        for cand, _ in eff_pool:              # register each plan shape (in pool order) so update() can learn it
            self._ensure_arm(plan_key(cand))

        # The bandit's kill switch stops exploration as well as learning (learning/registry.py lists this optimizer under
        # it); what was already learned still decides. The random draw is still taken, so a seeded run that is not frozen
        # makes exactly the choices it made before.
        frozen = self.bandit.is_frozen

        # greedy (exploit) reference — see _arm_value for the rank key (untried first while learning)
        greedy_i = max(range(m), key=lambda i: self._arm_value(ctx, eff_pool[i][0], eff_pool[i][1], goal, frozen))
        eps = 0.0 if frozen else self.bandit.epsilon
        explore = m > 1 and self._rand() < eps
        if explore:
            # Tier 3 (or Tier 2 shadow): pick a NON-greedy feasible arm uniformly.
            others = [i for i in range(m) if i != greedy_i]
            chosen_i = others[int(self._rand() * len(others)) % len(others)]
            mode = "shadow" if shadow else "explore"
        else:
            chosen_i, mode = greedy_i, "exploit"

        chosen, chosen_sc = eff_pool[chosen_i]
        if not frozen:                    # counted after the probabilities' state was read (greedy_i above)
            per_ctx = self._attempts.setdefault(ctx, {})
            per_ctx[plan_key(chosen)] = per_ctx.get(plan_key(chosen), 0) + 1

        # Selection probabilities, logged for off-policy evaluation. Given the eligible pool and the state before this
        # decision, the greedy candidate is served with probability 1-ε, and the explore branch picks one of the other m-1
        # uniformly, so each of them has ε/(m-1); with one candidate, or no exploration, the greedy one is certain.
        # Learning and off-policy values are kept per ARM (plan_key), and two candidates can share an arm, so `p` is the
        # probability of the logged arm (the sum over its candidates) and `p_candidate` that of the served candidate.
        def _prob(i: int) -> float:
            if m == 1 or eps <= 0.0:
                return 1.0 if i == greedy_i else 0.0
            return (1.0 - eps) if i == greedy_i else eps / (m - 1)

        arm = plan_key(chosen)
        p_candidate = _prob(chosen_i)
        p = sum(_prob(i) for i in range(m) if plan_key(eff_pool[i][0]) == arm)

        for i, (cand, sc) in enumerate(eff_pool):
            if i != chosen_i:
                rejected.append((cand, f"not selected (value rank; mode={mode})"))

        extra = {"bandit": {"context": ctx, "arm": arm, "mode": mode,
                            "p": round(p, 6), "p_candidate": round(p_candidate, 6), "p_basis": P_BASIS,
                            "propensity_status": EXACT, "eligible": m, "epsilon": self.bandit.epsilon}}
        if frozen:
            extra["bandit"]["frozen"] = True
        if self.decision_log is not None:
            self._log_decision(extra["bandit"], ctx, eff_pool, greedy_i, frozen)
        # Gen-5 honest abstention: is the chosen plan confident enough to serve?
        if self.abstain_gate is not None:
            v = self.abstain_gate.evaluate(chosen_sc, goal)
            extra["abstention"] = {"action": v.action, "confidence": round(v.confidence, 6), "reason": v.reason}

        return Plan(
            intent=Intent(bucket="unknown"),   # runtime attaches the real intent
            chosen=chosen,
            score=chosen_sc,
            rejected=tuple(rejected),
            extra=extra,
        )

    def _log_decision(self, b: dict, ctx: str, eff_pool, greedy_i: int, frozen: bool) -> None:
        """Write the decision record before the plan is returned, and put its id in the plan's bandit record so an
        outcome can be joined to it. Reads state only; any failure here is counted by the log and never reaches serving."""
        from .decision_log import policy_version
        log = self.decision_log
        try:
            decision_id = log.new_decision_id()
            eligible = []
            for cand, sc in eff_pool:
                key = plan_key(cand)
                n, mean = self.bandit.value(ctx, key)
                eligible.append({"arm": key, "prior": round(float(sc.total), 6), "n": n,
                                 "mean": round(mean, 6) if n > 0 else None})
            shadow = log.shadow_choices([e["arm"] for e in eligible], greedy_i, frozen) if log.shadow else None
            served = {"arm": b["arm"], "mode": b["mode"], "p": b["p"], "p_candidate": b["p_candidate"],
                      "p_basis": b["p_basis"], "propensity_status": b["propensity_status"],
                      "epsilon": self.bandit.epsilon, "discount": self.bandit.discount, "frozen": frozen}
            version = policy_version({"optimizer": "BanditOptimizer", "epsilon": self.bandit.epsilon,
                                      "discount": self.bandit.discount, "trust_weight": self.trust_weight,
                                      "seed": self._seed, "p_basis": P_BASIS})
        except Exception:                                    # noqa: BLE001 — a log never breaks serving
            log._emit_failed()
            return
        if log.decision(decision_id=decision_id, context=ctx, eligible=eligible, served=served,
                        policy_version=version, shadow=shadow):
            b["decision_id"] = decision_id

    # ── learning ──
    def learn(self, context: str, candidate_or_key, reward: float) -> None:
        """Fold a measured reward into the bandit for (context, arm). Accepts a Candidate or an arm key."""
        key = candidate_or_key if isinstance(candidate_or_key, str) else plan_key(candidate_or_key)
        self._ensure_arm(key)
        self.bandit.update(context, _Arm(key), reward)

    def learn_from_plan(self, plan: Plan, reward: float) -> None:
        """Convenience: learn using the (context, arm) recorded in ``plan.extra['bandit']``. A plan from ``preview`` (what
        ``ContextRuntime.plan``/``explain``/``simulate`` return) is refused with ``NotADecision``: the policy did not choose
        it, so a reward for it is not evidence about the policy's choice. Learn from a plan ``decide()`` returned."""
        if is_inspection(plan):
            raise NotADecision("an inspection plan (executed: False) was not chosen by the policy and is never learned from; "
                               "use a plan from decide() or run()")
        b = (plan.extra or {}).get("bandit")
        if b:
            self.learn(b["context"], b["arm"], reward)
            if self.decision_log is not None and b.get("decision_id"):
                # the runtime's measured reward is not a verification: it is logged as UNVERIFIED (an abstained plan
                # has no served-arm reward)
                abstained = ((plan.extra or {}).get("abstention") or {}).get("action") == "abstain"
                from .decision_log import UNVERIFIED
                try:
                    self.decision_log.outcome(b["decision_id"], UNVERIFIED, reward=None if abstained else reward,
                                              abstained=abstained)
                except Exception:                            # noqa: BLE001 — a log never breaks serving
                    self.decision_log._emit_failed()


def propensity_status(row) -> str:
    """Whether a logged selection probability can be used for off-policy estimates: ``"valid"``, ``"invalid"`` or
    ``"missing"``. ``row`` is a log row or a plan's ``extra['bandit']``.

    A row that records its own ``propensity_status`` is taken at its word when that word rules it out: ``UNAVAILABLE`` is
    ``"missing"``, ``INVALID`` (or anything that is not ``EXACT``) is ``"invalid"``. An ``EXACT`` row, like any other, still
    needs a ``p`` in (0, 1] and the ``P_BASIS`` that says what ``p`` means.

    Before ``P_BASIS`` existed, ``BanditOptimizer`` logged ε/m + (1-ε) for the greedy plan and ε/m for an explored one,
    although exploration never picks the greedy plan: the true values are 1-ε and ε/(m-1). Such a ``p`` is right only when
    it is 1 (one eligible plan, or no exploration). The rest cannot be corrected from the record, because it does not say
    whether two eligible candidates shared the arm, so they are ``"invalid"``, never repaired. Chat decisions recorded
    before their probability was logged carry ``p: null`` and are ``"missing"``, never reconstructed."""
    import math
    recorded = row.get("propensity_status") or None         # "" (an event that did not record one) = not recorded
    if recorded == UNAVAILABLE:
        return "missing"
    if recorded is not None and recorded != EXACT:
        return "invalid"
    if "p" not in row or row.get("p") is None:
        return "missing"
    try:
        p = float(row["p"])
    except (TypeError, ValueError):
        return "invalid"
    if not (math.isfinite(p) and 0.0 < p <= 1.0):
        return "invalid"                                    # a served arm has a positive probability, at most 1
    if row.get("p_basis") == P_BASIS:
        return "valid"
    if recorded == EXACT:
        return "invalid"                                    # EXACT, but nothing says whether p is per arm or per candidate
    return "valid" if p == 1.0 else "invalid"


class IneligiblePropensity(ValueError):
    """An off-policy estimate was asked to refuse rows whose propensity cannot be trusted, and the log has some.
    ``skipped`` counts them by ``propensity_status`` (``"invalid"`` / ``"missing"``)."""

    def __init__(self, skipped: dict[str, int]):
        self.skipped = dict(skipped)
        super().__init__(f"the log has rows whose propensity cannot be used for an off-policy estimate: {self.skipped}")


#: What ``offpolicy_estimate`` / ``offpolicy_values`` may use: only rows whose propensity is ``"valid"`` (the default), or
#: every row as before this check existed (``"all"``, to reproduce old numbers).
OFFPOLICY_INCLUDE = ("valid", "all")


@dataclass(frozen=True)
class OffPolicyEstimate:
    """``values``: ``{context: {arm: (effective_weight, estimated_value)}}``. ``used``: rows weighted. ``skipped``: rows
    left out, by ``propensity_status`` (``"invalid"`` / ``"missing"``), so a caller can see how much of the log it lost."""
    values: dict[str, dict[str, tuple[float, float]]]
    used: int
    skipped: dict[str, int]


#: What ``offpolicy_estimate`` does with a row it cannot use: leave it out and count it (``"skip"``, the default), or refuse
#: to estimate at all (``"refuse"``, raising ``IneligiblePropensity``).
OFFPOLICY_ON_INELIGIBLE = ("skip", "refuse")


def offpolicy_estimate(logs, *, include: str = "valid", on_ineligible: str = "skip") -> OffPolicyEstimate:
    """Tier-1 off-policy evaluation: estimate each arm's value per context from already-observed
    executions, WITHOUT running anything. Self-normalized inverse-propensity weighting over the logged
    selection probabilities corrects for the fact that exploratory data isn't uniformly sampled.

    ``logs``: iterable of dicts ``{"context", "arm", "reward", "p", "p_basis"}`` (as recorded in Plan.extra).
    With ``include="valid"`` (the default) a row is weighted only when ``propensity_status`` says its ``p`` can be
    trusted; the others are counted in ``skipped``, or, with ``on_ineligible="refuse"``, make the whole estimate raise
    ``IneligiblePropensity`` before anything is returned. ``include="all"`` weights every row the way this function did
    before that check (a row without ``p`` as if ``p`` were 1), only to reproduce earlier numbers; it cannot be combined
    with ``on_ineligible="refuse"``.
    """
    if include not in OFFPOLICY_INCLUDE:
        raise ValueError(f"include must be one of {OFFPOLICY_INCLUDE}, not {include!r}")
    if on_ineligible not in OFFPOLICY_ON_INELIGIBLE:
        raise ValueError(f"on_ineligible must be one of {OFFPOLICY_ON_INELIGIBLE}, not {on_ineligible!r}")
    if include == "all" and on_ineligible == "refuse":
        raise ValueError('include="all" weights every row, so it cannot refuse ineligible ones')
    acc: dict[str, dict[str, list[float]]] = {}
    used, skipped = 0, {"invalid": 0, "missing": 0}
    for row in logs:
        if include == "valid":
            status = propensity_status(row)
            if status != "valid":
                skipped[status] += 1
                continue
            p = float(row["p"])
        else:
            p = row.get("p")
            p = 1.0 if p is None else float(p)
        ctx, arm = row["context"], row["arm"]
        w = 1.0 / max(p, 1e-6)     # guard divide-by-zero
        cell = acc.setdefault(ctx, {}).setdefault(arm, [0.0, 0.0])   # [sum_w, sum_w*reward]
        cell[0] += w
        cell[1] += w * float(row["reward"])
        used += 1
    if on_ineligible == "refuse" and any(skipped.values()):
        raise IneligiblePropensity(skipped)
    out: dict[str, dict[str, tuple[float, float]]] = {}
    for ctx, arms in acc.items():
        out[ctx] = {a: (sw, (swr / sw if sw else 0.0)) for a, (sw, swr) in arms.items()}
    return OffPolicyEstimate(values=out, used=used, skipped=skipped)


def offpolicy_values(logs, *, include: str = "valid",
                     on_ineligible: str = "skip") -> dict[str, dict[str, tuple[float, float]]]:
    """``offpolicy_estimate(logs, include=include, on_ineligible=on_ineligible).values``: ``{context: {arm:
    (effective_weight, estimated_value)}}``, higher value = better plan, letting the planner rank alternatives it never
    served on the live path. Rows whose propensity cannot be trusted are left out unless ``include="all"`` (or refused
    with ``on_ineligible="refuse"``); use ``offpolicy_estimate`` to see how many."""
    return offpolicy_estimate(logs, include=include, on_ineligible=on_ineligible).values
