"""Adaptive execution without adaptive learning — per-request, cost-based retrieval selection for the chat tenants.

With learning frozen and ``CR_FROZEN_POLICY=default`` a chat tenant no longer serves one fixed strategy for every request.
It decides per request, from signals that are not learned, with the runtime's existing planner and cost optimizer:

1. **First pass (plan).** The rule intent analyzer classifies the request; the rule candidate generator names the retrieval
   methods that suit its representation; each becomes a candidate over the tenant's own (non-LLM) strategies; the
   ``KnapsackOptimizer`` scores them with the ``HeuristicEstimator``'s static priors and picks one. That strategy runs.
2. **Escalation (DIVER).** When the tenant has a DIVER arm, the evidence the first pass returned is measured — how much of
   the request it covers (evidence sufficiency) — and the request's complexity is read from its form. Two candidates are
   then scored by the same optimizer: *keep the first pass* (expected recall = the measured sufficiency) and *DIVER*
   (expected recall raised by a configured gain on the uncovered part, scaled by complexity; priced with its upstream calls
   and added latency). DIVER runs only when its expected quality improvement outweighs its cost and latency.

Nothing learned is read or written: no bandit, quality ledger, calibration map, cost-model statistics or measured cost
profile (the estimator used here is built without a statistics file or profile). The priors are configuration, recorded
in every trace (``params``) and hashable, so a qualification run can freeze them.

Fallback: when the optimizer cannot decide (no candidate, an error) or the chosen first-pass method fails, the declared
default strategy (hybrid, k=5, no rerank) is served and the reason is recorded. When DIVER was chosen and cannot run as
DIVER (empty index, no reasoning upstream, empty expansion) the first-pass evidence is served instead and the fallback is
recorded in the trace and logged — never a silent single-round answer under DIVER's name.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import asdict, dataclass, field, replace
from typing import Any

from ..costmodel.estimators import HeuristicEstimator
from ..optimizer.knapsack import KnapsackOptimizer
from ..planner.candidates import RuleCandidateGenerator
from ..planner.intent import RuleIntentAnalyzer
from ..types import Candidate, Constraints, Goal, Intent, Plan, StepSpec

SELECTOR_VERSION = "adaptive-execution/1"
DIVER_POLICIES = ("auto", "off", "always")
# Methods the first pass may use: the tenant's in-process (non-LLM) retrievers. DIVER (`temporal` in the chat tenants) is
# priced and decided in the escalation step; modality arms are not chosen for text questions here.
FIRST_PASS_EXCLUDED = frozenset({"temporal", "image", "colpali", "video"})
DIVER_METHOD = "temporal"          # the chat tenants' strategy method that resolves to DIVER

_STOP = {"the", "a", "an", "and", "or", "of", "to", "in", "for", "on", "at", "by", "with", "from", "as", "is", "are", "was",
         "were", "be", "been", "what", "which", "who", "whom", "whose", "when", "where", "why", "how", "did", "does", "do",
         "has", "have", "had", "its", "it", "this", "that", "these", "those", "their", "there", "than", "then", "into",
         "about", "per", "can", "could", "would", "should", "will", "much", "many", "any", "all", "not", "but", "also",
         "according", "based", "provide", "give", "tell", "please", "using", "use", "data", "information"}
_COMPARATIVE = re.compile(
    r"\b(compar\w*|versus|vs\.?|difference|differ\w*|chang\w*|trend\w*|growth|grew|grow\w*|increas\w*|decreas\w*|"
    r"declin\w*|ratio|relative\s+to|proportion|percentage\s+of|both|each|respectively|over\s+the\s+(period|years?)|"
    r"year[- ]over[- ]year|yoy|from\s+\S+\s+to\s+\S+|between\s+.+\s+and\s+)\b", re.I)
_YEAR = re.compile(r"\b(?:19|20)\d{2}\b")
# periods as filings name them: FY2022, FY22, Q2 2023 (each distinct one counts)
_PERIOD = re.compile(r"\b(?:FY\s?(?:19|20)?\d{2}|Q[1-4](?:\s+(?:of\s+)?(?:FY\s?)?(?:19|20)?\d{2})?|(?:19|20)\d{2})\b", re.I)
# an answer that combines several values: a total, a difference between alternatives, a choice between named options
_AGGREGATE = re.compile(
    r"\b(combined|in\s+total|total\s+of|sum\s+of|together|aggregate\w*|by\s+how\s+(?:much|many)|how\s+(?:much|many)\s+more|"
    r"(?:larger|smaller|higher|lower|greater|more|less|fewer|bigger)\b[^?]{0,80}\bor\b|which\b[^?]{0,80}\b(?:or)\b)",
    re.I)
# named entities as written: capitalised words or spans, and all-caps or alphanumeric tickers (3M, AMD), not the
# sentence's first word
_NAMED = re.compile(r"\b(?:[A-Z][a-z]+[A-Za-z&]*(?:\s+[A-Z][a-z]+[A-Za-z&]*)*|[0-9]*[A-Z][A-Z0-9&]{0,6})\b")
_PARTS = re.compile(r"\(a\)[^?]*\?.*\(b\)|\b(?:both|two)\s+parts\b", re.I | re.S)
_NAMED_SKIP = {"USD", "FY", "CEO", "CFO", "US", "I", "A", "FDA", "COVID", "January", "February", "March", "April",
               "May", "June", "July", "August", "September", "October", "November", "December"}
_NUMBER = re.compile(r"\b\d+(?:[.,]\d+)?%?")


@dataclass(frozen=True)
class AdaptivePriors:
    """Static, configured priors of the adaptive selector. Not learned; set by environment at start-up."""

    tier: str = "cheap"                 # the chat upstream's cost/latency/quality tier in the estimator's tables
    diver_upstream_calls: int = 2       # one expansion + one listwise rerank (qualification dev set: mean 1.74 added)
    diver_call_cost_usd: float = 0.002  # price of one reasoning call (configured; the estimator adds it to cost)
    diver_latency_s: float = 3.4        # added latency of DIVER over the first pass (qualification dev set: median 3.4 s)
    diver_gain: float = 0.35            # share of the uncovered part of the request DIVER is expected to recover
    complexity_floor: float = 0.0       # gain multiplier for a request of complexity 0 (1.0 at complexity 1): a request
    #                                     with no complexity signal is answered from one pass
    # first-pass methods not offered on their own when the tenant also has hybrid, which fuses their ranking with BM25
    first_pass_dominated: tuple[str, ...] = ("vector",)

    @classmethod
    def from_env(cls) -> "AdaptivePriors":
        def num(name: str, default: float, lo: float, hi: float) -> float:
            raw = os.getenv(name, "").strip()
            if not raw:
                return default
            try:
                v = float(raw)
            except ValueError:
                raise RuntimeError(f"{name} must be a number, not {raw!r}") from None
            if not (lo <= v <= hi):
                raise RuntimeError(f"{name} must be between {lo} and {hi}")
            return v
        base = cls()
        raw = os.getenv("CR_ADAPTIVE_FIRST_PASS_DOMINATED")
        if raw is None:
            dominated = base.first_pass_dominated
        else:
            dominated = tuple(m for m in (x.strip().lower() for x in raw.split(",")) if m and m != "none")
        return cls(tier=os.getenv("CR_ADAPTIVE_TIER", "").strip() or base.tier,
                   first_pass_dominated=dominated,
                   diver_upstream_calls=int(num("CR_DIVER_UPSTREAM_CALLS_PRIOR", base.diver_upstream_calls, 0, 16)),
                   diver_call_cost_usd=num("CR_DIVER_CALL_COST_USD", base.diver_call_cost_usd, 0.0, 10.0),
                   diver_latency_s=num("CR_DIVER_LATENCY_PRIOR_S", base.diver_latency_s, 0.0, 600.0),
                   diver_gain=num("CR_DIVER_GAIN_PRIOR", base.diver_gain, 0.0, 1.0),
                   complexity_floor=num("CR_DIVER_COMPLEXITY_FLOOR", base.complexity_floor, 0.0, 1.0))


# ──────────────────────────── features (deterministic, from the request and the evidence) ────────────────────────────

def _terms(text: str) -> list[str]:
    out = []
    for w in re.findall(r"[a-z0-9][a-z0-9.%$-]*", (text or "").lower()):
        w = w.strip(".-")
        if len(w) > 2 and w not in _STOP:
            out.append(_stem(w))
    return list(dict.fromkeys(out))


def _stem(w: str) -> str:
    """A light, deterministic normalization so 'margins' meets 'margin' (no learned morphology)."""
    for suf in ("ies", "es", "s"):
        if len(w) > 4 and w.endswith(suf) and not w.endswith("ss"):
            return w[: -len(suf)] + ("y" if suf == "ies" else "")
    return w


def _anchors(text: str, intent: Intent) -> list[str]:
    """Identifiers that must appear in the evidence for it to be about the right thing: entities, years, numbers."""
    found = [e.lower() for e in intent.entities] + _YEAR.findall(text or "") + _NUMBER.findall(text or "")
    return list(dict.fromkeys(a.strip(".,%").lower() for a in found if a.strip(".,%")))


def _named_entities(request: str, intent: Intent) -> set[str]:
    """Distinct named things the request mentions, outside parentheses and not counting sentence-initial words,
    periods, numbers, months or units."""
    text = re.sub(r"\([^)]*\)", " ", request or "")
    initial = {m.start(1) for m in re.finditer(r"(?:^|[.?!]\s+)\s*(\w)", text)}
    named = set()
    for m in _NAMED.finditer(text):
        span = m.group(0).strip()
        if m.start() in initial:                      # a sentence-initial word is capitalised anyway: drop it
            span = span.partition(" ")[2].strip()
        if span:
            named.add(span)
    named |= {str(e) for e in intent.entities}
    return {n.lower() for n in named
            if n not in _NAMED_SKIP and n.upper() not in _NAMED_SKIP and not _PERIOD.fullmatch(n)
            and not re.fullmatch(r"[\d.,%$]+", n)}


def query_features(request: str, intent: Intent) -> dict:
    """Complexity of the request in [0,1] and the signals behind it: what makes one retrieval pass likely to miss part of
    the answer (several periods, entities or parts, a comparison or a combination of values, a multi-hop intent)."""
    text = request or ""
    terms = _terms(text)
    signals: list[str] = []
    c = 0.0
    if intent.bucket in ("multi_hop", "temporal", "synthesis"):
        c += 0.35
        signals.append(f"intent:{intent.bucket}")
    periods = {re.sub(r"\s+", " ", p.lower()) for p in _PERIOD.findall(text)}
    if len(periods) >= 2:
        c += 0.15
        signals.append("several periods")
    entities = _named_entities(text, intent)
    if len(entities) >= 2:
        c += 0.15
        signals.append("several entities")
    if _COMPARATIVE.search(text):
        c += 0.2
        signals.append("comparative or change")
    if _AGGREGATE.search(text):
        c += 0.2
        signals.append("combines values")
    if text.count("?") >= 2 or _PARTS.search(text):
        c += 0.1
        signals.append("several parts")
    if len(terms) >= 12:
        c += 0.1
        signals.append("long")
    return {"complexity": round(min(1.0, c), 4), "complexity_signals": signals, "terms": len(terms),
            "entities": len(entities)}


def evidence_sufficiency(request: str, intent: Intent, hits) -> dict:
    """How much of the request the evidence in hand covers, in [0,1] (0 = nothing retrieved)."""
    terms = _terms(request)
    anchors = _anchors(request, intent)
    hits = list(hits or [])
    if not hits:
        return {"sufficiency": 0.0, "term_coverage": 0.0, "anchor_coverage": 0.0, "best_hit_coverage": 0.0,
                "hits": 0, "documents": 0, "anchors": len(anchors)}
    hit_terms = [set(_terms(getattr(h, "text", "") or "")) for h in hits]
    union = set().union(*hit_terms)
    raw_union = " ".join((getattr(h, "text", "") or "").lower() for h in hits)
    if terms:
        term_cov = sum(1 for t in terms if t in union) / len(terms)
        best = max(sum(1 for t in terms if t in ht) / len(terms) for ht in hit_terms)
    else:
        term_cov, best = 1.0, 1.0
    anchor_cov = (sum(1 for a in anchors if a in raw_union) / len(anchors)) if anchors else term_cov
    s = 0.45 * term_cov + 0.35 * anchor_cov + 0.20 * best
    return {"sufficiency": round(s, 4), "term_coverage": round(term_cov, 4), "anchor_coverage": round(anchor_cov, 4),
            "best_hit_coverage": round(best, 4), "hits": len(hits),
            "documents": len({getattr(h, "filename", "") for h in hits}), "anchors": len(anchors)}


# ──────────────────────────── the selector ────────────────────────────

@dataclass
class FirstPass:
    intent: Intent
    goal: Goal
    plan: Plan | None
    method: str                       # the chosen first-pass method
    generation: dict
    candidates: list[dict] = field(default_factory=list)
    fallback: dict | None = None


@dataclass
class Escalation:
    use_diver: bool
    offered: bool
    features: dict
    candidates: list[dict] = field(default_factory=list)
    reason: str = ""


class AdaptiveSelector:
    """Per-request strategy selection over a tenant's strategies with the runtime's planner and cost optimizer. Stateless:
    one instance serves every request of a tenant; nothing is learned or persisted."""

    def __init__(self, *, diver_policy: str = "auto", priors: AdaptivePriors | None = None,
                 intent=None, candidates=None, estimator=None, generation_policy: str = "adaptive"):
        from . import generation as gen
        if diver_policy not in DIVER_POLICIES:
            raise ValueError(f"diver_policy must be one of {', '.join(DIVER_POLICIES)}, not {diver_policy!r}")
        if generation_policy not in gen.GENERATION_POLICIES:
            raise ValueError(f"generation_policy must be one of {', '.join(gen.GENERATION_POLICIES)}, "
                             f"not {generation_policy!r}")
        self.diver_policy = diver_policy
        self.generation_policy = generation_policy
        self.priors = priors or AdaptivePriors()
        self.intent = intent or RuleIntentAnalyzer()
        self.generator = candidates or RuleCandidateGenerator()
        # static priors only: no statistics file and no measured profile (both would be learned/observed state)
        self.estimator = estimator or HeuristicEstimator(stats_path=None, profile=None)
        self.optimizer = KnapsackOptimizer(self.estimator)

    @classmethod
    def from_env(cls) -> "AdaptiveSelector":
        policy = os.getenv("CR_ADAPTIVE_DIVER", "auto").strip().lower() or "auto"
        if policy not in DIVER_POLICIES:
            raise RuntimeError(f"CR_ADAPTIVE_DIVER must be one of {', '.join(DIVER_POLICIES)}, not {policy!r}")
        from . import generation as gen
        try:
            gpolicy = gen.policy_from_env()
        except ValueError as exc:
            raise RuntimeError(str(exc)) from None
        return cls(diver_policy=policy, priors=AdaptivePriors.from_env(), generation_policy=gpolicy)

    def with_policy(self, diver_policy: str | None = None, *, generation_policy: str | None = None) -> "AdaptiveSelector":
        """The same selector with another DIVER and/or generation policy (qualification arms and stages)."""
        return AdaptiveSelector(diver_policy=diver_policy or self.diver_policy, priors=self.priors, intent=self.intent,
                                candidates=self.generator, estimator=self.estimator,
                                generation_policy=generation_policy or self.generation_policy)

    # ── parameters (what a qualification run freezes) ──
    def params(self) -> dict:
        from ..costmodel import estimators as est
        from ..costmodel import score as sc
        from ..reasoner import strategies as genstrat
        return {"selector": SELECTOR_VERSION, "diver_policy": self.diver_policy, "priors": asdict(self.priors),
                "generation": {"policy": self.generation_policy, "layer_enabled": genstrat.enabled(),
                               "ladders": {b: list(v) for b, v in sorted(genstrat._ACTIVE_PRIORS.items())}},
                "estimator": getattr(self.estimator, "version", type(self.estimator).__name__),
                "weights": dict(sc.DEFAULT_WEIGHTS), "lat_scale_s": sc.LAT_SCALE_S, "cost_scale_usd": sc.COST_SCALE_USD,
                "tier_priors": {"accuracy": est.TIER_ACCURACY.get(self.priors.tier),
                                "cost": est.TIER_COST.get(self.priors.tier),
                                "latency": est.TIER_LATENCY.get(self.priors.tier)}}

    def params_digest(self) -> str:
        return hashlib.sha256(json.dumps(self.params(), sort_keys=True).encode()).hexdigest()[:16]

    # ── step 1: the first pass ──
    def _candidate(self, method: str, final_k: int, gen: str, **retrieve_params) -> Candidate:
        steps = (StepSpec("retrieve", {"method": method, "top_k": final_k, **retrieve_params}),
                 StepSpec("route", {"tier": self.priors.tier}),
                 StepSpec("reason", {"strategy": gen, "capability": "synthesis"}))
        return Candidate(steps=steps, model_tier=self.priors.tier)

    def _row(self, key: str, method: str, cand: Candidate, score, stage: str, **extra) -> dict:
        rp = cand.steps[0].params
        return {"key": key, "method": method, "stage": stage,
                "expected_recall": rp.get("expected_recall"),
                "expected_accuracy": score.expected_accuracy, "cost_usd": score.cost_usd,
                "latency_s": score.latency_seconds, "upstream_calls": int(rp.get("upstream_calls", 0) or 0),
                "score": score.total, "feasible": score.feasible, **extra}

    def first_pass(self, request: str, strategies, *, tenant: str | None = None) -> FirstPass:
        goal = Goal(text=request, constraints=Constraints(tenant=tenant))
        intent = self.intent.analyze(goal)
        by_method: dict[str, Any] = {}
        for s in strategies:                                   # one strategy per method: the first one declared
            if s.method not in FIRST_PASS_EXCLUDED:
                by_method.setdefault(s.method, s)
        dominated: list[str] = []
        if "hybrid" in by_method:                              # hybrid already carries these methods' ranking
            dominated = [m for m in self.priors.first_pass_dominated if m in by_method and m != "hybrid"]
            for m in dominated:
                del by_method[m]
        generated = self.generator.generate(intent, goal)
        planner_methods, gens = [], []
        for c in generated:
            m = c.steps[0].params.get("method", "hybrid") if c.steps else "hybrid"
            planner_methods.append(m)
            g = next((s.params.get("strategy") for s in c.steps if s.type == "reason"), None)
            if g:
                gens.append(g)
        planner_methods = list(dict.fromkeys(planner_methods))
        gens = list(dict.fromkeys(gens))
        gen = gens[0] if gens else "single_shot"
        generation = self._generation(intent, gens, gen)
        eligible = [m for m in planner_methods if m in by_method]
        rows: list[dict] = []
        not_offered = [m for m in planner_methods if m not in by_method]
        if not eligible:
            return FirstPass(intent, goal, None, "hybrid", generation, rows,
                             {"to": "hybrid", "reason": f"no planner method is a first-pass strategy of this tenant "
                                                        f"(planner offered {', '.join(planner_methods) or 'none'})"})
        scored = []
        for m in eligible:
            cand = self._candidate(m, by_method[m].final_k, gen)
            scored.append((cand, self.optimizer.score(cand, goal)))
        plan = self.optimizer.select(scored, goal, context=intent.bucket)
        plan = replace(plan, intent=intent)
        chosen_method = plan.chosen.steps[0].params["method"]
        for cand, sc in scored:
            m = cand.steps[0].params["method"]
            rows.append(self._row(by_method[m].key, m, cand, sc, "first_pass", chosen=m == chosen_method,
                                  reason=("highest score under the static cost model" if m == chosen_method else
                                          f"lower score {sc.total:.3f} < {plan.score.total:.3f}")))
        for m in not_offered:
            rows.append({"key": None, "method": m, "stage": "first_pass", "chosen": False,
                         "reason": ("priced in the escalation step" if m == DIVER_METHOD else
                                    "hybrid fuses its ranking with BM25 (configured as dominated)" if m in dominated
                                    else "not a first-pass strategy of this tenant")})
        return FirstPass(intent, goal, plan, chosen_method, generation, rows)

    def _generation(self, intent: Intent, ladder: list[str], chosen: str) -> dict:
        """The generation strategy for the answer. Selected here (no model call); ``applied`` is set by the chat turn
        that writes the answer with it — an execution that produces no answer (a Query Board execution) leaves it
        false."""
        from ..reasoner import strategies as genstrat
        from . import generation as gen
        t = time.perf_counter()
        pick = gen.choose(intent.bucket, ladder, self.generation_policy)
        return {"enabled": genstrat.enabled(), "policy": self.generation_policy, "bucket": intent.bucket,
                "ladder": ladder, "selected": pick.selected, "strategy": pick.selected, "source": pick.source,
                "applied": False, "fallback": pick.fallback,
                "selection_ms": round((time.perf_counter() - t) * 1000.0, 3)}

    # ── step 2: escalate to DIVER? ──
    def escalate(self, request: str, first: FirstPass, hits, first_key: str, *, diver_available: bool,
                 diver_unavailable_reason: str = "") -> Escalation:
        feats = query_features(request, first.intent)
        suff = evidence_sufficiency(request, first.intent, hits)
        features = {"intent_bucket": first.intent.bucket, "representation": first.intent.representation,
                    "intent_confidence": first.intent.confidence, **feats, "evidence": suff}
        if self.diver_policy == "off":
            return Escalation(False, False, features, [], "DIVER is not a candidate (policy off)")
        if not diver_available:
            return Escalation(False, False, features, [], f"DIVER is not a candidate ({diver_unavailable_reason})")
        s, c = suff["sufficiency"], feats["complexity"]
        gain = self.priors.diver_gain * (1.0 - s) * (self.priors.complexity_floor + (1.0 - self.priors.complexity_floor) * c)
        gen = first.generation.get("strategy") or "single_shot"
        keep = self._candidate(first.method, 5, gen, expected_recall=s)
        diver = self._candidate("diver", 8, gen, expected_recall=min(0.99, s + gain),
                                upstream_calls=self.priors.diver_upstream_calls,
                                call_cost_usd=self.priors.diver_call_cost_usd,
                                extra_latency_s=self.priors.diver_latency_s)
        scored = [(keep, self.optimizer.score(keep, first.goal)), (diver, self.optimizer.score(diver, first.goal))]
        plan = self.optimizer.select(scored, first.goal, context=first.intent.bucket)
        use = plan.chosen is diver
        (ks, kscore), (_, dscore) = scored
        improvement = round(dscore.expected_accuracy - kscore.expected_accuracy, 4)
        rows = [self._row(first_key, first.method, keep, kscore, "escalation", chosen=not use,
                          reason=("expected improvement of DIVER does not pay for its cost and latency" if not use
                                  else "lower score than DIVER")),
                self._row("temporal:k8:norr", "diver", diver, dscore, "escalation", chosen=use, engine="diver",
                          expected_improvement=improvement,
                          reason=("expected quality improvement outweighs its cost and latency" if use else
                                  f"lower score {dscore.total:.3f} < {kscore.total:.3f}"))]
        if self.diver_policy == "always":
            return Escalation(True, True, features, rows, "DIVER on every request (policy always)")
        return Escalation(use, True, features, rows,
                          f"sufficiency {s:.2f}, complexity {c:.2f}: expected improvement {improvement:+.3f} "
                          f"{'outweighs' if use else 'does not outweigh'} {self.priors.diver_upstream_calls} upstream "
                          f"calls and {self.priors.diver_latency_s:.1f} s")
