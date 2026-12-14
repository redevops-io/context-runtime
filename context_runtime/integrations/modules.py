"""The business-module fleet — every agentic module as a Context Runtime tenant.

The old agentic-os ran a fleet of hand-wired module controllers. Context Runtime replaces
that with one pattern: each module is a **tenant** with a *goal* (answer its domain
question) and a *metric* (its own success signal), and Context Runtime learns the cheapest
source bundle that meets the goal — exactly like the edge-sentinel SOC tenant, but
data-driven from a catalog so "migrate all" is a table, not 16 files.

  * ``ModuleSpec`` — declares a module: its OSS core, context sources, success metric,
    and approval-gated actions.
  * ``CATALOG`` — every existing agentic module + net-new tenants from the use-cases doc.
  * ``ModuleTenant`` — the generic tenant: classify the question → bandit picks a source
    bundle → run the source tools → assemble context → recommend an approval-gated
    action → learn from the reported outcome. Shared bandit + cost-model with every
    other tenant.
"""
from __future__ import annotations

import hashlib
import warnings
from dataclasses import dataclass, field
from itertools import combinations

from ..runtime.runtime import ContextRuntime
from ..tools.authz import PrivilegedExecutionUnavailable, RegistryConfigurationError, resolve_authorizer
from ..tools.base import ACTIONS, ApprovalPolicy, ToolRegistry, ToolResult, ToolSpec, function_tool
from ..types import Goal, Hit, Plan, Trace
from .bandit import EpsilonGreedyBandit

# ──────────────────────────── module declarations ────────────────────────────


@dataclass(frozen=True)
class ModuleSpec:
    name: str
    core: str                       # the OSS core it wraps (Lago, Metabase, …)
    pain: str                       # the business question it answers
    sources: tuple[str, ...]        # available context sources (become source tools)
    metric: str                     # the reward signal (its own success measure)
    actions: tuple[str, ...] = ()   # side-effecting, approval-gated actions
    # True for a row of CATALOG below: this repository wrote those action names, so each one owes an
    curated_actions: bool = True


# Every agentic-os-stack module (migrated) + net-new tenants from Use-cases.odt (new).
CATALOG: dict[str, ModuleSpec] = {
    # ── migrated from the agentic fleet ──
    "billing":        ModuleSpec("billing", "Lago", "payments & reconciliation",
                                 ("invoices", "ledger", "stripe", "dunning"), "reconciliation_match", ("refund", "dunning")),
    "support":        ModuleSpec("support", "Chatwoot", "customer support",
                                 ("tickets", "kb", "crm", "release_notes"), "resolution_rate", ("escalate",)),
    "control_tower":  ModuleSpec("control_tower", "Metabase", "business intelligence",
                                 ("warehouse", "salesforce", "stripe", "marketing"), "answer_correct", ()),
    "compliance":     ModuleSpec("compliance", "OpenSCAP", "compliance & data-privacy",
                                 ("scan_results", "policy", "evidence"), "control_pass_rate", ("remediate",)),
    "books":          ModuleSpec("books", "ERPNext", "bookkeeping & close",
                                 ("ledger", "bank", "invoices"), "close_correct", ("close",)),
    "crm":            ModuleSpec("crm", "ERPNext", "CRM & pipeline",
                                 ("contacts", "deals", "activity"), "lead_quality", ()),
    "market_radar":   ModuleSpec("market_radar", "changedetection.io", "competitive intel",
                                 ("competitor_pages", "news", "pricing"), "signal_precision", ()),
    "growth_engine":  ModuleSpec("growth_engine", "Umami", "marketing attribution",
                                 ("analytics", "campaigns", "attribution"), "attribution_accuracy", ()),
    "social":         ModuleSpec("social", "Postiz", "social-media growth",
                                 ("calendar", "engagement", "trends"), "engagement_lift", ("post",)),
    "lifecycle":      ModuleSpec("lifecycle", "Listmonk", "lifecycle messaging",
                                 ("subscribers", "segments", "campaigns"), "deliverability", ("send_campaign",)),
    "privacy":        ModuleSpec("privacy", "DSAR/GDPR", "data-subject requests",
                                 ("data_map", "requests", "consent"), "dsar_sla", ("fulfill_dsar",)),
    "edge_sentinel":  ModuleSpec("edge_sentinel", "CrowdSec", "network security (SOC)",
                                 ("crowdsec", "threat_intel", "edr"), "correct_verdict", ("block_ip",)),
    "outreach":       ModuleSpec("outreach", "Twenty CRM", "pilot outreach & pipeline",
                                 ("signals", "accounts", "artifacts", "sequences"), "reply_to_pilot", ("send_sequence",)),
    "guide":          ModuleSpec("guide", "Context Runtime", "onboarding & help",
                                 ("docs", "walkthroughs", "faqs", "changelog"), "answer_grounded", ()),
    "growth_assistant": ModuleSpec("growth_assistant", "ERPNext", "founder growth & traction",
                                 ("playbooks", "benchmarks", "channels"), "traction_lift", ()),
    # ── net-new tenants from the use-cases doc ──
    "incident":       ModuleSpec("incident", "Kubernetes", "incident response",
                                 ("logs", "git", "metrics", "runbook"), "root_cause_found", ("rollback",)),
    "research":       ModuleSpec("research", "PubMed", "scientific research",
                                 ("pubmed", "citations", "reviews", "trials", "contradictions"), "answer_grounded", ()),
    "finance":        ModuleSpec("finance", "SEC EDGAR", "financial analysis",
                                 ("filings", "earnings_calls", "macro", "analyst", "news"), "thesis_support", ()),
    "personal":       ModuleSpec("personal", "Personal data", "personal AI",
                                 ("calendar", "email", "docs", "tasks", "memories"), "task_completed", ()),
    # GTM revenue intelligence — the rich tenant lives in revenue_intelligence.py (providers as tools +
    # NO_OUTREACH gate); this row registers it in the fleet. Metric: correct enrichment at min data cost.
    "revenue_intelligence": ModuleSpec("revenue_intelligence", "Apollo/PDL/Hunter/BuiltWith",
                                 "GTM revenue intelligence",
                                 ("crm", "apollo", "pdl", "hunter", "builtwith"),
                                 "correct_enrichment", ("outreach_send",)),
}

COST_LAMBDA = 0.2   # efficiency penalty per source in a bundle (cheapest-sufficient frontier)


# ──────────────────────────── source bundles (the arms) ────────────────────────────


@dataclass(frozen=True)
class SourceBundle:
    sources: tuple[str, ...]

    @property
    def key(self) -> str:
        return "+".join(self.sources)


def _bundles(sources: tuple[str, ...], max_size: int = 2) -> tuple[SourceBundle, ...]:
    """Singletons + small combinations + the full set — spanning cheap→thorough."""
    arms: list[SourceBundle] = [SourceBundle((s,)) for s in sources]
    for n in range(2, min(max_size, len(sources)) + 1):
        arms += [SourceBundle(c) for c in combinations(sources, n)]
    arms.append(SourceBundle(tuple(sources)))
    # de-dup by key, keep order
    seen, out = set(), []
    for a in arms:
        if a.key not in seen:
            seen.add(a.key); out.append(a)
    return tuple(out)


def reward(success: bool, bundle: SourceBundle, n_sources: int) -> float:
    if not success:
        return 0.0
    return round(1.0 - COST_LAMBDA * (len(bundle.sources) / max(1, n_sources)), 4)


# ──────────────────────────── question kind (bandit context) ────────────────────────────

import re as _re

# word-boundary matched so "how" doesn't match "show", etc.
_ACTION_RE = _re.compile(r"\b(refund|close|send|block|escalate|remediate|rollback|post|"
                         r"fulfil\w*|issue|ban)\b", _re.I)
_ANALYSIS_RE = _re.compile(r"\b(why|how|analy\w*|trend\w*|explain|compare)\b", _re.I)


def question_kind(q: str) -> str:
    if _ACTION_RE.search(q):
        return "action"
    if _ANALYSIS_RE.search(q):
        return "analysis"
    return "lookup"


# ──────────────────────────── the generic tenant ────────────────────────────


@dataclass
class ModuleResult:
    module: str
    kind: str
    bundle: SourceBundle
    hits: tuple[Hit, ...]
    context: str
    recommended_action: str | None
    plan: Plan


def _source_tool(module: str, source: str):
    def run(args: dict) -> ToolResult:
        q = args.get("query", "")
        hit = Hit(chunk_id=f"{module}:{source}", filename=f"{module}/{source}", source=source,
                  text=f"[{module}/{source}] record relevant to: {q}", score=1.0)
        return ToolResult(ok=True, hits=[hit], text=f"{module}/{source}")
    # The source tool reads records out of the module's own bundle and writes nothing — `read`. A
    # source name is not evidence (the inventory calls `sbom`, a scan, a write and `search_articles`,
    # a lookup, a read): this class describes the implementation above. An integrator that swaps a
    # source for a live third-party fetch or scan registers a different tool and classifies it.
    return function_tool(f"{module}_{source}", run, description=f"{module} source: {source}",
                         action="read")


# What each declared fleet action accomplishes, read off the platform's own classification table
# (agentic_os/tool_actions.py, evidence rows in docs/TOOL_CLASSIFICATION_INVENTORY.md) wherever the
# same capability exists there — and only where it does: `refund` and `dunning` are the platform's
# own `refund` / `billing.refund` / `billing.dunning` = write; `post` is `social.publish` = write;
# `send_campaign` and `send_sequence` are `outreach.send_all` = write; `escalate` is
# `support.escalate` = write; `remediate` is `compliance.remediate` = write; `rollback` is
# `infra.rollback_release` = write; `fulfill_dsar` is `privacy.delete` = delete. `close` has no
# counterpart there (the platform registers only `close_status`, a read of whether a period is
# closed), so it is classified from what closing a period does — it posts entries — as write.
# `outreach_send` is the GTM module's own action; the platform's comparable row is again
# `outreach.send_all` = write, and the tool behind it (`SendOutreachTool` in revenue_intelligence.py)
# is registered side-effecting and approval-gated, so the two axes agree here rather than disagreeing.
# Declared per action, never derived from the word "action".
_ACTION_CLASSES: dict[str, str] = {
    "refund": "write",
    "dunning": "write",
    "escalate": "write",
    "remediate": "write",
    "close": "write",
    "post": "write",
    "send_campaign": "write",
    "send_sequence": "write",
    "block_ip": "write",
    "rollback": "write",
    "outreach_send": "write",
    "fulfill_dsar": "delete",
}


def _action_tool(module: str, action: str, *, curated: bool = True):
    def run(args: dict) -> ToolResult:
        return ToolResult(ok=True, data={"action": action, "applied": False},
                          text=f"[dry-run] {module}.{action}({args})")
    action_class = _ACTION_CLASSES.get(action)
    if action_class is None and curated:
        raise RegistryConfigurationError(
            f"the fleet action {module}.{action} has no recorded risk class — add it to _ACTION_CLASSES "
            f"in modules.py with the evidence for what it actually does, instead of defaulting it")
    if action_class is None:
        # A module the registry discovered at run time, not a row this file wrote. Nobody has read what
        # this action does, and "nobody read it" is not a licence to guess read: an unclassified tool is
        # matched by no grant, so it is denied at the call — the same outcome the platform prescribes for
        # an unknown effect, without taking the whole fleet down with one unreviewed module.
        warnings.warn(
            f"the fleet action {module}.{action} has no recorded risk class: it is registered "
            f"unclassified, so no grant matches it and every call is denied until someone reads the "
            f"implementation and records what it does in _ACTION_CLASSES (modules.py).", stacklevel=3)
    return function_tool(f"{module}_{action}", run, description=f"{module} action: {action}",
                         side_effecting=True, approval_required=True, action=action_class or "")


class ModuleTenant:
    """One business module as a Context Runtime tenant (goal + metric + learned policy)."""

    def __init__(self, spec: ModuleSpec, runtime: ContextRuntime | None = None,
                 bandit: EpsilonGreedyBandit | None = None, approver=None, epsilon: float = 0.12,
                 persist_path: str | None = None,
                 authorizer=None, local_trust: bool = False, local_trust_reason: str = "",
                 authorizer_on_missing: str = "raise", privileged: bool = True, require_approved: bool = False,
                 frozen: bool = False):
        self.spec = spec
        # ``privileged=False`` is a promise about this object, not a request: it says the caller is a
        # read-only surface, so ``act`` is refused here as well as at the registry. A surface that could
        # execute and asked to be built without a plane is refused at construction instead.
        self.privileged = privileged
        self.runtime = runtime or ContextRuntime.default([])
        self.arms = _bundles(spec.sources)
        self.bandit = bandit or EpsilonGreedyBandit(self.arms, epsilon=epsilon, persist_path=persist_path,
                                                    scope={"tenant": spec.name}, require_approved=require_approved,
                                                    frozen=frozen)
        # The approval policy decides whether a confirmed caller may run a side-effecting tool; who is
        # allowed to ask at all is a separate answer, named here (explicit ``authorizer``, else a plane
        # installed with set_default_authorizer, else declared local authority — see tools/authz.py).
        self.registry = ToolRegistry(ApprovalPolicy(mode="deny_side_effects", approver=approver),
                                     authorizer=resolve_authorizer(
                                         authorizer, local_trust=local_trust,
                                         local_trust_reason=local_trust_reason,
                                         context=f"module fleet tenant {spec.name!r}",
                                         on_missing=authorizer_on_missing, privileged=privileged))
        for s in spec.sources:
            self.registry.register(_source_tool(spec.name, s))
        for a in spec.actions:
            self.registry.register(_action_tool(spec.name, a, curated=spec.curated_actions))
        self._pending: dict[str, tuple[Plan, SourceBundle, str]] = {}

    def handle(self, question: str) -> ModuleResult:
        kind = question_kind(question)
        plan = self.runtime.plan(Goal(text=question))
        bundle = self.bandit.select(f"{self.spec.name}:{kind}")
        hits: list[Hit] = []
        for src in bundle.sources:
            res = self.registry.run(f"{self.spec.name}_{src}", {"query": question})
            if res.ok:
                hits.extend(res.hits)
        context = "\n".join(f"[{i+1}] {h.text}" for i, h in enumerate(hits))
        action = (f"{self.spec.name}.{self.spec.actions[0]}"
                  if kind == "action" and self.spec.actions else None)
        self._pending[self._key(question)] = (plan, bundle, kind)
        return ModuleResult(self.spec.name, kind, bundle, tuple(hits), context, action, plan)

    def act(self, action: str, **args) -> ToolResult:
        if not self.privileged:
            raise PrivilegedExecutionUnavailable(
                f"{self.spec.name}.{action} was refused: this tenant was built as a read-only surface "
                f"(privileged=False), so it has no execution path to authorize a call through. A service that "
                f"means to act builds a privileged tenant and installs a plane to ask.")
        return self.registry.run(f"{self.spec.name}_{action}", args)

    def record_outcome(self, question: str, success: bool) -> float:
        key = self._key(question)
        if key not in self._pending:
            return 0.0
        plan, bundle, kind = self._pending.pop(key)
        r = reward(success, bundle, len(self.spec.sources))
        self.bandit.update(f"{self.spec.name}:{kind}", bundle, r)
        self.runtime.estimator.observe(plan, Trace(
            plan_id=plan.id, goal_text=question, actual_tokens=len(bundle.sources) * 200,
            verification_passed=success))
        return r

    def policy(self) -> dict[str, str]:
        return self.bandit.policy()

    @staticmethod
    def _key(q: str) -> str:
        return hashlib.sha256(q.encode()).hexdigest()[:16]


def build_fleet(runtime: ContextRuntime | None = None, approver=None, *,
                authorizer=None, local_trust: bool = False,
                local_trust_reason: str = "") -> dict[str, ModuleTenant]:
    """Instantiate the whole catalog as Context Runtime tenants — the migrated fleet."""
    rt = runtime or ContextRuntime.default([])
    return {name: ModuleTenant(spec, runtime=rt, approver=approver, authorizer=authorizer,
                               local_trust=local_trust, local_trust_reason=local_trust_reason)
            for name, spec in CATALOG.items()}
