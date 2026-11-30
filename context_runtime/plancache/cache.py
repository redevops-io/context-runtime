"""Plan Cache — deterministic replay keyed on versioned evidence (SPEC §7, principle #7).

The key includes ``source_fingerprint`` — the hash of the pinned source *versions* (each source's
content fingerprint, ``SourceRef.version``). So a plan is reused only for the SAME intent against the
SAME pinned evidence identity under the SAME policy/constraints (exact replay); mutating a source's
version changes ``source_fingerprint`` and misses (re-plan = re-evaluation). ``NullPlanCache`` is the
v0.1 always-miss stub; :class:`SnapshotPlanCache` is the v0.2 store that makes the key load-bearing.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

from ..types import Goal, Intent, Plan


# Cache-key schema tag. Bumped whenever the *shape* of the key changes so that any persisted entry
# written under an older shape can never collide with a new key (explicit invalidation). ``v2-scope``
# folds tenant + permissions into ``policy_fingerprint`` — pre-fix ``v1`` entries (sensitivity-only) are
# thereby unreachable and must be re-planned, which is the intended isolation-fix behaviour.
# ``v3-graph`` adds the identity of the graph a graph-using plan was made against (provider id + snapshot id of the graph
# scope) to the plan's sources, so a changed graph is a different key. Every older persisted key is unreachable by design.
KEY_SCHEMA = "v3-graph"


@dataclass(frozen=True)
class PlanCacheKey:
    intent_normalized: str
    source_fingerprint: str
    policy_fingerprint: str
    constraint_envelope: str
    analyzer_version: str = "rule_intent-0.1"
    planner_version: str = "knapsack-0.1"
    key_schema: str = KEY_SCHEMA


def _h(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()[:16]


def build_key(intent: Intent, goal: Goal, graph: str = "") -> PlanCacheKey:
    """The replay key. ``graph`` is ``"<provider id>:<graph snapshot id>"`` for a plan that reads a graph provider (empty for
    every other plan, whose key is therefore unchanged apart from the schema tag): the graph is evidence, so a different
    snapshot of it is a different source and misses."""
    sources = sorted(f"{s.name}:{s.version or '∅'}" for s in goal.sources)
    if graph:
        sources.append(f"graph:{graph}")
    c = goal.constraints
    envelope = f"{c.max_cost_usd}|{c.max_latency_seconds}|{c.max_tokens}|{c.require_citations}|{c.require_verification}|{c.sensitivity}"
    # The isolation fingerprint (SPEC §7): a plan is replayed only within the same tenant, under the same
    # effective permission set, at the same sensitivity. Prior to v2-scope this was ``_h(sensitivity)``
    # only — two tenants with the same intent/sources/sensitivity shared a key, so tenant A's authorized
    # plan could be served to tenant B on the cache-HIT path (policy is evaluated on the MISS path only).
    # tenant/permissions default to (∅, empty) so single-tenant callers hash to a stable value.
    if c.require_exact or c.require_complete:      # only when set, so every existing key is unchanged
        envelope += f"|exact={c.require_exact}|complete={c.require_complete}"
    if c.allow_approximation:                      # only when set, so every other key is unchanged
        envelope += "|approx=True"
    perms = ",".join(sorted(c.permissions))
    policy_fingerprint = _h(f"{c.tenant or '∅'}|{perms}|{c.sensitivity}")
    return PlanCacheKey(
        intent_normalized=intent.normalized,
        source_fingerprint=_h("|".join(sources)),
        policy_fingerprint=policy_fingerprint,
        constraint_envelope=_h(envelope),
    )


def scope_fingerprint(tenant: str | None, permissions: tuple[str, ...] = ()) -> str:
    """Isolation salt for an authenticated identity, reused by overlays that scope a plan cache from an
    ambient principal rather than from ``Constraints`` (e.g. the enterprise identity-scoped cache). Kept
    here so the AGPL default and any overlay derive the tenant/permission fingerprint the same way."""
    perms = ",".join(sorted(permissions))
    return _h(f"{tenant or '∅'}|{perms}")


class NullPlanCache:
    """v0.1: always misses. Kept for the v0.1 conformance profile and for callers that opt out of
    caching (e.g. an online optimizer that must re-select every call)."""

    def get(self, key: PlanCacheKey) -> Plan | None:
        return None

    def put(self, key: PlanCacheKey, plan: Plan) -> None:
        return None


class SnapshotPlanCache:
    """v0.2 deterministic-replay cache: an exact-match store keyed on :class:`PlanCacheKey` (whose
    ``source_fingerprint`` pins the evidence identity). Same intent + same pinned sources + same
    policy/constraints ⇒ HIT (replay reuses the sealed plan); a mutated source version ⇒ new
    ``source_fingerprint`` ⇒ MISS (re-plan). Principle #7 made load-bearing rather than a stub.

    In-memory and process-local; a durable backend (keyed identically) can drop in behind this contract.
    """

    def __init__(self) -> None:
        self._store: dict[PlanCacheKey, Plan] = {}

    def get(self, key: PlanCacheKey) -> Plan | None:
        return self._store.get(key)

    def put(self, key: PlanCacheKey, plan: Plan) -> None:
        self._store[key] = plan
