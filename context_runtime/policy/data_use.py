"""Provider data-use policy: the schema, provenance labels and the deterministic decision function (PUBLIC).

Each provider (and, optionally, each capability) carries a ``data_use`` block: an explicit tri-state per
dimension (ALLOWED / RESTRICTED / PROHIBITED / UNKNOWN; UNKNOWN is a denial), agent-registration and
metered-API facts, and provenance for every claim (clause, URL, confidence, legal-review status).

Data carries a :class:`Label` (the provider policy it came from, frozen at tagging time) through every
transformation: derived or aggregated data inherits the union of its inputs' leaves, so the STRICTEST
restriction of any input applies, and nothing in this module can relax a label. :func:`decide` is a pure
function of (request, labels, optional registry): no clock, no I/O, no model, no randomness.

This module is standard-library only and is kept byte-identical in agentic-os and context-runtime
(``tests/data/data_use_conformance.json`` is run against both). It is generic policy infrastructure; it contains
no adaptive-intelligence logic. See docs/adr/ADR-provider-data-use-policy.md and docs/PROVIDER_DATA_USE_POLICY.md.
"""
from __future__ import annotations

import enum
import hashlib
import hmac
import json
from dataclasses import dataclass, field, replace
from typing import Any, Dict, Generic, Iterable, List, Mapping, Optional, Sequence, Tuple, TypeVar

SCHEMA = "provider-data-use/v1"
RECEIPT_SCHEMA = "data-use-decision/v1"
T = TypeVar("T")


class PolicyError(ValueError):
    """A policy document is malformed or asserts something the review rules do not allow (loud, at load time)."""


class LabelError(ValueError):
    """A label or envelope is missing, malformed, or fails its integrity check."""


class UntaggedInputError(LabelError):
    """A derivation was given an input with no provenance (the way a tag is stripped). Use ``local()`` for data
    that really has no provider, or ``synthetic()`` for generated data."""


# ── vocabulary ────────────────────────────────────────────────────────────────────────────────────────────
class Tri(str, enum.Enum):
    ALLOWED = "ALLOWED"
    RESTRICTED = "RESTRICTED"        # allowed only while every named condition is attested (and within any limit)
    PROHIBITED = "PROHIBITED"
    UNKNOWN = "UNKNOWN"              # a denial: unknown is never silently authorised

    @property
    def strictness(self) -> int:
        return _STRICT[self.value]


_STRICT = {"ALLOWED": 0, "RESTRICTED": 1, "UNKNOWN": 2, "PROHIBITED": 3}


class LegalReview(str, enum.Enum):
    UNREVIEWED = "UNREVIEWED"
    REVIEWED = "REVIEWED"                       # counsel read the public terms
    CLARIFIED_IN_WRITING = "CLARIFIED_IN_WRITING"   # the provider confirmed the reading in writing

    @property
    def reviewed(self) -> bool:
        return self is not LegalReview.UNREVIEWED


class Confidence(str, enum.Enum):
    CONFIRMED = "CONFIRMED"          # read on an official provider page
    UNCONFIRMED = "UNCONFIRMED"      # third party, snippet, inference, or not found


class Purpose(str, enum.Enum):
    INVOKE = "INVOKE"                              # call the provider (registration + metering checks)
    MODEL_INFERENCE = "MODEL_INFERENCE"            # send data to a model for inference (no weight change)
    RETAIN = "RETAIN"                              # keep a copy beyond the request
    ADAPTIVE_LEARNING = "ADAPTIVE_LEARNING"        # runtime-level adaptation (no weight change); single-customer unless scope says otherwise
    TRAINING = "TRAINING"                          # model training / fine-tuning (weights change)
    CROSS_CUSTOMER_POOL = "CROSS_CUSTOMER_POOL"    # pooling across customers (analytics, benchmarks, shared stores)
    EXPORT = "EXPORT"                              # data leaves to a destination
    TELEMETRY = "TELEMETRY"                        # content-free operational metrics only


DIMENSIONS: Tuple[str, ...] = (
    "operational_use", "inference_with_external_models", "external_model_provider_disclosure",
    "retention_persistent_copy", "derived_aggregated_data", "runtime_adaptive_learning",
    "model_training_fine_tuning", "cross_customer_learning")

#: Dimensions where a RESTRICTED value is not honoured until counsel has reviewed it, and where ALLOWED
#: needs the provider's written clarification (ALLOWED elsewhere needs REVIEWED and a CONFIRMED clause).
HIGH_RISK = frozenset({"inference_with_external_models", "external_model_provider_disclosure", "runtime_adaptive_learning",
                       "model_training_fine_tuning", "cross_customer_learning"})
NEEDS_WRITTEN_CLARIFICATION = frozenset({"runtime_adaptive_learning", "model_training_fine_tuning", "cross_customer_learning"})

#: Closed set of attestable conditions. A policy naming anything else fails to load; a request may attest any of them.
CONDITIONS = frozenset({
    "customer_authorised_connection",   # the customer connected this provider account to this runtime
    "application_purpose_only",         # the data is used only to provide the application to that customer
    "internal_business_purpose_only",   # the customer's own internal business purposes
    "single_customer_scope",            # nothing leaves the customer's own scope
    "destination_no_training",          # the recipient is contractually barred from training on it
    "destination_zero_retention",       # the recipient does not retain it
    "destination_in_boundary",          # the recipient is inside the customer's trust boundary
    "written_agreement_with_recipient", # a written agreement with the recipient exists
    "human_approved",                   # a person approved this specific use
    "content_free",                     # counts, sizes, latencies, costs: no provider content
    "agent_registered",                 # the agent identity is registered with the provider
    "metering_acknowledged",            # the metered cost of the call is acknowledged/budgeted
    "provider_written_clarification",   # the provider clarified this use in writing
    "associated_user_consent",          # the customer/user the data belongs to consented to passing it on (Xero cl. 7(b)(ii))
    "provider_use_case_approved",       # the provider approved this app's use case (Xero cl. 8)
})

RETENTION_ORDER = {"transient": 0, "session": 1, "cache": 2, "persistent": 3}   # unknown class = beyond every limit
MODEL_DESTINATIONS = ("external_model", "in_boundary_model")
EXPORT_DESTINATIONS = ("customer_system", "third_party_system", "local_file", "dataset")
NON_TRANSIENT_EXPORTS = ("third_party_system", "local_file", "dataset")


class Registration(str, enum.Enum):
    YES = "YES"
    NO = "NO"
    UNKNOWN = "UNKNOWN"


class RegStatus(str, enum.Enum):
    NOT_APPLICABLE = "NOT_APPLICABLE"
    UNREGISTERED = "UNREGISTERED"
    PENDING = "PENDING"
    REGISTERED = "REGISTERED"
    UNAVAILABLE = "UNAVAILABLE"      # the provider has no registration path for this kind of agent yet
    UNKNOWN = "UNKNOWN"


class Metering(str, enum.Enum):
    NONE = "NONE"
    PLANNED = "PLANNED"
    ACTIVE = "ACTIVE"
    UNKNOWN = "UNKNOWN"


def _enum(cls, value, what):
    if isinstance(value, bool) and cls is Registration:       # YAML 1.1 reads an unquoted NO / YES as a boolean
        value = "YES" if value else "NO"
    try:
        return cls(str(value).strip().upper() if value is not None else "")
    except ValueError:
        raise PolicyError(f"{what}: {value!r} is not one of {[m.value for m in cls]}") from None


def canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str)


def _digest(obj: Any) -> str:
    return hashlib.sha256(canonical(obj).encode("utf-8")).hexdigest()


# ── policy model ──────────────────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class DimensionPolicy:
    value: Tri = Tri.UNKNOWN
    conditions: Tuple[str, ...] = ()
    max_retention_class: Optional[str] = None    # retention_persistent_copy only
    clause: str = ""
    confidence: Confidence = Confidence.UNCONFIRMED
    note: str = ""

    def effective(self, dimension: str, review: LegalReview) -> Tuple[Tri, str]:
        """What the engine honours: the recorded value after the legal-review rules (defence in depth: the
        loader rejects these combinations too). Returns (value, why-it-was-downgraded or '')."""
        v = self.value
        if v is Tri.ALLOWED:
            need = LegalReview.CLARIFIED_IN_WRITING if dimension in NEEDS_WRITTEN_CLARIFICATION else LegalReview.REVIEWED
            ok = (review is LegalReview.CLARIFIED_IN_WRITING) or (need is LegalReview.REVIEWED and review.reviewed)
            if not ok or self.confidence is not Confidence.CONFIRMED:
                return Tri.UNKNOWN, f"ALLOWED needs {need.value} and a CONFIRMED clause (is {review.value}/{self.confidence.value})"
        if v is Tri.RESTRICTED and dimension in HIGH_RISK and not review.reviewed:
            return Tri.UNKNOWN, "RESTRICTED on a high-risk dimension is honoured only after legal review"
        return v, ""

    def to_dict(self) -> dict:
        d = {"value": self.value.value, "conditions": list(self.conditions), "clause": self.clause,
             "confidence": self.confidence.value}
        if self.max_retention_class:
            d["max_retention_class"] = self.max_retention_class
        if self.note:
            d["note"] = self.note
        return d

    @classmethod
    def from_dict(cls, d: Mapping[str, Any], *, where: str = "dimension") -> "DimensionPolicy":
        d = d or {}
        extra = set(d) - {"value", "conditions", "max_retention_class", "clause", "confidence", "note"}
        if extra:
            raise PolicyError(f"{where}: unknown keys {sorted(extra)}")
        conds = tuple(sorted({str(c) for c in (d.get("conditions") or ())}))
        bad = [c for c in conds if c not in CONDITIONS]
        if bad:
            raise PolicyError(f"{where}: unknown condition(s) {bad}; the vocabulary is closed")
        mrc = d.get("max_retention_class")
        if mrc is not None and str(mrc) not in RETENTION_ORDER:
            raise PolicyError(f"{where}: max_retention_class {mrc!r} is not one of {sorted(RETENTION_ORDER)}")
        return cls(value=_enum(Tri, d.get("value", "UNKNOWN"), f"{where}.value"), conditions=conds,
                   max_retention_class=str(mrc) if mrc is not None else None, clause=str(d.get("clause") or ""),
                   confidence=_enum(Confidence, d.get("confidence", "UNCONFIRMED"), f"{where}.confidence"),
                   note=str(d.get("note") or ""))


UNKNOWN_DIM = DimensionPolicy()


def stricter(a: DimensionPolicy, b: DimensionPolicy) -> DimensionPolicy:
    """The strictest of two dimension policies. Equal RESTRICTED values merge (union of conditions, lowest limit)."""
    if a.value is Tri.RESTRICTED and b.value is Tri.RESTRICTED:
        lim = [x for x in (a.max_retention_class, b.max_retention_class) if x]
        lowest = min(lim, key=lambda c: RETENTION_ORDER.get(c, 99)) if lim else None
        return replace(a, conditions=tuple(sorted(set(a.conditions) | set(b.conditions))), max_retention_class=lowest,
                       clause="; ".join(x for x in dict.fromkeys([a.clause, b.clause]) if x),
                       confidence=(Confidence.CONFIRMED if a.confidence is b.confidence is Confidence.CONFIRMED
                                   else Confidence.UNCONFIRMED))
    return b if b.value.strictness > a.value.strictness else a


@dataclass(frozen=True)
class AgentRegistration:
    required: Registration = Registration.UNKNOWN
    status: RegStatus = RegStatus.UNKNOWN
    clause: str = ""
    confidence: Confidence = Confidence.UNCONFIRMED
    note: str = ""
    effective_date: Optional[str] = None
    by_channel: Tuple[Tuple[str, "AgentRegistration"], ...] = ()     # e.g. ("mcp", AgentRegistration(...))

    def for_channel(self, channel: str) -> "AgentRegistration":
        return dict(self.by_channel).get(channel, self)

    def to_dict(self) -> dict:
        d = {"required": self.required.value, "status": self.status.value, "clause": self.clause,
             "confidence": self.confidence.value, "note": self.note, "effective_date": self.effective_date}
        if self.by_channel:
            d["by_channel"] = {k: v.to_dict() for k, v in self.by_channel}
        return d

    @classmethod
    def from_dict(cls, d: Optional[Mapping[str, Any]], *, where: str = "agent_registration") -> "AgentRegistration":
        d = d or {}
        chans = tuple(sorted((str(k), cls.from_dict(v, where=f"{where}.by_channel.{k}"))
                             for k, v in (d.get("by_channel") or {}).items()))
        return cls(required=_enum(Registration, d.get("required", "UNKNOWN"), f"{where}.required"),
                   status=_enum(RegStatus, d.get("status", "UNKNOWN"), f"{where}.status"), clause=str(d.get("clause") or ""),
                   confidence=_enum(Confidence, d.get("confidence", "UNCONFIRMED"), f"{where}.confidence"),
                   note=str(d.get("note") or ""), effective_date=(str(d["effective_date"]) if d.get("effective_date") else None),
                   by_channel=chans)


@dataclass(frozen=True)
class UnitCost:
    name: str
    amount: str                  # a decimal string: data, never float arithmetic in policy
    currency: str
    per: str
    note: str = ""

    def to_dict(self) -> dict:
        return {"name": self.name, "amount": self.amount, "currency": self.currency, "per": self.per, "note": self.note}


@dataclass(frozen=True)
class MeteredApi:
    mode: Metering = Metering.UNKNOWN
    unit_costs: Tuple[UnitCost, ...] = ()
    clause: str = ""
    confidence: Confidence = Confidence.UNCONFIRMED
    note: str = ""
    effective_date: Optional[str] = None

    def to_dict(self) -> dict:
        return {"mode": self.mode.value, "unit_costs": [u.to_dict() for u in self.unit_costs], "clause": self.clause,
                "confidence": self.confidence.value, "note": self.note, "effective_date": self.effective_date}

    @classmethod
    def from_dict(cls, d: Optional[Mapping[str, Any]], *, where: str = "metered_api") -> "MeteredApi":
        d = d or {}
        costs = []
        for i, u in enumerate(d.get("unit_costs") or ()):
            try:
                costs.append(UnitCost(str(u["name"]), str(u["amount"]), str(u["currency"]), str(u["per"]), str(u.get("note") or "")))
            except KeyError as e:
                raise PolicyError(f"{where}.unit_costs[{i}]: missing {e}") from None
        return cls(mode=_enum(Metering, d.get("mode", "UNKNOWN"), f"{where}.mode"), unit_costs=tuple(costs),
                   clause=str(d.get("clause") or ""), confidence=_enum(Confidence, d.get("confidence", "UNCONFIRMED"), f"{where}.confidence"),
                   note=str(d.get("note") or ""), effective_date=(str(d["effective_date"]) if d.get("effective_date") else None))


@dataclass(frozen=True)
class ProviderPolicy:
    """The resolved policy for one provider + capability (or the all-UNKNOWN policy of something not in the registry)."""
    provider: str
    capability: str = ""
    known: bool = False
    legal_review: LegalReview = LegalReview.UNREVIEWED
    source_clause: str = ""
    effective_date: Optional[str] = None
    official_url: Optional[str] = None
    last_reviewed: Optional[str] = None
    dimensions: Tuple[Tuple[str, DimensionPolicy], ...] = tuple((d, UNKNOWN_DIM) for d in DIMENSIONS)
    agent_registration: AgentRegistration = AgentRegistration()
    metered_api: MeteredApi = MeteredApi()
    unknown_reason: str = ""

    def dim(self, name: str) -> DimensionPolicy:
        return dict(self.dimensions).get(name, UNKNOWN_DIM)

    def to_dict(self) -> dict:
        return {"provider": self.provider, "capability": self.capability, "known": self.known,
                "legal_review": self.legal_review.value, "source_clause": self.source_clause,
                "effective_date": self.effective_date, "official_url": self.official_url, "last_reviewed": self.last_reviewed,
                "dimensions": {k: v.to_dict() for k, v in self.dimensions},
                "agent_registration": self.agent_registration.to_dict(), "metered_api": self.metered_api.to_dict(),
                "unknown_reason": self.unknown_reason}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "ProviderPolicy":
        dims = dict((k, DimensionPolicy.from_dict(v, where=f"dimensions.{k}")) for k, v in (d.get("dimensions") or {}).items())
        unknown = set(dims) - set(DIMENSIONS)
        if unknown:
            raise PolicyError(f"unknown dimensions {sorted(unknown)}")
        return cls(provider=str(d.get("provider", "")), capability=str(d.get("capability", "")), known=bool(d.get("known", False)),
                   legal_review=_enum(LegalReview, d.get("legal_review", "UNREVIEWED"), "legal_review"),
                   source_clause=str(d.get("source_clause") or ""), effective_date=d.get("effective_date"),
                   official_url=d.get("official_url"), last_reviewed=d.get("last_reviewed"),
                   dimensions=tuple((k, dims.get(k, UNKNOWN_DIM)) for k in DIMENSIONS),
                   agent_registration=AgentRegistration.from_dict(d.get("agent_registration")),
                   metered_api=MeteredApi.from_dict(d.get("metered_api")), unknown_reason=str(d.get("unknown_reason") or ""))

    @property
    def digest(self) -> str:
        return _digest(self.to_dict())


def unknown_policy(provider: str, capability: str = "", reason: str = "not in the policy registry") -> ProviderPolicy:
    """What anything unregistered resolves to: every dimension UNKNOWN, so every use is denied."""
    return ProviderPolicy(provider=str(provider), capability=str(capability), known=False, unknown_reason=reason)


# ── parsing (a plain dict, e.g. from YAML) ──────────────────────────────────────────────────────────────────
_PROVIDER_KEYS = {"legal_review", "source_clause", "effective_date", "official_url", "last_reviewed", "data_use",
                  "agent_registration", "metered_api", "capabilities", "family", "notes"}
_CAP_KEYS = {"legal_review", "data_use", "agent_registration", "metered_api", "loosen", "source_clause", "last_reviewed", "notes"}


def _validate_dim(provider: str, dim: str, d: DimensionPolicy, review: LegalReview, has_url: bool, where: str) -> None:
    if dim not in DIMENSIONS:
        raise PolicyError(f"{where}: unknown dimension {dim!r}")
    if d.max_retention_class and dim != "retention_persistent_copy":
        raise PolicyError(f"{where}: max_retention_class belongs to retention_persistent_copy only")
    if d.value is Tri.ALLOWED:
        if d.conditions:
            raise PolicyError(f"{where}: ALLOWED cannot carry conditions (use RESTRICTED)")
        eff, why = d.effective(dim, review)
        if eff is not Tri.ALLOWED:
            raise PolicyError(f"{where}: {why}")
    if d.value is Tri.RESTRICTED and not (d.conditions or d.max_retention_class):
        raise PolicyError(f"{where}: RESTRICTED must name at least one condition or a retention limit")
    if d.value in (Tri.ALLOWED, Tri.RESTRICTED, Tri.PROHIBITED) and not d.clause:
        raise PolicyError(f"{where}: {d.value.value} must cite a clause")
    if d.confidence is Confidence.CONFIRMED and not has_url:
        raise PolicyError(f"{where}: a CONFIRMED claim needs the provider's official_url")


def _check_dates(where: str, *vals: Optional[str]) -> None:
    import re
    for v in vals:
        if v is not None and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(v)):
            raise PolicyError(f"{where}: date {v!r} must be YYYY-MM-DD (or null)")


def parse_provider(provider: str, node: Mapping[str, Any]) -> Tuple[ProviderPolicy, Dict[str, ProviderPolicy]]:
    """Parse one provider block into (provider-level policy, {capability: effective policy})."""
    extra = set(node) - _PROVIDER_KEYS
    if extra:
        raise PolicyError(f"{provider}: unknown keys {sorted(extra)}")
    review = _enum(LegalReview, node.get("legal_review", "UNREVIEWED"), f"{provider}.legal_review")
    url = node.get("official_url")
    eff, last = node.get("effective_date"), node.get("last_reviewed")
    eff, last = (str(eff) if eff else None), (str(last) if last else None)
    _check_dates(provider, eff, last)
    dims = {d: UNKNOWN_DIM for d in DIMENSIONS}
    for dim, raw in (node.get("data_use") or {}).items():
        d = DimensionPolicy.from_dict(raw, where=f"{provider}.data_use.{dim}")
        _validate_dim(provider, dim, d, review, bool(url), f"{provider}.data_use.{dim}")
        dims[dim] = d
    if review is not LegalReview.UNREVIEWED and not last:
        raise PolicyError(f"{provider}: legal_review {review.value} requires last_reviewed")
    base = ProviderPolicy(
        provider=provider, known=True, legal_review=review, source_clause=str(node.get("source_clause") or ""),
        effective_date=eff, official_url=str(url) if url else None, last_reviewed=last,
        dimensions=tuple((k, dims[k]) for k in DIMENSIONS),
        agent_registration=AgentRegistration.from_dict(node.get("agent_registration"), where=f"{provider}.agent_registration"),
        metered_api=MeteredApi.from_dict(node.get("metered_api"), where=f"{provider}.metered_api"))
    caps: Dict[str, ProviderPolicy] = {}
    for cap, cnode in (node.get("capabilities") or {}).items():
        cnode = cnode or {}
        extra = set(cnode) - _CAP_KEYS
        if extra:
            raise PolicyError(f"{provider}.{cap}: unknown keys {sorted(extra)}")
        caps[str(cap)] = apply_override(base, str(cap), cnode)
    return base, caps


def apply_override(base: ProviderPolicy, capability: str, cnode: Mapping[str, Any]) -> ProviderPolicy:
    """A capability block can only TIGHTEN the provider block (strictest per dimension), unless it sets
    ``loosen: true`` AND carries its own legal_review of REVIEWED or better: then its values replace the provider's."""
    where = f"{base.provider}.{capability}"
    own_review = _enum(LegalReview, cnode["legal_review"], f"{where}.legal_review") if cnode.get("legal_review") else None
    loosen = bool(cnode.get("loosen", False))
    if loosen and not (own_review and own_review.reviewed):
        raise PolicyError(f"{where}: loosen requires the capability's own legal_review of REVIEWED or CLARIFIED_IN_WRITING")
    review = own_review if (loosen and own_review) else base.legal_review
    dims = dict(base.dimensions)
    for dim, raw in (cnode.get("data_use") or {}).items():
        d = DimensionPolicy.from_dict(raw, where=f"{where}.data_use.{dim}")
        _validate_dim(base.provider, dim, d, review, bool(base.official_url), f"{where}.data_use.{dim}")
        dims[dim] = d if loosen else stricter(dims.get(dim, UNKNOWN_DIM), d)
    return replace(
        base, capability=capability, legal_review=review, dimensions=tuple((k, dims[k]) for k in DIMENSIONS),
        source_clause=str(cnode.get("source_clause") or base.source_clause),
        last_reviewed=str(cnode["last_reviewed"]) if cnode.get("last_reviewed") else base.last_reviewed,
        agent_registration=(AgentRegistration.from_dict(cnode["agent_registration"], where=f"{where}.agent_registration")
                            if "agent_registration" in cnode else base.agent_registration),
        metered_api=(MeteredApi.from_dict(cnode["metered_api"], where=f"{where}.metered_api")
                     if "metered_api" in cnode else base.metered_api))


class PolicyRegistry:
    """Providers × capabilities → :class:`ProviderPolicy`. Anything not registered resolves to the all-UNKNOWN policy."""

    def __init__(self, providers: Mapping[str, ProviderPolicy], capabilities: Mapping[Tuple[str, str], ProviderPolicy],
                 *, aliases: Optional[Mapping[str, str]] = None, unreviewed: Iterable[str] = (),
                 known_capabilities: Optional[Mapping[str, Iterable[str]]] = None, contract_version: str = SCHEMA):
        self._providers = dict(providers)
        self._caps = dict(capabilities)
        self._aliases = {self._norm(k): self._norm(v) for k, v in (aliases or {}).items()}
        self._unreviewed = frozenset(self._norm(p) for p in unreviewed)
        self._known = None if known_capabilities is None else {self._norm(p): frozenset(c) for p, c in known_capabilities.items()}
        self.contract_version = contract_version

    @staticmethod
    def _norm(p: str) -> str:
        return str(p or "").strip().lower()

    @classmethod
    def from_dict(cls, doc: Mapping[str, Any], *, known_capabilities: Optional[Mapping[str, Iterable[str]]] = None) -> "PolicyRegistry":
        if doc.get("contract_version") != SCHEMA:
            raise PolicyError(f"contract_version must be {SCHEMA!r}")
        providers, caps = {}, {}
        for p, node in (doc.get("providers") or {}).items():
            base, cs = parse_provider(cls._norm(p), node or {})
            providers[base.provider] = base
            caps.update({(base.provider, c): v for c, v in cs.items()})
        aliases = dict(doc.get("aliases") or {})
        for a, target in aliases.items():
            if cls._norm(target) not in providers and cls._norm(target) not in {cls._norm(u) for u in doc.get("providers_unreviewed") or ()}:
                raise PolicyError(f"alias {a!r} points at unregistered provider {target!r}")
        return cls(providers, caps, aliases=aliases, unreviewed=doc.get("providers_unreviewed") or (),
                   known_capabilities=known_capabilities, contract_version=doc["contract_version"])

    def canonical_provider(self, provider: str) -> str:
        n = self._norm(provider)
        return self._aliases.get(n, n)

    def providers(self) -> Tuple[str, ...]:
        return tuple(sorted(set(self._providers) | self._unreviewed))

    def has_provider(self, provider: str) -> bool:
        p = self.canonical_provider(provider)
        return p in self._providers or p in self._unreviewed

    def provider_policy(self, provider: str) -> ProviderPolicy:
        p = self.canonical_provider(provider)
        if p in self._providers:
            return self._providers[p]
        if p in self._unreviewed:
            return replace(unknown_policy(p, "", "provider listed but its terms have not been reviewed"), known=True)
        return unknown_policy(p, "", "provider is not in the policy registry")

    def capabilities_of(self, provider: str) -> Tuple[str, ...]:
        p = self.canonical_provider(provider)
        names = {c for (pp, c) in self._caps if pp == p} | set((self._known or {}).get(p, ()))
        return tuple(sorted(names))

    def resolve(self, provider: str, capability: str) -> ProviderPolicy:
        """The policy a use of ``capability`` on ``provider`` is held to. Never raises; unknown means all-UNKNOWN."""
        p, cap = self.canonical_provider(provider), str(capability or "").strip()
        if not p or not self.has_provider(p):
            return unknown_policy(p or str(provider), cap, "provider is not in the policy registry")
        if not cap:
            return unknown_policy(p, "", "no capability named: a use must resolve to a provider AND a capability")
        if (p, cap) in self._caps:
            return self._caps[(p, cap)]
        if self._known is not None and cap not in self._known.get(p, frozenset()):
            return unknown_policy(p, cap, "capability is not in the connector capability registry")
        base = self.provider_policy(p)
        return replace(base, capability=cap)


# ── provenance labels ───────────────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Leaf:
    """One provider policy a piece of data is subject to, frozen at tagging time."""
    policy: Optional[ProviderPolicy]          # None only for synthetic leaves
    synthetic: bool = False
    generator: str = ""                       # synthetic only: what produced it
    tenant: Optional[str] = None              # the customer the data belongs to
    refs: Tuple[str, ...] = ()                # record ids (never content)
    via: Tuple[str, ...] = ()                 # hops it passed through, e.g. ("mcp:filesystem",)

    @property
    def provider(self) -> str:
        return self.policy.provider if self.policy else f"synthetic:{self.generator}"

    @property
    def capability(self) -> str:
        return self.policy.capability if self.policy else ""

    @property
    def identity(self) -> Tuple:
        return (self.provider, self.capability, self.synthetic, self.tenant, self.policy.digest if self.policy else "")

    def to_dict(self) -> dict:
        return {"policy": self.policy.to_dict() if self.policy else None, "synthetic": self.synthetic, "generator": self.generator,
                "tenant": self.tenant, "refs": list(self.refs), "via": list(self.via)}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Leaf":
        pol = d.get("policy")
        return cls(policy=ProviderPolicy.from_dict(pol) if pol else None, synthetic=bool(d.get("synthetic", False)),
                   generator=str(d.get("generator") or ""), tenant=d.get("tenant"), refs=tuple(d.get("refs") or ()),
                   via=tuple(d.get("via") or ()))


def _merge_leaves(leaves: Iterable[Leaf]) -> Tuple[Leaf, ...]:
    by: Dict[Tuple, Leaf] = {}
    for lf in leaves:
        cur = by.get(lf.identity)
        by[lf.identity] = lf if cur is None else replace(
            cur, refs=tuple(sorted(set(cur.refs) | set(lf.refs)))[:64], via=tuple(dict.fromkeys(cur.via + lf.via)))
    return tuple(sorted(by.values(), key=lambda x: x.identity))


@dataclass(frozen=True)
class Label:
    """The provenance of a piece of data. ``leaves`` empty = locally authored data with no provider (declared with
    :func:`local`, never inferred). Nothing here lowers a restriction: merging only unions leaves."""
    leaves: Tuple[Leaf, ...] = ()
    derived: bool = False
    transforms: Tuple[str, ...] = ()
    seal: str = ""

    def _body(self) -> dict:
        return {"derived": self.derived, "transforms": list(self.transforms), "leaves": [lf.to_dict() for lf in self.leaves]}

    def compute_seal(self, key: Optional[bytes]) -> str:
        body = canonical(self._body()).encode("utf-8")
        return ("hmac:" + hmac.new(key, body, hashlib.sha256).hexdigest()) if key else ("sha256:" + hashlib.sha256(body).hexdigest())

    def sealed(self, key: Optional[bytes] = None) -> "Label":
        return replace(self, seal=self.compute_seal(key))

    def verify(self, key: Optional[bytes] = None) -> bool:
        """With a key: the seal must be that key's HMAC (a forged or edited label fails). Without: the label must at least
        be internally consistent (catches accidental edits only; it is not tamper-proof against a caller who can recompute it)."""
        if not self.seal:
            return False
        return hmac.compare_digest(self.seal, self.compute_seal(key))

    @property
    def synthetic_only(self) -> bool:
        return bool(self.leaves) and all(lf.synthetic for lf in self.leaves)

    @property
    def tenants(self) -> frozenset:
        return frozenset(lf.tenant for lf in self.leaves if lf.tenant is not None and not lf.synthetic)

    @property
    def digest(self) -> str:
        return _digest(self._body())

    def to_dict(self) -> dict:
        return {**self._body(), "seal": self.seal}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Label":
        if not isinstance(d, Mapping) or "leaves" not in d:
            raise LabelError("not a data-use label")
        try:
            return cls(leaves=tuple(Leaf.from_dict(x) for x in d["leaves"]), derived=bool(d.get("derived", False)),
                       transforms=tuple(d.get("transforms") or ()), seal=str(d.get("seal") or ""))
        except (PolicyError, KeyError, TypeError, AttributeError, ValueError) as e:
            raise LabelError(f"malformed label: {e}") from None


def label_for(policy: ProviderPolicy, *, tenant: Optional[str] = None, ref: str = "", via: Sequence[str] = (),
              key: Optional[bytes] = None) -> Label:
    return Label((Leaf(policy=policy, tenant=tenant, refs=(ref,) if ref else (), via=tuple(via)),)).sealed(key)


def synthetic_label(generator: str, *, key: Optional[bytes] = None) -> Label:
    if not str(generator).strip():
        raise LabelError("synthetic data must name its generator")
    return Label((Leaf(policy=None, synthetic=True, generator=str(generator).strip()),)).sealed(key)


def local_label(key: Optional[bytes] = None) -> Label:
    """Data authored here, with no provider behind it (an explicit declaration, not a default)."""
    return Label(()).sealed(key)


@dataclass(frozen=True)
class Tagged(Generic[T]):
    """A value together with its label. Anything that moves provider data between connectors, exports, stores or
    models should move a ``Tagged``; the gates treat a bare value as untagged."""
    value: T
    label: Label

    def to_envelope(self) -> dict:
        return {"data": self.value, "_data_use": self.label.to_dict()}

    @classmethod
    def from_envelope(cls, env: Mapping[str, Any], *, key: Optional[bytes] = None) -> "Tagged":
        if not isinstance(env, Mapping) or "_data_use" not in env:
            raise LabelError("envelope has no _data_use label (the tag was stripped)")
        label = Label.from_dict(env["_data_use"])
        if not label.verify(key):
            raise LabelError("envelope label fails its integrity check")
        return cls(env.get("data"), label)


def merge_labels(labels: Iterable[Label], *, derived: bool = False, transform: str = "", key: Optional[bytes] = None,
                 verify: bool = True) -> Label:
    """Union of the inputs' leaves, re-sealed. Every input must pass its integrity check first (``verify``), otherwise merging would
    launder a forged or edited label by re-sealing it."""
    labels = list(labels)
    if verify:
        for lb in labels:
            if not lb.verify(key):
                raise LabelError("an input label fails its integrity check")
    leaves = _merge_leaves(lf for lb in labels for lf in lb.leaves)
    transforms = list(dict.fromkeys(t for lb in labels for t in lb.transforms))
    if transform:
        transforms = list(dict.fromkeys(transforms + [transform]))
    return Label(leaves, derived=derived or any(lb.derived for lb in labels), transforms=tuple(transforms)).sealed(key)


def derive(value: T, *inputs: Any, transform: str, key: Optional[bytes] = None) -> Tagged[T]:
    """Mark ``value`` as derived from ``inputs`` (all must be :class:`Tagged`): the result carries every input's
    leaves, so the strictest restriction of any input applies. A bare input raises: that is how a tag is laundered."""
    if not inputs:
        raise UntaggedInputError("derive needs at least one input; use local() or synthetic() for data with no provider")
    if not str(transform).strip():
        raise LabelError("a derivation must name its transform")
    for i, x in enumerate(inputs):
        if not isinstance(x, Tagged):
            raise UntaggedInputError(f"input {i} has no provenance ({type(x).__name__}): wrap it with local() if it has no provider")
    return Tagged(value, merge_labels((x.label for x in inputs), derived=True, transform=str(transform), key=key))


def collect(values: Iterable[Any], *, key: Optional[bytes] = None) -> Tuple[Label, List[Any]]:
    """The union label of a collection of Tagged values (not 'derived': nothing was transformed) and the bare values."""
    vals = list(values)
    for i, x in enumerate(vals):
        if not isinstance(x, Tagged):
            raise UntaggedInputError(f"item {i} has no provenance ({type(x).__name__})")
    return merge_labels((x.label for x in vals), key=key), [x.value for x in vals]


# ── the decision ────────────────────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class DataUseRequest:
    purpose: Purpose
    label: Optional[Label]                       # None = the data carried no provenance at all
    point: str = ""                              # the enforcement point asking, for the receipt
    destination_kind: str = ""                   # external_model | in_boundary_model | customer_system | third_party_system | local_file | dataset
    destination_id: str = ""
    retention_class: str = "transient"           # transient | session | cache | persistent
    scope: str = "single_customer"               # or cross_customer (a shared store, a pooled dataset)
    tenant: Optional[str] = None                 # the customer on whose behalf the use happens
    data_form: str = "content"                   # content | content_free
    conditions: frozenset = frozenset()          # conditions the enforcement point attests are met
    channel: str = "direct"                      # direct | mcp | ...
    untagged: str = "deny"                       # deny | allow: what an unlabelled input means at this point
    produces_derived: bool = False               # the use itself creates derived data (learning artefacts, datasets)


@dataclass(frozen=True)
class Finding:
    provider: str
    capability: str
    dimension: str
    recorded: str
    effective: str
    verdict: str          # allow | deny | exempt
    code: str
    clause: str
    detail: str

    def to_dict(self) -> dict:
        return dict(self.__dict__)


@dataclass(frozen=True)
class DataUseDecision:
    allowed: bool
    code: str
    reason: str
    clause_ref: str
    purpose: str
    point: str
    findings: Tuple[Finding, ...]
    synthetic_exempt: bool
    decision_id: str
    policy_digest: str
    request_summary: Mapping[str, Any] = field(default_factory=dict)
    notes: Tuple[str, ...] = ()

    @property
    def denials(self) -> Tuple[Finding, ...]:
        return tuple(f for f in self.findings if f.verdict == "deny")

    def receipt(self) -> dict:
        """A JSON-able record of the decision. Carries no provider content, only identifiers, clauses and verdicts."""
        r = {"schema": RECEIPT_SCHEMA, "decision_id": self.decision_id, "allowed": self.allowed, "code": self.code,
             "reason": self.reason, "clause_ref": self.clause_ref, "purpose": self.purpose, "point": self.point,
             "synthetic_exempt": self.synthetic_exempt, "policy_digest": self.policy_digest,
             "request": dict(self.request_summary), "findings": [f.to_dict() for f in self.findings], "notes": list(self.notes)}
        if self.synthetic_exempt:
            r["synthetic_note"] = ("exempt from provider data-use policy: the data is tagged synthetic (generated, "
                                   "no provider data); the exemption is recorded here by design")
        return r


_DENIAL_ORDER = {"UNKNOWN_PROVIDER_OR_CAPABILITY": 0, "DIMENSION_PROHIBITED": 1, "AGENT_NOT_REGISTERED": 2, "DIMENSION_UNKNOWN": 3,
                 "RETENTION_LIMIT": 4, "CONDITIONS_UNMET": 5, "METERING_NOT_ACKNOWLEDGED": 6}


def _rank(cls_name: str) -> int:
    return RETENTION_ORDER.get(cls_name, 99)


def _required(req: DataUseRequest, label: Label) -> Tuple[List[str], List[str], str]:
    """(dimensions, notes, bad_request_reason) the purpose needs for each non-synthetic leaf. Pure table lookup."""
    p, dims, notes = req.purpose, ["operational_use"], []
    retained = _rank(req.retention_class) > 0
    cross = (req.scope == "cross_customer" or len(label.tenants) > 1 or
             (req.tenant is not None and any(t != req.tenant for t in label.tenants)))
    if req.retention_class not in RETENTION_ORDER:
        return [], notes, f"unknown retention class {req.retention_class!r}"
    if p is Purpose.INVOKE:
        pass
    elif p is Purpose.TELEMETRY:
        if req.data_form != "content_free":
            return [], notes, "telemetry must be content-free; content is a RETAIN or EXPORT"
    elif p is Purpose.MODEL_INFERENCE:
        if req.destination_kind == "external_model":
            dims += ["inference_with_external_models", "external_model_provider_disclosure"]
        elif req.destination_kind != "in_boundary_model":
            return [], notes, f"model destination {req.destination_kind!r} must be external_model or in_boundary_model"
        if retained:
            dims.append("retention_persistent_copy")
    elif p is Purpose.RETAIN:
        if retained:
            dims.append("retention_persistent_copy")
    elif p is Purpose.ADAPTIVE_LEARNING:
        dims += ["runtime_adaptive_learning", "derived_aggregated_data"] + (["retention_persistent_copy"] if retained else [])
        if cross:
            dims.append("cross_customer_learning")
    elif p is Purpose.TRAINING:
        dims += ["model_training_fine_tuning", "derived_aggregated_data"] + (["retention_persistent_copy"] if retained else [])
        if cross:
            dims.append("cross_customer_learning")
    elif p is Purpose.CROSS_CUSTOMER_POOL:
        dims += ["cross_customer_learning", "derived_aggregated_data"] + (["retention_persistent_copy"] if retained else [])
    elif p is Purpose.EXPORT:
        if req.destination_kind not in EXPORT_DESTINATIONS:
            return [], notes, f"export destination {req.destination_kind!r} must be one of {list(EXPORT_DESTINATIONS)}"
        if req.destination_kind in NON_TRANSIENT_EXPORTS:       # a copy now exists outside this runtime
            dims.append("retention_persistent_copy")
            if _rank(req.retention_class) < RETENTION_ORDER["persistent"]:
                notes.append("export to a file, dataset or third-party system is treated as a persistent copy")
        if cross:
            dims.append("cross_customer_learning")
    else:  # pragma: no cover
        return [], notes, f"unknown purpose {p!r}"
    # Derived/aggregated data is gated beyond the operational loop: anywhere it leaves the transient, in-boundary, own-customer path.
    leaves_loop = (p in (Purpose.ADAPTIVE_LEARNING, Purpose.TRAINING, Purpose.CROSS_CUSTOMER_POOL) or req.produces_derived
                   or (p is Purpose.MODEL_INFERENCE and req.destination_kind == "external_model")
                   or (p is Purpose.EXPORT and req.destination_kind in NON_TRANSIENT_EXPORTS) or retained)
    if label.derived and leaves_loop and "derived_aggregated_data" not in dims:
        dims.append("derived_aggregated_data")
    return list(dict.fromkeys(dims)), notes, ""


def _effective_retention(req: DataUseRequest) -> str:
    """The retention class a use is judged at: an export to a file, dataset or third-party system leaves a copy outside this runtime, so it is
    persistent whatever class the caller declared (a lower declared class can never relax it)."""
    if req.purpose is Purpose.EXPORT and req.destination_kind in NON_TRANSIENT_EXPORTS and _rank(req.retention_class) < RETENTION_ORDER["persistent"]:
        return "persistent"
    return req.retention_class


def _retention_ok(d: DimensionPolicy, eff: Tri, requested: str) -> bool:
    if eff is Tri.ALLOWED:
        return True
    if eff is Tri.RESTRICTED:
        return _rank(requested) <= _rank(d.max_retention_class or "persistent")
    return False


def _eval_leaf(lf: Leaf, req: DataUseRequest, dims: Sequence[str], registry: Optional[PolicyRegistry]) -> List[Finding]:
    pol = lf.policy
    assert pol is not None
    if registry is not None:
        # Re-resolve now: policy may have tightened since the data was tagged. Data dimensions take the strictest of the
        # frozen label and today's registry; legal review takes the lower of the two; registration and metering are
        # facts about the call being made now, so today's registry wins.
        current = registry.resolve(pol.provider, pol.capability)
        merged = {k: stricter(pol.dim(k), current.dim(k)) for k in DIMENSIONS}
        lowest = min((pol.legal_review, current.legal_review), key=lambda r: list(LegalReview).index(r))
        pol = replace(pol, known=pol.known and current.known, dimensions=tuple((k, merged[k]) for k in DIMENSIONS),
                      unknown_reason=current.unknown_reason or pol.unknown_reason, legal_review=lowest,
                      agent_registration=current.agent_registration, metered_api=current.metered_api)
    out: List[Finding] = []
    if not pol.known:
        return [Finding(pol.provider, pol.capability, "*", "UNKNOWN", "UNKNOWN", "deny", "UNKNOWN_PROVIDER_OR_CAPABILITY", "",
                        pol.unknown_reason or "not in the policy registry")]
    for dim in dims:
        d = pol.dim(dim)
        eff, why = d.effective(dim, pol.legal_review)
        base = dict(provider=pol.provider, capability=pol.capability, dimension=dim, recorded=d.value.value, effective=eff.value, clause=d.clause)
        if dim == "retention_persistent_copy":
            held = _effective_retention(req)
            if _rank(held) == 0:
                continue
            if eff in (Tri.UNKNOWN, Tri.PROHIBITED):
                out.append(Finding(**base, verdict="deny", code="DIMENSION_" + eff.value,
                                   detail=f"{dim} is {eff.value}: only transient (in-process) handling is allowed" + (f" ({why})" if why else "")))
                continue
            if not _retention_ok(d, eff, held):
                out.append(Finding(**base, verdict="deny", code="RETENTION_LIMIT",
                                   detail=f"retention {held!r} exceeds the limit {d.max_retention_class!r}"))
                continue
        if eff is Tri.ALLOWED:
            out.append(Finding(**base, verdict="allow", code="ALLOWED", detail=""))
        elif eff is Tri.RESTRICTED:
            missing = sorted(set(d.conditions) - set(req.conditions))
            if missing:
                out.append(Finding(**base, verdict="deny", code="CONDITIONS_UNMET", detail=f"{dim} is RESTRICTED; unmet condition(s): {', '.join(missing)}"))
            else:
                out.append(Finding(**base, verdict="allow", code="RESTRICTED_CONDITIONS_MET", detail=f"conditions attested: {', '.join(d.conditions) or 'retention limit'}"))
        elif eff is Tri.PROHIBITED:
            out.append(Finding(**base, verdict="deny", code="DIMENSION_PROHIBITED", detail=f"{dim} is PROHIBITED by the provider's terms"))
        else:
            out.append(Finding(**base, verdict="deny", code="DIMENSION_UNKNOWN",
                               detail=f"{dim} is UNKNOWN: unknown is a denial" + (f" ({why or pol.unknown_reason})" if (why or pol.unknown_reason) else "")))
    if req.purpose is Purpose.INVOKE:
        out += _eval_invoke(pol, req)
    return out


def _eval_invoke(pol: ProviderPolicy, req: DataUseRequest) -> List[Finding]:
    out: List[Finding] = []
    base = dict(provider=pol.provider, capability=pol.capability)
    reg = pol.agent_registration.for_channel(req.channel)
    f = dict(base, dimension="agent_registration", recorded=f"{reg.required.value}/{reg.status.value}", effective=reg.required.value, clause=reg.clause)
    if reg.required is Registration.UNKNOWN:
        out.append(Finding(**f, verdict="deny", code="AGENT_REGISTRATION_UNKNOWN", detail=f"whether this provider requires agent registration on channel {req.channel!r} is UNKNOWN"))
    elif reg.required is Registration.YES and not (reg.status is RegStatus.REGISTERED and "agent_registered" in req.conditions):
        out.append(Finding(**f, verdict="deny", code="AGENT_NOT_REGISTERED",
                           detail=f"agent registration is required (status {reg.status.value}) and must be attested as agent_registered"))
    else:
        out.append(Finding(**f, verdict="allow", code="REGISTRATION_OK", detail=""))
    m = pol.metered_api
    g = dict(base, dimension="metered_api", recorded=m.mode.value, effective=m.mode.value, clause=m.clause)
    if m.mode is Metering.UNKNOWN:
        out.append(Finding(**g, verdict="deny", code="METERING_UNKNOWN", detail="whether calls are metered is UNKNOWN"))
    elif m.mode is Metering.ACTIVE and "metering_acknowledged" not in req.conditions:
        out.append(Finding(**g, verdict="deny", code="METERING_NOT_ACKNOWLEDGED", detail="calls are metered and the cost has not been acknowledged"))
    else:
        out.append(Finding(**g, verdict="allow", code="METERING_PLANNED_NOTED" if m.mode is Metering.PLANNED else "METERING_OK",
                           detail="metering is planned: costs will apply" if m.mode is Metering.PLANNED else ""))
    return out


def decide(request: DataUseRequest, *, registry: Optional[PolicyRegistry] = None, seal_key: Optional[bytes] = None) -> DataUseDecision:
    """Allow or deny one use of (possibly provider-derived) data. Pure and deterministic: the same request and policies always
    give the same decision, reason and clause reference. Unknown provider, unknown capability, an UNKNOWN dimension, an
    unmet condition, a missing or invalid label: all deny, and the receipt records which and why."""
    label = request.label
    summary = {"purpose": request.purpose.value, "point": request.point, "destination_kind": request.destination_kind,
               "destination_id": request.destination_id, "retention_class": request.retention_class, "scope": request.scope,
               "conditions": sorted(request.conditions), "channel": request.channel, "label_digest": label.digest if label else None}

    def done(allowed: bool, code: str, reason: str, clause: str, findings: Sequence[Finding], *, synthetic: bool = False,
             notes: Sequence[str] = ()) -> DataUseDecision:
        pdig = _digest(sorted(lf.policy.digest for lf in (label.leaves if label else ()) if lf.policy))
        did = _digest({"req": summary, "code": code, "allowed": allowed, "pol": pdig, "f": [f.to_dict() for f in findings]})[:24]
        return DataUseDecision(allowed, code, reason, clause, request.purpose.value, request.point, tuple(findings), synthetic,
                               did, pdig, summary, tuple(notes))

    def deny(code: str, reason: str, clause: str = "") -> DataUseDecision:
        return done(False, code, reason, clause, [Finding("", "", "*", "", "", "deny", code, clause, reason)])

    if label is None:
        if request.untagged == "allow":
            return done(True, "ALLOW_UNTAGGED_LOCAL", "no provenance and this point treats untagged data as local (recorded)", "", (),
                        notes=("untagged input accepted by policy at this point",))
        return deny("DENY_UNTAGGED", "the data carries no provenance label: it may have been stripped, so it is treated as unknown provider data")
    if not label.verify(seal_key):
        return deny("DENY_TAG_INTEGRITY", "the provenance label is missing its seal or fails its integrity check")
    if not label.leaves:
        return done(True, "ALLOW_NO_PROVIDER_DATA", "declared local data: no provider policy applies", "", ())
    dims, notes, bad = _required(request, label)
    if bad:
        return deny("DENY_BAD_REQUEST", bad)
    findings: List[Finding] = []
    exempt = [lf for lf in label.leaves if lf.synthetic]
    for lf in exempt:
        findings.append(Finding(lf.provider, "", "*", "SYNTHETIC", "EXEMPT", "exempt", "SYNTHETIC_EXEMPT", "",
                                "synthetic data is exempt from provider data-use policy"))
    for lf in label.leaves:
        if not lf.synthetic:
            findings += _eval_leaf(lf, request, dims, registry)
    denials = [f for f in findings if f.verdict == "deny"]
    if denials:
        first = sorted(denials, key=lambda f: _DENIAL_ORDER.get(f.code, 9))[0]      # the most telling denial heads the receipt
        return done(False, "DENY_" + first.code if not first.code.startswith("DENY_") else first.code,
                    f"{first.provider}/{first.capability or '*'}: {first.detail}", first.clause or "no clause recorded (policy UNKNOWN)",
                    findings, notes=notes)
    real = [f for f in findings if f.verdict == "allow"]
    if not real and exempt:
        return done(True, "ALLOW_SYNTHETIC_EXEMPT", "synthetic data: exempt from provider data-use policy (no provider data involved)", "",
                    findings, synthetic=True, notes=notes)
    clause = next((f.clause for f in real if f.clause), "")
    return done(True, "ALLOW", "every applicable provider dimension allows this use", clause, findings, synthetic=bool(exempt), notes=notes)
