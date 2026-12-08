"""The reader-scope linker: one reader's registrations linked together, and every slot's history indexed for the resolver.

A *reader scope* (runtime-contracts ``ReaderScope``) is the set of registrations one reader (a person, or an agent) may read.
:func:`link_scope` runs when that set or one of its registrations changes, never per question. It:

* takes each registration's extraction output as indexed (:class:`RegistrationFacts`: the documents, their ``DocumentFacts``
  and the snapshot id of the registration's graph scope), so nothing is re-read;
* links the union of the reader's documents (:func:`.link.link`) and verifies it (:func:`.verify.verify_linked`): an amendment
  registered in one folder joins a contract registered in another only when the reader may read both (decision D-A9), and a
  folder the reader may not read cannot add, change or withhold anything;
* builds, for every slot of every family, the list of verified events (:class:`.resolve.Event`) with their effective dates, the
  verified precedence clauses of the family, the doubts that may touch the slot (:class:`.resolve.Doubt`) and the family's
  coverage;
* indexes slot labels (for questions) and the spans of every statement and change (for retrieved passages), so a question
  touches only the slots it names or its passages show.

Doubts (an unresolved or unread change is never ignored):

* a change the linker could not resolve makes every slot it may name ``unresolved`` once it can apply: its candidate slots
  when they are known; **every slot of the family when they are not** (no candidate, a candidate instrument or clause that
  states no slot, a target of another kind). This is the conservative reading of the oracle's scoped mode;
* a change the verifier refuted makes its target slot (or, for another target, every slot of the family) ``unresolved``;
* an instrument that names a family instrument by title, without a date or parties that contradict it, but whose membership
  cannot be established (or rests only on a measurement-only ``LinkPolicy`` rule), makes the slots its changes name
  ``unresolved``; an instrument whose words name another date or other parties has no effect (it is another contract);
* a model proposal that passed the verifier makes the slot it names ``unresolved`` (``proposed_only``; it never sets a value).

Model-assisted reading (phase P5): with a sentence proposer (:class:`.relations.LocalModelProposer`), every value sentence no
rule read in an amending member is offered to it with the family's slots, and its answers go through
:func:`.proposals.classify`. For a member whose every such sentence got an answer, coverage is decided per slot instead of per
family: a sentence with an admitted proposal makes the slot it names ``unresolved``; any sentence a model's answer alone would
clear (a "none", a target named only by the model) keeps every slot it could change ``incomplete`` until a person confirms the
reading (:mod:`.confirm`, decision D-A7). A member the proposer could not read (unavailable) keeps the rules' reading: its
unread statements make the family ``incomplete`` and its in-force facts carry the disclosed limit. Every slot records why its
documents were analysed in part (:class:`AnalysisNote`), which :mod:`.context` reports as the fact's ``analysis``.

Coverage: a member document read only in part (length bounds, work budget, sentences with change wording no rule reads, values
stated without change wording) makes every slot of its family ``incomplete``; a registration of the reader scope whose facts are
not available (not indexed yet, emptied by a failed re-index, a restart) makes every slot ``incomplete``. Neither is ever read
as "no amendments".

The snapshot id names the reader scope, the snapshot id of every member registration and the resolver version: any change of a
member's graph scope gives a new one.
"""
from __future__ import annotations

import bisect
from datetime import datetime, timezone
import json
import re
from dataclasses import dataclass, field, fields, is_dataclass, replace
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from runtime_contracts.canonical import content_hash
from runtime_contracts.graph import (
    CoverageRecord,
    CoverageStatus,
    EvidenceSpan,
    Extractor,
    ScopeRef,
)
from runtime_contracts.graph import x_contracts as X
from runtime_contracts.graph.analysis import HumanConfirmation
from runtime_contracts.graph.resolved import (ChainStep, ConditionState, EvidenceItem, EvidenceKind, EvidenceRole,
                                              EvidenceText, FactStatus, SlotRef, VerificationState, item_content, raw_states_value,
                                              step_content)
from runtime_contracts.graph.typed_value import TypedValue, ValueKind

from ..activation import admits_event
from . import text as T
from .extract import one_dollar, reading_dollar
from .graph import RULE_EXTRACTOR, ContractGraph
from .link import ESTABLISHED, ROLE_LIMITED, Linked, offer_view, _parties as _party_set, LinkPolicy, link, slot_of_assertion, title_matches
from .model import RULE_EXTRACTOR_VERSION, Document, DocumentFacts, Span
from .proposals import (Candidate, OutcomeCache, RelationProposer, SentenceOutcome, admit, candidates_of, classify,
                        could_change, slot_kinds,
                        slot_options)
from .resolve import Doubt, Event, Rule
from .confirm import ConfirmationStore, Shown, accepted, shown_for, shown_for_negative
from .wire import safe_text, wire_extractor, wire_locator, wire_value
from .verify import PROPOSED, VERIFIED_MODEL, VERIFIED_RULE, VERIFIER_VERSION, verify_linked

RESOLVER_VERSION = "2"
MAX_REVOCATION_DEPTH = 16
SCOPE_SCHEMA = "context-runtime.contract-scope/v1"
#: The relation type coverage is reported for in a fact's completeness (one record per family instrument version).
COVERAGE_RELATION = X.CHANGES


class ScopeError(ValueError):
    """The registrations do not match the reader scope, or a passage lies outside it."""


@dataclass(frozen=True)
class RegistrationFacts:
    """One registration as indexed: its graph scope, that scope's snapshot id, and the extraction of every document version.
    ``available`` False: the registration is in the reader scope but its facts cannot be read (not indexed yet, an emptied
    scope after a failed re-index, a restart without the index cache); every fact of the reader scope is then ``incomplete``."""

    registration_id: str
    scope: ScopeRef
    snapshot_id: str
    documents: Tuple[Document, ...] = ()
    facts: Tuple[DocumentFacts, ...] = ()
    available: bool = True
    reason: str = ""

    @classmethod
    def from_graph(cls, graph: ContractGraph, scope: ScopeRef, snapshot_id: str) -> "RegistrationFacts":
        if scope.subject != graph.registration_id:
            raise ScopeError("the scope belongs to another registration")
        docs = tuple(graph.documents[p] for p in sorted(graph.documents))
        return cls(graph.registration_id, scope, snapshot_id, docs, tuple(graph.linked.facts[p] for p in sorted(graph.linked.facts)))

    @classmethod
    def unavailable(cls, scope: ScopeRef, snapshot_id: str, reason: str) -> "RegistrationFacts":
        return cls(scope.subject, scope, snapshot_id, (), (), False, reason)


def _is_date(text: str) -> bool:
    import re as _re
    return bool(_re.fullmatch(r"\d{4}-\d{2}-\d{2}", text or ""))


def wire_slot(sd: "SlotData") -> SlotRef:
    """The slot as the wire carries it (labels under the contract's free-text rule)."""
    return SlotRef(sd.family_ref, sd.key, safe_text(sd.label, 500) or safe_text(sd.key, 500), safe_text(sd.term, 500))


@dataclass(frozen=True)
class Item:
    """Where an event, a doubt, a statement or a clause comes from: everything a ``ResolvedFact`` evidence item needs."""

    ref: str
    scope: ScopeRef
    registration_id: str
    path: str                     # the path inside its registration
    sha256: str
    content_hash: str
    start: int
    end: int
    quote: str
    kind: str                     # clause | definition | restatement | change | precedence_clause | heading | recital | contract_id | passage
    extractor: Extractor = RULE_EXTRACTOR
    verified: bool = True
    value: Optional[TypedValue] = None
    confirmation: Optional[HumanConfirmation] = None   # D-A7: a person accepted this model item under its current binding
    note: str = ""                # what a reader must know about this item (a person's rejection, ...)
    confirmed_effective: str = "" # a confirmed item: the effective date its confirmation bound (binding v3)
    signed: str = ""              # the date its instrument was signed (bound on the wire: later-signed wins, owner S1)
    prevails: str = ""            # a precedence clause: later_signed | earlier_signed | the instrument it ranks highest

    @property
    def confirmed_by(self) -> str:
        return f"{self.confirmation.person} on {self.confirmation.at}" if self.confirmation is not None else ""

    @property
    def locator(self) -> str:
        return f"{self.path}#c{self.start}-{self.end}"

    @property
    def span(self) -> EvidenceSpan:
        """The span on the wire: a digit-free locator (the contract's free-text rule) over the verbatim quote."""
        return EvidenceSpan.of_quote(wire_locator(self.path, self.start, self.end), self.quote)


@dataclass(frozen=True)
class AnalysisNote:
    """Why one document was analysed in part for a slot (or, on a family, for every slot of it). A note tied to a doubt
    counts only once the doubt is live."""

    doc: Tuple[str, str, str]     # (registration, path, content hash)
    reason: str                   # a runtime-contracts AnalysisReason value
    count: int = 0                # sentences that could change the slot and are unresolved
    pending: int = 0              # model-proposed changes waiting for a person
    doubt: Optional[Doubt] = None
    key: str = ""                 # what is counted (a sentence, a proposal): one document lists it once across slots


@dataclass
class SlotData:
    """Everything the resolver needs for one slot, built once per reader scope."""

    family: str                   # family key (the base's qualified path)
    family_ref: str
    key: str
    label: str
    term: str = ""
    events: List[Event] = field(default_factory=list)
    doubts: List[Doubt] = field(default_factory=list)
    partial: List[str] = field(default_factory=list)                        # P5: reasons this slot alone is incomplete
    partial_records: Set[Tuple[str, str]] = field(default_factory=set)      # (registration, sha) read in part for this slot
    notes: List[AnalysisNote] = field(default_factory=list)                 # why documents were analysed in part for it


@dataclass
class FamilyData:
    key: str
    ref: str
    base: str
    members: List[str]
    rules: List[Rule] = field(default_factory=list)
    coverage: List[CoverageRecord] = field(default_factory=list)
    partial: List[str] = field(default_factory=list)          # in-scope reasons a member was read in part
    membership: Dict[str, str] = field(default_factory=dict)  # instrument -> its membership evidence item ref
    titles: Dict[str, str] = field(default_factory=dict)      # instrument -> its own heading item (what a revocation names it by)
    unknown_docs: Set[Tuple[str, str, str]] = field(default_factory=set)   # documents that could belong (unknown members)
    spans: Set[ScopeRef] = field(default_factory=set)         # the scopes the family's instruments live in
    amended: bool = False                                     # a member besides the base (an amendment, restatement, notice ...)
    p5: bool = False                                          # every member besides the base was read with model assistance
    notes: List[AnalysisNote] = field(default_factory=list)   # family-wide: documents analysed in part for every slot
    documents: List[Tuple[str, str, str]] = field(default_factory=list)   # (registration, path, sha) of every member
    model_used: bool = False                                  # a proposer was configured for this snapshot
    slot_keys: List[str] = field(default_factory=list)        # the family's slots
    p5_unavailable: List[str] = field(default_factory=list)   # members the proposer could not read


@dataclass
class ScopeSnapshot:
    """One reader scope, linked and indexed. Immutable once built; a member change builds a new one."""

    reader_scope: X.ReaderScope
    snapshot_id: str
    members: Dict[str, str]                                    # scope key -> member snapshot id
    families: Dict[str, FamilyData] = field(default_factory=dict)
    slots: Dict[Tuple[str, str], SlotData] = field(default_factory=dict)
    items: Dict[str, Item] = field(default_factory=dict)
    instruments: Dict[str, Tuple[str, str]] = field(default_factory=dict)    # instrument key -> (registration id, path)
    documents: Dict[Tuple[str, str], Tuple[str, str]] = field(default_factory=dict)   # (registration, path) -> (sha, text)
    spans: Dict[Tuple[str, str], List[Tuple[int, int, Tuple[str, str], str]]] = field(default_factory=dict)
    labels: Dict[str, List[Tuple[Tuple[str, ...], Tuple[str, str]]]] = field(default_factory=dict)
    unavailable: List[str] = field(default_factory=list)       # reasons, naming in-scope registrations only
    unavailable_registrations: List[str] = field(default_factory=list)
    scopes: Dict[str, ScopeRef] = field(default_factory=dict)  # registration id -> scope
    by_ref: Dict[str, Tuple[str, str]] = field(default_factory=dict)   # slot ref -> slot id
    sentence_outcomes: List[SentenceOutcome] = field(default_factory=list)   # P5: what each offered sentence did
    confirmable: List[Tuple["Shown", bool]] = field(default_factory=list)     # D-A7: (what a person is shown, accepted now)
    confirmations_version: int = -1                                         # the store's version this snapshot applied
    analysed_at: str = ""                                                   # UTC instant this snapshot was linked
    expiry: Dict[str, Tuple[str, str]] = field(default_factory=dict)        # instrument -> (its "until" item ref, date)
    extractor_version: str = ""                                             # the rule extractor (+ the model's, with P5)

    # ------------------------------------------------------------------ lookups (question time; no corpus scan)
    def slots_named(self, question: str) -> List[Tuple[str, str]]:
        """Slots whose label (a caption or defined term) the question names, as words."""
        words = T.norm(question).split()
        out: Set[Tuple[str, str]] = set()
        for i, w in enumerate(words):
            for toks, sid in self.labels.get(w, ()):
                if tuple(words[i:i + len(toks)]) == toks:
                    out.add(sid)
        return sorted(out)

    def slots_in(self, registration_id: str, path: str, start: int, end: int) -> List[Tuple[str, str]]:
        """Slots stated or changed by a statement whose span overlaps ``[start, end)`` of a document."""
        idx = self.spans.get((registration_id, path), [])
        out: Set[Tuple[str, str]] = set()
        lo = bisect.bisect_left(idx, (start - _MAX_ITEM_CHARS,))
        for s, e, sid, _ref in idx[lo:]:
            if s >= end:
                break
            if e > start:
                out.add(sid)
        return sorted(out)

    def slot_by_ref(self, slot_ref: str) -> Optional[Tuple[str, str]]:
        return self.by_ref.get(slot_ref)


_MAX_ITEM_CHARS = 25_000


# ------------------------------------------------------------------------------------------------ path qualification
def _requalify(obj: Any, path: str, memo: Dict[int, Any]) -> Any:
    """``obj`` with every ``Span.path`` (and ``DocumentFacts.document_path``) replaced by ``path``."""
    if isinstance(obj, Span):
        return replace(obj, path=path)
    if isinstance(obj, tuple):
        return tuple(_requalify(x, path, memo) for x in obj)
    if is_dataclass(obj) and not isinstance(obj, type) and type(obj).__module__.endswith("contracts.model"):
        key = id(obj)
        if key in memo:
            return memo[key]
        changes = {}
        for f in fields(obj):
            v = getattr(obj, f.name)
            nv = _requalify(v, path, memo)
            if nv is not v:
                changes[f.name] = nv
        if isinstance(obj, DocumentFacts):
            changes["document_path"] = path
        out = replace(obj, **changes) if changes else obj
        memo[key] = out
        return out
    return obj


def _new_value(c) -> Optional[TypedValue]:
    """The value a change gives its slot, when it states one: a set's or a patch's figure. A relative change's delta, a
    deletion and a reference give none (a percent delta can change money, a duration or a count)."""
    return c.value if c.op in ("set", "patch") else None


def _kind_group(v: Optional[TypedValue]) -> Optional[str]:
    """The kind a value belongs to for "could this change that slot": a rate counts as its quantity's kind. None for no value,
    ``none`` and ``text`` (they could become anything)."""
    if v is None:
        return None
    k = v.kind.value
    if k == "rate":
        k = v.quantity.kind.value if v.quantity is not None else "rate"
    return None if k in ("none", "text") else k

#: The period word a periodic money term carries ("Monthly Fee"), by rate period: a rate stated per exactly that period is the
#: term's amount ("USD 20000 per month" for the Monthly Fee is USD 20000). Coordinator decision 2026-12-07 (G12).
PERIOD_WORDS = {"month": "monthly", "week": "weekly", "day": "daily", "hour": "hourly", "year": "annual"}
_PERIOD_TAIL = re.compile(r"\s*(?:per\s+(?:month|year|week|day|hour)|monthly|yearly|weekly|daily|hourly)\s*$", re.I)


def periodic_amount(term: str, value: Optional[TypedValue]) -> Optional[TypedValue]:
    """``value`` as the slot named ``term`` states it. A money rate whose period is exactly the one period word ``term`` carries
    (a "Monthly Fee" of "USD 20000 per month") is that money amount, with the raw form its controlling text states without the
    period ("USD 20000"). Any other value, period or term is returned unchanged (and the contract refuses a kind change)."""
    if value is None or value.kind is not ValueKind.RATE or value.quantity is None or value.quantity.kind is not ValueKind.MONEY:
        return value
    words = set(T.norm(term or "").split())
    carried = [p for p, w in PERIOD_WORDS.items() if w in words]
    per = getattr(value.per, "value", value.per)
    if carried != [per]:
        return value
    raw = _PERIOD_TAIL.sub("", value.raw)
    if raw == value.raw:
        return value
    q = value.quantity
    try:
        out = TypedValue.money(q.major_amount, q.currency, raw=raw)
    except Exception:                    # noqa: BLE001 - a raw form the strict parser refuses keeps the rate (refused)
        return value
    return out if raw_states_value(out) else value



# ------------------------------------------------------------------------------------------------ timing
@dataclass(frozen=True)
class Timing:
    effective: Optional[str]
    earliest: str
    expires: Optional[str]
    condition: str = "n/a"        # met | unknown | n/a
    satisfied: Tuple[Span, ...] = ()   # met: the statements that the condition was satisfied


def _timing(L: Linked, q: str) -> Timing:
    """When an instrument takes effect, from its own effect statements and the satisfaction statements of its family."""
    f = L.facts[q]
    ex = f.instrument.executed or ""
    eff = [(i, e) for i, e in enumerate(f.effects) if e.applies_to < 0]
    until = sorted(e.value.date for _, e in eff if e.kind == "until" and e.value is not None)
    expires = until[0] if until else None
    sat = {cl.index: L.facts[cl.notice].satisfactions[cl.satisfaction].date for cl in L.conditions if cl.path == q}
    sat_span = {cl.index: L.facts[cl.notice].satisfactions[cl.satisfaction].span for cl in L.conditions if cl.path == q}
    by_span: Dict[int, List[Span]] = {}
    for ci, c in enumerate(f.conditions):
        if ci in sat_span:
            by_span.setdefault(c.effect, []).append(sat_span[ci])
    by_effect: Dict[int, List[Optional[str]]] = {}
    for ci, c in enumerate(f.conditions):
        by_effect.setdefault(c.effect, []).append(sat.get(ci))
    later = [i for i, e in eff if e.kind == "later_of"]
    if later:
        li = later[0]
        parts = [e.value.date for i, e in eff if i > li and e.kind == "on_date" and e.value is not None]
        conds = by_effect.get(li, [])
        if not conds or any(d is None for d in conds):
            return Timing(None, max(parts) if parts else ex, expires, "unknown")
        return Timing(max(parts + [d for d in conds if d]), ex, expires, "met", tuple(by_span.get(li, [])))
    dates: List[str] = []
    unknown, cond = False, "n/a"
    satisfied: List[Span] = []
    for i, e in eff:
        if e.kind == "on_signature" and ex:
            dates.append(ex)
        elif e.kind == "after" and e.value is not None:
            n = int(float(e.value.amount))
            if e.counts_from == "signature":
                if ex:
                    dates.append(T.add_days(ex, n))
                else:
                    unknown = True
            else:
                ds = by_effect.get(i, [])
                if not ds or any(d is None for d in ds):
                    unknown, cond = True, "unknown"
                else:
                    dates.append(T.add_days(ds[0], n))
                    cond = "met"
                    satisfied += by_span.get(i, [])
        elif e.kind in ("on_date", "retroactive") and e.value is not None:
            dates.append(e.value.date)
    if unknown:
        return Timing(None, ex, expires, "unknown")
    if len(set(dates)) > 1:
        return Timing(None, min(dates), expires, "unknown")      # two different effective dates stated: which one is not told
    if dates:
        return Timing(dates[0], dates[0] if not ex else min(ex, dates[0]), expires, cond, tuple(satisfied))
    return Timing(ex or None, ex, expires, "n/a" if ex else "unknown")


def _change_timing(L: Linked, q: str, index: int, inst: Timing) -> Timing:
    f = L.facts[q]
    c = f.changes[index]
    own = sorted({e.value.date for e in f.effects if e.applies_to == index and e.kind == "on_date" and e.value is not None})
    if c.conditions:
        return Timing(None, inst.effective or inst.earliest, inst.expires, "unknown")
    if own and inst.effective is not None:
        if len(own) > 1:
            return Timing(None, own[0], inst.expires, "unknown")
        return Timing(own[0], own[0], inst.expires, inst.condition, inst.satisfied)
    return inst


# ------------------------------------------------------------------------------------------------ the linker
#: The analysis instant of a snapshot that read no recorded decision and was given no clock (resolution never reads the wall clock).
ANALYSIS_EPOCH = "2000-01-01T00:00:00Z"


#: The tag of a slot's partial reason that the fail-closed reading set (:mod:`.unread`): the source verifier's re-derivation honours
#: these, while it does not consult the model-related completeness reasons.
FAIL_CLOSED_TAG = "[unread]"
#: How many unknown members one family lists (each already withholds what it names; past this many the whole family is withheld).
MAX_UNKNOWN_LISTED = 8


class _Builder:
    def __init__(self, reader: X.ReaderScope, regs: Sequence[RegistrationFacts], policy: Optional[LinkPolicy],
                 proposer: Optional[RelationProposer], outcome_cache: Optional[OutcomeCache] = None,
                 confirmations: Optional[ConfirmationStore] = None, clock=None) -> None:
        self.reader, self.regs, self.policy, self.proposer = reader, regs, policy, proposer
        self.clock = clock
        self.outcome_cache, self.confirmations = outcome_cache, confirmations
        self.p5: Optional[Tuple[Set[str], Set[str], List[SentenceOutcome], Dict[str, List[Candidate]]]] = None
        self.qual: Dict[str, Tuple[RegistrationFacts, Document]] = {}
        self.docs: Dict[str, Document] = {}
        self.chash: Dict[str, str] = {}

    def run(self) -> ScopeSnapshot:
        reader = self.reader
        members = {r.scope.key(): r.snapshot_id for r in self.regs}
        snap_id = content_hash({"schema": SCOPE_SCHEMA, "reader_scope": reader.digest, "resolver": RESOLVER_VERSION,
                                "members": sorted([k, v] for k, v in members.items())})
        S = ScopeSnapshot(reader, snap_id, members)
        S.scopes = {r.registration_id: r.scope for r in self.regs}
        facts: List[DocumentFacts] = []
        for i, r in enumerate(sorted(self.regs, key=lambda r: r.scope.key())):
            if not r.available:
                S.unavailable_registrations.append(r.registration_id)
                S.unavailable.append(f"the folder registered as {r.registration_id} is not indexed ({r.reason or 'no facts'}): "
                                     "re-register it")
                continue
            by_path = {f.document_path: f for f in r.facts}
            for d in r.documents:
                f = by_path.get(d.path)
                if f is None or f.sha256 != d.sha256:
                    S.unavailable.append(f"{r.registration_id}: {d.path} was not indexed in this version")
                    continue
                q = f"r{i}/{d.path}"
                self.qual[q] = (r, d)
                self.docs[q] = Document(q, d.text)
                self.chash[q] = content_hash({"text": d.text})
                facts.append(_requalify(f, q, {}))
                S.documents[(r.registration_id, d.path)] = (d.sha256, d.text)
                S.instruments[q] = (r.registration_id, d.path)
        L = link(facts, self.policy)
        with reading_dollar(one_dollar(L.facts.values())):
            assertions, changes = verify_linked(self.docs, L)
        self.L, self.S = L, S
        self.applied_confirmations: List[str] = []
        proposals = []
        if self.proposer is None or callable(getattr(self.proposer, "read", None)):
            self.p5 = self._read_candidates(L)
            S.sentence_outcomes = [o for o in self.p5[2] if o.verdict not in ("model_not_used",)]
        else:
            V = offer_view(L)
            proposals = admit(self.proposer.propose([self.docs[p] for p in sorted(self.docs)], V), self.docs, V)
        self._families(assertions, changes, proposals)
        self._fail_closed_reading()
        self._derived_closure()
        for sid, sd in S.slots.items():
            S.by_ref[X.slot_ref(sd.family_ref, sd.key)] = sid
            if "§" in sd.key:
                continue
            toks = tuple(sd.key.split())
            if toks:
                S.labels.setdefault(toks[0], []).append((toks, sid))
        for k in S.spans:
            S.spans[k].sort()
        # no wall clock: the analysis is a function of its inputs. Its instant is the clock's when one is injected, else the
        # latest recorded decision it read (so a record it applied is never "after the analysis"), else a fixed epoch
        if self.clock is not None:
            S.analysed_at = self.clock().astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        else:
            times = sorted(c.at for c in (self.confirmations.all() if self.confirmations is not None else []))
            S.analysed_at = times[-1] if times else ANALYSIS_EPOCH
        ex = getattr(self.proposer, "extractor", None)
        S.extractor_version = f"rules:{RULE_EXTRACTOR_VERSION}" + (f"+{ex.id}@{ex.version}" if ex is not None else "")
        if self.confirmations is not None:
            S.confirmations_version = self.confirmations.version
        if self.proposer is not None or self.applied_confirmations:
            # what the model read and which confirmations applied are part of what this snapshot answers from
            S.snapshot_id = content_hash({"schema": SCOPE_SCHEMA, "base": S.snapshot_id, "verifier": VERIFIER_VERSION,
                                          "proposer": [getattr(getattr(self.proposer, "extractor", None), "id", ""),
                                                       getattr(getattr(self.proposer, "extractor", None), "version", "")],
                                          "confirmations": sorted(self.applied_confirmations)})
        return S

    # refs ---------------------------------------------------------------------------------------------------------------
    def inst_ref(self, q: str) -> str:
        r, d = self.qual[q]
        return X.instrument_ref(r.registration_id, d.path, d.sha256)

    def sentence(self, span: Span) -> Span:
        """The whole sentence ``span`` lies in (a lifecycle step's controlling text is a whole sentence, which the
        runtime-contracts lifecycle templates read in full)."""
        text = self.docs[span.path].text
        start = max(text.rfind(". ", 0, span.start) + 2 if text.rfind(". ", 0, span.start) >= 0 else 0,
                    text.rfind("\n", 0, span.start) + 1)
        stop = [i for i in (text.find(".", span.end), text.find("\n", span.end)) if i >= 0]
        end = min(stop) + 1 if stop and text[min(stop)] == "." else (min(stop) if stop else len(text))
        while start < span.start and text[start].isspace():
            start += 1
        return Span(span.path, span.sha256, start, end, text[start:end])

    def item(self, ref: str, span: Span, kind: str, *, value: Optional[TypedValue] = None, verified: bool = True,
             extractor: Extractor = RULE_EXTRACTOR, confirmation: Optional[HumanConfirmation] = None, note: str = "",
             confirmed_effective: str = "", prevails: str = "") -> str:
        if ref in self.S.items:
            return ref
        r, d = self.qual[span.path]
        signed = self.L.facts[span.path].instrument.executed or "" if span.path in self.L.facts else ""
        self.S.items[ref] = Item(ref, r.scope, r.registration_id, d.path, d.sha256, self.chash[span.path], span.start, span.end,
                                 span.quote, kind, extractor, verified, value, confirmation, note, confirmed_effective,
                                 signed if _is_date(signed) else "", prevails)
        return ref

    def bound_card(self, shown: Shown, *, ref: str, span: Span, sd: "SlotData", family: str, op: str,
                   value: Optional[TypedValue], when: Optional[str], condition: str, extractor: Extractor) -> Shown:
        """``shown`` bound (v3) to what the resolver will emit for the accepted reading: the slot, the evidence item and the
        chain step that applies it (runtime-contracts ``binding_of_item``)."""
        r, d = self.qual[span.path]
        item = EvidenceItem(ref, EvidenceRole.CANDIDATE, FactStatus.UNRESOLVED, EvidenceKind.CHANGE, r.scope, r.registration_id,
                            d.sha256, self.chash[span.path], EvidenceSpan.of_quote(wire_locator(d.path, span.start, span.end),
                                                                                    span.quote),
                            wire_extractor(extractor), VerificationState.PROPOSED, wire_value(value, span.quote), when or "", "", None,
                            EvidenceText(span.start, span.end, span.quote),
                            (lambda x: x if _is_date(x) else "")(self.L.facts[span.path].instrument.executed or ""))
        base = self.S.families[family].base
        base_scope = self.S.scopes[self.S.instruments[base][0]]
        spans = tuple(sorted({r.scope, base_scope}, key=lambda x: x.key()))
        step = ChainStep(ref, op, VerificationState.VERIFIED_RULE, spans, when or "",
                         {"met": ConditionState.MET, "unknown": ConditionState.UNKNOWN}.get(condition,
                                                                                            ConditionState.NOT_APPLICABLE))
        fields = {k: getattr(shown, k) for k in shown.__dataclass_fields__ if k != "binding"}
        fields.update(slot_wire=json.dumps(wire_slot(sd).to_dict(), sort_keys=True),
                      item_wire=json.dumps(item_content(item), sort_keys=True),
                      relation_wire=json.dumps(step_content(step), sort_keys=True))
        return Shown.bind(**fields)

    def sat_refs(self, t: "Timing") -> Tuple[str, ...]:
        """The items of the statements that a met condition was satisfied (evidence a fact with that change cites)."""
        if t.condition != "met":
            return ()
        return tuple(self.item(f"{self.inst_ref(sp.path)}#sat{sp.start}", sp, "satisfaction") for sp in t.satisfied)

    def index(self, span: Span, sid: Tuple[str, str], ref: str) -> None:
        r, d = self.qual[span.path]
        self.S.spans.setdefault((r.registration_id, d.path), []).append((span.start, span.end, sid, ref))

    # families -----------------------------------------------------------------------------------------------------------
    def _families(self, assertions, changes, proposals) -> None:
        L, S = self.L, self.S
        timing = {q: _timing(L, q) for q in L.facts}
        for q in L.facts:
            if timing[q].expires and q in self.qual:
                # an instrument that ends on a date: its "until" statement is the step that voids it then (owner decision B)
                until = [e for e in L.facts[q].effects if e.applies_to < 0 and e.kind == "until" and e.value is not None
                         and e.value.date == timing[q].expires]
                if until:
                    S.expiry[q] = (self.item(f"{self.inst_ref(q)}#until", self.sentence(until[0].span), "change"),
                                   timing[q].expires)
        established = {q for q, m in L.memberships.items() if m.evidence in ESTABLISHED}
        verified_changes = {(c.path, c.index): c for c in changes if c.state == VERIFIED_RULE and c.path in established}
        refuted_changes = [c for c in changes if c.state != VERIFIED_RULE]
        resolved = {(r.path, r.index): r for r in L.resolved}
        fams = sorted({m.family for m in L.memberships.values()})
        for fam in fams:
            base = L.facts[fam].instrument
            fref = X.family_ref(self.inst_ref(fam), [T.norm(p) for p in base.parties], base.executed)
            members = L.members(fam)
            F = FamilyData(fam, fref, fam, members, amended=any(q != fam for q in members))
            S.families[fam] = F
            F.model_used = self.proposer is not None
            for q in members:
                r, d = self.qual[q]
                doc = (r.registration_id, d.path, d.sha256)
                F.documents.append(doc)
                F.spans.add(r.scope)
                f = L.facts[q]
                reasons = self._family_wide_reasons(q) if self.p5 is not None else self._legacy_reasons(q)
                if self.p5 is not None and q in self.p5[1]:
                    F.p5_unavailable.append(d.path)
                why = [t for t, _r, _n in reasons]
                F.notes.extend(AnalysisNote(doc, rsn, n) for _t, rsn, n in reasons)
                partial = bool(why)
                F.coverage.append(CoverageRecord(r.registration_id, d.sha256, COVERAGE_RELATION,
                                                 CoverageStatus.PARTIAL if partial else CoverageStatus.COMPLETE))
                if partial:
                    F.partial.append(f"{d.path} was read in part: {'; '.join(why)}"[:480])
                m = L.memberships[q]
                kind = {"heading": "heading", "dated": "recital", "titled": "recital", "contract_id": "contract_id"}.get(m.evidence, "")
                span = m.span if m.span is not None and m.span.path == q else (f.instrument.title_span or f.instrument.executed_span)
                if kind and span is not None:
                    ts = f.instrument.title_span
                    if m.evidence in ("dated", "titled") and ts is not None and ts.start <= span.start < ts.end:
                        kind = "heading"
                    F.membership[q] = self.item(f"{self.inst_ref(q)}#instrument_of", span, kind)
                if f.instrument.title_span is not None and f.instrument.title_span.path == q:
                    F.titles[q] = self.item(f"{self.inst_ref(q)}#title", f.instrument.title_span, "heading")
            for pl in L.precedences:
                if pl.path not in members:
                    continue
                pr = L.facts[pl.path].precedences[pl.index]
                prevails = {"later_prevails": "later_signed", "earlier_prevails": "earlier_signed"}.get(
                    pr.kind, self.inst_ref(pl.higher) if pl.higher in self.qual else self.inst_ref(pl.path))
                ref = self.item(f"{self.inst_ref(pl.path)}#p{pl.index}", pr.span, "precedence_clause", prevails=prevails)
                F.rules.append(Rule(ref, pr.kind, pl.path, timing[pl.path].effective, L.facts[pl.path].instrument.executed or "",
                                    pl.higher, pl.lower))
            F.p5 = self.proposer is not None and not F.p5_unavailable
            for key, _info in sorted(L.slots.get(fam, {}).items()):
                label = key
                S.slots[(fam, key)] = SlotData(fam, fref, key, label)
                F.slot_keys.append(key)
        # statements
        counts: Dict[str, int] = {}
        for a in assertions:
            if a.state != VERIFIED_RULE or a.path not in established:
                continue
            q, asr = a.path, a.assertion
            prov = X.provision_ref(self.inst_ref(q), asr.clause)
            counts[prov] = k = counts.get(prov, 0) + 1
            sid = (a.family, a.key)
            sd = S.slots.get(sid)
            if sd is None:
                continue
            inst = L.facts[q].instrument
            base = q == a.family and inst.kind == "base"
            kind = "definition" if asr.via == "term" else ("clause" if base else "restatement")
            value = periodic_amount(asr.label if asr.via == "term" else (sd.term or sd.label or sd.key), asr.value)
            ref = self.item(f"{prov}#a{k}", asr.span, kind, value=value)
            t = timing[q]
            if asr.via == "term":
                sd.term = asr.label
            sd.label = asr.label if sd.label == sd.key else sd.label
            sd.events.append(Event(ref, "state" if base else "set", q, kind, value, t.effective, t.earliest, t.expires,
                                   inst.executed or "", len(sd.events), condition=t.condition, satisfactions=self.sat_refs(t)))
            self.index(asr.span, sid, ref)
        # changes
        root_slot: Dict[Tuple[str, int], Optional[str]] = {}

        def slot_of_change(path: str, idx: int, d: int = 0) -> Optional[str]:
            if (path, idx) in root_slot:
                return root_slot[(path, idx)]
            r = resolved.get((path, idx))
            out = None
            if r is not None and d < 8:
                if r.target.startswith("slot:"):
                    out = r.target[5:]
                elif r.target.startswith("change:"):
                    p2, i2 = r.target[7:].rsplit("#", 1)
                    out = slot_of_change(p2, int(i2), d + 1)
            root_slot[(path, idx)] = out
            return out

        def change_ref(path: str, idx: int) -> str:
            c = L.facts[path].changes[idx]
            return f"{X.provision_ref(self.inst_ref(path), c.clause)}#c{idx}"

        revokes, restates = [], []
        for (q, idx), v in sorted(verified_changes.items()):
            c = v.change
            fam = v.family
            t = _change_timing(L, q, idx, timing[q])
            inst = L.facts[q].instrument
            key = v.target_key if v.target_kind == "slot" else (slot_of_change(q, idx) if v.target_kind != "instrument" else None)
            sd0 = S.slots.get((fam, key or "")) if key else None
            cvalue = periodic_amount(sd0.term or sd0.label or sd0.key, c.value) if sd0 is not None else c.value
            ref = self.item(change_ref(q, idx), c.span, "change", value=cvalue)
            if v.target_kind == "instrument":
                if c.op == "revoke":
                    revokes.append((fam, q, idx, v.target_path, ref, t))
                elif c.op == "restate":
                    restates.append((fam, q, idx, ref, t))
                continue
            key = v.target_key if v.target_kind == "slot" else slot_of_change(q, idx)
            sd = S.slots.get((fam, key or ""))
            if sd is None:
                self._family_doubt(fam, Doubt(ref, q, "ambiguous_target", t.effective, t.earliest, _new_value(c)), c.span)
                continue
            target = change_ref(v.target_path, v.target_index) if v.target_kind == "change" else ""
            op = "patch" if v.target_kind == "change" else c.op
            sd.events.append(Event(ref, op, q, "change", cvalue, t.effective, t.earliest, t.expires, inst.executed or "", idx,
                                   target=target, ref_slot=v.ref_key, condition=t.condition, satisfactions=self.sat_refs(t)))
            self.index(c.span, (fam, sd.key), ref)
        if self.p5 is not None:
            self._model_readings(timing)                 # before revocations and restatements reach the slots' events
        # a restatement that restates and supersedes ends every slot of the family from its effective date; what it states again
        # (its own statements, after the marker) applies from then on
        for fam, q, idx, ref, t in restates:
            for sid, sd in S.slots.items():
                if sid[0] == fam:
                    sd.events.append(Event(ref, "restate", q, "change", None, t.effective, t.earliest, t.expires,
                                           L.facts[q].instrument.executed or "", -1 - idx, condition=t.condition, satisfactions=self.sat_refs(t)))
        # a change whose new value is of another kind than every original statement of its slot cannot be a change of it (S4)
        for sd in S.slots.values():
            kinds = {_kind_group(e.value) for e in sd.events if e.op == "state" or (e.op == "set" and e.kind == "restatement")}
            kinds.discard(None)
            if not kinds:
                continue
            keep = []
            for e in sd.events:
                g = _kind_group(e.value) if e.op in ("set", "patch") and e.kind == "change" else None
                if g is not None and g not in kinds:
                    sd.doubts.append(Doubt(e.ref, e.instrument, "ambiguous_target", e.effective, e.earliest))
                else:
                    keep.append(e)
            sd.events = keep
        # revocations, to a fixed point: a revocation of an instrument that itself revokes reaches every slot that one reaches
        for _ in range(MAX_REVOCATION_DEPTH):
            added = False
            for fam, q, idx, target_path, ref, t in revokes:
                for sid, sd in S.slots.items():
                    if sid[0] == fam and any(e.instrument == target_path for e in sd.events) and not any(e.ref == ref for e in sd.events):
                        sd.events.append(Event(ref, "revoke", q, "change", None, t.effective, t.earliest, t.expires,
                                               L.facts[q].instrument.executed or "", idx, target=target_path))
                        added = True
            if not added:
                break
        # doubts: unresolved and refuted changes of members, instruments of unknown membership, proposals
        for u in L.unresolved:
            fam = L.family_of(u.path)
            if fam is None:
                continue
            c = L.facts[u.path].changes[u.index]
            t = _change_timing(L, u.path, u.index, timing[u.path])
            ref = self.item(change_ref(u.path, u.index), c.span, "change", value=c.value, verified=False)
            keys = self._candidate_slots(fam, u.candidates, slot_of_change)
            if u.reason == "old_value_mismatch" and c.old is not None and keys is not None:
                # the stated old value names the slot actually meant: every slot that ever stated it is in doubt too
                old_key = json.dumps(c.old.value_key(), sort_keys=True)
                keys = sorted(set(keys) | {sid[1] for sid, sd in S.slots.items() if sid[0] == fam and any(
                    e.value is not None and json.dumps(e.value.value_key(), sort_keys=True) == old_key for e in sd.events)})
            self._doubt(fam, keys, Doubt(ref, u.path, "ambiguous_target", t.effective, t.earliest, _new_value(c)), c.span)
        for v in refuted_changes:
            if v.family not in S.families:
                continue
            t = _change_timing(L, v.path, v.index, timing[v.path])
            ref = self.item(change_ref(v.path, v.index), v.change.span, "change", value=v.change.value, verified=False)
            key = v.target_key if v.target_kind == "slot" else (slot_of_change(v.path, v.index) if v.target_kind == "change" else None)
            self._doubt(v.family, [key] if key else None, Doubt(ref, v.path, "ambiguous_target", t.effective, t.earliest,
                                                                 _new_value(v.change)), v.change.span)
        for q, m in sorted(L.memberships.items()):
            if m.evidence in ESTABLISHED:
                continue
            # membership by a measurement-only policy rule: the instrument's changes never apply, they make their slots doubtful
            self._unestablished(q, [m.family], timing[q], change_ref)
        for u in L.unknown_memberships:
            cands = self._unknown_candidates(u.path)
            if cands:
                self._unestablished(u.path, cands, timing[u.path], change_ref)
        for o in proposals:
            if o.state not in (PROPOSED, VERIFIED_MODEL):
                continue
            x = o.change or o.assertion
            fam = L.family_of(o.proposal.path)
            if x is None or fam is None:
                continue
            span = o.change.change.span if o.change is not None else o.assertion.assertion.span
            key = o.change.target_key if o.change is not None else o.assertion.key
            ref = self.item(f"{X.provision_ref(self.inst_ref(o.proposal.path), (o.change.change if o.change else o.assertion.assertion).clause)}"
                            f"#p{'c' if o.change else 'a'}{span.start}", span, "change" if o.change else "clause",
                            verified=False, extractor=o.proposal.proposer,
                            value=(o.change.change.value if o.change else o.assertion.value))
            t = timing[o.proposal.path]
            self._doubt(fam, [key], Doubt(ref, o.proposal.path, "proposed_only", t.effective, t.earliest), span)

    # P5 ----------------------------------------------------------------------------------------------------------------
    def _read_candidates(self, L: Linked):
        """Every value sentence no rule read, in every established member other than the base, and what it does. With a
        sentence proposer the sentences are offered to it and its answers classified; without one (or for a document it could
        not read) each sentence keeps every slot it could change withheld (owner decision 2026-12-06): ``model_not_used`` or
        ``model_unavailable``. Returns the members (all established non-base members), the members the proposer could not read,
        the outcomes and the candidates by document."""
        L = offer_view(L)                # what the proposer and its verifier read (:func:`.link.offer_view`)
        cands = candidates_of(L, self.docs)
        flat = [c for fam in sorted(cands) for c in cands[fam]]
        outcomes: List[SentenceOutcome] = []
        if self.proposer is not None and callable(getattr(self.proposer, "read", None)) and flat:
            slots = {fam: slot_options(L, fam) for fam in cands}
            titles = {p: (L.facts[p].instrument.title, L.facts[p].instrument.kind) for p in L.facts}
            readings = list(self.proposer.read(self.docs, flat, slots, titles))
            outcomes = classify(flat, readings, self.docs, L, cache=self.outcome_cache)
        else:
            outcomes = [SentenceOutcome(c, "unavailable") for c in flat]
        kinds_cache: Dict[str, Dict[str, Tuple[str, ...]]] = {}
        unread = "model_unavailable" if self.proposer is not None else "model_not_used"
        fixed: List[SentenceOutcome] = []
        for o in outcomes:
            if o.verdict == "unavailable":
                kinds = kinds_cache.setdefault(o.candidate.family, slot_kinds(L, o.candidate.family))
                o = SentenceOutcome(o.candidate, unread, blocked=could_change(o.candidate, kinds), detail=o.detail)
            fixed.append(o)
        unavailable = {o.candidate.path for o in fixed if o.verdict == "model_unavailable"}
        covered = {p for p, m in L.memberships.items() if m.evidence in ESTABLISHED and p != m.family}
        by_path: Dict[str, List[Candidate]] = {}
        for c in flat:
            by_path.setdefault(c.path, []).append(c)
        return covered, unavailable, fixed, by_path

    def _role_limited(self, q: str) -> bool:
        m = self.L.memberships.get(q)
        return m is not None and m.family != q and m.evidence in ESTABLISHED and m.role in ROLE_LIMITED

    def _bounds(self, q: str) -> List[Tuple[str, str, int]]:
        """The extractor's own bounds that cut the reading of ``q``: (text, analysis reason, count)."""
        out = []
        for r in self.L.facts[q].partial_reasons:
            if re.match(r"^\d+ sentence\(s\) with change wording were not read", r):
                continue
            out.append((r, "timeout" if "watchdog" in r else "truncated", 0))
        return out

    def _legacy_reasons(self, q: str) -> List[Tuple[str, str, int]]:
        """A proposer with only ``propose`` (no sentence reading): the rules' family-wide reading."""
        L = self.L
        f = L.facts[q]
        out = self._bounds(q)
        if self._role_limited(q):
            return out               # its unread sentences withhold the slots they name (_fail_closed_reading)
        if f.unresolved:
            out.append((f"{len(f.unresolved)} sentence(s) with change wording were not read", "unread_candidates", len(f.unresolved)))
        unread = [k for (p, _i, k) in L.unread_statements if p == q]
        if unread:
            out.append((f"{len(unread)} value statement(s) without change wording", "unread_candidates", len(unread)))
        return out

    def _family_wide_reasons(self, q: str) -> List[Tuple[str, str, int]]:
        """Why a member is read in part for every slot of its family: the extractor's bounds, sentences with change wording or
        structure no rule reads, and value sentences that were never offered (too many of them). The value sentences offered
        are decided per slot."""
        f = self.L.facts[q]
        if self._role_limited(q):
            return self._bounds(q)   # its unread sentences withhold the slots they name (_fail_closed_reading)
        offered = {(c.start, c.end) for c in self.p5[3].get(q, [])}
        rest = [u for u in f.unresolved if not (u.reason == "unread_value" and (u.span.start, u.span.end) in offered)]
        out = self._bounds(q)
        if rest:
            out.append((f"{len(rest)} sentence(s) with change wording were not read ({', '.join(sorted({x.reason for x in rest}))})",
                        "unread_candidates", len(rest)))
        never = [x for x in f.statements if (x.span.start, x.span.end) not in offered]
        if never:                                        # a value sentence never offered to the proposer (too many of them)
            out.append((f"{len(never)} value statement(s) without change wording were not offered for reading", "truncated",
                        len(never)))
        return out

    def _model_readings(self, timing: Dict[str, "Timing"]) -> None:
        """Per-slot effects of the value sentences: an admitted proposal makes its slot unresolved (or, accepted by a person,
        changes it); every sentence nothing cleared keeps each slot it could change incomplete, with the reasons."""
        S = self.S
        covered = self.p5[0]
        for so in self.p5[2]:
            c = so.candidate
            if c.path not in covered or c.family not in S.families:
                continue
            r, d = self.qual[c.path]
            doc = (r.registration_id, d.path, d.sha256)
            if so.verdict == "model_negative" and not c.hostile:
                shown = shown_for_negative(c, self.L, self._locate, self._chash, self.proposer.extractor)
                applied, _decision = accepted(self.confirmations, shown)
                S.confirmable.append((shown, _decision != ""))
                if applied is not None:
                    self.applied_confirmations.append(applied.binding)
                    continue                                 # a person confirmed that it changes none of the terms
                for key in so.blocked:
                    sd = S.slots.get((c.family, key))
                    if sd is not None and not _decision:
                        sd.notes.append(AnalysisNote(doc, "unconfirmed", 0, 1, key=c.id))
            reason = {"model_negative": "model_negative", "model_not_used": "model_not_used",
                      "model_unavailable": "model_unavailable"}.get(so.verdict, "")
            for key in so.blocked:
                sd = S.slots.get((c.family, key))
                if sd is None:
                    continue
                sd.partial.append(f"{d.path} has a sentence that may change this term and could not be read ({so.verdict}): "
                                  f"{c.quote[:160]}"[:480])
                sd.partial_records.add((r.registration_id, d.sha256))
                sd.notes.append(AnalysisNote(doc, "unread_candidates", 1, key=c.id))
                if reason:
                    sd.notes.append(AnalysisNote(doc, reason, 0, key=c.id))
            for o in so.verified:
                ch = o.change
                if ch is None or (c.family, ch.target_key) not in S.slots:
                    continue
                self._model_change(c, so, o, timing)

    def _locate(self, q: str) -> Tuple[str, str, str]:
        return (self.qual[q][0].registration_id, self.qual[q][1].path, self.qual[q][1].sha256)

    def _chash(self, q: str) -> str:
        return self.chash[q]

    def _model_change(self, c: Candidate, so: SentenceOutcome, o, timing: Dict[str, "Timing"]) -> None:
        """An admitted model proposal: a doubt of its slot (withheld, with the proposed value as a candidate), or, for a
        ``verified_model`` set or delete a named person accepted under its current binding (D-A7), an event of its slot."""
        S, L = self.S, self.L
        ch = o.change
        sd = S.slots[(c.family, ch.target_key)]
        span = ch.change.span
        r, d = self.qual[c.path]
        t = timing[c.path]
        eff, earliest = t.effective, t.earliest
        if o.effective_date:                             # a date the sentence states: never later than it says
            eff = min(x for x in (eff, o.effective_date) if x) if eff else None
            earliest = min(x for x in (earliest, o.effective_date) if x)
        decision, applied = "", None
        base_ref = f"{X.provision_ref(self.inst_ref(c.path), ch.change.clause)}#pc{span.start}"
        when = o.effective_date or t.effective           # the sentence's own date, when it states one
        shown = shown_for(o, L, self._locate, self._chash, sd.label)
        if shown is not None:
            shown = self.bound_card(shown, ref=base_ref + "h", span=span, sd=sd, family=c.family, op=ch.change.op,
                                    value=ch.change.value, when=when, condition=t.condition,
                                    extractor=o.proposal.proposer)
            applied, decision = accepted(self.confirmations, shown)
            S.confirmable.append((shown, decision != ""))
        # confirmed only by an acceptance that applies under the current binding: signed and verified by the approvals layer
        confirmed = applied is not None and self.confirmations is not None and self.confirmations.applies(applied)
        if confirmed and admits_event(o.proposal.proposer.kind, verified=True, confirmed=confirmed):
            record = applied.record()
            ref = self.item(base_ref + "h", span, "change", value=ch.change.value, verified=True, extractor=o.proposal.proposer,
                            confirmation=record, confirmed_effective=when or "")
            sd.events.append(Event(ref, ch.change.op, c.path, "change", ch.change.value if ch.change.op == "set" else None,
                                   when, o.effective_date or t.earliest, t.expires, L.facts[c.path].instrument.executed or "",
                                   100_000 + span.start, condition=t.condition, satisfactions=self.sat_refs(t)))
            self.index(span, (c.family, sd.key), ref)
            self.applied_confirmations.append(applied.binding)
            return
        note = "a person rejected this model reading; the sentence may still change this term" if decision == "reject" else ""
        ref = self.item(base_ref, span, "change", verified=False, extractor=o.proposal.proposer, value=ch.change.value, note=note)
        doubt = Doubt(ref, c.path, "proposed_only", eff, earliest, ch.change.value if ch.change.op == "set" else None)
        self._doubt(c.family, [ch.target_key], doubt, span)
        pend = 1 if shown is not None and not decision else 0
        sd.notes.append(AnalysisNote((r.registration_id, d.path, d.sha256), "unread_candidates", 1, 0, doubt, key=f"{c.id}:{sd.key}"))
        sd.notes.append(AnalysisNote((r.registration_id, d.path, d.sha256), "unconfirmed", 0, pend, doubt, key=f"{c.id}:{sd.key}"))

    def _candidate_slots(self, fam: str, candidates: Sequence[str], slot_of_change) -> Optional[List[str]]:
        """The slots an unresolved change may name; None when they cannot be told (then: every slot of the family)."""
        if not candidates:
            return None
        L = self.L
        out: List[str] = []
        for cand in candidates:
            if cand.startswith("slot:"):
                out.append(cand[5:])
            elif cand.startswith("change:"):
                p, i = cand[7:].rsplit("#", 1)
                k = slot_of_change(p, int(i))
                if k is None:
                    return None
                out.append(k)
            elif cand.startswith("instrument:"):
                return None
            elif "#" in cand:
                p, clause = cand.rsplit("#", 1)
                if p not in L.facts:
                    return None
                f = L.facts[p]
                keys = {slot_of_assertion(L, p, a.key, a.clause) for a in f.assertions if a.clause == clause}
                keys |= {T.slot_key_of(pr.caption) for pr in f.provisions if pr.clause == clause and pr.caption}
                keys |= {T.slot_key_of(t.term) for t in f.terms if t.clause == clause}
                keys = {k for k in keys if (fam, k) in self.S.slots}
                if not keys:
                    return None
                out.extend(sorted(keys))
            else:
                return None
        out = [k for k in out if (fam, k) in self.S.slots]
        return out or None

    def _doubt(self, fam: str, keys: Optional[Sequence[str]], d: Doubt, span: Span) -> None:
        if keys is None:
            self._family_doubt(fam, d, span)
            return
        for k in keys:
            sd = self.S.slots.get((fam, k))
            if sd is not None:
                sd.doubts.append(d)
                self.index(span, (fam, k), d.ref)

    def _family_doubt(self, fam: str, d: Doubt, span: Optional[Span] = None) -> None:
        """A doubt whose slot cannot be told: every slot of the family it could change. A change that states a typed value can
        only change a slot whose value is of the same kind (money, duration, percent, count, date), so a slot whose every stated
        value is of another kind is left alone; a slot with no typed value, or one that once stated "none", is always included,
        and so is every slot when the change states no typed value (a deletion, a revocation)."""
        group = _kind_group(d.value)
        for sid, sd in self.S.slots.items():
            if sid[0] != fam:
                continue
            if group is not None:
                kinds = {_kind_group(e.value) for e in sd.events if e.value is not None and e.op in ("state", "set")}
                if kinds and None not in kinds and group not in kinds:
                    continue
            sd.doubts.append(d)
            if span is not None:
                self.index(span, sid, d.ref)

    def _fail_closed_reading(self) -> None:
        """What no rule read never counts as nothing (:mod:`.unread`): an unread sentence of a member that refers to a family
        instrument or names a slot's term, and a document of the reader scope that could belong to a family but is not a
        member, keep the slots they could change incomplete."""
        from . import unread as U
        S, L = self.S, self.L
        notices = {c.notice for c in L.conditions} | {r.path for r in getattr(L, "registers", [])}
        from .link import dollar_conflicts
        dollar_bad = set(dollar_conflicts(L))
        for fam, F in S.families.items():
            slots = {sid[1]: sd for sid, sd in S.slots.items() if sid[0] == fam}
            if not slots:
                continue
            if fam in dollar_bad:
                for sd in slots.values():
                    sd.partial.append(f"{FAIL_CLOSED_TAG} a bare $ was read as a currency this contract does not name as its only one")
                continue
            terms = {k: tuple({T.norm(k), T.norm(sd.label)} - {""}) for k, sd in slots.items()}
            members = list(F.members)
            titles = [T.norm_title(L.facts[q].instrument.title) for q in members if L.facts[q].instrument.title]

            def withhold(q: str, keys: Optional[Sequence[str]], why: str, reason: str) -> None:
                r, d = self.qual[q]
                doc = (r.registration_id, d.path, d.sha256)
                for k, sd in slots.items():
                    if keys is not None and k not in keys:
                        continue
                    sd.partial.append(f"{FAIL_CLOSED_TAG} {d.path}: {why}"[:480])
                    sd.partial_records.add((r.registration_id, d.sha256))
                    sd.notes.append(AnalysisNote(doc, reason, 1, 0, key=f"unread:{d.path}:{why[:60]}"))
                if q not in members:
                    F.unknown_docs.add(doc)
            for q in members:
                f = L.facts[q]
                if self._bounds(q):
                    continue          # the extractor's bounds cut its reading: every slot of the family is withheld for it (I13)
                if self._role_limited(q):
                    # a part of the base, a subsidiary instrument or a notice changes only the slots it names. Every sentence of it
                    # that no rule applied (unread, unparsed change wording, a value statement) withholds the slots whose terms it
                    # names, and all of them when it refers to another instrument of the contract (an amendment, a variation);
                    # the agreement it belongs to and its own kind are its membership words, not such a reference
                    own = {T.norm_title(f.instrument.title), T.norm_title(L.facts[F.base].instrument.title)}
                    others = [t for t, m in zip(titles, members) if t not in own and m != F.base]
                    text = self.docs[q].text
                    sents = [sent for _s, _e, sent in U.unread_sentences(text, U.covered_spans(f, text))]
                    sents += [x.span.quote for x in (*f.unresolved, *f.statements)]
                    for sent in sents:
                        if U.refers(sent, others, base_self=True):
                            withhold(q, None, "a sentence no rule read refers to another instrument of the contract",
                                     "unread_candidates")
                            continue
                        keys = U.names_terms(sent, terms)
                        if keys:
                            withhold(q, keys, "a sentence no rule read names this term", "unread_candidates")
                    continue
                base = q == F.base
                covered = U.covered_spans(f, self.docs[q].text)
                for s0, e0, sent in U.unread_sentences(self.docs[q].text, covered):
                    if base:
                        others = [t for t, m in zip(titles, members) if m != q]
                        if U.refers(sent, others, base_self=True):
                            withhold(q, None, "a sentence no rule read refers to another instrument of the contract",
                                     "unread_candidates")
                            continue
                        keys = U.names_terms(sent, terms)
                        if keys and U._CHANGE_OR_LIFE.search(sent):
                            withhold(q, keys, "a sentence no rule read names this term with change wording", "unread_candidates")
                        continue
                    if U.refers(sent, titles, base_self=False):
                        withhold(q, None, "a sentence no rule read refers to an instrument of the contract", "unread_candidates")
                        continue
                    keys = U.names_terms(sent, terms)
                    if keys:
                        withhold(q, keys, "a sentence no rule read names this term", "unread_candidates")
            base_inst = L.facts[F.base].instrument
            clauses = [p.clause for p in L.facts[F.base].provisions]
            listed = 0
            for q in sorted(self.docs):
                if q in members or q in notices or q not in L.facts:
                    continue
                inst_q = L.facts[q].instrument
                if U.never_executed(inst_q):
                    continue          # a draft or a form by its own heading: never an instrument of any contract
                if self.qual[q][0].registration_id != self.qual[F.base][0].registration_id and inst_q.parties and \
                        _party_set(inst_q.parties) != _party_set(base_inst.parties):
                    # decision S2's intent: a document of another folder that states other parties is another contract's; it
                    # never casts doubt on this one (in the base's own folder it still does, and so does one stating no parties)
                    continue
                own = inst_q.title_span
                ok, keys = U.could_belong(self.docs[q].text, inst_q.parties, base_inst.title, base_inst.parties,
                                          base_inst.executed or "", clauses, terms,
                                          (own.start, own.end) if own is not None else None, U.is_other_base(inst_q, base_inst))
                if ok and listed >= MAX_UNKNOWN_LISTED:
                    # more could belong than one answer lists: every slot of the family is withheld, and an answer's analysis
                    # stays bounded by the family, not by the reader scope (question time must not grow with the corpus)
                    withhold(q, None, "more documents of the reader scope could belong to this contract (unknown membership)",
                             "not_processed")
                    break
                if ok:
                    listed += 1
                    withhold(q, keys, "a document of the reader scope could belong to this contract and is not a member "
                                      "(unknown membership)", "not_processed")

    def _derived_closure(self) -> None:
        """Safety for derived figures (task 5): a slot whose statement names other slots of its family (``core.derived_from``,
        :func:`.link.derived_inputs`) depends on them, transitively, through the existing closure (:func:`all_dependencies`, the
        dependency map oriented by the runtime-contracts x-contracts orientation table). Every change of an input (taking
        effect by the answer's date), every doubt about an input and every reason an input is read in part makes the derived
        figure unresolved or incomplete in the same way, unless the figure is recomputed from that input by a registered
        transformation (a set by reference: the resolver recomputes it). Nothing is ever recomputed here; this only withholds."""
        from ..context_planning.closure import all_dependencies
        from .link import derived_inputs
        S, L = self.S, self.L
        orient = X.CLOSURE_ORIENTATION["core.derived_from"]
        deps: Dict[str, List[str]] = {}
        for fam, key, inp, _a in derived_inputs(L):
            if (fam, key) not in S.slots or (fam, inp) not in S.slots:
                continue
            a, b = (X.slot_ref(S.slots[(fam, key)].family_ref, key), X.slot_ref(S.slots[(fam, inp)].family_ref, inp))
            src, dst = (a, b) if orient == "forward" else (b, a)
            deps.setdefault(src, [])
            if dst not in deps[src]:
                deps[src].append(dst)
        if not deps:
            return
        by_ref = {X.slot_ref(sd.family_ref, sd.key): sid for sid, sd in S.slots.items()}
        for src in sorted(deps):
            sid = by_ref[src]
            sd = S.slots[sid]
            recomputed = {e.ref_slot for e in sd.events if e.op == "setref"}
            for dref in all_dependencies(src, deps, hops=None):
                yid = by_ref.get(dref)
                if yid is None or yid == sid or yid[1] in recomputed:
                    continue
                y = S.slots[yid]
                for e in y.events:
                    if e.op != "state":
                        sd.doubts.append(Doubt(e.ref, e.instrument, "derived_input_changed", e.effective, e.earliest))
                for d in y.doubts:
                    sd.doubts.append(Doubt(d.ref, d.instrument, "derived_input_changed", d.effective, d.earliest))
                for why in y.partial:
                    sd.partial.append(f"{FAIL_CLOSED_TAG} a figure it is derived from ({y.key}) may change: "
                                      f"{why.replace(FAIL_CLOSED_TAG, '').strip()}"[:480])
                sd.partial_records |= y.partial_records
                sd.notes.extend(y.notes)

    def _unknown_candidates(self, q: str) -> List[str]:
        """Families an instrument of unknown membership may belong to: its words name a member instrument by title, and no date
        or parties it states contradict that instrument (a different date or other parties name another contract)."""
        L = self.L
        f = L.facts[q]
        if not f.instrument.is_executed:
            return []
        out: Set[str] = set()
        own = tuple(sorted({T.norm(p) for p in f.instrument.parties if T.norm(p)}))
        for b in f.instrument.base_refs:
            for p, m in L.memberships.items():
                if p == q:
                    continue
                if not title_matches(b.title, L.facts[p].instrument):
                    continue
                if b.date and b.date != L.facts[p].instrument.executed:
                    continue
                if not b.date and self.qual[q][0].registration_id != self.qual[m.family][0].registration_id:
                    continue                      # decision S2: a title-only reference counts only in the base's own folder
                fam_parties = tuple(sorted({T.norm(x) for x in L.facts[m.family].instrument.parties if T.norm(x)}))
                if (b.parties and tuple(sorted({T.norm(x) for x in b.parties})) != fam_parties) or (own and own != fam_parties):
                    continue
                out.add(m.family)
        return sorted(out)

    def _unestablished(self, q: str, families: Sequence[str], t: Timing, change_ref) -> None:
        """The changes of an instrument whose membership is not established: each makes the slots it names unresolved."""
        L = self.L
        f = L.facts[q]
        for idx, c in enumerate(f.changes):
            ref = self.item(change_ref(q, idx), c.span, "change", value=c.value, verified=False)
            for fam in families:
                keys: Optional[List[str]] = None
                if c.target.kind == "slot":
                    keys = [c.target.key] if (fam, c.target.key) in self.S.slots else []
                elif c.target.kind == "locator" and not c.target.title:
                    keys = None
                else:
                    keys = None
                if keys == []:
                    continue
                self._doubt(fam, keys, Doubt(ref, q, "membership_not_established", t.effective, t.earliest, _new_value(c)), c.span)


def link_scope(reader_scope: X.ReaderScope, registrations: Iterable[RegistrationFacts], *,
               policy: Optional[LinkPolicy] = None, proposer: Optional[RelationProposer] = None,
               outcome_cache: Optional[OutcomeCache] = None,
               confirmations: Optional[ConfirmationStore] = None, clock=None) -> ScopeSnapshot:
    """Link one reader's registrations and index every slot. Every registration must be a scope of ``reader_scope``; a scope
    of the reader scope with no registration given is reported unavailable (its facts are unknown, so every fact is
    incomplete)."""
    regs = list(registrations)
    keys = {r.scope.key() for r in regs}
    if len(keys) != len(regs):
        raise ScopeError("a registration is given twice")
    for r in regs:
        if not reader_scope.contains(r.scope):
            raise ScopeError(f"registration {r.registration_id!r} is not in the reader scope")
        if r.scope.subject != r.registration_id:
            raise ScopeError("a registration's scope names another registration")
    for s in reader_scope.scopes:
        if s.key() not in keys:
            regs.append(RegistrationFacts.unavailable(s, content_hash({"unindexed": s.canonical_form()}), "not indexed"))
    return _Builder(reader_scope, regs, policy, proposer, outcome_cache, confirmations, clock).run()


def registration_of(graph: ContractGraph, scope: ScopeRef, snapshot_id: str) -> RegistrationFacts:
    return RegistrationFacts.from_graph(graph, scope, snapshot_id)


__all__ = ["COVERAGE_RELATION", "FamilyData", "Item", "RESOLVER_VERSION", "RegistrationFacts", "ScopeError", "ScopeSnapshot",
           "SlotData", "Timing", "link_scope", "registration_of"]


