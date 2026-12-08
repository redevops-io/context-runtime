"""``resolve_context``: the one function every answer-producing consumer renders from.

``resolve_context(question_or_slots, reader_scope, as_of, snapshot, passages=())`` returns a runtime-contracts
``ResolvedContext``: the retrieved passages, the status of every quoted line that states a slot, and one ``ResolvedFact`` per
slot the question names or the passages show, all bound to one snapshot, one as-of date and one reader scope.

Question-time work is bounded by what the question touches: the slots its words name (a lookup in the scope's label index) and
the slots the passages' lines state or change (a lookup in the scope's span index), plus the slots those reference. Each slot
is resolved from its own events only (:mod:`.resolve`). Nothing is extracted, linked or scanned per question.

Every fact passes the runtime-contracts constructor checks (status, labels, chain, value, time, membership and scope rules).
If a resolution cannot be expressed as a fact those checks accept, it is withheld as ``unresolved`` (and counted in
:data:`DIAGNOSTICS`), never weakened. No evidence item, basis, gap or detail names anything outside the reader scope: every item
comes from the reader's own registrations.

:class:`ReaderScopeResolver` keeps one reader scope's linked snapshot, rebuilds it when a member registration changes, and binds
each answer to one snapshot: if a member changes while a context is resolved, it resolves once more on the new snapshot, and a
second change raises :class:`SnapshotChanged` (never a mixed answer).
"""
from __future__ import annotations

import threading
from collections import Counter
import dataclasses
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from runtime_contracts.graph import (
    Completeness,
    CoverageRecord,
    CoverageStatus,
    EvidenceSpan,
    ScopeRef,
)
from runtime_contracts.graph import x_contracts as X
from runtime_contracts.graph.resolved import (
    Alternative,
    BasisKind,
    ChainStep,
    ConditionState,
    Admitted,
    Derivation,
    EvidenceItem,
    EvidenceKind,
    EvidenceText,
    EvidenceRole,
    FactStatus,
    LineAnnotation,
    Passage,
    ResolutionBasis,
    ResolvedContext,
    ResolvedFact,
    ResolvedFactError,
    SlotRef,
    Uncertainty,
    VerificationState,
    derive,
    digit_free,
    raw_states_value,
    voided_steps,
)

from .resolve import (
    CONDITIONAL,
    CONFLICTED,
    DELETED,
    IN_FORCE,
    INCOMPLETE,
    NOT_STATED,
    UNRESOLVED,
    Doubt,
    Event,
    Outcome,
    Step,
    resolve_events,
)
from runtime_contracts.graph.analysis import AnalysisReason, DocumentAnalysis, FactAnalysis

from runtime_contracts.graph.decision import FactDecision, ResolutionInputs, check_decision, decide
from runtime_contracts.graph.validate_resolved import response

from ..activation import verification_state
from .link import LINKER_VERSION

#: The resolver's logic version (resolve, scope, context, confirm, relations, the source verifier, the wire forms, the graph
#: writer and the pinned runtime-contracts rules): carried in every decision's inputs with the linker's version, so a
#: resolution, a confirmation or a cache made under other resolver rules never matches (N4). Digit-free, pinned to a source hash.
RESOLVER_VERSION = "resolver-qb"
from .verify import VERIFIER_VERSION
from .scope import COVERAGE_RELATION, Item, RegistrationFacts, ScopeError, ScopeSnapshot, link_scope, wire_slot
from .wire import safe_text, wire_extractor, wire_locator, wire_value

#: The disclosed limit (owner decision 2026-12-06, "disclose now, P5 must close") carried by every in-force fact of a family with
#: at least one instrument besides its base that was not read with model assistance (P5): a document that words the term
#: differently is not recognised as changing it. A family whose every amending member was read with model assistance does not
#: carry it: each value sentence no rule read was mapped to a slot (that slot is then unresolved), cleared as a decoy, or left
#: the slots it could change incomplete.
UNRECOGNISED_WORDING = ("disclosed limit: an amending document of this contract that words this term differently (a synonym or "
                        "paraphrase, with no change wording) may not be recognised")

#: Carried by the in-force facts of a family with a member the model-assisted reading (P5) could not read: that member was read
#: by the rules only.
PROPOSALS_UNAVAILABLE = ("model-assisted reading was unavailable for a document of this contract: it was read by the rules only, "
                         "so a differently worded change in it may not be recognised")

#: Resolutions the contract refused and that were withheld instead (should stay zero; tests assert it).
DIAGNOSTICS: Counter = Counter()




class SnapshotChanged(RuntimeError):
    """A member registration changed twice while one context was resolved: the answer is not given on a mixed snapshot."""


@dataclass(frozen=True)
class PassageRef:
    """A retrieved passage: character offsets ``[start, end)`` of a document of a registration in the reader scope."""

    id: str
    registration_id: str
    path: str
    start: int
    end: int


SlotSelector = Union[str, Sequence[str]]


# ------------------------------------------------------------------------------------------------ the context
def resolve_context(question_or_slots: SlotSelector, reader_scope: X.ReaderScope, as_of: str, snapshot: ScopeSnapshot,
                    passages: Iterable[PassageRef] = (), *, known_on: Optional[str] = None) -> ResolvedContext:
    """Resolve the slots a question (a string) or an explicit list of slot refs (``fam:...#slot:<key>``) touches, plus the
    slots the passages' lines state or change, over ``snapshot`` (which must be the snapshot of ``reader_scope``).

    ``as_of`` is the date the caller asks about. A value set by a document signed after ``as_of`` (a retroactive change) is
    answered, and the fact's basis says it was set retroactively and when; ``known_on`` leaves out every document signed after
    that date instead (the slot as the documents stood then)."""
    if snapshot.reader_scope.digest != reader_scope.digest:
        raise ScopeError("the snapshot was linked for another reader scope")
    passages = list(passages)
    wanted: List[Tuple[str, str]] = []
    if isinstance(question_or_slots, str):
        wanted += snapshot.slots_named(question_or_slots)
    else:
        for s in question_or_slots:
            sid = snapshot.slot_by_ref(s)
            if sid is not None:
                wanted.append(sid)
    rc_passages: List[Passage] = []
    texts: Dict[str, Tuple[str, str, str, int, int]] = {}
    for p in passages:
        scope = snapshot.scopes.get(p.registration_id)
        if scope is None or not reader_scope.contains(scope):
            raise ScopeError(f"passage {p.id!r} comes from outside the reader scope")
        doc = snapshot.documents.get((p.registration_id, p.path))
        if doc is None:
            raise ScopeError(f"passage {p.id!r} names a document this snapshot has not indexed")
        sha, text = doc
        if not 0 <= p.start < p.end <= len(text):
            raise ScopeError(f"passage {p.id!r} lies outside its document")
        rc_passages.append(Passage(p.id, scope, p.registration_id, sha,
                                   EvidenceSpan.of_quote(wire_locator(p.path, p.start, p.end), text[p.start:p.end])))
        texts[p.id] = (p.registration_id, p.path, text, p.start, p.end)
        wanted += snapshot.slots_in(p.registration_id, p.path, p.start, p.end)
    resolver = _SlotResolver(snapshot, reader_scope, as_of, known_on)
    facts = {}
    for sid in dict.fromkeys(wanted):
        f = resolver.fact(sid)
        facts[f.slot.ref] = f
    annotations = _annotations(snapshot, facts, texts)
    gaps = tuple(safe_text(g) for g in snapshot.unavailable[:20])
    return ResolvedContext(snapshot.snapshot_id, as_of, reader_scope, tuple(rc_passages), tuple(annotations),
                           tuple(facts.values()), gaps,
                           context_analysis(snapshot, {sid[0] for sid in dict.fromkeys(wanted)},
                                            {(p.source_id, p.source_version) for p in rc_passages} |
                                            {(e.source_id, e.source_version) for f in facts.values() for e in f.evidence}))


def decisions_of(snapshot: ScopeSnapshot, ctx: ResolvedContext) -> List[FactDecision]:
    """One validated effective-state decision per fact of ``ctx`` (runtime-contracts ``FactDecision``): the only thing a
    consumer may present a figure as current from."""
    out = []
    for f in ctx.facts:
        sid = snapshot.slot_by_ref(f.slot.ref)
        fam_docs = {sha for _r, _p, sha in snapshot.families[sid[0]].documents} if sid else set()
        docs = fam_docs | {e.source_version for e in f.evidence} | \
            ({x.source_version for x in f.analysis.documents} if f.analysis is not None else set())
        inputs = ResolutionInputs(tuple(sorted(docs)), _wire_version(snapshot.extractor_version), _wire_version(f"{LINKER_VERSION}+{RESOLVER_VERSION}"),
                                  VERIFIER_VERSION,
                                  tuple(sorted({e.confirmation.binding for e in f.evidence if e.confirmation is not None})))
        d = decide(f, inputs)
        check_decision(d, f, context_documents={x.source_version for x in (ctx.analysis or ())})
        out.append(d)
    return out


def _wire_version(v: str) -> str:
    """A version as the wire shows it: unchanged when it is already free text, else spelled digit-free (lossless)."""
    from runtime_contracts.graph.resolved import free_text_problem
    return v if not free_text_problem(v) else digit_free(v)


def _decisions_from_context(ctx: ResolvedContext) -> List[FactDecision]:
    """Decisions of a context without its snapshot: the inputs are every document the fact, its analysis and its records name."""
    from .model import RULE_EXTRACTOR_VERSION
    out = []
    for f in ctx.facts:
        docs = {e.source_version for e in f.evidence}
        if f.analysis is not None:
            docs |= {x.source_version for x in f.analysis.documents}
        docs |= {d for e in f.evidence if e.confirmation is not None for d in e.confirmation.documents}
        inputs = ResolutionInputs(tuple(sorted(docs)), _wire_version(f"rules:{RULE_EXTRACTOR_VERSION}"), _wire_version(f"{LINKER_VERSION}+{RESOLVER_VERSION}"),
                                  VERIFIER_VERSION,
                                  tuple(sorted({e.confirmation.binding for e in f.evidence if e.confirmation is not None})))
        d = decide(f, inputs)
        check_decision(d, f, context_documents={x.source_version for x in (ctx.analysis or ())})
        out.append(d)
    return out


def resolution_response(ctx: ResolvedContext, snapshot: Optional[ScopeSnapshot] = None, *,
                        documents: Optional[Dict[str, str]] = None) -> Optional[Dict[str, Any]]:
    """The ``aos.resolution-response/v1`` envelope of a resolved context: the v2 context and one decision per fact. With the
    ``snapshot`` it was resolved on, the decisions name every family document, and every fact is checked against the stored
    documents (:func:`.source_verify.verify_response_against_sources`; ``documents``, content sha256 -> text, may be given
    instead) before it is returned: a fact whose evidence does not hold is dropped, never presented."""
    wire = response(ctx, decisions_of(snapshot, ctx) if snapshot is not None else _decisions_from_context(ctx))
    locations = None
    if documents is None and snapshot is not None:
        # the WHOLE reader scope's stored documents, not only the producer's family: the verifier decides membership itself,
        # with the folder each document is registered in (the same reader scope the producer linked)
        documents = {sha: text for (_reg, _path), (sha, text) in snapshot.documents.items()}
        locations = {sha: (reg, path) for (reg, path), (sha, _text) in snapshot.documents.items()}
    if documents is None:
        return wire
    from .source_verify import verify_response_against_sources
    return verify_response_against_sources(wire, documents, locations)


def resolve_response(question_or_slots: SlotSelector, reader_scope: X.ReaderScope, as_of: str, snapshot: ScopeSnapshot,
                     passages: Iterable[PassageRef] = (), *, known_on: Optional[str] = None) -> Dict[str, Any]:
    """The answer a consumer receives: ``{"schema": "aos.resolution-response/v1", "contract_version", "context",
    "decisions"}``, every fact checked against the stored documents. Consumers read it through
    ``runtime_contracts.graph.validate_resolved.present``."""
    ctx = resolve_context(question_or_slots, reader_scope, as_of, snapshot, passages, known_on=known_on)
    return resolution_response(ctx, snapshot)


def _annotations(S: ScopeSnapshot, facts: Dict[str, ResolvedFact], texts) -> List[LineAnnotation]:
    """Every quoted line that states or changes a resolved slot carries that slot's status for that item."""
    out = []
    by_slot = {}
    for f in facts.values():
        by_slot[(f.slot.family, f.slot.key)] = f
    for pid, (reg, path, text, start, end) in texts.items():
        for s, e, sid, ref in S.spans.get((reg, path), []):
            if e <= start or s >= end:
                continue
            sd = S.slots.get(sid)
            if sd is None:
                continue
            f = facts.get(X.slot_ref(sd.family_ref, sd.key))
            if f is None:
                continue
            st = f.status_of(ref)
            if st is None:
                continue
            line = text.count("\n", 0, max(s, start)) + 1
            out.append(LineAnnotation(f"{path}:{line}", pid, f.slot.ref, ref, st))
    uniq = {(a.passage_id, a.line_id, a.slot, a.ref): a for a in out}
    return list(uniq.values())


# ------------------------------------------------------------------------------------------------ one slot
def _verification(it: Item) -> VerificationState:
    """How an item renders, decided by :mod:`context_runtime.activation` (a model item a person accepted is verified_human)."""
    return verification_state(it.extractor.kind, verified=it.verified, confirmed=it.confirmation is not None)


def _analysis(S: ScopeSnapshot, sid: Tuple[str, str], as_of: str, evidence: Iterable[EvidenceItem]) -> FactAnalysis:
    """How completely the documents behind one slot were analysed as of ``as_of`` (runtime-contracts ``FactAnalysis``): every
    document of the evidence, every family document a reason or a count applies to (the family's notes and this slot's; a note
    tied to a model proposal counts once that proposal could apply), and every family document a confirmation depended on."""
    sd, F = S.slots[sid], S.families[sid[0]]
    evidence = list(evidence)
    cited = {(e.source_id, e.source_version) for e in evidence}
    confirmed = {d for e in evidence if e.confirmation is not None for d in e.confirmation.documents}
    per: Dict[Tuple[str, str], Dict[str, Any]] = {}
    paths: Dict[Tuple[str, str], str] = {}
    for reg, path, sha in F.documents:
        paths[(reg, sha)] = path
    seen = set()
    for n in [*F.notes, *sd.notes]:
        if n.doubt is not None and not n.doubt.live(as_of):
            continue
        if n.key:
            if (n.doc, n.reason, n.key) in seen:
                continue
            seen.add((n.doc, n.reason, n.key))
        k = (n.doc[0], n.doc[2])
        paths.setdefault(k, n.doc[1])
        x = per.setdefault(k, {"reasons": set(), "count": 0, "pending": 0})
        x["reasons"].add(n.reason)
        x["count"] += n.count
        x["pending"] += n.pending
    keys = set(per) | cited | {k for k in paths if k[1] in confirmed}
    docs = []
    for k in sorted(keys):
        x = per.get(k, {"reasons": set(), "count": 0, "pending": 0})
        reasons = set(x["reasons"])
        if x["count"]:
            reasons.add("unread_candidates")
        if x["pending"]:
            reasons.add("unconfirmed")
        docs.append(DocumentAnalysis(k[0], k[1], safe_text(paths.get(k, ""), 500), tuple(sorted(reasons)), x["count"], x["pending"]))
    fact_reasons = []
    if S.unavailable or S.unavailable_registrations:
        fact_reasons.append(AnalysisReason.NOT_PROCESSED)
    return FactAnalysis(tuple(docs), tuple(fact_reasons), VERIFIER_VERSION, S.analysed_at)


def context_analysis(S: ScopeSnapshot, families: Optional[Iterable[str]] = None,
                     passages: Iterable[Tuple[str, str]] = ()) -> Tuple[DocumentAnalysis, ...]:
    """The documents of the given families (default: all of the reader scope's) and of the passages, each with its
    document-wide reasons (those that apply to every fact it could affect: a bound that cut its reading, sentences with change
    wording no rule reads), and an unindexed registration as not processed."""
    per: Dict[Tuple[str, str], Dict[str, Any]] = {}
    keys = S.families.keys() if families is None else sorted(set(families))
    for F in (S.families[k] for k in keys if k in S.families):
        for reg, path, sha in F.documents:
            per.setdefault((reg, sha), {"path": path, "reasons": set()})
        for n in F.notes:
            per.setdefault((n.doc[0], n.doc[2]), {"path": n.doc[1], "reasons": set()})["reasons"].add(n.reason)
        for reg, path, sha in F.unknown_docs:   # documents that could belong (the facts list them with their reason)
            per.setdefault((reg, sha), {"path": path, "reasons": set()})
    for reg, sha in passages:
        per.setdefault((reg, sha), {"path": "", "reasons": set()})
    out = [DocumentAnalysis(reg, sha, safe_text(x["path"], 500), tuple(sorted(x["reasons"]))) for (reg, sha), x in sorted(per.items())]
    for reg in S.unavailable_registrations:
        if (reg, "unindexed") not in per:
            out.append(DocumentAnalysis(reg, "unindexed", "", (AnalysisReason.NOT_PROCESSED,)))
    return tuple(out)


_KIND = {"clause": EvidenceKind.CLAUSE, "definition": EvidenceKind.DEFINITION, "restatement": EvidenceKind.RESTATEMENT,
         "change": EvidenceKind.CHANGE, "precedence_clause": EvidenceKind.PRECEDENCE_CLAUSE, "heading": EvidenceKind.HEADING,
         "recital": EvidenceKind.RECITAL, "contract_id": EvidenceKind.CONTRACT_ID, "passage": EvidenceKind.PASSAGE,
         "satisfaction": EvidenceKind.SATISFACTION}
_STATUS = {IN_FORCE: FactStatus.IN_FORCE, DELETED: FactStatus.DELETED, CONFLICTED: FactStatus.CONFLICTED,
           CONDITIONAL: FactStatus.CONDITIONAL, UNRESOLVED: FactStatus.UNRESOLVED, NOT_STATED: FactStatus.NOT_STATED,
           INCOMPLETE: FactStatus.INCOMPLETE}


class _SlotResolver:
    def __init__(self, S: ScopeSnapshot, reader: X.ReaderScope, as_of: str, known_on: Optional[str] = None) -> None:
        self.S, self.reader, self.as_of, self.known_on = S, reader, as_of, known_on
        self.outcomes: Dict[Tuple[str, str], Outcome] = {}
        self.bare = False
        self.applied_refs: Optional[set] = None

    # outcomes ---------------------------------------------------------------------------------------------------------
    def outcome(self, sid: Tuple[str, str], depth: int = 0) -> Outcome:
        if sid in self.outcomes:
            return self.outcomes[sid]
        S = self.S
        sd = S.slots[sid]
        F = S.families[sid[0]]
        if S.unavailable_registrations or S.unavailable or F.partial or sd.partial:
            out = Outcome(INCOMPLETE, context=list(sd.events), reason="partial_coverage")
        else:
            def ref(key: str, d: int) -> Outcome:
                other = (sid[0], key)
                if other not in S.slots:
                    return Outcome(UNRESOLVED, reason="reference_unknown", uncertainty=["unparsed_value"])
                return self.outcome(other, d)
            out = resolve_events(sd.events, F.rules, self.as_of, doubts=sd.doubts, resolve_ref=ref, depth=depth,
                                 known_on=self.known_on)
        self.outcomes[sid] = out
        return out

    # facts ------------------------------------------------------------------------------------------------------------
    def fact(self, sid: Tuple[str, str]) -> ResolvedFact:
        out = self.outcome(sid)
        try:
            return self._fact(sid, out)
        except ResolvedFactError as exc:
            DIAGNOSTICS[f"refused:{out.status}:{exc}"[:700]] += 1
            safe = Outcome(UNRESOLVED, context=[], candidates=[], reason="not_expressible", uncertainty=["unparsed_value"],
                           basis=[("ambiguous_target", "")])
            safe.context = [e for e in self.S.slots[sid].events]
            self.bare = True
            try:
                return self._fact(sid, safe)
            except ResolvedFactError as exc2:
                DIAGNOSTICS[f"refused:fallback:{exc2}"[:700]] += 1
                # nothing of the slot can be expressed: an unresolved fact with no evidence, every reason stated
                return ResolvedFact(wire_slot(self.S.slots[sid]), self.as_of, FactStatus.UNRESOLVED, (), self._completeness(sid),
                                    self.S.snapshot_id, self.reader, None, (), (ResolutionBasis(BasisKind.AMBIGUOUS_TARGET),),
                                    (), (Uncertainty.UNPARSED_VALUE,), (), _analysis(self.S, sid, self.as_of, ()))
            finally:
                self.bare = False

    def _completeness(self, sid: Tuple[str, str]) -> Completeness:
        """The coverage of every instrument of the family, plus an ``unknown`` record for each registration of the reader
        scope whose facts are not available."""
        sd = self.S.slots[sid]
        cov = [CoverageRecord(c.source_id, c.source_version, c.relation_type, CoverageStatus.PARTIAL)
               if (c.source_id, c.source_version) in sd.partial_records else c
               for c in self.S.families[sid[0]].coverage]
        for reg in self.S.unavailable_registrations:
            cov.append(CoverageRecord(reg, "unindexed", COVERAGE_RELATION, CoverageStatus.UNKNOWN))
        return Completeness(tuple(cov), True)

    def _target(self, s: Step) -> str:
        """What a revocation voids (an instrument ref) or a patch patches (a change ref); "" for any other step."""
        e = s.event
        if s.op == "revoke" and e.target in self.S.instruments:
            reg, path = self.S.instruments[e.target]
            sha = self.S.documents[(reg, path)][0]
            return X.instrument_ref(reg, path, sha)
        if s.op == "patch":
            return e.target
        return ""

    def _inst_ref_of(self, instrument: str) -> str:
        reg, path = self.S.instruments[instrument]
        return X.instrument_ref(reg, path, self.S.documents[(reg, path)][0])

    def _scope_of(self, instrument: str) -> ScopeRef:
        return self.S.scopes[self.S.instruments[instrument][0]]

    def _ev(self, ref: str, role: EvidenceRole, status: FactStatus, *, value_from: Optional[Event] = None,
            effective_from: str = "", superseded_by: str = "") -> EvidenceItem:
        it: Item = self.S.items[ref]
        if it.confirmation is not None and (self.bare or (self.applied_refs is not None and ref not in self.applied_refs
                                                           and not (it.confirmed_effective > self.as_of))):
            # a confirmed reading the fact does not apply (a withheld fact, or the fallback): shown without its record, which
            # binds the relationship it confirmed (binding v3)
            # the fallback fact of a slot whose resolution could not be expressed: a confirmed reading is shown unconfirmed
            it = dataclasses.replace(it, confirmation=None)
        elif it.confirmation is not None:
            effective_from = it.confirmed_effective              # the date the person's record bound (binding v3)
        value = it.value if value_from is None else value_from.value
        value = wire_value(value, it.quote)
        if value is not None and not raw_states_value(value):
            value = None              # a value whose written form does not state it exactly is never carried (the fact withholds)
        ver = _verification(it)
        # every item is bound to its controlling text: the verbatim characters [start, end) of its stored document
        return EvidenceItem(ref, role, status, _KIND[it.kind], it.scope, it.registration_id, it.sha256, it.content_hash,
                            it.span, wire_extractor(it.extractor), ver, value, effective_from, superseded_by,
                            it.confirmation, EvidenceText(it.start, it.end, it.quote), it.signed if it.kind in ("change", "clause", "restatement", "definition") else "",
                            it.prevails if it.kind == "precedence_clause" else "")

    def _fact(self, sid: Tuple[str, str], out: Outcome) -> ResolvedFact:
        S = self.S
        sd = S.slots[sid]
        F = S.families[sid[0]]
        st = _STATUS[out.status]
        slot = wire_slot(sd)
        ev: Dict[Tuple[str, EvidenceRole], EvidenceItem] = {}
        labels: Dict[str, FactStatus] = {}

        def add(e: EvidenceItem) -> None:
            if e.ref in labels and labels[e.ref] is not e.status:
                return                                   # one ref, one label: its first (most specific) role wins
            labels[e.ref] = e.status
            ev.setdefault((e.ref, e.role), e)

        eff = lambda e: e.effective or ""                 # noqa: E731
        chain: List[ChainStep] = []
        basis: List[ResolutionBasis] = []
        alternatives: List[Alternative] = []
        uncertainty = [Uncertainty(u) for u in out.uncertainty]
        gaps: List[str] = []
        value = out.value
        self.applied_refs = None if out.status in (IN_FORCE, DELETED) else {s.event.ref for s in out.chain}
        if out.status in (IN_FORCE, DELETED):
            ctrl = out.controlling[-1]
            # a restatement's marker ends the slot before the restatement states it again: it is a change of the chain
            steps = list(out.chain)
            for m in sorted((e for e in out.superseded if e.op == "restate" and (e.effective or "") <= self.as_of),
                            key=lambda e: e.effective or ""):
                at = next((i for i, x in enumerate(steps) if (x.event.effective or "") > (m.effective or "") or
                           ((x.event.effective or "") == (m.effective or "") and x.event.instrument == m.instrument)), len(steps))
                steps.insert(at, Step(m, "restate", "", m.condition))
            expired = {e.ref: e for e in S.slots[sid].events if e.expires and e.expires <= self.as_of
                       and e.instrument in S.expiry and e.ref not in out.voided and e.op != "state"
                       and e.ref not in {c.ref for c in out.controlling}}
            for e in expired.values():
                ref, when = S.expiry[e.instrument]
                v = Event(ref, "revoke", e.instrument, "change", None, when, when, None, e.signed, 10 ** 6, target=e.instrument)
                out.voided[e.ref] = v
                if v.ref not in {x.ref for x in out.voids}:
                    out.voids.append(v)
                for p in S.slots[sid].events:
                    if p.op == "patch" and p.target == e.ref and p.ref not in out.voided:
                        out.voided[p.ref] = v                    # a patch of an expired change ends with it
            if out.voided or out.voids:
                # owner decision B: what voided earlier changes is a step, and so is each change it voids
                have = {x.event.ref for x in steps}
                extra = [Step(e, "set" if e.op == "state" else e.op, "", e.condition)
                         for e in S.slots[sid].events if e.ref in out.voided and e.ref not in have and e.op != "state"]
                extra += [Step(v, v.op, "", v.condition) for v in out.voids if v.ref not in have]
                steps = steps + extra
            # the contract's order (owner decision S1): later-signed last across effective dates; resolve's order kept for ties
            steps = sorted(steps, key=lambda x: (x.event.signed or "", x.event.effective or ""))
            out = dataclasses.replace(out, chain=steps, superseded=[e for e in out.superseded if e.op != "restate"
                                                                    or not (e.effective or "") <= self.as_of])
            for c in out.controlling:
                add(self._ev(c.ref, EvidenceRole.CONTROLLING, st, effective_from=eff(c)))
            applied = [s.event for s in out.chain] or [ctrl]

            def prevails(x: Event, e: Event) -> bool:
                # owner decision S1: the later-signed change prevails across different effective dates; otherwise the dates
                if x.effective and e.effective and x.effective != e.effective and x.signed and e.signed and x.signed != e.signed:
                    return x.signed > e.signed
                return (x.effective or "") >= (e.effective or "")

            def replaced_by(e: Event) -> str:
                # supersession runs forward: what voided it, else the first applied change that prevails over it
                if e.ref in out.voided:
                    return out.voided[e.ref].ref
                later = [x for x in applied if x.ref != e.ref and x.ref not in out.voided and x.op not in ("revoke",)
                         and prevails(x, e)]
                return later[0].ref if later else ctrl.ref
            for s in out.chain:
                if s.event.ref in labels:
                    continue
                if s.event.ref not in out.voided and (s.op == "revoke" or (s.op == "patch" and s.event.value is None)):
                    # a revocation or a void patch that holds: it states no value, and nothing replaced it
                    add(self._ev(s.event.ref, EvidenceRole.CONTEXT, FactStatus.NOT_STATED, effective_from=eff(s.event)))
                else:
                    add(self._ev(s.event.ref, EvidenceRole.SUPERSEDED, FactStatus.SUPERSEDED, effective_from=eff(s.event),
                                 superseded_by=replaced_by(s.event)))
            for e in out.superseded:
                it = S.items[e.ref]
                later = replaced_by(e)
                if (it.value is None or e.op in ("revoke",)) and later != ctrl.ref or \
                        (it.value is None and later == ctrl.ref and ctrl.ref in {x.ref for x in applied} and prevails(ctrl, e)):
                    # a value-less change (a deletion, a void) that a later applied change replaced
                    add(self._ev(e.ref, EvidenceRole.SUPERSEDED, FactStatus.SUPERSEDED, effective_from=eff(e),
                                 superseded_by=later))
                elif it.value is None or e.op in ("revoke",):
                    add(self._ev(e.ref, EvidenceRole.CONTEXT, FactStatus.NOT_STATED, effective_from=eff(e)))
                else:
                    add(self._ev(e.ref, EvidenceRole.SUPERSEDED, FactStatus.SUPERSEDED, effective_from=eff(e),
                                 superseded_by=replaced_by(e)))
            self._scheduled(out, add)
            base_scope = self._scope_of(F.base)
            for s in out.chain:
                spans = tuple(sorted({S.items[s.event.ref].scope, base_scope}, key=lambda x: x.key()))
                it = S.items[s.event.ref]
                rec = None if self.bare else it.confirmation
                chain.append(ChainStep(s.event.ref, s.op, _verification(dataclasses.replace(it, confirmation=rec)), spans,
                                       eff(s.event), ConditionState.MET if s.condition == "met" else ConditionState.NOT_APPLICABLE,
                                       s.precedence, rec, self._target(s)))
            for r in out.rules:
                add(self._ev(r.ref, EvidenceRole.PRECEDENCE, FactStatus.NOT_STATED))
            for s in out.chain:
                if s.condition == "met":
                    # a change applied because its condition was met cites the statement that it was
                    for sat in s.event.satisfactions:
                        add(self._ev(sat, EvidenceRole.CONDITION, FactStatus.NOT_STATED))
            contributors = {c.instrument for c in out.controlling} | {s.event.instrument for s in out.chain}
            for q in sorted(contributors):
                mref = F.membership.get(q)
                if mref is not None:
                    add(self._ev(mref, EvidenceRole.MEMBERSHIP, FactStatus.NOT_STATED))
                tref = F.titles.get(q)
                if tref is not None and tref != mref and any(s.op == "revoke" or (s.op == "patch" and s.event.value is None)
                                                             for s in out.chain):
                    # a lifecycle sentence's title resolves only when every member of the fact shows its own heading (RC H3)
                    add(self._ev(tref, EvidenceRole.MEMBERSHIP, FactStatus.NOT_STATED))
            for s in out.chain:
                # a revocation or a withdrawal names what it acts on by that instrument's title: the instrument's own heading is
                # evidence (runtime-contracts lifecycle templates)
                q = None
                if s.op == "revoke":
                    q = s.event.target
                elif s.op == "patch" and s.event.value is None:
                    inst = self._target(s).split("#", 1)[0]
                    q = next((x for x in S.instruments if self._inst_ref_of(x) == inst), None)
                tref = F.titles.get(q) if q is not None else None
                if tref is not None and tref != F.membership.get(q):
                    add(self._ev(tref, EvidenceRole.MEMBERSHIP, FactStatus.NOT_STATED))
            if out.reference is not None:
                key, sub = out.reference
                rc = sub.controlling[0]
                add(self._ev(rc.ref, EvidenceRole.REFERENCE, FactStatus.NOT_STATED, effective_from=eff(rc)))
            retro = sorted({(e.signed, S.items[e.ref].path) for e in out.retroactive})
            notes = [f"set retroactively by {p} signed {d}, after {self.as_of}" for d, p in retro]
            for ref in sorted({c.ref for c in out.controlling} | {s.event.ref for s in out.chain}):
                it = S.items[ref]
                if it.confirmed_by:
                    notes.append(f"a model reading of {it.path} confirmed by {it.confirmed_by}")
            note = safe_text("; ".join(notes))
            for i, (kind, ref) in enumerate(out.basis):
                basis.append(ResolutionBasis(BasisKind(kind), ref, note if i == 0 else ""))
        elif out.status == INCOMPLETE:
            for e in sd.events:
                add(self._ev(e.ref, EvidenceRole.CONTEXT, FactStatus.INCOMPLETE))
            for d in sd.doubts:
                add(self._ev(d.ref, EvidenceRole.CONTEXT, FactStatus.INCOMPLETE))
            basis.append(ResolutionBasis(BasisKind.PARTIAL_COVERAGE))
            uncertainty.append(Uncertainty.PARTIAL_COVERAGE)
            gaps += [safe_text(g) for g in F.partial[:10] + sd.partial[:10] + S.unavailable[:10]]
        else:
            for c in out.candidates:
                add(self._ev(c.ref, EvidenceRole.CANDIDATE, st))
            for d in out.doubts:
                add(self._ev(d.ref, EvidenceRole.CANDIDATE, st))
            self._scheduled(out, add)
            for e in out.context:
                add(self._ev(e.ref, EvidenceRole.CONTEXT, st))
            for r in out.rules:
                add(self._ev(r.ref, EvidenceRole.PRECEDENCE, FactStatus.NOT_STATED))
            base_scope = self._scope_of(F.base)
            for s in out.chain:
                it = S.items[s.event.ref]
                rec = None if self.bare else it.confirmation
                spans = tuple(sorted({it.scope, base_scope}, key=lambda x: x.key())) if rec is not None else (it.scope,)
                chain.append(ChainStep(s.event.ref, s.op, _verification(dataclasses.replace(it, confirmation=rec)), spans,
                                       it.confirmed_effective if rec is not None else "",
                                       ConditionState.UNKNOWN if s.condition == "unknown" else ConditionState.NOT_APPLICABLE,
                                       s.precedence, rec, self._target(s)))
            for a in out.alternatives:
                # an alternative carries exactly a cited item's wire value and date (runtime-contracts CE3); a value no single
                # cited item states (a computed one, or items that disagree) is not shown: the candidate is listed without it
                stated = [e for e in ev.values() if e.ref in a.refs and e.value is not None]
                same = [e for e in stated if a.value is not None and e.value.value_key() == a.value.value_key()]
                if same and len(same) == len(stated):
                    alternatives.append(Alternative(a.refs, BasisKind(a.basis), same[0].value, same[0].effective_from))
                else:
                    dated = [e.effective_from for e in ev.values() if e.ref in a.refs and e.effective_from == a.applies_from]
                    alternatives.append(Alternative(a.refs, BasisKind(a.basis), None, a.applies_from if dated else ""))
            for kind, ref in out.basis:
                basis.append(ResolutionBasis(BasisKind(kind), ref))
            if out.status == UNRESOLVED and not uncertainty:
                uncertainty.append(Uncertainty.UNPARSED_VALUE)
            if out.status == UNRESOLVED:
                gaps += sorted({safe_text(self._gap(d)) for d in out.doubts})[:10]
            if out.status == NOT_STATED and not basis:
                basis.append(ResolutionBasis(BasisKind.NO_STATEMENT))
        items = tuple(ev.values())
        derivation = None
        if out.status == IN_FORCE and value is not None:
            removed = voided_steps(tuple(chain), {e.ref: e for e in items})
            kept = [st for i, st in enumerate(chain) if i not in removed]
            computed = bool(kept) and kept[-1].op in ("relative", "setref")
            if computed:
                # the derivation is recomputed by the contract from the admissible items: inputs, transformation, result
                result, used, transformation = derive(tuple(chain), len(chain) - 1, Admitted.of(items, bound=True),
                                                      signed=slot.signed)
                if result is not None and transformation:
                    derivation = Derivation(transformation, used, value)
            else:
                ctl = next((e for e in items if e.role is EvidenceRole.CONTROLLING and e.value is not None
                            and e.value.value_key() == value.value_key()), None)
                value = ctl.value if ctl is not None else value     # the controlling item's wire form, raw included
        return ResolvedFact(slot, self.as_of, st, items, self._completeness(sid), S.snapshot_id, self.reader,
                            value, tuple(chain), tuple(basis), tuple(alternatives), tuple(sorted(set(uncertainty), key=lambda u: u.value)),
                            tuple(gaps), _analysis(S, sid, self.as_of, items), derivation)

    def _scheduled(self, out: Outcome, add: Callable[[EvidenceItem], None]) -> None:
        for e in out.scheduled:
            when = e.effective if e.effective is not None else e.earliest
            if when and when > self.as_of:
                add(self._ev(e.ref, EvidenceRole.SCHEDULED, FactStatus.NOT_STATED, effective_from=when))

    def _gap(self, d: Doubt) -> str:
        it = self.S.items[d.ref]
        if it.note:
            return f"a change in {it.path} may apply to this; {it.note}"[:480]
        why = {"ambiguous_target": "which provision it changes cannot be told",
               "membership_not_established": "whether that document belongs to this contract cannot be told",
               "proposed_only": "it was proposed by a model and is not verified",
               "derived_input_changed": "it changes a figure this one is derived from, and this figure is not recomputed"
               }.get(d.reason, "it could not be read")
        return f"a change in {it.path} may apply to this; {why}"[:480]


# ------------------------------------------------------------------------------------------------ snapshot binding
class ReaderScopeResolver:
    """One reader's linked snapshot, kept current and re-authorised for every answer.

    * ``reader_scope``: the reader's scopes, or a callable returning them. With a callable it is read again for every answer
      (decision S5): a registration the reader lost access to is dropped from the next answer, and a new one is linked in.
    * ``sources``: the registrations as currently indexed (only those inside the current reader scope are linked; a scope of the
      reader scope with no registration is unavailable, so its facts are ``incomplete``).
    * ``current``: each member's current snapshot id (scope key -> id), cheaply (the graph provider's ``snapshot_id``).

    An answer names one snapshot: if a member or the reader scope changes while it is resolved, it is resolved once more on
    the new snapshot, and a second change raises :class:`SnapshotChanged`."""

    def __init__(self, reader_scope: Union[X.ReaderScope, Callable[[], X.ReaderScope]],
                 sources: Callable[[], Sequence[RegistrationFacts]], current: Callable[[], Dict[str, str]], **link_options) -> None:
        self._reader = reader_scope if callable(reader_scope) else (lambda: reader_scope)
        self._sources, self._current = sources, current
        self._opts = link_options
        self._snap: Optional[ScopeSnapshot] = None
        self._lock = threading.Lock()
        self.relinks = 0

    @property
    def reader_scope(self) -> X.ReaderScope:
        return self._reader()

    def _state(self, reader: X.ReaderScope) -> Dict[str, str]:
        cur = self._current()
        return {k: v for k, v in cur.items() if any(s.key() == k for s in reader.scopes)}

    def snapshot(self) -> ScopeSnapshot:
        with self._lock:
            reader = self._reader()
            cur = self._state(reader)
            store = self._opts.get("confirmations")
            if self._snap is None or self._snap.reader_scope.digest != reader.digest or \
                    {k: v for k, v in self._snap.members.items() if k in cur} != cur or \
                    (store is not None and store.version != self._snap.confirmations_version):
                regs = [r for r in self._sources() if reader.contains(r.scope)]
                self._snap = link_scope(reader, regs, **self._opts)
                self.relinks += 1
            return self._snap

    def context(self, question_or_slots: SlotSelector, as_of: str, passages: Iterable[PassageRef] = (), *,
                known_on: Optional[str] = None) -> ResolvedContext:
        passages = list(passages)
        for _attempt in range(2):
            snap = self.snapshot()
            ctx = resolve_context(question_or_slots, snap.reader_scope, as_of, snap, passages, known_on=known_on)
            reader = self._reader()
            if reader.digest == snap.reader_scope.digest and \
                    self._state(reader) == {k: v for k, v in snap.members.items() if k in self._state(reader)}:
                return ctx
        raise SnapshotChanged("the documents or the reader's access changed twice while this answer was resolved; ask again")

    def response(self, question_or_slots: SlotSelector, as_of: str, passages: Iterable[PassageRef] = (), *,
                 known_on: Optional[str] = None) -> Dict[str, Any]:
        """The answer envelope with one decision per fact, bound to one snapshot (see :func:`resolve_response`)."""
        passages = list(passages)
        for _attempt in range(2):
            snap = self.snapshot()
            out = resolve_response(question_or_slots, snap.reader_scope, as_of, snap, passages, known_on=known_on)
            reader = self._reader()
            if reader.digest == snap.reader_scope.digest and \
                    self._state(reader) == {k: v for k, v in snap.members.items() if k in self._state(reader)}:
                return out
        raise SnapshotChanged("the documents or the reader's access changed twice while this answer was resolved; ask again")


def registrations_of(items: Iterable[Tuple[object, ScopeRef, str]]) -> List[RegistrationFacts]:
    """``(ContractGraph, scope, snapshot_id)`` triples as :class:`RegistrationFacts`."""
    return [RegistrationFacts.from_graph(g, s, sid) for g, s, sid in items]
