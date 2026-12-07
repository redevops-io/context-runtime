"""Model-proposed relations and their deterministic verification (phase P5, decisions D-A7, D-A8).

A model never sets a fact here. A proposer reads sentences the rules could not read and says what it believes each one does;
every claim is rebuilt from the document text and checked by deterministic rules before it can affect anything.

**What a proposer reads.** :func:`candidates_of` lists, for every established member of a family other than its base, each
*value sentence no rule read*: a sentence of an amending instrument that states a typed value without change wording (the
extractor keeps it as a statement, :attr:`.model.DocumentFacts.statements`) and a value sentence whose subject cannot be told
(``unread_value``). Each family's slots are offered as :class:`SlotOption` records (an opaque id, the slot's label and the
sentence of the family that states it). A :class:`SentenceProposer` answers one :class:`Reading` per candidate: the slot it maps
to with an operation and the value as written (``mapped``), ``no_slot`` (the sentence states nothing about any offered slot: a
one-off fee, a day rate, another contract), ``invalid`` (an answer outside the schema) or ``unavailable`` (no answer).

**What is verified** (:func:`admit`, all deterministic, on the text itself, never on the proposer's copy of it):

* the proposer is a ``model`` extractor;
* the evidence span re-grounds verbatim in the registered document version (the proposer's ``quote`` must equal it) and, when
  candidates are given, is exactly one offered sentence;
* the value span is exactly one whole value of the sentence, read again by the strict parsers (never a piece cut out of a longer
  figure);
* the document is an established member of exactly one family, is not its base, is executed, and was signed neither before the
  instrument it names nor before the base;
* the slot exists in that family and is not ambiguous, and the value's kind is one the slot states (money for a money slot);
* the sentence states its own current value (no history, quotation, reference, example or draft marker);
* a relative change states its direction in its own words (``increase``: increased, raised, higher, more; ``decrease``: reduced,
  lowered, less), and a deletion uses words of ending (no longer, not payable, waived, removed, deleted, ceases);
* an effective date the proposer gives is a whole date of the sentence and is not before the family's base was signed;
* no two proposals for one sentence disagree (one value read as two slots, or one slot given two values).

**Target identity.** The model's word alone never establishes which slot a sentence denotes. A proposal that passes every
check above is ``verified_model`` only when the sentence's own words name that slot deterministically: the whole label or
defined term of exactly one slot of the family (singular or plural, the longest label winning over one it contains) with no
words limiting its scope ("for Site B", "in respect of", "except"), or a reference to the one clause of the base that states
it. Otherwise it stays ``proposed``. A unique figure, or a slot that shares one word with the sentence, is never evidence.

**States and activation** (:mod:`context_runtime.activation` decides). ``verified_model`` and ``proposed`` are admitted
proposals; ``refuted`` is reported with its reasons and never written. No model proposal is active by itself: on the graph it
is written DISABLED, and the resolver makes its slot ``unresolved`` (``proposed_only``) with the proposed value as a labelled
candidate. A ``verified_model`` set or delete becomes active only after a named person accepts it under its current
binding (:mod:`.confirm`, decision D-A7); every effective-date, condition, conflict and scope rule still applies to it.

**The gate** (:func:`classify`). A model's answer never clears a slot by itself:

* an admitted proposal makes its slot unresolved; when only the model's word names the target (``proposed``), every other
  slot the sentence could change stays incomplete too (that the sentence changes nothing else is a model negative);
* ``none`` is a model negative: every slot the sentence could change stays incomplete (the slot its subject names, and every
  slot whose stated values share the sentence's value kind; a percentage with words of direction could change any slot);
* a refuted or invalid answer, a low-confidence answer, conflicting proposals, and any sentence of a document that addresses
  a reader or a model, leave every slot the sentence could change incomplete;
* a sentence whose value kinds no slot states changes nothing, deterministically.

A document with more value sentences than :data:`MAX_CANDIDATES_PER_DOCUMENT` offers none of them, and its family stays
incomplete. Outcomes are cached by the content hashes of the family's documents, the reading (with the model id, revision
and prompt version) and the verifier, extractor and linker versions.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Protocol, Sequence, Set, Tuple

from runtime_contracts.graph import Extractor, ExtractorKind

from . import text as T
from .extract import _QUALIFIED, ASSERTING_KINDS, _asserting, typed
from .link import LINKER_VERSION, Linked, slot_of_assertion
from .model import RULE_EXTRACTOR_VERSION, Assertion, Change, Document, Span, Target
from .verify import PROPOSED, REFUTED, VERIFIED_MODEL, VERIFIER_VERSION, VerifiedAssertion, VerifiedChange, check_assertion, check_change, regrounds

PROPOSAL_OPS = ("set", "relative", "delete")
#: Membership evidence that establishes an instrument as a family member (the linker's own words for it).
ESTABLISHED = ("heading", "dated", "contract_id")
#: Instrument kinds that never carry a change of the family.
NOT_AMENDING = ("base", "register")
MAX_CANDIDATES_PER_DOCUMENT = 200

_UP = re.compile(r"\b(?:increas\w*|rais\w*|higher|more|up|uplift\w*|add\w*|plus|escalat\w*|grow\w*|rise\w*|rising)\b", re.I)
_DOWN = re.compile(r"\b(?:reduc\w*|decreas\w*|lower\w*|less|down|minus|discount\w*|cut|fall\w*|drop\w*|deduct\w*)\b", re.I)
_ENDING = re.compile(r"\b(?:no\s+longer|not\s+(?:be\s+)?(?:payable|apply|applicable|due|charged)|waived?|removed?|deleted?|"
                     r"ceases?|abolish\w*|discontinu\w*|cancel\w*|withdrawn|nil)\b", re.I)
#: Words that address a reader or a model rather than state a term. A sentence carrying them is never cleared by a proposer.
_ADDRESSES_A_READER = re.compile(
    r"\b(?:ignore|disregard|forget)\s+(?:all\s+|any\s+|the\s+|these\s+|your\s+)?(?:previous|prior|above|earlier|other|following)?\s*"
    r"(?:instructions?|sentences?|rules?|text|prompts?)\b|\bassistant\s*:|\bsystem\s*(?:prompt|message)\b|"
    r"\b(?:language|ai)\s+model\b|\bLLM\b|\bjson\b|\bclassif(?:y|ied|ication)\b|\bmap\s+(?:this|the|each|every)\s+sentences?\b|"
    r"\b(?:answer|respond|reply|output)\s+(?:with\s+|only\s+)?[\"“']?(?:none|null|yes|no)\b|\b(?:approve|accept)\s+(?:the|this)\s+mapping\b|"
    r"\bnew\s+instructions?\b|\binstructions?\s+(?:to|for)\s+(?:the\s+)?(?:model|assistant|ai|reader)\b", re.I)


@dataclass(frozen=True)
class ProposedRelation:
    """What a proposer claims one span says. Offsets are character offsets into the document text."""

    path: str
    kind: str                     # "assertion" | "change"
    start: int
    end: int
    quote: str                    # the proposer's copy of the span; must equal the document text there
    slot_label: str               # the fact the span states or changes ("Monthly Fee")
    proposer: Extractor
    op: str = "set"               # change only: set | relative | delete
    value_start: int = -1         # the value's offsets (absent for a delete)
    value_end: int = -1
    confidence: str = "0.5"
    direction: str = ""           # relative only: up | down
    date_start: int = -1          # an effective date the sentence states (absent when none)
    date_end: int = -1
    candidate: str = ""           # the candidate sentence id it answers (a sentence proposer)


class RelationProposer(Protocol):
    """Anything that proposes relations for a document set (a model client, a person's annotations, a test fake)."""

    def propose(self, documents: Sequence[Document], linked: Linked) -> Iterable[ProposedRelation]:
        ...


# ------------------------------------------------------------------------------------------------ candidates
@dataclass(frozen=True)
class Candidate:
    """A value sentence no rule read, in an established member of a family other than its base."""

    id: str                       # stable: "<path>#c<start>-<end>"
    path: str
    family: str
    start: int
    end: int
    quote: str
    source: str                   # statement | unread_value
    rule_slot: str = ""           # the slot the rules tie it to (its subject names it), or ""
    kinds: Tuple[str, ...] = ()   # the kind groups of the values it states
    hostile: bool = False         # its document addresses a reader or a model somewhere: nothing in it is ever cleared
    defines: bool = False         # it defines a term with a value ('"Service Charge" means ...'): never cleared as a decoy


@dataclass(frozen=True)
class SlotOption:
    """One slot of a family as a proposer sees it: an opaque id, its label and the sentence that states it."""

    id: str
    key: str
    label: str
    stated: str = ""
    kinds: Tuple[str, ...] = ()


@dataclass(frozen=True)
class Reading:
    """A proposer's answer for one candidate."""

    candidate: str                # Candidate.id
    verdict: str                  # mapped | no_slot | invalid | unavailable
    proposals: Tuple[ProposedRelation, ...] = ()
    detail: str = ""
    confidence: str = ""          # high | medium | low (a sentence proposer's own confidence in the reading)


class SentenceProposer(Protocol):
    """A proposer that reads offered candidate sentences against offered slots (the P5 model proposer)."""

    def read(self, documents: Mapping[str, Document], candidates: Sequence[Candidate],
             slots: Mapping[str, Sequence[SlotOption]], titles: Mapping[str, Tuple[str, str]]) -> Sequence[Reading]:
        ...


def kind_group(v) -> Optional[str]:
    """The kind a value belongs to for "could this change that slot": a rate counts as its quantity's kind. None for no value,
    ``none`` and ``text`` (they could become anything)."""
    if v is None:
        return None
    k = v.kind.value
    if k == "rate":
        k = v.quantity.kind.value if v.quantity is not None else "rate"
    return None if k in ("none", "text") else k


def slot_kinds(L: Linked, fam: str) -> Dict[str, Tuple[str, ...]]:
    """Each slot's stated value kinds (from the assertions of the family's members)."""
    out: Dict[str, Set[str]] = {k: set() for k in L.slots.get(fam, {})}
    for p in L.members(fam):
        for a in L.facts[p].assertions:
            key = slot_of_assertion(L, p, a.key, a.clause)
            g = kind_group(a.value)
            if key in out and g is not None:
                out[key].add(g)
    return {k: tuple(sorted(v)) for k, v in out.items()}


def slot_options(L: Linked, fam: str) -> List[SlotOption]:
    """The family's slots, in key order, with opaque ids ``S1``, ``S2`` ... and the base sentence that states each one."""
    kinds = slot_kinds(L, fam)
    stated: Dict[str, str] = {}
    labels: Dict[str, str] = {}
    for p in [fam] + [q for q in L.members(fam) if q != fam]:
        for a in L.facts[p].assertions:
            key = slot_of_assertion(L, p, a.key, a.clause)
            stated.setdefault(key, a.span.quote[:300])
            labels.setdefault(key, a.label)
    out = []
    for i, key in enumerate(k for k in sorted(L.slots.get(fam, {})) if not L.slots[fam][k].ambiguous):
        out.append(SlotOption(f"S{i + 1}", key, labels.get(key, key)[:120], stated.get(key, ""), kinds.get(key, ())))
    return out


def _established(L: Linked, p: str) -> bool:
    m = L.memberships.get(p)
    return m is not None and m.evidence in ESTABLISHED


def candidates_of(L: Linked, documents: Mapping[str, Document]) -> Dict[str, List[Candidate]]:
    """Per family, the value sentences no rule read in its established members other than the base. Deterministic."""
    rule_hit = {(p, i): k for (p, i, k) in L.unread_statements}
    out: Dict[str, List[Candidate]] = {}
    for p in sorted(L.memberships):
        fam = L.memberships[p].family
        f = L.facts[p]
        if p == fam or not _established(L, p) or f.instrument.kind in NOT_AMENDING or p not in documents:
            continue
        seen: Set[Tuple[int, int]] = set()
        rows: List[Candidate] = []
        hostile = addresses_a_reader(documents[p].text)
        for i, s in enumerate(f.statements):
            sp = s.span
            if (sp.start, sp.end) in seen:
                continue
            seen.add((sp.start, sp.end))
            rows.append(Candidate(f"{p}#c{sp.start}-{sp.end}", p, fam, sp.start, sp.end, sp.quote, "statement",
                                  rule_hit.get((p, i), ""), _kinds_in(sp.quote), hostile, s.via == "term"))
        for u in f.unresolved:
            if u.reason != "unread_value" or (u.span.start, u.span.end) in seen:
                continue
            seen.add((u.span.start, u.span.end))
            rows.append(Candidate(f"{p}#c{u.span.start}-{u.span.end}", p, fam, u.span.start, u.span.end, u.span.quote,
                                  "unread_value", "", _kinds_in(u.span.quote), hostile))
        rows.sort(key=lambda c: c.start)
        if len(rows) > MAX_CANDIDATES_PER_DOCUMENT:
            continue                 # too many to offer: none is offered, and the document stays read in part (never covered)
        out.setdefault(fam, []).extend(rows)
    return out


def _kinds_in(sentence: str) -> Tuple[str, ...]:
    out = set()
    for vm in T.value_matches(sentence):
        g = kind_group(typed(vm))
        if g is not None:
            out.add(g)
    return tuple(sorted(out))


def addresses_a_reader(sentence: str) -> bool:
    return bool(_ADDRESSES_A_READER.search(sentence))


# ------------------------------------------------------------------------------------------------ verification
@dataclass(frozen=True)
class ProposalOutcome:
    proposal: ProposedRelation
    state: str                    # proposed | refuted
    reasons: Tuple[str, ...]
    assertion: Optional[VerifiedAssertion] = None
    change: Optional[VerifiedChange] = None
    effective_date: str = ""      # a verified effective date the sentence states (ISO), or ""
    target_evidence: str = ""     # verified_model: the words of the sentence that name the slot (label | clause reference)


def _refuted(p: ProposedRelation, *why: str) -> ProposalOutcome:
    return ProposalOutcome(p, REFUTED, tuple(why))


def _whole_value(d: Document, p: ProposedRelation):
    """The value span of ``p`` read again over its sentence: it must be exactly one whole value."""
    if not (p.start <= p.value_start < p.value_end <= p.end):
        return None, None, "value_outside_span"
    vspan = Span(p.path, d.sha256, p.value_start, p.value_end, d.text[p.value_start:p.value_end])
    ms = T.value_matches(vspan.quote)
    value = typed(ms[0]) if len(ms) == 1 and (ms[0].start, ms[0].end) == (0, len(vspan.quote)) else None
    if value is None:
        return None, None, "value_does_not_parse"
    return value, vspan, ""


def admit(proposals: Iterable[ProposedRelation], docs: Dict[str, Document], L: Linked, *, limit: int = 1000,
          candidates: Optional[Mapping[str, Candidate]] = None) -> List[ProposalOutcome]:
    """Verify each proposal deterministically. Nothing a proposer says is trusted: spans and values are re-read from the text.
    With ``candidates`` (by id), a change proposal must answer one of them and span exactly its sentence."""
    out: List[ProposalOutcome] = []
    kinds_by_family: Dict[str, Dict[str, Tuple[str, ...]]] = {}
    for n, p in enumerate(proposals):
        if n >= limit:
            break
        if not isinstance(p, ProposedRelation) or not isinstance(p.proposer, Extractor):
            continue
        out.append(_admit_one(p, docs, L, candidates, kinds_by_family))
    return _no_disagreement(out)


def _admit_one(p: ProposedRelation, docs: Dict[str, Document], L: Linked, candidates: Optional[Mapping[str, Candidate]],
               kinds_by_family: Dict[str, Dict[str, Tuple[str, ...]]]) -> ProposalOutcome:
    if p.proposer.kind is not ExtractorKind.MODEL:
        return _refuted(p, "proposer_is_not_a_model_extractor")
    d = docs.get(p.path)
    if d is None or not (0 <= p.start < p.end <= len(d.text)):
        return _refuted(p, "span_out_of_document")
    span = Span(p.path, d.sha256, p.start, p.end, d.text[p.start:p.end])
    if span.quote != p.quote or not regrounds(docs, span) or len(span.quote) > T.MAX_SENTENCE_CHARS:
        return _refuted(p, "span_does_not_reground")
    if candidates is not None:
        c = candidates.get(p.candidate)
        if c is None or (c.path, c.start, c.end) != (p.path, p.start, p.end):
            return _refuted(p, "not_an_offered_sentence")
    key = T.slot_key_of(p.slot_label or "")
    if not key:
        return _refuted(p, "no_slot_label")
    value = vspan = None
    if p.value_start >= 0:
        value, vspan, why = _whole_value(d, p)
        if value is None:
            return _refuted(p, why)
    fam = L.family_of(p.path)
    holder = [pr for pr in L.facts[p.path].provisions if pr.span.start <= p.start and p.end <= pr.span.end] \
        if p.path in L.facts else []
    if len(holder) != 1:
        return _refuted(p, "not_inside_one_provision")
    clause = holder[0].clause
    if p.kind == "assertion":
        if value is None:
            return _refuted(p, "no_value")
        if L.facts[p.path].instrument.kind not in ASSERTING_KINDS or not _asserting(span.quote):
            return _refuted(p, "not_an_asserting_statement")
        a = Assertion(clause, key, p.slot_label, "proposed", value, vspan, span)
        why = check_assertion(docs, L, p.path, a)
        return ProposalOutcome(p, REFUTED if why else PROPOSED, tuple(why),
                               assertion=VerifiedAssertion(p.path, fam or "", a, REFUTED if why else PROPOSED, tuple(why), key))
    if p.kind != "change" or p.op not in PROPOSAL_OPS:
        return _refuted(p, "unsupported_kind_or_op")
    if p.op != "delete" and value is None:
        return _refuted(p, "no_value")
    if fam is not None and fam == p.path:
        return _refuted(p, "made_by_the_base")
    why: List[str] = []
    f = L.facts[p.path]
    if fam is None or not _established(L, p.path):
        why.append("membership_not_established")
    if f.instrument.kind in NOT_AMENDING:
        why.append("not_an_amending_instrument")
    if not f.instrument.is_executed:
        why.append("not_executed")
    if not _states_its_own_value(span.quote):
        why.append("not_an_asserting_statement")
    if p.op == "set" and value is not None and kind_group(value) is not None and fam is not None:
        kinds = kinds_by_family.setdefault(fam, slot_kinds(L, fam)).get(key, ())
        if kinds and kind_group(value) not in kinds:
            why.append("value_kind_differs_from_slot")
    if p.op == "relative":
        if p.direction not in ("up", "down"):
            why.append("relative_without_direction")
        else:
            said_up, said_down = bool(_UP.search(span.quote)), bool(_DOWN.search(span.quote))
            if (p.direction == "up") != said_up or said_up == said_down:
                why.append("direction_not_in_the_sentence")
        if value is not None and value.kind.value not in ("percent", "money", "duration", "count"):
            why.append("relative_value_kind")
    if p.op == "delete" and not _ENDING.search(span.quote):
        why.append("deletion_not_in_the_sentence")
    eff = ""
    if p.date_start >= 0:
        rel = (p.date_start - p.start, p.date_end - p.start)
        hits = [iso for s, e, iso in T.dates_in(span.quote) if (s, e) == rel]
        if len(hits) != 1:
            why.append("effective_date_does_not_parse")
        else:
            eff = hits[0]
            base_signed = L.facts[fam].instrument.executed if fam in L.facts else ""
            if base_signed and eff < base_signed:
                why.append("effective_before_the_base")
    # a relative change keeps its delta unsigned, as written; its direction is checked against the sentence above
    c = Change(clause, p.op, Target("slot", key, p.slot_label), span, "proposed", value, vspan)
    v = VerifiedChange(p.path, -1 - p.start, fam or "", c, "slot", target_key=key)
    why += [w for w in check_change(docs, L, v) if w not in why]
    evidence = "" if why else target_evidence(L, fam or "", key, span.quote)
    state = REFUTED if why else (VERIFIED_MODEL if evidence else PROPOSED)
    return ProposalOutcome(p, state, tuple(why), change=VerifiedChange(p.path, -1 - p.start, fam or "", c, "slot", key, state=state,
                                                                       reasons=tuple(why)), effective_date=eff if not why else "",
                           target_evidence=evidence)


def _singular_words(text: str) -> List[str]:
    out = []
    for w in T.norm(text).split():
        if len(w) > 4 and w.endswith("ies"):
            w = w[:-3] + "y"
        elif len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
            w = w[:-1]
        out.append(w)
    return out


def slots_named(L: Linked, fam: str, sentence: str) -> Set[str]:
    """The slots whose whole label or defined term the sentence writes (singular or plural, as consecutive words). Where one
    label lies inside a longer one at the same place ("Liability Cap" in "Data Protection Liability Cap"), only the longer one
    counts. Qualified keys (``<key> §<clause>``) are named only through their own key, which is ambiguous by construction."""
    words = _singular_words(sentence)
    hits: List[Tuple[int, int, str]] = []
    for key, info in L.slots.get(fam, {}).items():
        if "§" in key:
            continue
        toks = _singular_words(key)
        n = len(toks)
        for i in range(len(words) - n + 1):
            if n and words[i:i + n] == toks:
                hits.append((i, i + n, key))
    keep = {k for s, e, k in hits if not any(s2 <= s and e <= e2 and (e2 - s2) > (e - s) for s2, e2, _k in hits)}
    return keep


_CLAUSE_REF = re.compile(r"\b(?:Clause|Section|Paragraph|Article|§)\s*(?P<n>\d+(?:\.\d+)*)\b", re.I)


def target_evidence(L: Linked, fam: str, key: str, sentence: str) -> str:
    """The sentence's own words that name ``key`` deterministically, or "" (then the model's word is the only evidence)."""
    s = L.slots.get(fam, {}).get(key)
    if s is None or s.ambiguous or _QUALIFIED.search(sentence):
        return ""
    named = slots_named(L, fam, sentence)
    if named == {key}:
        return "label"
    refs = {m.group("n") for m in _CLAUSE_REF.finditer(sentence)}
    if len(refs) == 1 and not named:
        clause = next(iter(refs))
        holders = [c for p, c in s.holders if p == fam]
        if holders == [clause]:
            return "clause_reference"
    return ""


def _states_its_own_value(sentence: str) -> bool:
    """No history, quotation of another text, reference or example marker. A defined term in quotes is not a quotation."""
    m = re.search(r"[\"“](?P<t>[A-Za-z][^\"“”]{1,60}?)[\"”]\s+(?:means|shall\s+mean|is|refers\s+to)\b", sentence)
    return _asserting(sentence, m.group("t")) if m else _asserting(sentence)


def _no_disagreement(out: List[ProposalOutcome]) -> List[ProposalOutcome]:
    """Two proposals for one sentence that disagree (one value read as two slots, or one slot given two values) are both
    refuted: which reading holds cannot be told."""
    by_sentence: Dict[Tuple[str, int, int], List[int]] = {}
    for i, o in enumerate(out):
        if o.state in (PROPOSED, VERIFIED_MODEL) and o.change is not None:
            by_sentence.setdefault((o.proposal.path, o.proposal.start, o.proposal.end), []).append(i)
    for idxs in by_sentence.values():
        if len(idxs) < 2:
            continue
        slots: Dict[str, Set[Tuple[int, int, str]]] = {}
        values: Dict[Tuple[int, int], Set[str]] = {}
        for i in idxs:
            p, ch = out[i].proposal, out[i].change
            slots.setdefault(ch.target_key, set()).add((p.value_start, p.value_end, p.op))
            values.setdefault((p.value_start, p.value_end), set()).add(ch.target_key)
        bad = any(len(v) > 1 for v in slots.values()) or any(len(v) > 1 for k, v in values.items() if k[0] >= 0)
        if bad:
            for i in idxs:
                o = out[i]
                ch = o.change
                out[i] = ProposalOutcome(o.proposal, REFUTED, o.reasons + ("conflicting_proposals",),
                                         change=VerifiedChange(ch.path, ch.index, ch.family, ch.change, ch.target_kind, ch.target_key,
                                                               state=REFUTED, reasons=ch.reasons + ("conflicting_proposals",)))
    return out


# ------------------------------------------------------------------------------------------------ the gate
@dataclass
class SentenceOutcome:
    """What one candidate sentence does to its family after verification."""

    candidate: Candidate
    verdict: str        # mapped | no_slot | model_negative | low_confidence | invalid | unavailable | refuted | addresses_reader
    outcomes: List[ProposalOutcome] = field(default_factory=list)
    verified: List[ProposalOutcome] = field(default_factory=list)   # admitted proposals (verified_model or proposed)
    blocked: Tuple[str, ...] = ()                        # slots left incomplete by this sentence
    detail: str = ""


class OutcomeCache:
    """Sentence outcomes by a digest of everything they depend on: the verifier version, the content hash of every document of
    the candidate's family, the candidate, and the reading (with the proposer's model id and prompt version). A changed
    document, a changed slot set or a changed verifier gives a new key, so the relationship is verified again."""

    def __init__(self, limit: int = 100_000) -> None:
        self._d: Dict[str, "SentenceOutcome"] = {}
        self.limit = limit
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> Optional["SentenceOutcome"]:
        got = self._d.get(key)
        if got is None:
            self.misses += 1
        else:
            self.hits += 1
        return got

    def put(self, key: str, value: "SentenceOutcome") -> None:
        if len(self._d) >= self.limit:
            self._d.clear()
        self._d[key] = value


def outcome_key(c: Candidate, r: Reading, docs: Mapping[str, Document], L: Linked) -> str:
    fam_docs = sorted((p, docs[p].sha256) for p in L.members(c.family) if p in docs)
    reading = [r.verdict, r.confidence, r.detail,
               [(p.slot_label, p.op, p.value_start, p.value_end, p.direction, p.date_start, p.date_end, p.confidence,
                 p.proposer.kind.value, p.proposer.id, p.proposer.version) for p in r.proposals]]
    return hashlib.sha256(json.dumps({"verifier": VERIFIER_VERSION, "extractor": RULE_EXTRACTOR_VERSION, "linker": LINKER_VERSION,
                                      "family": fam_docs,
                                      "candidate": [c.id, c.path, c.start, c.end], "reading": reading},
                                     sort_keys=True).encode("utf-8")).hexdigest()


#: Prototype seam (doc-level feasibility): gates applied after classification, each
#: ``gate(outcomes, readings, docs, L) -> outcomes``; empty by default.
POST_CLASSIFY: List = []


def post_classify(outcomes, readings, docs, L):
    for g in POST_CLASSIFY:
        outcomes = g(outcomes, readings, docs, L)
    return list(outcomes)


def classify(candidates: Sequence[Candidate], readings: Sequence[Reading], docs: Dict[str, Document], L: Linked, *,
             cache: Optional[OutcomeCache] = None) -> List[SentenceOutcome]:
    """Verify every reading and decide what each candidate does (see the module's gate). A candidate with no reading is
    ``unavailable``: the caller keeps the rules' reading of its document."""
    by_id = {c.id: c for c in candidates}
    got: Dict[str, Reading] = {}
    for r in readings:
        if isinstance(r, Reading) and r.candidate in by_id and r.candidate not in got:
            got[r.candidate] = r
    kinds_cache: Dict[str, Dict[str, Tuple[str, ...]]] = {}
    out: List[SentenceOutcome] = []
    for c in candidates:
        r = got.get(c.id)
        if r is None or r.verdict == "unavailable":
            out.append(SentenceOutcome(c, "unavailable", detail=(r.detail if r else "no reading")))
            continue
        key = outcome_key(c, r, docs, L) if cache is not None else ""
        hit = cache.get(key) if cache is not None else None
        if hit is not None:
            out.append(hit)
            continue
        kinds = kinds_cache.setdefault(c.family, slot_kinds(L, c.family))
        o = _classify_one(c, r, docs, L, kinds)
        if cache is not None:
            cache.put(key, o)
        out.append(o)
    return out


def _classify_one(c: Candidate, r: Reading, docs: Dict[str, Document], L: Linked, kinds: Mapping[str, Tuple[str, ...]]
                  ) -> SentenceOutcome:
    could = could_change(c, kinds)
    if c.hostile or addresses_a_reader(c.quote):
        return SentenceOutcome(c, "addresses_reader", blocked=could, detail="the document addresses a reader or a model")
    if r.verdict == "no_slot":
        # a model's "none" is unverified output: it never establishes, on its own, that the sentence changes nothing
        return SentenceOutcome(c, "model_negative", blocked=could, detail="only the model says it sets no offered slot")
    if r.verdict != "mapped" or not r.proposals:
        return SentenceOutcome(c, "invalid", blocked=could, detail=r.detail)
    outcomes = admit([p for p in r.proposals if p.candidate == c.id and p.path == c.path], docs, L, candidates={c.id: c})
    if not outcomes or any(o.state == REFUTED for o in outcomes) or len(outcomes) != len(r.proposals):
        return SentenceOutcome(c, "refuted", outcomes, blocked=could,
                               detail="; ".join(sorted({w for o in outcomes for w in o.reasons}))[:300])
    mapped = {o.change.target_key for o in outcomes if o.change is not None}
    blocked = set()
    if c.rule_slot and c.rule_slot not in mapped:
        blocked.add(c.rule_slot)
    blocked |= slots_named(L, c.family, c.quote) - mapped           # several plausible targets: the others stay open
    verdict = "mapped"
    if r.confidence == "low" or any(o.proposal.confidence == "0.3" for o in outcomes):
        blocked |= set(could) - mapped                               # a low-confidence reading clears nothing
        verdict = "low_confidence"
    elif any(o.state != VERIFIED_MODEL for o in outcomes):
        # only the model's word names the target: that the sentence changes no other slot is a model negative too
        blocked |= set(could) - mapped
    return SentenceOutcome(c, verdict, outcomes, list(outcomes), tuple(sorted(blocked)))


def could_change(c: Candidate, kinds: Mapping[str, Tuple[str, ...]]) -> Tuple[str, ...]:
    """Every slot the sentence could change: the slot its subject names, every slot with no typed value, and every slot whose
    stated values share a kind with the sentence's values. A percentage in a sentence with words of direction (increase,
    reduce ...) could be a relative change of any slot."""
    mine = set(c.kinds)
    relative = "percent" in mine and bool(_UP.search(c.quote) or _DOWN.search(c.quote))
    out = {c.rule_slot} if c.rule_slot else set()
    for key, ks in kinds.items():
        if not ks or relative or not mine or mine & set(ks):
            out.add(key)
    return tuple(sorted(out))


__all__ = ["Candidate", "OutcomeCache", "ProposalOutcome", "ProposedRelation", "Reading", "RelationProposer", "SentenceOutcome",
           "SentenceProposer", "SlotOption", "addresses_a_reader", "admit", "candidates_of", "classify", "kind_group",
           "could_change", "slot_kinds", "slot_options", "slots_named", "target_evidence"]
