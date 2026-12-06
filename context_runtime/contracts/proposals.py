"""The seam for model-proposed relations (phase P5, decision D-A8). No model is called here.

A proposer (a model behind an egress-authorised endpoint, later) reads the documents and the linked rule facts and returns
:class:`ProposedRelation` records: a statement or a change it believes a span makes, in its own words (a slot label, an
operation, the character offsets of the span and of the value). Each proposal enters **unverified** and goes through the same
deterministic checks as a rule item (:mod:`.verify`), after being rebuilt from the document text, never from the proposer's
copy of it:

* the span and the value span re-ground verbatim in the registered document version (the proposer's ``quote`` must equal it);
* the value is read again from its span by the strict parsers;
* the value span is exactly one whole value of the evidence span (never a piece cut out of a longer figure);
* the document is a member of exactly one established family, and the slot label is exactly one non-ambiguous slot of it;
* an assertion comes from the base or a restatement, in a sentence that states the instrument's own value (no history,
  quotation, reference or example);
* a change is not made by the base itself, and is signed neither before the instrument it names nor before the family's base.

A proposal that passes becomes ``proposed``: it is written to the graph DISABLED with a ``model`` extractor, and it never sets a
value in force (invariant I18; whether a model-proposed and verified item may ever do so is decision D-A7). One that fails is
``refuted``, reported with its reasons and not written.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Protocol, Sequence, Tuple

from runtime_contracts.graph import Extractor, ExtractorKind

from . import text as T
from .extract import ASSERTING_KINDS, _asserting, typed
from .link import Linked
from .model import Assertion, Change, Document, Span, Target
from .verify import PROPOSED, REFUTED, VerifiedAssertion, VerifiedChange, check_assertion, check_change, regrounds

PROPOSAL_OPS = ("set", "relative", "delete")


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


class RelationProposer(Protocol):
    """Anything that proposes relations for a document set (a model client, a person's annotations, a test fake)."""

    def propose(self, documents: Sequence[Document], linked: Linked) -> Iterable[ProposedRelation]:
        ...


@dataclass(frozen=True)
class ProposalOutcome:
    proposal: ProposedRelation
    state: str                    # proposed | refuted
    reasons: Tuple[str, ...]
    assertion: Optional[VerifiedAssertion] = None
    change: Optional[VerifiedChange] = None


def _refuted(p: ProposedRelation, *why: str) -> ProposalOutcome:
    return ProposalOutcome(p, REFUTED, tuple(why))


def admit(proposals: Iterable[ProposedRelation], docs: Dict[str, Document], L: Linked, *, limit: int = 1000) -> List[ProposalOutcome]:
    """Verify each proposal deterministically. Nothing a proposer says is trusted: spans and values are re-read from the text."""
    out: List[ProposalOutcome] = []
    for n, p in enumerate(proposals):
        if n >= limit:
            break
        if not isinstance(p, ProposedRelation) or not isinstance(p.proposer, Extractor):
            continue
        if p.proposer.kind is not ExtractorKind.MODEL:
            out.append(_refuted(p, "proposer_is_not_a_model_extractor"))
            continue
        d = docs.get(p.path)
        if d is None or not (0 <= p.start < p.end <= len(d.text)):
            out.append(_refuted(p, "span_out_of_document"))
            continue
        span = Span(p.path, d.sha256, p.start, p.end, d.text[p.start:p.end])
        if span.quote != p.quote or not regrounds(docs, span) or len(span.quote) > T.MAX_SENTENCE_CHARS:
            out.append(_refuted(p, "span_does_not_reground"))
            continue
        key = T.slot_key_of(p.slot_label or "")
        if not key:
            out.append(_refuted(p, "no_slot_label"))
            continue
        value = vspan = None
        if p.value_start >= 0:
            if not (p.start <= p.value_start < p.value_end <= p.end):
                out.append(_refuted(p, "value_outside_span"))
                continue
            vspan = Span(p.path, d.sha256, p.value_start, p.value_end, d.text[p.value_start:p.value_end])
            ms = T.value_matches(vspan.quote)
            value = typed(ms[0]) if len(ms) == 1 and (ms[0].start, ms[0].end) == (0, len(vspan.quote)) else None
            if value is None:
                out.append(_refuted(p, "value_does_not_parse"))
                continue
        fam = L.family_of(p.path)
        holder = [pr for pr in L.facts[p.path].provisions if pr.span.start <= p.start and p.end <= pr.span.end] \
            if p.path in L.facts else []
        if len(holder) != 1:
            out.append(_refuted(p, "not_inside_one_provision"))
            continue
        clause = holder[0].clause
        if p.kind == "assertion":
            if value is None:
                out.append(_refuted(p, "no_value"))
                continue
            if L.facts[p.path].instrument.kind not in ASSERTING_KINDS or not _asserting(span.quote):
                out.append(_refuted(p, "not_an_asserting_statement"))
                continue
            a = Assertion(clause, key, p.slot_label, "proposed", value, vspan, span)
            why = check_assertion(docs, L, p.path, a)
            out.append(ProposalOutcome(p, REFUTED if why else PROPOSED, tuple(why),
                                       assertion=VerifiedAssertion(p.path, fam or "", a, REFUTED if why else PROPOSED, tuple(why), key)))
            continue
        if p.kind != "change" or p.op not in PROPOSAL_OPS:
            out.append(_refuted(p, "unsupported_kind_or_op"))
            continue
        if p.op != "delete" and value is None:
            out.append(_refuted(p, "no_value"))
            continue
        if fam is not None and fam == p.path:
            out.append(_refuted(p, "made_by_the_base"))
            continue
        c = Change(clause, p.op, Target("slot", key, p.slot_label), span, "proposed", value, vspan)
        v = VerifiedChange(p.path, -1 - p.start, fam or "", c, "slot", target_key=key)
        why = check_change(docs, L, v)
        state = REFUTED if why else PROPOSED
        out.append(ProposalOutcome(p, state, tuple(why), change=VerifiedChange(p.path, -1 - p.start, fam or "", c, "slot", key, state=state,
                                                                               reasons=tuple(why))))
    return out
