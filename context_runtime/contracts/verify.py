"""The deterministic verifier: an extracted or proposed item becomes *verified* only if every check below passes on the
document text itself. The same checks run on rule items and on model-proposed items (:mod:`.proposals`); only the state a
passing item gets differs (``verified_rule`` for the rule extractor; ``verified_model`` or ``proposed`` for a model, see
:mod:`.proposals`; decision D-A7).

Checks (all must pass; the first failures are kept as reasons):

* **re-grounding**: the evidence span, and every anchor and value span, is the verbatim text of the registered document version at
  those offsets, and the runtime-contracts ``EvidenceSpan`` built from it ``matches`` that text;
* **value**: the value's ``raw`` is exactly its span, and the span read again by the strict parsers gives an equal value of the same
  kind (``text`` values are never produced here);
* **containment**: value and anchor spans lie inside the evidence span;
* **membership**: the document belongs to exactly one established family (:mod:`.link`);
* **target**: a change names exactly one target in that family (the linker's resolution is re-checked: the slot exists and is not
  ambiguous, the changed change or instrument is a member), a stated old value equals a value the target states, and the amender
  was not signed before its target.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from runtime_contracts.graph import EvidenceSpan
from runtime_contracts.graph.typed_value import Comparison, TypedValue, compare

from . import text as T
from .extract import typed
from .link import Linked, slot_of_assertion
from .model import Assertion, Change, Document, Span

VERIFIED_RULE = "verified_rule"
#: A model proposal that passed every check, including deterministic evidence of its target (:mod:`.proposals`).
VERIFIED_MODEL = "verified_model"
#: A model proposal that passed every check except that only the model's word names its target: kept as a proposal.
PROPOSED = "proposed"
REFUTED = "refuted"
#: The version of the verification rules. Cached relationship outcomes are keyed by it, so a change of the rules re-verifies.
#: The verification rules' logic revision ("verifier-" + runtime-contracts ``resolved.digit_free`` of the revision, here 2): it
#: travels as free text on the wire, agentic-os approves exactly this spelling, and every confirmation's binding includes it.
#: Bump it only when the rules change (tests/test_contracts_versions.py pins a hash of the rules against it).
VERIFIER_VERSION = "verifier-qc"


@dataclass(frozen=True)
class VerifiedAssertion:
    path: str
    family: str
    assertion: Assertion
    state: str
    reasons: Tuple[str, ...] = ()
    slot: str = ""              # the slot key it states (the assertion's key, or its clause's own slot when the key is shared)

    @property
    def key(self) -> str:
        return self.slot or self.assertion.key

    @property
    def value(self) -> TypedValue:
        return self.assertion.value

    @property
    def span(self) -> Span:
        return self.assertion.span


@dataclass(frozen=True)
class VerifiedChange:
    path: str
    index: int
    family: str
    change: Change
    target_kind: str            # slot | change | instrument
    target_key: str = ""        # slot key
    target_path: str = ""       # changed change's or instrument's document
    target_index: int = -1      # changed change's index
    ref_key: str = ""           # setref: the referenced slot key
    state: str = VERIFIED_RULE
    reasons: Tuple[str, ...] = ()


def regrounds(docs: Dict[str, Document], span: Optional[Span]) -> bool:
    """``span`` is the verbatim text of its document version, and the contract's span check agrees."""
    if span is None:
        return False
    d = docs.get(span.path)
    if d is None or d.sha256 != span.sha256 or not 0 <= span.start < span.end <= len(d.text):
        return False
    here = d.text[span.start:span.end]
    return here == span.quote and EvidenceSpan.of_quote(span.locator, span.quote).matches(here)


def value_holds(docs: Dict[str, Document], value: Optional[TypedValue], vspan: Optional[Span],
                outer: Optional[Span] = None) -> bool:
    """The value is what its span says, read again by the strict parsers. With ``outer`` (the evidence span), the values are
    read again over the whole evidence span and the value span must be exactly one of them: a span cut out of a longer figure
    ("USD 16" of "USD 16,000", "5%" of "15%") is refused."""
    if value is None or vspan is None or not regrounds(docs, vspan) or value.raw != vspan.quote:
        return False
    if outer is not None:
        if not _inside(vspan, outer) or not regrounds(docs, outer):
            return False
        rel = (vspan.start - outer.start, vspan.end - outer.start)
        if value.kind.value == "date":
            return any((s, e) == rel and iso == value.date for s, e, iso in T.dates_in(outer.quote))
        hits = [m for m in T.value_matches(outer.quote) if (m.start, m.end) == rel]
        if len(hits) != 1:
            return False
        again = typed(hits[0])
        if again is None:
            return False
        if value.kind.value == "percent" and value.amount.startswith("-"):   # a relative change's signed delta
            return again.kind is value.kind and again.amount == value.amount[1:]
        return again.kind is value.kind and compare(again, value) is Comparison.EQUAL
    if value.kind.value == "percent" and value.amount.startswith("-"):     # a relative change's signed delta: the sign is in the verb
        again = [typed(vm) for vm in T.value_matches(vspan.quote + "%")] if not vspan.quote.endswith("%") else \
            [typed(vm) for vm in T.value_matches(vspan.quote)]
        return len(again) == 1 and again[0] is not None and again[0].amount == value.amount.lstrip("-")
    if value.kind.value == "percent" and not vspan.quote.rstrip().endswith(("%", "cent")):
        again = [typed(vm) for vm in T.value_matches(vspan.quote + "%")]
        return len(again) == 1 and again[0] is not None and compare(again[0], value) is Comparison.EQUAL
    if value.kind.value == "date":
        ds = T.dates_in(vspan.quote)
        return len(ds) == 1 and ds[0][2] == value.date
    matches = T.value_matches(vspan.quote)
    if len(matches) != 1 or (matches[0].start, matches[0].end) != (0, len(vspan.quote)):
        return False
    again = typed(matches[0])
    return again is not None and again.kind is value.kind and compare(again, value) is Comparison.EQUAL


def _inside(inner: Optional[Span], outer: Span) -> bool:
    return inner is not None and inner.path == outer.path and outer.start <= inner.start and inner.end <= outer.end


def check_assertion(docs: Dict[str, Document], L: Linked, path: str, a: Assertion) -> List[str]:
    why: List[str] = []
    if not regrounds(docs, a.span):
        why.append("span_does_not_reground")
    if not value_holds(docs, a.value, a.value_span, a.span):
        why.append("value_does_not_parse_from_its_span")
    if not _inside(a.value_span, a.span):
        why.append("value_outside_span")
    if L.family_of(path) is None:
        why.append("not_member")
    else:
        slot = L.slots.get(L.family_of(path), {}).get(slot_of_assertion(L, path, a.key, a.clause))
        if slot is None:
            why.append("no_slot")
        elif slot.ambiguous:
            why.append("ambiguous_slot")
    return why


def check_change(docs: Dict[str, Document], L: Linked, v: VerifiedChange) -> List[str]:
    c = v.change
    why: List[str] = []
    if not regrounds(docs, c.span):
        why.append("span_does_not_reground")
    if c.target.anchor is not None and (not regrounds(docs, c.target.anchor) or not _inside(c.target.anchor, c.span)):
        why.append("anchor_does_not_reground")
    if c.value is not None and not value_holds(docs, c.value, c.value_span, c.span):
        why.append("value_does_not_parse_from_its_span")
    if c.old is not None and not value_holds(docs, c.old, c.old_span, c.span):
        why.append("old_value_does_not_parse_from_its_span")
    if c.delta is not None and not value_holds(docs, c.delta, c.delta_span, c.span):
        why.append("delta_does_not_parse_from_its_span")
    for cond in c.conditions:
        if not regrounds(docs, cond) or not _inside(cond, c.span):
            why.append("condition_does_not_reground")
    if c.op in ("set", "relative") and c.value is None:
        why.append("no_value")
    fam = L.family_of(v.path)
    if fam is None or fam != v.family:
        why.append("not_member")
        return why
    named = L.memberships[v.path].named or fam
    for anchor in {named, fam} - {v.path}:            # never signed before the instrument it names or the family's base
        da, dt = L.facts[v.path].instrument.executed, L.facts[anchor].instrument.executed
        if da and dt and da < dt:
            why.append("predating")
    if v.target_kind == "slot":
        s = L.slots.get(fam, {}).get(v.target_key)
        if s is None or s.ambiguous:
            why.append("target_not_unique")
    elif v.target_kind in ("change", "instrument"):
        if L.family_of(v.target_path) != fam or v.target_path == v.path:
            why.append("target_not_in_family")
        da, dt = L.facts[v.path].instrument.executed, L.facts[v.target_path].instrument.executed
        if da and dt and da < dt:
            why.append("predating")
    if v.ref_key:
        s = L.slots.get(fam, {}).get(v.ref_key)
        if s is None or s.ambiguous:
            why.append("reference_not_unique")
    if c.old is not None and v.target_kind in ("slot", "change"):
        stated = _stated(L, fam, v)
        if not any(compare(c.old, x) is Comparison.EQUAL for x in stated):
            why.append("old_value_mismatch")
    return why


def _stated(L: Linked, fam: str, v: VerifiedChange) -> List[TypedValue]:
    if v.target_kind == "change":
        t = L.facts[v.target_path].changes[v.target_index]
        return [t.value] if t.value is not None else []
    out = [a.value for p in L.members(fam) for a in L.facts[p].assertions if slot_of_assertion(L, p, a.key, a.clause) == v.target_key]
    for r in L.resolved:
        ch = L.facts[r.path].changes[r.index]
        if r.target == f"slot:{v.target_key}" and ch.value is not None and (r.path, r.index) != (v.path, v.index):
            out.append(ch.value)
    return out


def verify_linked(docs: Dict[str, Document], L: Linked) -> Tuple[List[VerifiedAssertion], List[VerifiedChange]]:
    """Every assertion and resolved change of ``L``, each with its state (``verified_rule`` or ``refuted``)."""
    out_a: List[VerifiedAssertion] = []
    for path in sorted(L.facts):
        fam = L.family_of(path)
        if fam is None:
            continue
        for a in L.facts[path].assertions:
            why = check_assertion(docs, L, path, a)
            out_a.append(VerifiedAssertion(path, fam, a, REFUTED if why else VERIFIED_RULE, tuple(why),
                                           slot_of_assertion(L, path, a.key, a.clause)))
    out_c: List[VerifiedChange] = []
    for r in L.resolved:
        c = L.facts[r.path].changes[r.index]
        kind, rest = r.target.split(":", 1)
        v = VerifiedChange(r.path, r.index, L.family_of(r.path) or "", c, kind,
                           target_key=rest if kind == "slot" else "",
                           target_path=rest.rsplit("#", 1)[0] if kind == "change" else (rest if kind == "instrument" else ""),
                           target_index=int(rest.rsplit("#", 1)[1]) if kind == "change" else -1,
                           ref_key=r.ref[5:] if r.ref.startswith("slot:") else "")
        why = check_change(docs, L, v)
        out_c.append(VerifiedChange(v.path, v.index, v.family, c, v.target_kind, v.target_key, v.target_path, v.target_index,
                                    v.ref_key, REFUTED if why else VERIFIED_RULE, tuple(why)))
    # a change of a change holds only if the changed change itself holds (to a fixed point: chains are short)
    for _ in range(8):
        ok = {(v.path, v.index) for v in out_c if v.state == VERIFIED_RULE}
        bad = [i for i, v in enumerate(out_c) if v.state == VERIFIED_RULE and v.target_kind == "change"
               and (v.target_path, v.target_index) not in ok]
        if not bad:
            break
        for i in bad:
            v = out_c[i]
            out_c[i] = VerifiedChange(v.path, v.index, v.family, v.change, v.target_kind, v.target_key, v.target_path,
                                      v.target_index, v.ref_key, REFUTED, v.reasons + ("target_not_verified",))
    return out_a, out_c
