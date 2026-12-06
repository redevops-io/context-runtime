"""The resolver: which value of one slot is in force as of one date, from the slot's verified statements and changes only.

It works on one slot's :class:`Event` list (built once per reader scope by :mod:`.scope`), so a question costs the events of the
slots it touches, never the corpus. The semantics are those of the ER-01 amendment workload (rules R1-R10), expressed under the
runtime-contracts v0.3.19 chain rules (``docs/graph-contract-facts.md``) wherever the two differ:

* **R1 / time.** An event applies when its effective date is known and on or before ``as_of``. An instrument's effective date is
  the date its own words give (on signature, a date, N days after signature, N days after a notice that a family document states
  was given, the later of several, retroactive), else its signing date. A change whose effective date waits for a condition no
  family document states as met, or that has no date at all, is **conditional** from the earliest date it could take effect: the
  slot is ``conditional`` from then on, whatever comes later (it might take effect after a later change). A change effective
  after ``as_of`` is ``scheduled``: listed, never applied. An instrument that ceases to apply on a date (R8) stops applying on
  that date, and the value in force without it applies again.
* **R2 / R3 / order.** Events apply in effective-date order. Two events of one slot from different instruments that take effect
  on the same day are ordered only by a verified precedence clause of the family in force on ``as_of`` ("the later-signed
  instrument prevails", "the earlier ...", or a ranked clause naming both instruments); otherwise, unless they commute (two equal
  sets, two deletions), the slot is ``conflicted`` (R10). Signing dates never order same-day changes silently (the contract's
  rule: undated or same-day changes are never ordered without a clause).
* **R4.** A relative change applies to the value in force; with none (unset, deleted, a reference) the slot is ``unresolved``.
* **R5.** A restatement's statements are absolute sets at the restatement's effective date: a restatement that repeats an old
  value wins only if it takes effect after the change it repeats over.
* **R6.** A deletion makes the slot ``deleted`` (value ``none``); a later set reinstates it.
* **R7.** A patch (a change of an earlier change) replaces that change's value from the patch's effective date; a void patch, or
  the revocation of the changing instrument, removes it.
* **R9.** A setref takes the referenced slot's value as of ``as_of``.

Shapes the contract cannot check (a relative applied between a change and a later patch of it, a patch dated before what it
changes, a reference to a computed or deleted value) are ``unresolved``, never answered.

Nothing here reads text, links documents or builds contract objects: :mod:`.context` turns an :class:`Outcome` into a
runtime-contracts ``ResolvedFact``.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from runtime_contracts.graph.resolved import apply_relative, apply_setref
from runtime_contracts.graph.typed_value import TypedValue, ValueKind

#: Statuses an outcome can have (``incomplete`` is decided by coverage, before any event is read).
IN_FORCE, DELETED, CONFLICTED, CONDITIONAL, UNRESOLVED, NOT_STATED, INCOMPLETE = (
    "in_force", "deleted", "conflicted", "conditional", "unresolved", "not_stated", "incomplete")
ABSOLUTE = ("state", "set", "delete", "setref")
MAX_PATCH_DEPTH = 8
MAX_REF_DEPTH = 4


@dataclass(frozen=True)
class Event:
    """One verified statement or change of one slot.

    ``op``: ``state`` (an original statement of the base), ``set`` (a change, or a restatement's statement), ``delete``,
    ``relative`` (``value`` is the signed delta), ``setref`` (``ref_slot`` is the slot whose value it takes; ``value`` an
    optional percent multiplier), ``patch`` (changes the event ``target``; ``value`` None voids it) and ``revoke`` (voids every
    event of the instrument ``target``). ``effective`` None means the date it takes effect is not known (a condition no document
    states as met, or no date at all); ``earliest`` is then the earliest date it could ("" when even that is unknown)."""

    ref: str
    op: str
    instrument: str
    kind: str = "change"                  # evidence kind: clause | definition | restatement | change
    value: Optional[TypedValue] = None
    effective: Optional[str] = None
    earliest: str = ""
    expires: Optional[str] = None
    signed: str = ""
    index: int = 0                        # order within its instrument
    target: str = ""
    ref_slot: str = ""
    condition: str = "n/a"                # met | unknown | n/a: whether its effective date waited for a condition


@dataclass(frozen=True)
class Rule:
    """A verified order-of-precedence clause of the family. ``later_prevails`` / ``earlier_prevails`` order same-day instruments
    by signing date; ``ranked`` puts ``higher`` above ``lower``."""

    ref: str
    kind: str
    instrument: str
    effective: Optional[str]
    signed: str = ""
    higher: str = ""
    lower: str = ""


@dataclass(frozen=True)
class Doubt:
    """Something that may change the slot and cannot be read: an unresolved change naming it, a change of an instrument whose
    family cannot be told, a model proposal. ``live`` from ``effective`` (or, when that is unknown, from ``earliest``)."""

    ref: str
    instrument: str
    reason: str                           # ambiguous_target | membership_not_established | proposed_only | unparsed
    effective: Optional[str] = None
    earliest: str = ""
    value: Optional[TypedValue] = None

    def live(self, as_of: str) -> bool:
        if self.effective is not None:
            return self.effective <= as_of
        return not self.earliest or self.earliest <= as_of


@dataclass(frozen=True)
class Step:
    event: Event
    op: str
    precedence: str = ""                  # the rule ref that ordered it against a same-day event
    condition: str = "n/a"


@dataclass(frozen=True)
class Alt:
    refs: Tuple[str, ...]
    basis: str
    value: Optional[TypedValue] = None
    applies_from: str = ""


@dataclass
class Outcome:
    status: str
    value: Optional[TypedValue] = None
    chain: List[Step] = field(default_factory=list)
    controlling: List[Event] = field(default_factory=list)
    superseded: List[Event] = field(default_factory=list)       # replaced by ``controlling[-1]`` (the last chain step)
    scheduled: List[Event] = field(default_factory=list)        # effective after as_of: listed, never applied
    candidates: List[Event] = field(default_factory=list)       # the sides of a withheld fact
    context: List[Event] = field(default_factory=list)          # other statements of a withheld fact
    doubts: List[Doubt] = field(default_factory=list)
    alternatives: List[Alt] = field(default_factory=list)
    basis: List[Tuple[str, str]] = field(default_factory=list)  # (basis kind, ref)
    uncertainty: List[str] = field(default_factory=list)
    rules: List[Rule] = field(default_factory=list)             # precedence clauses the outcome relies on
    reference: Optional[Tuple[str, "Outcome"]] = None           # setref: the referenced slot and its outcome
    reason: str = ""                                            # a short machine reason for a withheld outcome

    @property
    def presents_value(self) -> bool:
        return self.status in (IN_FORCE, DELETED)


# ------------------------------------------------------------------------------------------------ helpers
def _key(v: Optional[TypedValue]) -> Optional[str]:
    return None if v is None else json.dumps(v.value_key(), sort_keys=True)


def _phase(e: Event, as_of: str) -> str:
    if e.effective is None:
        return "pending" if (not e.earliest or e.earliest <= as_of) else "future"
    if e.effective > as_of:
        return "scheduled"
    if e.expires is not None and e.expires <= as_of:
        return "expired"
    return "live"


def _commute(a: Event, b: Event, va: Optional[TypedValue], vb: Optional[TypedValue]) -> bool:
    """Two events whose order cannot change the result: two absolute sets of one value, or two deletions."""
    sa = "set" if a.op in ("state", "set") else a.op
    sb = "set" if b.op in ("state", "set") else b.op
    return sa == sb and sa in ("set", "delete") and _key(va) == _key(vb)


def _rule_in_force(rules: Sequence[Rule], as_of: str) -> Optional[Rule]:
    live = [r for r in rules if r.kind in ("later_prevails", "earlier_prevails") and r.effective is not None and r.effective <= as_of]
    if not live:
        return None
    live.sort(key=lambda r: (r.effective or "", r.signed, r.ref))
    top = live[-1]
    rivals = [r for r in live if (r.effective, r.signed) == (top.effective, top.signed) and r.kind != top.kind]
    return None if rivals else top


def _order_group(group: List[Event], rules: Sequence[Rule], as_of: str,
                 values: Dict[str, Optional[TypedValue]]) -> Tuple[Optional[List[Event]], Optional[Rule]]:
    """The order of same-day events of one slot, and the clause that decides it; (None, None) when nothing decides it and the
    order changes the result."""
    insts = sorted({e.instrument for e in group})
    within = sorted(group, key=lambda e: (e.instrument, e.index))
    if len(insts) == 1:
        # one instrument: two different statements of the slot in one instrument are a conflict, not an order
        for i, a in enumerate(within):
            for b in within[i + 1:]:
                if a.op in ("state", "set") and b.op in ("state", "set") and _key(values[a.ref]) != _key(values[b.ref]):
                    return None, None
        if len(within) > 1 and not all(_commute(a, b, values[a.ref], values[b.ref])
                                       for i, a in enumerate(within) for b in within[i + 1:]):
            return None, None
        return within, None
    if all(_commute(a, b, values[a.ref], values[b.ref]) for i, a in enumerate(within) for b in within[i + 1:]):
        return sorted(within, key=lambda e: (e.signed, e.instrument, e.index)), None
    # two instruments: a ranked clause of the family that names both ("in the event of conflict between this instrument and X,
    # X prevails") puts the higher one last
    if len(insts) == 2:
        a, b = insts
        hits = [r for r in rules if r.kind == "ranked" and r.effective is not None and r.effective <= as_of
                and {r.higher, r.lower} == {a, b}]
        if hits and len({r.higher for r in hits}) == 1:
            r = sorted(hits, key=lambda x: x.ref)[0]
            pos = {r.lower: 0, r.higher: 1}
            return sorted(group, key=lambda e: (pos[e.instrument], e.index)), r
    rule = _rule_in_force(rules, as_of)
    if rule is None:
        return None, None
    signed = {i: next(e.signed for e in group if e.instrument == i) for i in insts}
    if any(not s for s in signed.values()) or len(set(signed.values())) != len(insts):
        return None, None                     # same or unknown signing dates: the clause cannot order them
    order = sorted(insts, key=lambda i: signed[i], reverse=(rule.kind == "earlier_prevails"))
    pos = {i: k for k, i in enumerate(order)}
    return sorted(group, key=lambda e: (pos[e.instrument], e.index)), rule


# ------------------------------------------------------------------------------------------------ resolve
def resolve_events(events: Sequence[Event], rules: Sequence[Rule], as_of: str, *,
                   doubts: Sequence[Doubt] = (),
                   resolve_ref: Optional[Callable[[str, int], "Outcome"]] = None, depth: int = 0) -> Outcome:
    """The outcome of one slot as of ``as_of``. ``resolve_ref(slot_key, depth)`` resolves a referenced slot (setref)."""
    phases = {e.ref: _phase(e, as_of) for e in events}
    scheduled = [e for e in events if phases[e.ref] in ("scheduled", "future")]
    pending = [e for e in events if phases[e.ref] == "pending"]
    live = [e for e in events if phases[e.ref] == "live"]

    live_doubts = [d for d in doubts if d.live(as_of)]
    if live_doubts:
        return _withheld(UNRESOLVED, events, phases, doubts=live_doubts, reason=live_doubts[0].reason,
                         uncertainty=sorted({_doubt_uncertainty(d) for d in live_doubts}),
                         basis=[(_doubt_basis(live_doubts), "")])

    # revocations and patches (R7)
    voided: Dict[str, Event] = {}
    for r in sorted((e for e in live if e.op == "revoke"), key=lambda e: (e.effective or "", e.signed, e.ref)):
        for e in live:
            if e.instrument == r.target and e.op != "revoke":
                voided[e.ref] = r
    patches: Dict[str, Event] = {}
    for p in sorted((e for e in live if e.op == "patch" and e.ref not in voided), key=lambda e: (e.effective or "", e.signed, e.index)):
        patches[p.target] = p                   # the newest patch of a target wins
    unsupported = ""
    values: Dict[str, Optional[TypedValue]] = {}
    patch_chain: Dict[str, List[Event]] = {}

    def patched(e: Event, d: int = 0) -> Tuple[bool, Optional[TypedValue], List[Event]]:
        p = patches.get(e.ref)
        if p is None or d > MAX_PATCH_DEPTH:
            return True, e.value, []
        if p.value is None:
            return False, None, [p]
        ok, v, rest = patched(p, d + 1)
        if not ok:
            return False, None, [p, *rest]
        return True, v, [p, *rest]

    appliers = [e for e in live if e.op not in ("patch", "revoke") and e.ref not in voided]
    for e in list(appliers):
        ok, v, chain = patched(e)
        if chain and e.op != "set":
            unsupported = unsupported or "patch_of_non_set"
        if not ok:
            voided[e.ref] = chain[-1]
            appliers.remove(e)
            continue
        values[e.ref] = v
        patch_chain[e.ref] = chain

    # fold in effective-date order (R2); same-day events need a deciding clause (R3/R10)
    by_date: Dict[str, List[Event]] = {}
    for e in appliers:
        by_date.setdefault(e.effective or "", []).append(e)
    state: Tuple = ("unset",)
    applied: List[Tuple[Event, str]] = []         # (event, precedence rule ref)
    used_rules: Dict[str, Rule] = {}
    last_abs = -1
    conflict: List[Alt] = []
    conflict_events: List[Event] = []
    for d in sorted(by_date):
        group = by_date[d]
        order, rule = _order_group(group, rules, as_of, values)
        if order is None:
            # nothing decides the order and it changes the result (R10)
            before = state
            conflict, conflict_events = [], list(group)
            for e in sorted(group, key=lambda x: (x.instrument, x.index)):
                st = _apply(before, e, values.get(e.ref), resolve_ref, depth)
                conflict.append(Alt((e.ref,), "same_day_conflict", st[1] if st[0] == "value" else
                                    (TypedValue.none(raw="deleted") if st[0] == "deleted" else None), d))
            state = ("conflict",)
            continue
        for e in order:
            prec = rule.ref if rule is not None else ""
            if rule is not None:
                used_rules[rule.ref] = rule
            if state[0] == "conflict":
                if e.op == "relative":
                    applied.append((e, prec))
                    continue
                conflict, conflict_events = [], []
            state = _apply(state, e, values.get(e.ref), resolve_ref, depth)
            applied.append((e, prec))
            if e.op in ABSOLUTE:
                last_abs = len(applied) - 1

    # the result before any overlay
    if state[0] == "conflict":
        out = _withheld(CONFLICTED, events, phases, candidates=conflict_events, reason="same_day_conflict",
                        uncertainty=["conflicting_changes"], basis=[("same_day_conflict", "")])
        out.alternatives = conflict
        out.rules = list(used_rules.values())
        return out
    if pending:
        return _conditional(events, phases, pending, state, applied, last_abs, values)
    if unsupported:
        return _withheld(UNRESOLVED, events, phases, reason=unsupported, uncertainty=["unparsed_value"],
                         basis=[("ambiguous_target", "")])
    if state[0] == "unknown":
        return _withheld(UNRESOLVED, events, phases, reason=state[1], uncertainty=["unparsed_value"],
                         basis=[("ambiguous_target", "")])
    if state[0] == "unset":
        return Outcome(NOT_STATED, scheduled=scheduled, context=[e for e in events if e not in scheduled],
                       reason="no_statement_in_force")

    # a value or a deletion: the chain from the last absolute event, through its patches, to the relatives after it
    abs_e, abs_prec = applied[last_abs]
    steps: List[Step] = [Step(abs_e, "set" if abs_e.op == "state" else abs_e.op, abs_prec, abs_e.condition)]
    for p in patch_chain.get(abs_e.ref, []):          # the patch of the event first, then the patch of that patch, ...
        steps.append(Step(p, "patch", "", p.condition))
    for e, prec in applied[last_abs + 1:]:
        if e.op == "relative":
            steps.append(Step(e, "relative", prec, e.condition))
    # the contract's chain: dates never decrease, and same-day steps are ordered by a clause named on one of them
    dates = [s.event.effective or "" for s in steps]
    if dates != sorted(dates):
        return _withheld(UNRESOLVED, events, phases, reason="chain_out_of_date_order", uncertainty=["unparsed_value"],
                         basis=[("ambiguous_target", "")])
    for i, a in enumerate(steps):
        for b in steps[i + 1:]:
            if (a.event.effective or "") == (b.event.effective or "") and not (a.precedence or b.precedence) \
                    and not _commute(a.event, b.event, values.get(a.event.ref), values.get(b.event.ref)):
                return _withheld(UNRESOLVED, events, phases, reason="same_day_patch", uncertainty=["unparsed_value"],
                                 basis=[("ambiguous_target", "")])
    trivial = len(steps) == 1 and abs_e.op == "state"
    chain = [] if trivial else steps
    last = steps[-1].event
    if trivial:
        controlling = [e for e, _ in applied if e.op == "state" and (e.effective or "") == (abs_e.effective or "")
                       and _key(values.get(e.ref)) == _key(values.get(abs_e.ref))]
    else:
        controlling = [last]
    ctrl_refs = {c.ref for c in controlling}
    superseded = [e for e in events if e.ref not in ctrl_refs and phases[e.ref] in ("live", "expired")]
    out = Outcome(IN_FORCE if state[0] in ("value", "ref") else DELETED, chain=chain, controlling=controlling,
                  superseded=superseded, scheduled=scheduled, rules=[used_rules[s.precedence] for s in steps if s.precedence])
    if state[0] == "deleted":
        if last.op != "delete":
            return _withheld(UNRESOLVED, events, phases, reason="deleted_then_relative", uncertainty=["unparsed_value"],
                             basis=[("ambiguous_target", "")])
        out.value = TypedValue.none(raw="deleted")
        out.basis = [("deletion", "")]
    elif state[0] == "ref":
        if last.op != "setref":
            return _withheld(UNRESOLVED, events, phases, reason="relative_after_reference", uncertainty=["unparsed_value"],
                             basis=[("ambiguous_target", "")])
        ref_key, sub = state[1], state[2]
        if sub.status == INCOMPLETE:
            return Outcome(INCOMPLETE, reason="reference_incomplete", context=list(events))
        if sub.status != IN_FORCE or sub.chain and sub.chain[-1].op in ("relative", "setref") or \
                len({_key(c.value) for c in sub.controlling}) != 1 or sub.controlling[0].value is None:
            return _withheld(UNRESOLVED, events, phases, reason="reference_not_in_force", uncertainty=["unparsed_value"],
                             basis=[("ambiguous_target", "")])
        v = apply_setref(sub.value, last.value)
        if v is None:
            return _withheld(UNRESOLVED, events, phases, reason="reference_not_computable", uncertainty=["unparsed_value"],
                             basis=[("ambiguous_target", "")])
        out.value = v
        out.reference = (ref_key, sub)
        out.basis = [("later_effective", ""), ("setref", "")]
    else:
        out.value = state[1]
        if out.value is None or _negative(out.value):
            return _withheld(UNRESOLVED, events, phases, reason="no_value", uncertainty=["unparsed_value"],
                             basis=[("ambiguous_target", "")])
        if trivial:
            out.basis = [("sole_statement", "")]
        else:
            out.basis = [("later_effective", "")]
            if last.op == "relative":
                out.basis.append(("relative_change", ""))
            if any(s.op == "patch" for s in steps):
                out.basis.append(("patch", ""))
    for r in {s.precedence for s in steps if s.precedence}:
        out.basis.append(("precedence_clause", r))
    return out


def _negative(v: TypedValue) -> bool:
    if v.kind is ValueKind.MONEY:
        return v.amount_minor < 0
    if v.kind in (ValueKind.DURATION, ValueKind.PERCENT):
        return v.amount.startswith("-")
    if v.kind is ValueKind.COUNT:
        return v.n < 0
    return False


def _apply(state: Tuple, e: Event, value: Optional[TypedValue], resolve_ref, depth: int) -> Tuple:
    if e.op in ("state", "set"):
        return ("value", value) if value is not None else ("unknown", "set_without_value")
    if e.op == "delete":
        return ("deleted",)
    if e.op == "relative":
        if state[0] != "value" or value is None:
            return ("unknown", "relative_without_value_in_force")
        v = apply_relative(state[1], value)
        return ("value", v) if v is not None else ("unknown", "relative_not_computable")
    if e.op == "setref":
        if resolve_ref is None or depth >= MAX_REF_DEPTH:
            return ("unknown", "reference_too_deep")
        return ("ref", e.ref_slot, resolve_ref(e.ref_slot, depth + 1))
    return ("unknown", f"op_{e.op}")


def _doubt_uncertainty(d: Doubt) -> str:
    return {"proposed_only": "proposed_only"}.get(d.reason, "ambiguous_target")


def _doubt_basis(ds: Sequence[Doubt]) -> str:
    reasons = {d.reason for d in ds}
    if reasons == {"proposed_only"}:
        return "proposed_only"
    if "membership_not_established" in reasons and len(reasons) == 1:
        return "membership_not_established"
    return "ambiguous_target"


def _withheld(status: str, events: Sequence[Event], phases: Dict[str, str], *, candidates: Sequence[Event] = (),
              doubts: Sequence[Doubt] = (), reason: str = "", uncertainty: Sequence[str] = (),
              basis: Sequence[Tuple[str, str]] = ()) -> Outcome:
    cand = list(candidates)
    crefs = {c.ref for c in cand}
    scheduled = [e for e in events if phases[e.ref] in ("scheduled", "future") and e.ref not in crefs]
    context = [e for e in events if e.ref not in crefs and e not in scheduled]
    return Outcome(status, candidates=cand, context=context, scheduled=scheduled, doubts=list(doubts), reason=reason,
                   uncertainty=list(uncertainty), basis=list(basis))


def _conditional(events: Sequence[Event], phases: Dict[str, str], pending: Sequence[Event], state: Tuple,
                 applied: List[Tuple[Event, str]], last_abs: int, values: Dict[str, Optional[TypedValue]]) -> Outcome:
    """A change whose effective date is not known may already apply: both values are shown, none as current (R1)."""
    now_refs: Tuple[str, ...] = ()
    now_value: Optional[TypedValue] = None
    if state[0] == "value":
        now_value = state[1]
        now_refs = tuple(e.ref for e, _ in applied[max(last_abs, 0):]) if last_abs >= 0 else ()
    elif state[0] == "deleted":
        now_value = TypedValue.none(raw="deleted")
        now_refs = (applied[last_abs][0].ref,) if last_abs >= 0 else ()
    alts: List[Alt] = []
    for p in pending:
        if p.op in ("state", "set", "patch") and p.value is not None:
            v = p.value
        elif p.op == "delete":
            v = TypedValue.none(raw="deleted")
        elif p.op == "relative" and now_value is not None and now_value.kind is not ValueKind.NONE and p.value is not None:
            v = apply_relative(now_value, p.value)
        else:
            v = None
        alts.append(Alt((p.ref,), "condition_met", v, ""))
    alts.insert(0, Alt(now_refs or tuple(p.ref for p in pending), "condition_unmet", now_value, ""))
    crefs = {p.ref for p in pending} | set(now_refs)
    cands = [e for e in events if e.ref in crefs]
    out = _withheld(CONDITIONAL, events, phases, candidates=cands, reason="condition_state_unknown",
                    uncertainty=["condition_state_unknown"], basis=[("condition_unknown", "")])
    out.alternatives = alts
    out.chain = [Step(p, "set" if p.op == "state" else p.op, "", "unknown") for p in pending if p.op != "revoke"]
    if not out.chain:
        out.chain = [Step(pending[0], "revoke", "", "unknown")]
    return out
