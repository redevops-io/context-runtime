"""A seeded generator of structured contract families for the resolver tests, with three views of each family:

* :func:`solver_view`: the family as the ER-01 reference solver reads it (``er01_reference_solver``: instruments with
  machine-readable operations, the register);
* :func:`events_of`: the same family as the resolver's per-slot events and precedence rules (``context_runtime.contracts.resolve``);
* :func:`render`: the same family as documents in the surface forms the rules-first extractor reads.

Features (ER-01 DEV-style, no benchmark data): multistage chains (1-6 instruments), sets, deletions and reinstatements, relative
changes, set-by-reference (with a multiplier in the structured views), patches of an earlier instrument's paragraph and patches
of patches, void patches, restatements (sometimes repeating an old value), effective dates on signature / on a date / N days
later / retroactive / in the future, conditional effective dates waiting for a notice that is present or missing, sunsets,
same-day changes ordered by an order-of-precedence letter (later or earlier prevails, sometimes amended) or left unordered (a
conflict), and query dates around every effective date. All data is synthetic.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Dict, List, Optional, Tuple

from runtime_contracts.graph.typed_value import TypedValue, parse_duration, parse_money

MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
COMPANIES = ["Alder Systems Ltd", "Brook Logistics Inc", "Corve Analytics LLC", "Dunmore Retail plc", "Elm Street Foods Ltd",
             "Fallow Data Corp", "Gilt Harbour Ltd", "Heron Works LLP", "Ivel Freight Ltd", "Juniper Health Inc"]
#: obligation id -> (name, value kind, clause number, base sentence with {v})
OBLIGATIONS = {
    "fee": ("Monthly Fee", "money", "3.1", "Customer shall pay Supplier a Monthly Fee of {v} each month."),
    "late": ("Late Fee", "money", "3.3", "Customer shall pay a Late Fee of {v} for each overdue invoice."),
    "cap": ("Liability Cap", "money", "4.1", "Each party's cumulative exposure is capped at {v}."),
    "pay": ("Payment Period", "days", "3.2", "Customer shall pay each undisputed invoice within {v} of receipt."),
    "warranty": ("Warranty Period", "months", "5.1", "Supplier warrants the Services for {v} after delivery."),
    "notice": ("Termination Notice", "days", "6.1", "Either party may terminate for convenience on {v} written notice."),
    "cure": ("Cure Period", "days", "1.1", ""),
}
REF_DATE = date(2026, 6, 30)


def fmt_date(d: str, style: int) -> str:
    x = date.fromisoformat(d)
    return [x.isoformat(), f"{MONTHS[x.month - 1]} {x.day}, {x.year}", f"{x.day} {MONTHS[x.month - 1]} {x.year}"][style % 3]


def iso(d: date) -> str:
    return d.isoformat()


def value(kind: str, rng: random.Random, avoid: Tuple[str, ...] = ()) -> str:
    for _ in range(50):
        if kind == "money":
            v = f"USD {rng.randrange(20, 400) * 400}"
        elif kind == "days":
            v = f"{rng.choice([10, 15, 20, 30, 45, 60, 75, 90, 120])} days"
        else:
            v = f"{rng.choice([3, 6, 12, 18, 24, 36, 48])} months"
        if v not in avoid:
            return v
    return v


def typed(s: Optional[str]) -> Optional[TypedValue]:
    if s is None:
        return None
    return parse_money(s) if s.startswith("USD") else parse_duration(s)


@dataclass
class Op:
    i: int
    op: str                       # set | delete | relative | setref | patch | precedence_rule
    obligation_id: str = ""
    value: Optional[str] = None
    pct: int = 0
    dir: str = "up"
    ref: str = ""
    mult: int = 0
    target_doc: str = ""
    target_op: int = -1
    rule: str = ""
    unresolved_with: Tuple[str, ...] = ()
    stale: bool = False           # a restatement statement that repeats an old value
    unread: bool = False          # a restatement statement written in a form the extractor does not read (text view only)


@dataclass
class Inst:
    doc_id: str
    kind: str                     # base | amendment | restatement | notice | precedence_letter
    title: str
    executed: str
    effective: str
    ops: List[Op] = field(default_factory=list)
    eff_needs: List[str] = field(default_factory=list)
    min_eff: str = ""
    eff_rule: Tuple = ()          # ("date"|"signature"|"plus"|"retro"|"after_notice"|"later_of", params...)
    expires: Optional[str] = None
    present: bool = True
    notice_for: str = ""          # notice: the instrument whose condition it states as met
    k: int = 0


@dataclass
class Family:
    seed: int
    parties: Tuple[str, str]
    style: int
    obligations: List[str]
    insts: List[Inst]
    queries: List[Tuple[str, str]]
    tags: set = field(default_factory=set)

    @property
    def base(self) -> Inst:
        return self.insts[0]

    def inst(self, doc_id: str) -> Inst:
        return next(i for i in self.insts if i.doc_id == doc_id)


# ------------------------------------------------------------------------------------------------ generation
def make_family(seed: int, *, text_safe: bool = False, max_depth: int = 6) -> Family:
    """One family. ``text_safe`` keeps to the forms the text renderer can write (no multipliers)."""
    rng = random.Random(seed)
    a, b = rng.sample(COMPANIES, 2)
    style = rng.randrange(3)
    base_day = date(2021 + rng.randrange(3), rng.randrange(1, 13), rng.randrange(1, 28))
    obls = ["cure"] + rng.sample(["fee", "late", "cap", "pay", "warranty", "notice"], rng.randrange(3, 6))
    cur: Dict[str, str] = {}
    base = Inst("B0", "base", "Master Services Agreement", iso(base_day), iso(base_day), k=0)
    for o in obls:
        cur[o] = value(OBLIGATIONS[o][1], rng)
        base.ops.append(Op(len(base.ops), "set", o, cur[o]))
    insts = [base]
    fam = Family(seed, (a, b), style, obls, insts, [])
    letter_rule = None
    if rng.random() < 0.25:
        letter_rule = rng.choice(["later_wins", "earlier_wins"])
        lt = Inst("P0", "precedence_letter", "Order of Precedence Letter", iso(base_day + timedelta(days=3)),
                  iso(base_day + timedelta(days=3)), [Op(0, "precedence_rule", rule=letter_rule)], k=0)
        insts.append(lt)
        fam.tags.add("precedence_letter")
    depth = rng.randint(1, max_depth)
    last_exec = base_day
    prev_eff = base_day
    sets: List[Tuple[str, int, str, str]] = []           # (doc, op index, obligation, value) of amendment sets (patchable)
    k = 0
    deleted: set = set()
    for step in range(depth):
        k += 1
        execd = last_exec + timedelta(days=rng.randint(50, 150))
        last_exec = execd
        eff = execd
        rule = ("signature",)
        r = rng.random()
        if r < 0.2:
            eff, rule = execd + timedelta(days=rng.choice([20, 45])), ("date",)
        elif r < 0.3:
            n = rng.choice([30, 45])
            eff, rule = execd + timedelta(days=n), ("plus", n)
        elif r < 0.38 and step > 0:
            eff = max(base_day + timedelta(days=5), min(prev_eff - timedelta(days=3), execd - timedelta(days=rng.randint(20, 40))))
            rule = ("retro",)
            fam.tags.add("retroactive")
        elif r < 0.45:
            eff, rule = date(2027, 1, 1) + timedelta(days=rng.randint(0, 300)), ("date",)
            fam.tags.add("future")
        kind = "amendment"
        if rng.random() < 0.1 and step > 0:
            kind = "restatement"
            eff, rule = execd, ("signature",)
        inst = Inst(f"A{k}", kind, "Amended and Restated Master Services Agreement" if kind == "restatement" else f"Amendment No. {k}",
                    iso(execd), iso(eff), eff_rule=rule, k=k)
        same_eff = (letter_rule is not None or rng.random() < 0.15) and step > 0 and rng.random() < 0.35 and \
            insts[-1].kind == "amendment" and any(o.op == "set" for o in insts[-1].ops) and not insts[-1].eff_needs
        cond = None
        if kind == "amendment" and not same_eff and rng.random() < 0.18:
            cond = rng.choice(["after_notice", "later_of"])
        if same_eff:
            prev = insts[-1]
            inst.kind, inst.title = "amendment", f"Amendment No. {k}"
            inst.effective, inst.eff_rule = prev.effective, ("date",)
            o_prev = next(o for o in prev.ops if o.op == "set")
            v = value(OBLIGATIONS[o_prev.obligation_id][1], rng, (o_prev.value or "",))
            inst.ops.append(Op(0, "set", o_prev.obligation_id, v,
                               unresolved_with=() if letter_rule else (prev.doc_id,)))
            fam.tags.add("same_day_ordered" if letter_rule else "same_day_conflict")
            insts.append(inst)
            prev_eff = date.fromisoformat(inst.effective)
            continue
        if cond is not None:
            n_date = execd + timedelta(days=rng.randint(10, 120))
            nid = f"N{k}"
            present = rng.random() < 0.6
            notice = Inst(nid, "notice", f"Consent Notice (A{k})", iso(n_date), iso(n_date), present=present, notice_for=inst.doc_id, k=k)
            if cond == "after_notice":
                nd = rng.choice([14, 30, 45])
                eff = n_date + timedelta(days=nd)
                inst.min_eff, inst.eff_rule = iso(execd), ("after_notice", nd, nid)
            else:
                d_part = execd + timedelta(days=rng.choice([0, 20, 45]))
                eff = max(d_part, n_date)
                inst.min_eff, inst.eff_rule = iso(d_part), ("later_of", iso(d_part), nid)
            inst.effective, inst.eff_needs = iso(eff), [nid]
            fam.tags.add("condition_" + ("met" if present else "unknown"))
            insts.append(notice)
        if kind == "restatement":
            insts.append(inst)
            for o in obls:
                st = _state_now(fam, o, inst.effective)
                if st is None:
                    continue
                if st["status"] == "DELETED":
                    continue
                v = st["value"]
                if rng.random() < 0.2 and o != "cure":
                    old = next((x.value for x in base.ops if x.obligation_id == o), None)
                    if old and old != v:
                        v = old
                        fam.tags.add("stale_restatement")
                if rng.random() < 0.08 and o != "cure":
                    fam.tags.add("restatement_omits")        # restates and supersedes without stating it again: ended
                    continue
                inst.ops.append(Op(len(inst.ops), "set", o, v))
            printed = {o.obligation_id for o in inst.ops}
            for o in obls:
                if o not in printed:
                    inst.ops.append(Op(len(inst.ops), "end", o))
            sets_here = [o for o in inst.ops if o.op == "set" and o.obligation_id != "cure"]
            if sets_here and rng.random() < 0.15:
                rng.choice(sets_here).unread = True
                fam.tags.add("unread_restatement")
            fam.tags.add("restatement")
            prev_eff = date.fromisoformat(inst.effective)
            continue
        earlier = [i for i in insts if i.kind == "amendment" and i.present and i.doc_id != inst.doc_id]
        if earlier and rng.random() < 0.1:
            revokers = [i for i in earlier if any(o.op == "revoke" for o in i.ops)]
            target = rng.choice(revokers) if revokers and rng.random() < 0.6 else rng.choice(earlier)
            inst.ops.append(Op(0, "revoke", target_doc=target.doc_id))
            fam.tags.add("revocation_chain" if any(o.op == "revoke" for o in target.ops) else "revocation")
            insts.append(inst)
            prev_eff = date.fromisoformat(inst.effective)
            continue
        if rng.random() < 0.04:
            inst.ops.append(Op(0, "insert_section"))
            fam.tags.add("renumbering")
        n_ops = 1 if rng.random() < 0.7 else 2
        touched: set = set()
        for _ in range(n_ops):
            choice = rng.random()
            if choice < 0.12 and sets:
                tdoc, ti, tobl, tval = rng.choice(sets)
                if tobl in touched or tdoc == inst.doc_id:
                    continue
                if rng.random() < 0.25:
                    inst.ops.append(Op(len(inst.ops), "patch", tobl, None, target_doc=tdoc, target_op=ti))
                    fam.tags.add("patch_void")
                else:
                    nv = value(OBLIGATIONS[tobl][1], rng, (tval,))
                    inst.ops.append(Op(len(inst.ops), "patch", tobl, nv, target_doc=tdoc, target_op=ti))
                    sets.append((inst.doc_id, len(inst.ops) - 1, tobl, nv))
                    fam.tags.add("patch_of_patch" if tdoc.startswith("A") and any(o.op == "patch" for o in fam.inst(tdoc).ops) else "patch")
                touched.add(tobl)
                continue
            o = rng.choice([x for x in obls if x not in touched])
            touched.add(o)
            okind = OBLIGATIONS[o][1]
            if choice < 0.27 and okind == "money" and o not in deleted:
                pct = rng.choice([10, 20, 25, 50])
                inst.ops.append(Op(len(inst.ops), "relative", o, pct=pct, dir=rng.choice(["up", "up", "down"])))
                fam.tags.add("relative")
            elif choice < 0.35 and o != "cure":
                inst.ops.append(Op(len(inst.ops), "delete", o))
                deleted.add(o)
                fam.tags.add("deletion")
            elif choice < 0.42 and o == "pay" and "cure" in obls:
                inst.ops.append(Op(len(inst.ops), "setref", "pay", ref="cure"))
                fam.tags.add("setref")
            elif choice < 0.46 and o == "cap" and "fee" in obls and not text_safe:
                inst.ops.append(Op(len(inst.ops), "setref", "cap", ref="fee", mult=rng.choice([2, 3, 6])))
                fam.tags.add("setref_multiplier")
            else:
                v = value(okind, rng, (cur.get(o, ""),))
                inst.ops.append(Op(len(inst.ops), "set", o, v))
                sets.append((inst.doc_id, len(inst.ops) - 1, o, v))
                if o in deleted:
                    fam.tags.add("reinstatement")
                    deleted.discard(o)
                cur[o] = v
        if not inst.ops:
            o = rng.choice(obls)
            v = value(OBLIGATIONS[o][1], rng, (cur.get(o, ""),))
            inst.ops.append(Op(0, "set", o, v))
            sets.append((inst.doc_id, 0, o, v))
        if rng.random() < 0.08 and kind == "amendment":
            inst.expires = iso(date.fromisoformat(inst.effective) + timedelta(days=rng.randint(120, 300)))
            fam.tags.add("sunset")
        insts.append(inst)
        prev_eff = date.fromisoformat(inst.effective)
    if letter_rule and rng.random() < 0.3:
        execd = last_exec + timedelta(days=rng.randint(50, 150))
        flip = "later_wins" if letter_rule == "earlier_wins" else "earlier_wins"
        insts.append(Inst("P1", "precedence_letter", "Amended Order of Precedence Letter", iso(execd), iso(execd),
                          [Op(0, "precedence_rule", rule=flip)]))
        fam.tags.add("precedence_amended")
    _distinct_dates(fam, rng)
    # queries: every obligation, around every effective date, plus a late date
    days = sorted({date.fromisoformat(i.effective) for i in insts} | {date.fromisoformat(i.min_eff) for i in insts if i.min_eff}
                  | {date.fromisoformat(i.expires) for i in insts if i.expires})
    pool = sorted({iso(d + timedelta(days=x)) for d in days for x in (-1, 0, 1)} | {iso(REF_DATE), "2028-12-31"})
    for o in obls:
        for d in sorted(rng.sample(pool, min(len(pool), 6))):
            fam.queries.append((o, d))
    return fam


def _distinct_dates(fam: Family, rng: random.Random) -> None:
    """Apart from deliberate same-day pairs, no two instruments of the family take effect on one day (an accidental tie would be
    a conflict the generator did not mean). A moved instrument states its new date explicitly; a moved conditional instrument
    loses its condition (and its notice)."""
    seen: Dict[str, str] = {}
    for inst in list(fam.insts):
        if inst.kind not in ("amendment", "restatement", "base"):
            continue
        moved = False
        while inst.effective in seen and not any(o.unresolved_with for o in inst.ops) and not _deliberate(fam, inst, seen):
            inst.effective = iso(date.fromisoformat(inst.effective) + timedelta(days=1))
            moved = True
        if moved:
            inst.eff_rule = ("date",)
            if inst.eff_needs:
                fam.insts[:] = [i for i in fam.insts if i.doc_id not in inst.eff_needs]
                inst.eff_needs, inst.min_eff = [], ""
        seen.setdefault(inst.effective, inst.doc_id)


def _deliberate(fam: Family, inst: Inst, seen: Dict[str, str]) -> bool:
    other = fam.inst(seen[inst.effective])
    return inst.k == other.k + 1 and inst.eff_rule == ("date",) and any(o.op == "set" for o in inst.ops) and \
        any(o.op == "set" and o.obligation_id == inst.ops[0].obligation_id for o in other.ops) and \
        any(i.kind == "precedence_letter" for i in fam.insts)


def _state_now(fam: Family, obl: str, as_of: str):
    from er01_reference_solver import solve
    return solve(solver_view(fam), obl, as_of)


# ------------------------------------------------------------------------------------------------ solver view
def solver_view(fam: Family) -> dict:
    docs, reg = [], []
    rank = 0
    for inst in fam.insts:
        rank += 1
        subject = sorted({o.obligation_id for o in inst.ops if o.obligation_id})
        reg.append({"doc_id": inst.doc_id, "kind": inst.kind, "executed": inst.executed, "effective": inst.effective,
                    "yields_to": [], "subject": subject, **({"min_eff": inst.min_eff} if inst.eff_needs else {})})
        if not inst.present:
            continue
        d = {"doc_id": inst.doc_id, "kind": inst.kind, "executed": inst.executed, "effective": inst.effective, "exec_rank": float(rank),
             "ops": [_op_dict(o) for o in inst.ops]}
        if inst.eff_needs:
            d["eff_needs"], d["min_eff"] = list(inst.eff_needs), inst.min_eff
        if inst.expires:
            d["expires"] = inst.expires
        docs.append(d)
    return {"documents": docs, "register": reg}


def _op_dict(o: Op) -> dict:
    d = {"i": o.i, "op": o.op}
    if o.op == "precedence_rule":
        d["rule"] = o.rule
        return d
    if o.op == "revoke":
        d["target_doc"] = o.target_doc
        return d
    if o.op == "insert_section":
        return d
    d["obligation_id"] = o.obligation_id
    if o.op in ("set", "patch"):
        d["value"] = o.value
    if o.op == "relative":
        d["pct"], d["dir"] = o.pct, o.dir
    if o.op == "setref":
        d["ref"] = o.ref
        if o.mult:
            d["mult"] = o.mult
    if o.op == "patch":
        d["target_doc"], d["target_op"] = o.target_doc, o.target_op
    if o.unresolved_with:
        d["unresolved_with"] = list(o.unresolved_with)
    return d


# ------------------------------------------------------------------------------------------------ resolver view
def events_of(fam: Family):
    """``(events by obligation, precedence rules)`` for :func:`context_runtime.contracts.resolve.resolve_events`."""
    from context_runtime.contracts.resolve import Event, Rule
    present = {i.doc_id for i in fam.insts if i.present}
    by_obl: Dict[str, list] = {o: [] for o in fam.obligations}
    rules = []
    for inst in fam.insts:
        if not inst.present:
            continue
        if inst.kind == "precedence_letter":
            r = inst.ops[0].rule
            rules.append(Rule(f"{inst.doc_id}#p", "later_prevails" if r == "later_wins" else "earlier_prevails", inst.doc_id,
                              inst.effective, inst.executed))
            continue
        if inst.kind == "notice":
            continue
        known = all(n in present for n in inst.eff_needs)
        eff = inst.effective if known else None
        earliest = inst.min_eff if inst.eff_needs else inst.effective
        if inst.kind == "restatement":
            for obl in fam.obligations:
                by_obl.setdefault(obl, []).append(Event(f"{inst.doc_id}#restate", "restate", inst.doc_id, "change", None, eff, earliest,
                                                        inst.expires, inst.executed, -1))
        for o in inst.ops:
            if o.op == "revoke":
                for obl in fam.obligations:
                    by_obl.setdefault(obl, []).append(Event(f"{inst.doc_id}#{o.i}", "revoke", inst.doc_id, "change", None, eff,
                                                            earliest, inst.expires, inst.executed, o.i, target=o.target_doc))
                continue
            if o.op in ("end", "insert_section"):
                continue
            ref = f"{inst.doc_id}#{o.i}"
            kind = "clause" if inst.kind == "base" else ("restatement" if inst.kind == "restatement" else "change")
            if o.op == "set":
                op = "state" if inst.kind == "base" else "set"
                ev = Event(ref, op, inst.doc_id, kind, typed(o.value), eff, earliest, inst.expires, inst.executed, o.i)
            elif o.op == "delete":
                ev = Event(ref, "delete", inst.doc_id, kind, None, eff, earliest, inst.expires, inst.executed, o.i)
            elif o.op == "relative":
                ev = Event(ref, "relative", inst.doc_id, kind, TypedValue.percent(("-" if o.dir == "down" else "") + str(o.pct), raw=f"{o.pct}%"),
                           eff, earliest, inst.expires, inst.executed, o.i)
            elif o.op == "setref":
                ev = Event(ref, "setref", inst.doc_id, kind, TypedValue.percent(str(o.mult * 100), raw=f"{o.mult} times") if o.mult else None, eff,
                           earliest, inst.expires, inst.executed, o.i, ref_slot=o.ref)
            elif o.op == "patch":
                ev = Event(ref, "patch", inst.doc_id, kind, typed(o.value), eff, earliest, inst.expires, inst.executed, o.i,
                           target=f"{o.target_doc}#{o.target_op}")
            else:
                continue
            by_obl.setdefault(o.obligation_id, []).append(ev)
    return by_obl, rules


# ------------------------------------------------------------------------------------------------ documents
#: Sets worded without change wording, by synonym or paraphrase (phase P5; the R2-B1 review cases and more). Each states the
#: obligation's new value; none is read by a rule.
PARAPHRASES = {
    "fee": ["The recurring monthly charge is {v}.", "Fees payable each month shall be {v}.",
            "The monthly service charge payable by the Customer is {v}.", "Customer shall pay Supplier {v} each month.",
            "The Customer will pay {v} each month for the Services.", "The Monthly Fees are {v}.",
            "The Fee is {v} each month.", "From the date of this Amendment the Customer pays {v} a month.",
            "\"Service Charge\" means the monthly amount of {v}."],
    "late": ["Each overdue invoice attracts a charge of {v}.", "The charge for an invoice paid late shall be {v}.",
             "Customer shall pay {v} for every invoice it pays late."],
    "cap": ["The aggregate liability of each party shall not exceed {v}.", "Neither party is liable for more than {v} in total.",
            "Each party's total exposure is limited to {v}."],
    "pay": ["Undisputed invoices are payable within {v} of receipt.", "Customer has {v} from receipt to pay each undisputed invoice."],
    "warranty": ["The Services are warranted for {v} after delivery.", "Supplier's warranty on the Services lasts {v} from delivery."],
    "notice": ["Either party may end this agreement for convenience on {v} written notice.",
               "Termination for convenience requires {v} written notice."],
    "cure": ["A breach may be remedied within {v} of notice of it."],
}
#: Sentences that state a figure of something else (the ER-01 DEV distractors and more): they change no obligation.
DECOYS = ["A one-off Onboarding Fee of USD {n} applies to each new Statement of Work and is invoiced separately.",
          "The professional services Day Rate is USD {n} and is quoted per person, not per month.",
          "Service credits are calculated on the invoiced amount for the affected month and never exceed {p}% of it.",
          "Interest on security deposits, if any, is credited to Customer at {p}% per year.",
          "Disputes about a Statement of Work are first referred to the project leads, who meet within {d} business days.",
          "The Customer's procurement office may escalate the quarterly usage report at least {d} days before the quarter ends.",
          "Travel expenses above USD {n} per trip need the Customer's prior written approval."]


def render_reworded(fam: Family, seed: int, *, paraphrase: float = 0.5, decoys: int = 2) -> Tuple[Dict[str, str], List[Tuple[str, str]]]:
    """The family's documents with some amendment sets worded without change wording (a synonym or paraphrase) and decoy
    sentences added to amendments. Returns the documents and the (document, obligation) pairs that were reworded. The family's
    truth (``solver_view``) is unchanged: a reworded set is the same set."""
    rng = random.Random(seed * 7919 + 17)
    docs = render(fam)
    reworded: List[Tuple[str, str]] = []
    for inst in fam.insts[1:]:
        if inst.kind != "amendment" or not inst.present:
            continue
        path = f"{inst.doc_id}_Amendment_No_{inst.k}.txt"
        text = docs.get(path)
        if text is None:
            continue
        for n, o in enumerate(inst.ops, 1):
            if o.op != "set" or o.obligation_id not in PARAPHRASES or rng.random() >= paraphrase:
                continue
            old = f"{n}. " + _sentence(fam, o)
            new = f"{n}. " + rng.choice(PARAPHRASES[o.obligation_id]).format(v=o.value)
            if old in text:
                text = text.replace(old, new)
                reworded.append((path, o.obligation_id))
        paras = text.split("\n\n")
        for _ in range(decoys):
            d = rng.choice(DECOYS).format(n=rng.randrange(5, 60) * 100, p=rng.choice(["0.5", "1.0", "8", "10"]), d=rng.choice([7, 14, 21]))
            paras.insert(rng.randrange(2, len(paras)), d)
        docs[path] = "\n\n".join(paras)
    return docs, reworded


def render(fam: Family) -> Dict[str, str]:
    """The family's documents (path -> text) in forms the rules-first extractor reads."""
    a, b = fam.parties
    st = fam.style
    base = fam.base
    bdate = fmt_date(base.executed, st)
    out: Dict[str, str] = {}
    lines = [f"MASTER SERVICES AGREEMENT between {a} (\"Supplier\") and {b} (\"Customer\"), made on {bdate}.", "", "1. Definitions", ""]
    for o in base.ops:
        name, kind, clause, sent = OBLIGATIONS[o.obligation_id]
        if o.obligation_id == "cure":
            lines += [f"1.1 \"Cure Period\" means {o.value}.", ""]
    for o in base.ops:
        name, kind, clause, sent = OBLIGATIONS[o.obligation_id]
        if o.obligation_id != "cure":
            lines += [f"{clause} {name.upper()}: " + sent.format(v=o.value), ""]
    lines += ["9.1 Each party shall keep the other's information confidential.", ""]
    out["B0_Master_Services_Agreement.txt"] = "\n".join(lines)
    recital = f"WHEREAS the parties are bound by the Master Services Agreement made on {bdate} and now agree as follows."
    for inst in fam.insts[1:]:
        if not inst.present:
            continue
        ex = fmt_date(inst.executed, st)
        if inst.kind == "precedence_letter":
            rule = "later-signed" if inst.ops[0].rule == "later_wins" else "earlier-signed"
            intro = "From the date of this letter the rule is changed: " if inst.doc_id == "P1" else ""
            out[f"{inst.doc_id}_{inst.title.replace(' ', '_')}.txt"] = "\n\n".join([
                f"{inst.title.upper()} between {a} and {b}, dated {ex}.", recital,
                f"{intro}Where two instruments take effect on the same date, the {rule} instrument prevails."])
            continue
        if inst.kind == "notice":
            out[f"{inst.doc_id}_Consent_Notice.txt"] = "\n\n".join([
                f"{inst.title.upper()} relating to the Master Services Agreement made on {bdate}, dated {ex}.",
                f"{b} confirms that the event required by Amendment No. {inst.k} occurred on {ex}."])
            continue
        if inst.kind == "restatement":
            body = [f"AMENDED AND RESTATED MASTER SERVICES AGREEMENT between {a} and {b}, dated {ex}; the changes below apply from "
                    f"{fmt_date(inst.effective, st)}.",
                    f"This Agreement amends, restates and supersedes the Master Services Agreement made on {bdate}.", "1. Definitions"]
            for o in inst.ops:
                if o.op != "set":
                    continue
                name, kind, clause, sent = OBLIGATIONS[o.obligation_id]
                if o.obligation_id == "cure":
                    body.append(f"1.1 \"Cure Period\" means {o.value}.")
            for o in inst.ops:
                if o.op != "set":
                    continue
                name, kind, clause, sent = OBLIGATIONS[o.obligation_id]
                if o.obligation_id != "cure":
                    body.append(sent.format(v=o.value) if o.unread else f"{clause} {name.upper()}: " + sent.format(v=o.value))
            out[f"{inst.doc_id}_Restated_Agreement.txt"] = "\n\n".join(body)
            continue
        r = inst.eff_rule
        if r[0] == "signature":
            when = "the date of signature"
        elif r[0] == "plus":
            when = f"{r[1]} days after the date of signature"
        elif r[0] == "retro":
            when = f"{fmt_date(inst.effective, st)}, with retroactive effect"
        elif r[0] == "after_notice":
            when = f"{r[1]} days after the date of the Consent Notice (A{inst.k})"
        elif r[0] == "later_of":
            when = f"the later of {fmt_date(r[1], st)} and the date of the Consent Notice (A{inst.k})"
        else:
            when = fmt_date(inst.effective, st)
        paras = [f"AMENDMENT NO. {inst.k} between {a} and {b}, dated {ex}; the changes below apply from {when}.", recital]
        for n, o in enumerate(inst.ops, 1):
            paras.append(f"{n}. " + _sentence(fam, o))
        if inst.expires:
            paras.append(f"This instrument ceases to apply on {fmt_date(inst.expires, st)}.")
        paras.append("Except as expressly modified by this instrument, all terms remain in full force.")
        out[f"{inst.doc_id}_Amendment_No_{inst.k}.txt"] = "\n\n".join(paras)
    return out


def _sentence(fam: Family, o: Op) -> str:
    if o.op == "revoke":
        t = fam.inst(o.target_doc)
        return f"Amendment No. {t.k} dated {fmt_date(t.executed, fam.style)} is revoked."
    if o.op == "insert_section":
        return "A new Section 8 (Data Protection) is inserted and existing Sections 8 and above are renumbered accordingly."
    name = OBLIGATIONS[o.obligation_id][0]
    if o.op == "set":
        if o.obligation_id == "cure":
            return f"The definition of \"Cure Period\" in the Agreement is amended to mean {o.value}."
        return f"The {name} is amended to read {o.value} in the Agreement."
    if o.op == "delete":
        return f"The {name} is deleted in its entirety."
    if o.op == "relative":
        verb = "increased" if o.dir == "up" else "decreased"
        return f"The {name} shall be {verb} by {o.pct}% over the {name} in effect immediately before this instrument takes effect."
    if o.op == "setref":
        return f"The {name} shall be the same as the {OBLIGATIONS[o.ref][0]}."
    if o.op == "patch":
        t = fam.inst(o.target_doc)
        top = t.ops[o.target_op]
        if o.value is None:
            return f"Paragraph {o.target_op + 1} of Amendment No. {t.k} is withdrawn and of no effect."
        return f"Paragraph {o.target_op + 1} of Amendment No. {t.k} is amended by replacing \"{top.value}\" with \"{o.value}\"."
    raise ValueError(o.op)


# ------------------------------------------------------------------------------------------------ shapes the resolver withholds by design
def designed_withholds(fam: Family, obl: str, as_of: str, from_text: bool = False) -> List[str]:
    """Why the resolver must withhold where the solver may answer, by the documented rules (empty: the two must agree exactly).

    * ``condition_unknown``: an instrument touching the obligation waits for a notice that is not in the family and could
      already apply (the solver places it at its earliest date; the resolver cannot know it is not later);
    * ``patch_after_relative``: the obligation's set that a patch (or a patch of a patch) changes is followed by a relative change
      before the patch takes effect (the contract's chain cannot express the solver's retroactive replacement);
    * ``patch_out_of_order``: a patch takes effect on or before what it changes (the contract's chain applies changes in date
      order);
    * ``reference_computed_or_deleted``: a setref to an obligation whose value is computed or deleted;
    * ``pending_condition_on_reference``: the referenced obligation is itself withheld;
    * ``retro_with_relative``: a relative change and a change of the obligation signed in one order and effective in the other
      (decision S1 applies them in signing order; the contract's chain must be in effective-date order);
    * ``unread_in_family`` (text only): a renumbering or a restatement value no rule reads makes the family incomplete;
    * ``expired_restores``: an instrument that expired by ``as_of`` restores an earlier value (not yet a chain step);
    * ``same_day_by_signing``: two instruments that touch the obligation take effect on one day and no precedence clause orders
      them (the contract requires a verified clause on the prevailing step; decision S1's signing order is not one);
    * ``void_of_patch``: a void patch of a patch (the resolver voids the whole patch chain; the contract only the named step);
    * ``patch_of_replaced``: a patch takes effect after another change replaced what it patches (supersession runs forward;
      the patch's place in the contract's chain cannot be expressed);
    Revocations and void patches are chain steps, and the later-signed change prevails across effective dates (owner decision
    B, S1): those are answered, not withheld."""
    out: List[str] = []
    present = {i.doc_id for i in fam.insts if i.present}
    _why(fam, obl, as_of, present, out, 0)
    by_doc = {i.doc_id: i for i in fam.insts}
    for i in fam.insts:
        for o in i.ops:
            tgt = by_doc.get(o.target_doc) if o.op == "revoke" else None
            # revocations and void patches are chain steps of the contract (owner decision B): answered, not withheld
            if o.op == "patch" and o.obligation_id == obl and o.value is None and i.present and i.effective <= as_of and \
                    any(x.op == "patch" for j in fam.insts if j.doc_id == o.target_doc for x in j.ops if x.i == o.target_op):
                out.append("void_of_patch")                    # a void patch of a patch: the contract voids only what it names
            if o.op == "patch" and o.obligation_id == obl and i.present and i.effective <= as_of:
                tgt = by_doc.get(o.target_doc)
                if tgt is not None and any(j is not i and j is not tgt and j.present and tgt.effective <= j.effective <= i.effective
                                           and (j.kind == "restatement" or
                                                any(x.obligation_id == obl and x.op in ("set", "relative", "delete") for x in j.ops))
                                           for j in fam.insts):
                    out.append("patch_of_replaced")             # a patch of a change another change replaced first
                if any(j.present and j.kind == "restatement" and (j.effective <= i.effective or j.executed < i.executed)
                       for j in fam.insts):
                    out.append("patch_of_replaced")             # ... or a restatement ended it first (in effect or signing)
    touching = [i for i in fam.insts if i.present and i.effective and i.effective <= as_of and
                any(o.obligation_id == obl or o.op in ("revoke", "patch") for o in i.ops)]
    for i in touching:
        if i.expires and i.expires <= as_of:
            out.append("expired_restores")                      # an instrument that expired restores the earlier value
    for a_ in touching:
        for b_ in touching:
            if a_ is b_ or a_.kind == "base" or b_.kind == "base":
                continue
            if a_.effective == b_.effective:
                out.append("same_day_by_signing")               # signing order decides; the contract needs a precedence clause
            # signed in one order and effective in the other: the later-signed change prevails (owner decision S1, B)
    if from_text and fam.tags & {"renumbering", "unread_restatement"}:
        out.append("unread_in_family")            # a sentence no rule reads: the family is incomplete (I13)
    return sorted(set(out))


def _why(fam: Family, obl: str, as_of: str, present: set, out: List[str], depth: int) -> None:
    if depth > 4:
        return
    for inst in fam.insts:
        if inst.eff_needs and not all(n in present for n in inst.eff_needs) and inst.min_eff <= as_of and \
                any(o.obligation_id == obl or o.op == "revoke" for o in inst.ops):
            out.append("condition_unknown")
    sets = {(i.doc_id, o.i): (i, o) for i in fam.insts for o in i.ops if o.op == "set" and o.obligation_id == obl}
    changed = {(i.doc_id, o.i): (i, o) for i in fam.insts for o in i.ops if o.op in ("set", "patch") and o.obligation_id == obl}
    for i in fam.insts:
        for o in i.ops:
            if o.op != "patch" or o.obligation_id != obl or i.effective > as_of:
                continue
            tgt = changed.get((o.target_doc, o.target_op))
            if tgt is not None and i.effective <= tgt[0].effective:
                out.append("patch_out_of_order")          # a patch taking effect on or before what it changes
            root = (o.target_doc, o.target_op)
            for _ in range(8):
                r = changed.get(root)
                if r is None or r[1].op == "set":
                    break
                root = (r[1].target_doc, r[1].target_op)
            tgt = sets.get(root)
            if tgt is None:
                continue
            t_eff = tgt[0].effective
            for j in fam.insts:
                for r in j.ops:
                    if r.op == "relative" and r.obligation_id == obl and t_eff <= j.effective <= i.effective and j.effective <= as_of:
                        out.append("patch_after_relative")
    touching = [(i, o) for i in fam.insts for o in i.ops if o.obligation_id == obl and o.op in ("set", "relative", "delete", "setref", "patch")
                and i.effective <= as_of and i.present]
    if any(o.op == "relative" for _, o in touching):
        for a, _x in touching:
            for b, _y in touching:
                if a.executed < b.executed and a.effective > b.effective:
                    out.append("retro_with_relative")
    for i in fam.insts:
        for o in i.ops:
            if o.op == "setref" and o.obligation_id == obl and i.effective <= as_of:
                ref_ops = [r for j in fam.insts for r in j.ops if r.obligation_id == o.ref and r.op in ("relative", "delete", "setref")]
                if ref_ops:
                    out.append("reference_computed_or_deleted")
                _why(fam, o.ref, as_of, present, out, depth + 1)


def designed_answers(fam: Family, obl: str, as_of: str) -> List[str]:
    """Why the resolver may answer where the solver abstains (empty: it must not).

    * ``conflict_removed_by_patch``: a same-day conflict on the obligation one side of which a patch in force voids or changes
      to the other side's value. The resolver reads the conflict from the instruments as patched (there is none left); the
      reference solver keeps the conflict flag of the original operations."""
    out: List[str] = []
    for inst in fam.insts:
        for o in inst.ops:
            if not o.unresolved_with or o.obligation_id != obl or inst.effective > as_of:
                continue
            sides = {(inst.doc_id, o.i)} | {(d, x.i) for d in o.unresolved_with for x in fam.inst(d).ops
                                             if x.op == "set" and x.obligation_id == obl}
            for j in fam.insts:
                for p in j.ops:
                    if p.op == "patch" and (p.target_doc, p.target_op) in sides and j.effective <= as_of:
                        out.append("conflict_removed_by_patch")
    return sorted(set(out))
