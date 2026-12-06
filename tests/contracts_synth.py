"""A seeded generator of synthetic contract families for the contract-facts tests (no real documents, no benchmark data).

Each family is a base agreement with captioned clauses and a defined term, amendments that change them in several surface forms,
an order form that restates a value, and optional noise: an unrelated family with the same captions and values but other
parties, a non-instrument note that says "from now on the fee is ...", an unexecuted draft, and an ambiguous base (two clauses
with one caption). ``truth`` lists what a correct extractor must verify and what it must leave unresolved.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Dict, List, Optional, Tuple

MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
COMPANIES = ["Alder Systems Ltd", "Brook Logistics Inc", "Corve Analytics LLC", "Dunmore Retail plc", "Elm Street Foods Ltd",
             "Fallow Data Corp", "Gilt Harbour Ltd", "Heron Works LLP", "Ivel Freight Ltd", "Juniper Health Inc"]
SLOTS = {   # caption -> (kind, sentence with {v})
    "Monthly Fee": ("money", "Customer shall pay Supplier a Monthly Fee of {v} each month."),
    "Payment Period": ("days", "Customer shall pay each undisputed invoice within {v} of receipt."),
    "Warranty Period": ("months", "Supplier warrants the Services for {v} after delivery."),
    "Liability Cap": ("money", "Each party's cumulative exposure is capped at {v}."),
    "Termination Notice": ("days", "Either party may terminate for convenience on {v} written notice."),
}
TERM = "Cure Period"


def fmt_date(d: date, style: int) -> str:
    return [d.isoformat(), f"{MONTHS[d.month - 1]} {d.day}, {d.year}", f"{d.day} {MONTHS[d.month - 1]} {d.year}"][style % 3]


def value(kind: str, rng: random.Random) -> str:
    if kind == "money":
        return f"USD {rng.randrange(10, 400) * 100}"
    if kind == "days":
        return f"{rng.choice([10, 15, 20, 30, 45, 60, 90])} days"
    return f"{rng.choice([3, 6, 12, 18, 24, 36])} months"


@dataclass
class Expect:
    path: str
    key: str                  # slot key ("" for a patch)
    op: str
    value: Optional[str] = None
    target_path: str = ""     # patch: the amended instrument


@dataclass
class Family:
    docs: Dict[str, str]
    base: str
    changes: List[Expect] = field(default_factory=list)
    unresolved: List[Tuple[str, str]] = field(default_factory=list)   # (path, quote fragment) that must not verify
    members: List[str] = field(default_factory=list)
    non_members: List[str] = field(default_factory=list)
    noise: List[str] = field(default_factory=list)                    # documents of no family (or another family)
    values: Dict[str, str] = field(default_factory=dict)              # base values


def _norm(s: str) -> str:
    return " ".join(s.casefold().split())


def make_family(seed: int, *, noise: bool = True, ambiguous: bool = False, forms: Optional[List[str]] = None) -> Family:
    rng = random.Random(seed)
    a, b = rng.sample(COMPANIES, 2)
    style = rng.randrange(3)
    base_day = date(2021 + rng.randrange(4), rng.randrange(1, 13), rng.randrange(1, 28))
    base_title = rng.choice(["Master Services Agreement", "Supply Agreement", "Services Agreement"])
    caps = rng.sample(sorted(SLOTS), 4)
    vals = {c: value(SLOTS[c][0], rng) for c in caps}
    cure = f"{rng.choice([10, 20, 30])} days"
    lines = [f"{base_title.upper()} between {a} (\"Supplier\") and {b} (\"Customer\"), made on {fmt_date(base_day, style)}.", "",
             "1. Definitions", "", f"1.1 \"{TERM}\" means {cure}.", ""]
    for i, c in enumerate(caps, 2):
        lines += [f"{i}.1 {c.upper()}: " + SLOTS[c][1].format(v=vals[c]), ""]
    if ambiguous:
        lines += [f"8.1 {caps[0].upper()}: " + SLOTS[caps[0]][1].format(v=value(SLOTS[caps[0]][0], rng)), ""]
    lines += ["9.1 Each party shall keep the other's information confidential.", ""]
    base_path = f"{rng.randrange(10, 99)}_{base_title.replace(' ', '_').lower()}.txt"
    docs = {base_path: "\n".join(lines)}
    fam = Family(docs, base_path, members=[base_path], values={_norm(c): v for c, v in vals.items()})
    fam.values[_norm(TERM)] = cure
    when = base_day
    available = forms or ["varied", "amended_to_read", "locator_set", "locator_replace", "defined_term", "relative", "delete",
                          "notwithstanding", "same_as"]
    current = dict(vals)
    amend_paths: List[Tuple[str, str, str, date]] = []     # (path, title, caption changed, date)
    for k in range(1, rng.randrange(2, 5)):
        when = when + timedelta(days=rng.randrange(20, 200))
        title = rng.choice(["Amendment No. {k}", "Variation Agreement No. {k}", "Side Letter No. {k}"]).format(k=k)
        path = f"amendment_{k}_{rng.randrange(100, 999)}.txt"
        form = rng.choice(available)
        cap = rng.choice(caps)
        kind = SLOTS[cap][0]
        new = value(kind, rng)
        num = caps.index(cap) + 2
        recital = f"WHEREAS the parties are bound by the {base_title} made on {fmt_date(base_day, (style + k) % 3)} and now agree as follows."
        head = f"{title.upper()} between {a} and {b}, dated {fmt_date(when, style)}; the changes below apply from the date of signature."
        exp: Optional[Expect] = None
        if form == "varied":
            body = f"1. The {cap} is varied from {current[cap]} to {new}."
            exp = Expect(path, _norm(cap), "set", new)
        elif form == "amended_to_read":
            body = f"1. The {cap} is amended to read {new} in the Agreement."
            exp = Expect(path, _norm(cap), "set", new)
        elif form == "locator_set":
            body = f"1. Section {num}.1 is revised so that the operative figure is {new}."
            exp = Expect(path, _norm(cap), "set", new)
        elif form == "locator_replace":
            body = f"1. In Section {num}.1, the figure {current[cap]} is replaced by {new}."
            exp = Expect(path, _norm(cap), "set", new)
        elif form == "defined_term":
            new = f"{rng.choice([5, 15, 25, 40])} days"
            body = f"1. The definition of \"{TERM}\" in the Agreement is amended to mean {new}."
            exp = Expect(path, _norm(TERM), "set", new)
            cap = TERM
        elif form == "relative" and kind == "money":
            pct = rng.choice([5, 10, 20])
            body = f"1. The {cap} shall be increased by {pct}% over the {cap} in effect immediately before this instrument takes effect."
            exp = Expect(path, _norm(cap), "relative", f"{pct}")
            new = current[cap]
        elif form == "delete":
            body = f"1. Section {num}.1 ({cap}) is deleted in its entirety and replaced with \"[Reserved]\"."
            exp = Expect(path, _norm(cap), "delete")
        elif form == "notwithstanding":
            body = f"1. Notwithstanding anything to the contrary in the Agreement, the {cap} shall be {new}."
            exp = Expect(path, _norm(cap), "set", new)
        elif form == "same_as" and kind == "days":
            body = f"1. The {cap} shall be the same as the {TERM}."
            exp = Expect(path, _norm(cap), "setref")
            new = current[cap]
        else:
            form = "varied"
            body = f"1. The {cap} is varied from {current[cap]} to {new}."
            exp = Expect(path, _norm(cap), "set", new)
        filler = "Disputes about a Statement of Work are first referred to the project leads."
        docs[path] = "\n\n".join([head, recital, body, filler, "Except as expressly modified by this instrument, all terms remain in full force."])
        resolved = True
        if ambiguous and cap == caps[0] and form in ("varied", "amended_to_read", "notwithstanding", "relative", "same_as"):
            fam.unresolved.append((path, body[3:40]))
            resolved = False
        elif ambiguous and cap == caps[0] and form in ("locator_set", "locator_replace", "delete"):
            exp.key = f"{exp.key} §{num}.1"     # a number names one clause even where two share a caption: that clause's own slot
            fam.changes.append(exp)
        else:
            fam.changes.append(exp)
        fam.members.append(path)
        if resolved and cap in current and form not in ("relative", "same_as", "delete"):
            current[cap] = new
        amend_paths.append((path, title, cap, when))
    # a patch of the first amendment, when that amendment states a value
    first = next((e for e in fam.changes if e.path == amend_paths[0][0] and e.op == "set" and e.value), None)
    if first is not None and rng.random() < 0.6:
        when = when + timedelta(days=rng.randrange(5, 60))
        kind = "money" if first.value.startswith("USD") else ("days" if first.value.endswith("days") else "months")
        new = value(kind, rng)
        while new == first.value:
            new = value(kind, rng)
        path = f"patch_{rng.randrange(100, 999)}.txt"
        t0 = amend_paths[0][1]
        docs[path] = "\n\n".join([
            f"VARIATION AGREEMENT (PATCH) between {a} and {b}, dated {fmt_date(when, style)}.",
            f"Background: the {base_title} of {fmt_date(base_day, style)} continues; the parties wish to vary it as set out below.",
            f"1. Paragraph 1 of {t0} is amended by replacing \"{first.value}\" with \"{new}\".",
        ])
        fam.changes.append(Expect(path, "", "patch", new, target_path=amend_paths[0][0]))
        fam.members.append(path)
    # an order form restating a base value (an assertion of the same slot)
    cap = caps[1]
    of_path = f"order_form_{rng.randrange(100, 999)}.txt"
    docs[of_path] = "\n".join([f"ORDER FORM No. 1 under the {base_title} made on {fmt_date(base_day, style)} between {a} and {b}.", "",
                               f"- {cap}: {vals[cap]}", "- Delivery: on request"])
    fam.members.append(of_path)
    if noise:
        c, d = rng.sample([x for x in COMPANIES if x not in (a, b)], 2)
        other = f"other_{rng.randrange(100, 999)}.txt"
        docs[other] = "\n".join([f"{base_title.upper()} between {c} and {d}, made on {fmt_date(base_day, style)}.", "",
                                 *[f"{i}.1 {cp.upper()}: " + SLOTS[cp][1].format(v=vals[cp]) + "\n" for i, cp in enumerate(caps, 2)]])
        amend_other = f"other_amendment_{rng.randrange(100, 999)}.txt"
        docs[amend_other] = "\n\n".join([
            f"AMENDMENT NO. 1 between {c} and {d}, dated {fmt_date(when, style)}.",
            f"WHEREAS the parties are bound by the {base_title} made on {fmt_date(base_day, style)} and now agree as follows.",
            f"1. The {caps[0]} is varied from {vals[caps[0]]} to {value(SLOTS[caps[0]][0], rng)}."])
        note = f"note_{rng.randrange(100, 999)}.txt"
        docs[note] = f"Notes from the call.\n\nFrom now on the {caps[0].lower()} is USD 0. The {caps[1]} is now {vals[caps[1]]}."
        draft = f"draft_{rng.randrange(100, 999)}.txt"
        docs[draft] = "\n\n".join([f"DRAFT AMENDMENT NO. 9 (NOT EXECUTED) between {a} and {b}.",
                                   f"WHEREAS the parties are bound by the {base_title} made on {fmt_date(base_day, style)}.",
                                   f"1. The {caps[2]} is varied from {vals[caps[2]]} to {value(SLOTS[caps[2]][0], rng)}."])
        fam.noise += [other, amend_other, note, draft]
        fam.non_members += [note, draft]
    return fam
