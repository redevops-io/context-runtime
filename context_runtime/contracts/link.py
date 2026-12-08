"""Linking inside one document set: which instruments form a family, and which slot, provision, change or instrument each
change names. Every link needs explicit evidence and a unique target; anything else stays unresolved with its candidates.

Membership (who belongs to which contract family) is established only by the instrument's **own** words:

* ``dated``: its heading or recital names an executed instrument of the set by title **and** date ("the Master Services Agreement
  made on January 15, 2022"), and exactly one instrument has that title and date;
* ``parties``: it names the instrument by title together with that instrument's parties, all of them;
* ``contract_id``: it carries the contract identifier the base declares for itself;
* ``titled``: its heading or an opening recital names the agreement it belongs to without a date ("AMENDMENT No. 1 TO RIG CHARTER
  AGREEMENT", "STATEMENT OF WORK No. 1 under the MSA", "This SLA forms part of the Master Services Agreement"), by its title, the
  title's initials or the title of a restated agreement, and exactly one family base of the set answers to it. A dated reference
  described in words ("a testing services agreement dated 9 January 2024", "the Agreement dated …") is ``dated`` when exactly
  one base of the set was signed on that date and its title carries the reference's kind word. Any other number of candidates
  leaves the instrument an unknown member (its figures withheld);
* ``mutual``: it names the instrument by title only, exactly one instrument of the set has that title, **and** an instrument
  already in that family names this one by its title (an exhibit the base cites, a notice the amendment waits for).

A register listing corroborates and never establishes (decision D-A10). Parties stated by an instrument must agree with the
family's parties. A form, a draft or an unsigned proposal never joins a family. An instrument that cannot be tied to exactly one
family has no effect on any family: its changes stay unresolved (``core.unknown`` edges to the candidates, if any).

A target resolves only to exactly one item of the amender's own family: a slot by its key (caption or defined term), a
provision by its number in a named member instrument (the base when no instrument is named), a change by the paragraph of
another member, an instrument by title or signing date. A stated old value must equal the value the target states, and an
amender signed before its target is refused. Nothing is related by shared values, shared words or shared folders.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from runtime_contracts.graph.typed_value import Comparison, TypedValue, compare

from . import text as T
from .model import Assertion, Change, DocumentFacts, Instrument, Span

MAX_CHAIN = 8
#: Roles whose instruments change only the slots they name (a part of the base, a subsidiary instrument, a notice): their value
#: sentences are not read as possible changes of every slot of the same kind, only of the slots whose terms they name.
ROLE_LIMITED = ("part", "subsidiary", "notice")
#: Membership evidence that establishes an instrument as a member (the others are measurement-only policy rules).
ESTABLISHED = ("heading", "dated", "contract_id", "titled")
#: The version of the linking rules (family membership, slots, targets). Cached P5 outcomes are keyed by it.
LINKER_VERSION = "linker-qc"   # "2", spelled digit-free (runtime-contracts resolved.digit_free): shown on the wire


@dataclass(frozen=True)
class Membership:
    path: str
    family: str                 # base instrument path (the family key inside the set)
    evidence: str               # heading | dated | contract_id; with a policy flag: parties | mutual | title_only
    span: Optional[Span]
    named: str = ""             # the instrument its own words named (the base, a restatement, another member)
    role: str = ""              # base | amending | part | subsidiary | notice | other (by the instrument's kind, :func:`role_of`)


@dataclass(frozen=True)
class UnknownMembership:
    path: str
    candidates: Tuple[str, ...]  # base paths
    reason: str                 # ambiguous | parties_disagree | not_present | not_executed


@dataclass(frozen=True)
class SlotInfo:
    key: str
    holders: Tuple[Tuple[str, str], ...]   # (path, clause) of every assertion or definition of the key
    ambiguous: bool                        # one instrument states the key in two different provisions


@dataclass(frozen=True)
class ResolvedChange:
    path: str
    index: int                  # index in DocumentFacts.changes
    target: str                 # "slot:<key>" | "change:<path>#<index>" | "instrument:<path>"
    ref: str = ""               # setref: "slot:<key>"


@dataclass(frozen=True)
class UnresolvedChange:
    path: str
    index: int
    reason: str                 # not_member | no_candidate | ambiguous | old_value_mismatch | predating | self | no_value
    candidates: Tuple[str, ...] = ()


@dataclass(frozen=True)
class ConditionLink:
    path: str                   # the instrument that waits
    index: int                  # index in DocumentFacts.conditions
    notice: str                 # the notice document that states it happened
    satisfaction: int           # index in that document's satisfactions


@dataclass(frozen=True)
class PrecedenceLink:
    path: str
    index: int
    higher: str = ""            # ranked: instrument paths
    lower: str = ""


@dataclass(frozen=True)
class RegisterLink:
    path: str
    index: int
    instrument: str


@dataclass(frozen=True)
class LinkPolicy:
    """Membership rules beyond the default (title and date, or a contract id). All are **off by default and unsafe for default
    use**; they exist so their effect can be measured.

    * ``parties``: title together with all of the instrument's parties, no date. Counterexample: an amendment of an
      unregistered 2025 renewal between the same parties under the same title joins the registered 2022 agreement, and its
      change becomes a change of the wrong contract.
    * ``mutual``: title only, plus a family member naming that title. Counterexample: the base says "set out in the Pricing
      Schedule"; a "Pricing Schedule" issued under another agreement with the same title joins and its figures become the
      family's.
    * ``title_only``: title alone. It admits registers and statements of work (membership precision 0.67 on the ER-01 DEV set)."""

    parties: bool = False
    mutual: bool = False
    title_only: bool = False


@dataclass
class Linked:
    facts: Dict[str, DocumentFacts]
    policy: LinkPolicy = field(default_factory=LinkPolicy)
    memberships: Dict[str, Membership] = field(default_factory=dict)
    unknown_memberships: List[UnknownMembership] = field(default_factory=list)
    slots: Dict[str, Dict[str, SlotInfo]] = field(default_factory=dict)       # family -> key -> slot
    resolved: List[ResolvedChange] = field(default_factory=list)
    unresolved: List[UnresolvedChange] = field(default_factory=list)
    conditions: List[ConditionLink] = field(default_factory=list)
    unresolved_conditions: List[Tuple[str, int, str]] = field(default_factory=list)
    unread_statements: List[Tuple[str, int, str]] = field(default_factory=list)   # (path, statement index, slot key)
    precedences: List[PrecedenceLink] = field(default_factory=list)
    registers: List[RegisterLink] = field(default_factory=list)

    def family_of(self, path: str) -> Optional[str]:
        m = self.memberships.get(path)
        return m.family if m else None

    def members(self, family: str) -> List[str]:
        return sorted(p for p, m in self.memberships.items() if m.family == family)


# ------------------------------------------------------------------------------------------------ helpers
def title_matches(ref_title: str, inst: Instrument) -> bool:
    """The reference names the instrument's title: equal words, or one is the other followed by more words (at least two words
    in the shorter one: "the Patent Licence" names "PATENT LICENCE - FERNHOLLOW SENSOR FAMILY")."""
    a, b = T.norm_title(ref_title), T.norm_title(inst.title)
    if not a or not b:
        return False
    short, long_ = sorted((a, b), key=len)
    return a == b or (len(short.split()) >= 2 and long_.startswith(short + " "))


def _initials(title: str) -> str:
    ws = [w for w in T.norm_title(title).split() if w not in ("of", "and", "the", "for", "to", "a", "an")]
    return "".join(w[0] for w in ws) if len(ws) >= 2 else ""


def names_base(ref_title: str, inst: Instrument) -> bool:
    """A reference names a family base: its title (:func:`title_matches`); the title's initials written as one capitalised word
    ("the MSA" for MASTER SERVICES AGREEMENT); or the title of the agreement a restatement restates ("the Management Services
    Agreement" for AMENDED AND RESTATED MANAGEMENT SERVICES AGREEMENT). General drafting forms of a short name."""
    if title_matches(ref_title, inst):
        return True
    r = ref_title.strip()
    if re.fullmatch(r"[A-Z]{2,6}", r) and _initials(inst.title) == r.lower():
        return True
    b = T.norm_title(inst.title)
    m = re.match(r"amended and restated (.+)$", b)
    return bool(m and len(m.group(1).split()) >= 2 and T.norm_title(ref_title) == m.group(1))


#: Words that make a reference generic: it names a kind of instrument, never one instrument ("the Agreement", "the Contract").
_GENERIC = {"agreement", "contract", "letter", "licence", "license", "lease", "note", "terms", "charter", "deed", "instrument",
            "document"}


def _kind_word(ref_title: str) -> str:
    ws = T.norm_title(ref_title).split()
    return ws[-1] if ws else ""


_SUBSIDIARY = re.compile(r"\b(?:statement\s+of\s+work|sow|work\s+order|order\s+form|purchase\s+order|task\s+order|service\s+order)\b", re.I)


def role_of(inst: Instrument, is_base: bool) -> str:
    """The role of a member by its kind: the base; an amending instrument (amendment, restatement); a part of the base (an
    exhibit, schedule, annex, appendix or rate card); a subsidiary instrument (a statement of work or order: it changes only the
    slots it names); a notice (a condition or satisfaction where it says so); other."""
    if is_base:
        return "base"
    if inst.kind in ("amendment", "restatement"):
        return "amending"
    if inst.kind == "exhibit":
        return "part"
    if inst.kind == "notice":
        return "notice"
    if _SUBSIDIARY.search(inst.title or ""):
        return "subsidiary"
    return "other"


#: Company-form words and leading articles that one party's name carries in one instrument and not in another ("Acme Corp." /
#: "Acme Corporation", "the parties Acme Inc."); names compare without them.
_COMPANY_FORMS = {"inc", "incorporated", "llc", "l", "ltd", "limited", "plc", "corp", "corporation", "co", "company", "lp", "llp",
                  "gmbh", "ag", "ab", "as", "asa", "bv", "nv", "sa", "sas", "srl", "pty", "pte", "the", "parties", "party", "group"}


def party_key(name: str) -> str:
    ws = [w for w in T.norm(re.sub(r"\([^()]*\)", " ", name)).split() if w not in _COMPANY_FORMS]
    # a plural and a singular spelling of one word name the same party ("Life Science Corp." / "Life Sciences Corp.")
    return " ".join(w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w for w in ws)


#: How a party is written inside a parties block or a recital, around the name itself: a list number ("(1)", "2."), a role in
#: brackets or quotes ("(the \"Supplier\")"), the list's own joiner ("; and", ", and"), the agreement the recital is about ("… to
#: the Master Services Agreement dated …"), and a company form written with full stops ("L.L.C.", "N.V."). Each is a general
#: drafting form; none is part of the name.
_PARTY_ROLE = re.compile(r"\([^()]*\)|\"[^\"]*\"|\u201c[^\u201d]*\u201d")
_PARTY_NUMBER = re.compile(r"^\s*(?:[0-9]{1,2}[.)]|[a-z][.)])\s+", re.I)
_PARTY_ABOUT = re.compile(r"\s+(?:to|under|of|amending|supplementing|in\s+respect\s+of|relating\s+to)\s+(?:the|that|this|an?)\s+"
                          r"[^;]*\b(?:agreement|contract|deed|lease|amendment|instrument)\b.*$", re.I | re.S)
_PARTY_JOINER = re.compile(r"[\s,;.]*(?:\b(?:and|or)\b)?[\s,;]*$", re.I)
_DOTTED_FORM = re.compile(r"\b(?:[A-Za-z]\.){2,}")
#: What a cleanly parsed name never holds: a word of an agreement's text or a list's punctuation (the parse ran past the name).
_NOT_A_NAME = re.compile(r"\b(?:agreement|contract|amendment|dated|between|hereto|hereinafter|hereby)\b|[0-9;:]", re.I)


def clean_party_key(name: str) -> Optional[str]:
    """The party's comparison key (:func:`party_key`) read from the name alone, or None when the written party is not a clean
    name (the comparison then cannot tell two contracts apart, and nothing is decided on it)."""
    s = _PARTY_NUMBER.sub("", _PARTY_ROLE.sub(" ", name))
    s = _PARTY_JOINER.sub("", _PARTY_ABOUT.sub("", s))
    s = _DOTTED_FORM.sub(lambda m: m.group(0).replace(".", ""), s).strip()
    if not s or not s[0].isupper() or _NOT_A_NAME.search(s):
        return None
    return party_key(s) or None


def clean_parties(names: Sequence[str]) -> Optional[Tuple[str, ...]]:
    """Every party's clean key (:func:`clean_party_key`), or None when one is not clean or none is stated."""
    keys = [clean_party_key(n) for n in names if T.norm(n)]
    if not keys or any(k is None for k in keys):
        return None
    return tuple(sorted(set(keys)))  # type: ignore[arg-type]


def _parties(names: Sequence[str]) -> Tuple[str, ...]:
    return tuple(sorted({party_key(n) for n in names if party_key(n)}))


def _executed(f: DocumentFacts) -> bool:
    return f.instrument.is_executed


def _is_base(f: DocumentFacts) -> bool:
    i = f.instrument
    return i.kind == "base" and i.is_executed and bool(i.executed) and len(_parties(i.parties)) >= 1


def _instruments_titled(facts: Dict[str, DocumentFacts], title: str, date: str = "", among: Optional[Sequence[str]] = None) -> List[str]:
    pool = among if among is not None else list(facts)
    out = [p for p in pool if _executed(facts[p]) and title_matches(title, facts[p].instrument)
           and (not date or facts[p].instrument.executed == date)]
    return sorted(out)


# ------------------------------------------------------------------------------------------------ membership
def _same_type(a: TypedValue, b: TypedValue) -> bool:
    if a.kind is not b.kind:
        return False
    if a.kind.value == "money":
        return a.currency == b.currency
    if a.kind.value == "duration":
        return a.unit == b.unit
    return True


def _membership(L: Linked) -> None:
    facts = L.facts
    for p, f in sorted(facts.items()):
        if _is_base(f) and not [b for b in f.instrument.base_refs if b.evidence != "mention"] or \
                _is_root_restatement(facts, p, f):
            L.memberships[p] = Membership(p, p, "heading", f.instrument.title_span or f.instrument.executed_span, role="base")
    for _round in range(MAX_CHAIN):
        changed = False
        for p, f in sorted(facts.items()):
            if p in L.memberships:
                continue
            got = _membership_of(L, p, f)
            if got is not None:
                L.memberships[p] = got
                changed = True
        if not changed:
            break
    claimed = set(L.memberships)
    for p, f in sorted(facts.items()):
        if p in claimed:
            continue
        i = f.instrument
        if not i.is_executed:
            L.unknown_memberships.append(UnknownMembership(p, (), "not_executed"))
            continue
        cands = sorted({L.memberships[q].family for b in i.base_refs for q in _instruments_titled(facts, b.title)
                        if q in L.memberships and q != p})
        if cands or i.base_refs:
            L.unknown_memberships.append(UnknownMembership(p, tuple(cands), "ambiguous" if len(cands) > 1 else "not_established"))


def _is_root_restatement(facts: Dict[str, DocumentFacts], p: str, f: DocumentFacts) -> bool:
    """An executed restatement with its parties whose own words name no instrument of the set: the agreement it restates is not
    in the set, so the restatement is the family's base (it states every term)."""
    i = f.instrument
    if i.kind != "restatement" or not i.is_executed or not i.executed or not _parties(i.parties):
        return False
    return not any(q != p and names_base(b.title, facts[q].instrument) for b in i.base_refs for q in facts)


def _roots_named(L: Linked, p: str, title: str, date: str = "") -> List[str]:
    """Family bases of the set (other than ``p``) that a reference names by title, initials or restated title (and date)."""
    return sorted(q for q, m in L.memberships.items() if m.family == q and q != p and names_base(title, L.facts[q].instrument)
                  and (not date or L.facts[q].instrument.executed == date))


def _roots_dated(L: Linked, p: str, title: str, date: str) -> List[str]:
    """Family bases signed on ``date`` whose title carries the reference's kind word ("a testing services agreement dated 9
    January 2024" names the AGREEMENT signed that day). Only a reference that states a date resolves this way."""
    kw = _kind_word(title)
    if not date or kw not in _GENERIC:
        return []
    return sorted(q for q, m in L.memberships.items() if m.family == q and q != p and L.facts[q].instrument.executed == date
                  and (kw in T.norm_title(L.facts[q].instrument.title).split()
                       or kw in ("licence", "license") and {"licence", "license"} & set(T.norm_title(L.facts[q].instrument.title).split())))


def _membership_of(L: Linked, p: str, f: DocumentFacts) -> Optional[Membership]:
    facts, i = L.facts, f.instrument
    if not i.is_executed or i.kind in ("base",) and not i.base_refs:
        return None
    found: Dict[str, Membership] = {}
    for b in i.base_refs:
        if b.evidence in ("heading", "recital") and b.date:
            hits = [q for q in _instruments_titled(facts, b.title, b.date) if q != p]
            kind = "dated"
            if not hits:
                hits = _roots_named(L, p, b.title, b.date) or _roots_dated(L, p, b.title, b.date)
        elif b.evidence in ("heading", "recital") and not b.parties and not b.contract_id and \
                (len(T.norm_title(b.title).split()) >= 2 or re.fullmatch(r"[A-Z]{2,6}", b.title.strip())) and \
                T.norm_title(b.title) not in _GENERIC:
            # a dateless reference in the heading or an opening recital: the base it names, if exactly one base of the set
            hits = _roots_named(L, p, b.title)
            kind = "titled"
            # a reference that names a restatement only by the title it restates ("TO EMPLOYMENT AGREEMENT" for the AMENDED AND
            # RESTATED EMPLOYMENT AGREEMENT) may amend the original instead: it counts only when signed after the restatement
            hits = [q for q in hits if title_matches(b.title, facts[q].instrument) or _initials(facts[q].instrument.title) ==
                    b.title.strip().lower() or (i.executed and facts[q].instrument.executed and i.executed > facts[q].instrument.executed)]
        elif b.parties and L.policy.parties:
            hits = [q for q in _instruments_titled(facts, b.title) if q != p
                    and _parties(facts[q].instrument.parties) == _parties(b.parties)]
            kind = "parties"
        elif b.evidence == "mention" and L.policy.mutual:
            hits = [q for q in _instruments_titled(facts, b.title) if q != p]
            kind = "mutual"
        else:
            continue
        if len(hits) > 1 and i.parties:
            # two instruments with one title (and date): the parties this instrument names for itself tell them apart
            hits = [q for q in hits if _parties(facts[q].instrument.parties) == _parties(i.parties)]
        if len(hits) != 1 or hits[0] not in L.memberships:
            continue
        fam = L.memberships[hits[0]].family
        if kind == "mutual" and not _named_back(L, fam, i):
            continue
        found.setdefault(fam, Membership(p, fam, kind, b.span, hits[0]))
    for cid in i.own_ids:
        bases = [q for q, g in facts.items() if q != p and q in L.memberships and L.memberships[q].family == q and cid in g.instrument.own_ids]
        if len(bases) == 1 and i.kind != "base":
            found.setdefault(bases[0], Membership(p, bases[0], "contract_id", None, bases[0]))
    if not found and L.policy.title_only and i.kind in ("amendment", "notice", "exhibit", "restatement"):
        for b in (*i.base_refs, *i.mentions):
            hits = [q for q in _instruments_titled(facts, b.title) if q != p and q in L.memberships and L.memberships[q].family == q]
            if len(hits) == 1:
                found.setdefault(hits[0], Membership(p, hits[0], "title_only", b.span, hits[0]))
    if len(found) != 1:
        return None
    m = next(iter(found.values()))
    fam_parties = _parties(facts[m.family].instrument.parties)
    if i.parties and fam_parties and _parties(i.parties) != fam_parties:
        return None                       # parties it states for itself are another contract's
    if m.evidence == "titled" and not fam_parties:
        return None                       # a dateless reference needs a base that states its parties
    role = role_of(i, False)
    if m.evidence == "titled" and role not in ROLE_LIMITED and not _parties(i.parties):
        # an instrument that may change any slot (an amendment, a letter) and names its agreement by title alone must also
        # state its own parties, and they must be the agreement's (an unsigned-looking page naming the title is not enough)
        return None

    da, db = i.executed, facts[m.family].instrument.executed
    if m.evidence == "titled" and da and db and da < db:
        return None                       # signed before the agreement it names: another agreement of that title
    return Membership(p, m.family, m.evidence, m.span if m.span is not None else (i.title_span or i.executed_span), m.named, role)


def _named_back(L: Linked, family: str, inst: Instrument) -> bool:
    """An instrument already in ``family`` names ``inst`` by its title, and no other instrument of the set has that title."""
    if inst.title_source != "heading" and inst.kind not in ("notice", "exhibit"):
        return False
    same = [q for q, g in L.facts.items() if _executed(g) and T.norm_title(g.instrument.title) == T.norm_title(inst.title)]
    if len(same) != 1:
        return False
    for q, m in L.memberships.items():
        if m.family != family:
            continue
        for b in L.facts[q].instrument.mentions:
            if title_matches(b.title, inst) and len(_instruments_titled(L.facts, b.title)) == 1:
                return True
        for c in L.facts[q].conditions:
            if T.norm_title(c.title) == T.norm_title(inst.title):
                return True
    return False


# ------------------------------------------------------------------------------------------------ slots
def _slots(L: Linked) -> None:
    for fam in sorted({m.family for m in L.memberships.values()}):
        holders: Dict[str, List[Tuple[str, str]]] = {}
        for p in L.members(fam):
            f = L.facts[p]
            for a in f.assertions:
                # a statement named only by its sentence's subject names a new slot only in the base; elsewhere (a restatement,
                # an order form, a schedule) it may restate an existing slot, never create one
                if a.via in ("caption", "term", "label") or (a.via == "subject" and p == fam):
                    holders.setdefault(a.key, []).append((p, a.clause))
            for t in f.terms:
                holders.setdefault(T.slot_key_of(t.term), []).append((p, t.clause))
            for pr in f.provisions:
                if pr.caption and pr.numbered and f.instrument.kind in ("base", "restatement", "exhibit"):
                    holders.setdefault(T.slot_key_of(pr.caption), []).append((p, pr.clause))
        out: Dict[str, SlotInfo] = {}
        for key, hs in holders.items():
            uniq = tuple(sorted(set(hs)))
            per_doc: Dict[str, set] = {}
            for path, clause in uniq:
                per_doc.setdefault(path, set()).add(clause)
            ambiguous = any(len(c) > 1 for c in per_doc.values())
            out[key] = SlotInfo(key, uniq, ambiguous)
            if ambiguous:
                # two clauses of one instrument share the caption: each clause states its own fact. A reference by name stays
                # ambiguous; a reference by clause number reaches the clause's own slot ("<key> §<clause>")
                for path, clause in uniq:
                    if len(per_doc[path]) > 1:
                        q = qualified_key(key, clause)
                        out[q] = SlotInfo(q, ((path, clause),), False)
        L.slots[fam] = out


def qualified_key(key: str, clause: str) -> str:
    return f"{key} §{clause}"


def slot_of_assertion(L: "Linked", path: str, key: str, clause: str) -> str:
    """The slot an assertion states: its key, or the clause's own slot when the key is shared by two clauses of one instrument."""
    fam = L.family_of(path)
    s = L.slots.get(fam or "", {})
    q = qualified_key(key, clause)
    return q if key in s and s[key].ambiguous and q in s else key


# ------------------------------------------------------------------------------------------------ changes
def _resolve_slot(L: Linked, fam: str, key: str) -> Tuple[Optional[str], str, Tuple[str, ...]]:
    s = L.slots.get(fam, {}).get(key)
    if s is None:
        return None, "no_candidate", ()
    if s.ambiguous:
        return None, "ambiguous", tuple(f"{p}#{c}" for p, c in s.holders)
    return f"slot:{key}", "", ()


def _value_of_target(L: Linked, fam: str, target: str) -> List[TypedValue]:
    """Values the target states (assertions of a slot in member instruments; the value of a change)."""
    if target.startswith("slot:"):
        key = target[5:]
        out = [a.value for p in L.members(fam) for a in L.facts[p].assertions if slot_of_assertion(L, p, a.key, a.clause) == key]
        for r in L.resolved:
            if r.target == target and L.facts[r.path].changes[r.index].value is not None:
                out.append(L.facts[r.path].changes[r.index].value)
        return out
    if target.startswith("change:"):
        path, idx = target[7:].rsplit("#", 1)
        c = L.facts[path].changes[int(idx)]
        return [c.value] if c.value is not None else []
    return []


def _target_of_provision(L: Linked, fam: str, path: str, clause: str, caption: str) -> Tuple[Optional[str], str, Tuple[str, ...]]:
    f = L.facts[path]
    provs = [pr for pr in f.provisions if pr.numbered and pr.clause == clause]
    if len(provs) != 1:
        return None, "no_candidate" if not provs else "ambiguous", tuple(f"{path}#{pr.clause}" for pr in provs)
    pr = provs[0]
    if caption:
        others = [q for q in f.provisions if q.caption and T.slot_key_of(q.caption) == T.slot_key_of(caption) and q.clause != clause]
        if others and not (pr.caption and T.slot_key_of(pr.caption) == T.slot_key_of(caption)):
            return None, "ambiguous", (f"{path}#{clause}", *(f"{path}#{q.clause}" for q in others))
    changes = [i for i, c in enumerate(f.changes) if c.clause == clause]
    if f.instrument.kind in ("amendment",) and changes:
        if len(changes) != 1:
            return None, "ambiguous", tuple(f"change:{path}#{i}" for i in changes)
        return f"change:{path}#{changes[0]}", "", ()
    keys = sorted({a.key for a in f.assertions if a.clause == clause} | ({T.slot_key_of(pr.caption)} if pr.caption else set())
                  | {T.slot_key_of(t.term) for t in f.terms if t.clause == clause})
    if len(keys) != 1:
        return None, "no_candidate" if not keys else "ambiguous", tuple(f"slot:{k}" for k in keys)
    return _resolve_slot(L, fam, slot_of_assertion(L, path, keys[0], clause) if L.family_of(path) == fam else keys[0])


def _member_instrument(L: Linked, fam: str, title: str, date: str, exclude: str) -> Tuple[Optional[str], Tuple[str, ...]]:
    members = [p for p in L.members(fam) if p != exclude]
    if title:
        hits = _instruments_titled(L.facts, title, date, members)
    elif date:
        hits = sorted(p for p in members if L.facts[p].instrument.executed == date)
    else:
        hits = []
    return (hits[0], ()) if len(hits) == 1 else (None, tuple(hits))


def _resolve_change(L: Linked, p: str, idx: int, c: Change) -> None:
    fam = L.family_of(p)
    if fam is None:
        L.unresolved.append(UnresolvedChange(p, idx, "not_member"))
        return
    inst = L.facts[p].instrument
    if inst.kind == "base" and fam == p and c.op != "setref":
        L.unresolved.append(UnresolvedChange(p, idx, "self"))
        return
    named = L.memberships[p].named or fam
    # an amender signed before the instrument it names, or before the family's base, changes nothing (any target kind)
    for anchor in {named, fam} - {p}:
        da, dt = inst.executed, L.facts[anchor].instrument.executed
        if da and dt and da < dt:
            L.unresolved.append(UnresolvedChange(p, idx, "predating", (f"instrument:{anchor}",)))
            return
    tgt: Optional[str] = None
    why, cands = "", ()
    t = c.target
    target_doc = ""
    if t.kind == "slot":
        tgt, why, cands = _resolve_slot(L, fam, t.key)
    elif t.kind == "locator":
        if t.title:
            doc, cands = _member_instrument(L, fam, t.title, t.date, p)
            why = "no_candidate" if not cands else "ambiguous"
            word = T.norm_title(t.title)
            if doc is None and not cands and len(word.split()) == 1 and named != p \
                    and word in T.norm_title(L.facts[named].instrument.title).split():
                doc = named                       # "Clause 3.1 of the Lease": the lease this instrument itself names
        else:
            # a clause number with no instrument: the instrument this amender's own words name, never another one
            doc, why, cands = named, "", ()
            if named == p:
                doc, why = None, "no_candidate"
        if doc is not None and _restated_before(L, doc, inst.executed):
            # whichever form names it, an instrument restated before the amender was signed may have moved its clauses
            doc, why, cands = None, "ambiguous", (f"instrument:{doc}",)
        if doc is not None:
            target_doc = doc
            tgt, why, cands = _target_of_provision(L, fam, doc, t.clause, t.caption)
    elif t.kind == "provision_of":
        doc, cands = _member_instrument(L, fam, t.title, t.date, p)
        why = "no_candidate" if not cands else "ambiguous"
        if doc is not None:
            target_doc = doc
            g = L.facts[doc]
            idxs = [i for i, ch in enumerate(g.changes) if not t.clause or ch.clause == t.clause]
            if len(idxs) > 1 and not t.clause and c.value is not None:
                # "the provision of the instrument signed on <date> ... reads <figure>": only a change stating a figure of the
                # same type (kind, currency or unit) can be meant; still exactly one or nothing
                idxs = [i for i in idxs if g.changes[i].value is not None and _same_type(g.changes[i].value, c.value)]
            if len(idxs) == 1:
                tgt = f"change:{doc}#{idxs[0]}"
            else:
                tgt, why, cands = None, "no_candidate" if not idxs else "ambiguous", tuple(f"change:{doc}#{i}" for i in idxs)
    elif t.kind == "instrument":
        doc, cands = _member_instrument(L, fam, t.title, t.date, p)
        why = "no_candidate" if not cands else "ambiguous"
        if doc is not None:
            target_doc, tgt = doc, f"instrument:{doc}"
    if tgt is None:
        L.unresolved.append(UnresolvedChange(p, idx, why or "no_candidate", tuple(cands)))
        return
    if c.op == "patch" and not tgt.startswith("change:") or c.op in ("set", "relative", "delete", "setref") and not tgt.startswith("slot:"):
        L.unresolved.append(UnresolvedChange(p, idx, "target_kind", (tgt,)))
        return
    if target_doc:
        da, dt = inst.executed, L.facts[target_doc].instrument.executed
        if da and dt and da < dt:
            L.unresolved.append(UnresolvedChange(p, idx, "predating", (tgt,)))
            return
    if c.old is not None:
        stated = _value_of_target(L, fam, tgt)
        if not any(compare(c.old, v) is Comparison.EQUAL for v in stated):
            L.unresolved.append(UnresolvedChange(p, idx, "old_value_mismatch", (tgt,)))
            return
    if c.form == "relative_to" and c.delta is not None:
        prior = _prior_value(L, fam, tgt, p)
        if prior is None or not _applies(prior, c.delta, c.value):
            L.unresolved.append(UnresolvedChange(p, idx, "inconsistent_figures", (tgt,)))
            return
    ref = ""
    if c.op == "setref":
        if c.ref is None:
            L.unresolved.append(UnresolvedChange(p, idx, "no_candidate"))
            return
        r, why, cands = _resolve_slot(L, fam, c.ref.key)
        if r is None or r == tgt:
            L.unresolved.append(UnresolvedChange(p, idx, why or "self", tuple(cands)))
            return
        ref = r
    L.resolved.append(ResolvedChange(p, idx, tgt, ref))


def _prior_value(L: Linked, fam: str, tgt: str, amender: str) -> Optional[TypedValue]:
    """The value of slot ``tgt`` in force immediately before ``amender`` was signed, from the chain resolved so far (changes are
    resolved in signing order): the latest earlier set (or patch with a value) of the slot; with no earlier change, the value
    every base and restatement statement of the slot agrees on. ``None`` when no single value is established (a relative,
    reference, deletion or patch-less step, disagreeing statements, or nothing)."""
    when = L.facts[amender].instrument.executed
    earlier = []
    for r in L.resolved:
        if r.path == amender:
            continue
        d = L.facts[r.path].instrument.executed
        if not d or not when or d > when:
            continue
        ch = L.facts[r.path].changes[r.index]
        if r.target == tgt or (r.target.startswith("change:") and _patches_slot(L, r.target, tgt)):
            earlier.append((d, r.path, r.index, ch))
    if earlier:
        d, _, _, ch = max(earlier, key=lambda x: (x[0], x[1], x[2]))
        same_day = [x for x in earlier if x[0] == d]
        if len({x[3].value.value_key().__repr__() if x[3].value else None for x in same_day}) != 1:
            return None
        return ch.value if ch.op in ("set", "patch") else None
    key = tgt[5:] if tgt.startswith("slot:") else ""
    vals = [a.value for q in L.members(fam) if L.facts[q].instrument.kind in ("base", "restatement")
            and (not when or not L.facts[q].instrument.executed or L.facts[q].instrument.executed <= when)
            for a in L.facts[q].assertions if slot_of_assertion(L, q, a.key, a.clause) == key]
    if not vals or any(compare(v, vals[0]) is not Comparison.EQUAL for v in vals):
        return None
    return vals[0]


def _patches_slot(L: Linked, target: str, slot: str) -> bool:
    path, idx = target[7:].rsplit("#", 1)
    return any(r.path == path and r.index == int(idx) and r.target == slot for r in L.resolved)


def _applies(base: TypedValue, pct: TypedValue, result: Optional[TypedValue]) -> bool:
    """``base`` changed by ``pct`` percent is exactly ``result`` (same kind, currency or unit)."""
    from decimal import Decimal
    if result is None or base.kind is not result.kind or pct.kind.value != "percent":
        return False
    factor = (Decimal(100) + Decimal(pct.amount)) / Decimal(100)
    if base.kind.value == "money":
        return base.currency == result.currency and Decimal(base.amount_minor) * factor == Decimal(result.amount_minor)
    if base.kind.value in ("duration", "percent"):
        return getattr(base, "unit", None) == getattr(result, "unit", None) and Decimal(base.amount) * factor == Decimal(result.amount)
    if base.kind.value == "count":
        return Decimal(base.n) * factor == Decimal(result.n)
    return False


def _restated_before(L: Linked, path: str, when: str) -> bool:
    """A restatement of ``path`` (a resolved restate change) signed on or before ``when``: clause numbers of ``path`` may have
    moved."""
    for r in L.resolved:
        c = L.facts[r.path].changes[r.index]
        if c.op == "restate" and r.target == f"instrument:{path}":
            d = L.facts[r.path].instrument.executed
            if not when or not d or d <= when:
                return True
    return False


def _changes(L: Linked) -> None:
    # patches resolve against other members' changes, so read them in a fixed order (by signing date, then path)
    order = sorted(L.facts, key=lambda q: (L.facts[q].instrument.executed or "9999", q))
    for p in order:
        before = len(L.resolved)
        for idx, c in enumerate(L.facts[p].changes):
            _resolve_change(L, p, idx, c)
        _one_value_per_slot(L, p, before)


def _one_value_per_slot(L: Linked, p: str, start: int) -> None:
    """Two provisions of one instrument that give one slot different values: which one holds cannot be told, so both are
    unresolved (``ambiguous``), never two verified changes."""
    mine = L.resolved[start:]
    by_target: Dict[str, List[ResolvedChange]] = {}
    for r in mine:
        if L.facts[p].changes[r.index].op in ("set", "relative", "delete", "setref"):
            by_target.setdefault(r.target, []).append(r)
    bad = set()
    for tgt, rs in by_target.items():
        vals = {repr(L.facts[p].changes[r.index].value.value_key()) if L.facts[p].changes[r.index].value else
                L.facts[p].changes[r.index].op for r in rs}
        if len(rs) > 1 and len(vals) > 1:
            bad.update(id(r) for r in rs)
            for r in rs:
                L.unresolved.append(UnresolvedChange(p, r.index, "ambiguous", (tgt,)))
    if bad:
        L.resolved[start:] = [r for r in mine if id(r) not in bad]


# ------------------------------------------------------------------------------------------------ conditions, precedence, registers
def _conditions(L: Linked) -> None:
    for p in sorted(L.memberships):
        f = L.facts[p]
        fam = L.memberships[p].family
        for ci, cond in enumerate(f.conditions):
            notices = [q for q in _instruments_titled(L.facts, cond.title) if q != p and L.family_of(q) == fam]
            if len(notices) != 1:
                L.unresolved_conditions.append((p, ci, "no_notice" if not notices else "ambiguous"))
                continue
            sats = [i for i, s in enumerate(L.facts[notices[0]].satisfactions) if title_matches(s.names_title, f.instrument)]
            if len(sats) != 1:
                L.unresolved_conditions.append((p, ci, "not_satisfied" if not sats else "ambiguous"))
                continue
            L.conditions.append(ConditionLink(p, ci, notices[0], sats[0]))


def _statements(L: Linked) -> None:
    """A value an amending instrument of the family states with no change wording, for a slot of the family: it may be a
    change that no rule reads, so it is recorded as unread and the instrument's coverage is partial."""
    for p in sorted(L.memberships):
        fam = L.memberships[p].family
        slots = L.slots.get(fam, {})
        for i, s in enumerate(L.facts[p].statements):
            # the subject is a slot, or names one ("the Monthly Fee for Site B", "the Monthly Fees"): it may change that slot
            words = f" {_singular(s.key)} "
            hit = s.key if s.key in slots else next((k for k in sorted(slots) if "§" not in k and f" {_singular(k)} " in words), None)
            if hit is not None:
                L.unread_statements.append((p, i, hit))


def _singular(key: str) -> str:
    """Each word of a key in a singular form ("monthly fees" -> "monthly fee", "penalties" -> "penalty"), so a subject in the
    plural names the same slot."""
    out = []
    for w in key.split():
        if len(w) > 4 and w.endswith("ies"):
            w = w[:-3] + "y"
        elif len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
            w = w[:-1]
        out.append(w)
    return " ".join(out)


def _precedence(L: Linked) -> None:
    for p in sorted(L.memberships):
        fam = L.memberships[p].family
        for i, pr in enumerate(L.facts[p].precedences):
            if pr.kind != "ranked":
                L.precedences.append(PrecedenceLink(p, i))
                continue
            doc, _ = _member_instrument(L, fam, pr.higher, "", p)
            if doc is not None:
                L.precedences.append(PrecedenceLink(p, i, doc, p))


def _registers(L: Linked) -> None:
    for p, f in sorted(L.facts.items()):
        for i, e in enumerate(f.register_entries):
            hits = sorted(q for q in L.facts if q != p and (q.split("/")[-1].startswith(e.listed + "_") or q.split("/")[-1].startswith(e.listed + "-")
                                                            or title_matches(e.listed, L.facts[q].instrument)))
            if len(hits) == 1 and L.facts[hits[0]].instrument.executed == e.date:
                L.registers.append(RegisterLink(p, i, hits[0]))


def offer_view(L: Linked) -> Linked:
    """The family view the sentence proposer and its verifier (:mod:`.proposals`) read: a member by a dateless title (``titled``)
    is an established member like a dated one, and a member with a limited role (a part, a subsidiary instrument, a notice) is
    left out: it changes only the slots it names, which the scope's fail-closed reading withholds, so none of its sentences is
    offered as a possible change of every slot of the same kind."""
    import dataclasses
    ms: Dict[str, Membership] = {}
    for p, m in L.memberships.items():
        if m.family != p and m.evidence in ESTABLISHED and m.role in ROLE_LIMITED:
            continue
        ms[p] = dataclasses.replace(m, evidence="dated") if m.evidence == "titled" else m
    return dataclasses.replace(L, memberships=ms)


#: Wording that computes one figure from others: "calculated as", "equal to", "8 times", "multiplied by", "plus", "less", "x",
#: "per cent of" … (a general drafting form of a derived figure, wherever its sentence stands).
_DERIVES = re.compile(r"\b(?:calculated|computed|determined|derived|equals?\s+to|equals|equivalent\s+to|times|multiplied|"
                      r"plus|minus|less|x|per\s*cent\s+of|percent\s+of|percentage\s+of|aggregate\s+of|sum\s+of|product\s+of|"
                      r"proportion\s+of|pro\s+rata)\b|[\u00d7%]", re.I)
#: A sentence that derives "this amount" / "such fee" / "the foregoing" speaks of the figure its clause has just stated.
_ANAPHOR = re.compile(r"^\W*(?:this|such|that|the\s+said|the\s+foregoing|the\s+above)\s*(?:amount|sum|fee|figure|rate|price|"
                      r"charge|payment|value|percentage|number|quantity|period)?\b", re.I)


#: A clause's own number and caption before its first sentence ("1.3 CALCULATION: ").
_CLAUSE_LEAD = re.compile(r"\s*(?:[0-9]+(?:\.[0-9]+)*\.?\s+)?(?:[A-Z][A-Z0-9 &/'\-]*[:.\u2013\u2014-]\s+)?")


def _named(w: str, keys: Sequence[str]) -> List[str]:
    return [k for k in keys if f" {k} " in w]


def derived_inputs(L: Linked) -> List[Tuple[str, str, str, Span]]:
    """``(family, derived slot, input slot, statement span)``: a figure of the family may be computed from another slot, so a
    change to the input reaches the derived figure through closure (``core.derived_from``). Two general drafting forms, read in
    every member of the family:

    * a statement of a slot whose own sentence also names another slot ("Monthly Fee USD 20,000, being 8 times the Day Rate";
      "the Interest Rate is the Reference Rate plus the Margin");
    * a derivation sentence anywhere in a clause (:data:`_DERIVES`): the slots it names before the derivation wording are
      derived from the slots it names after it ("1.3 FEE CALCULATION: The Monthly Fee is calculated as 8 times the Day
      Rate"), and a sentence that opens with "this amount", "such fee", "the foregoing" (:data:`_ANAPHOR`) derives the figures
      its clause stated before it ("The Monthly Fee is USD 20,000. This amount is calculated as eight times the Day Rate").

    Only a figure recomputed by a registered transformation (a set by reference, the resolver's setref) follows such a change;
    any other derived figure is withheld while an input changes."""
    out: List[Tuple[str, str, str, Span]] = []

    def add(fam: str, derived: str, k: str, span: Span) -> None:
        if k == derived or f" {k} " in f" {derived} ":
            return            # the slot itself, or a word of its own name ("Fee" in "Monthly Fee")
        out.append((fam, derived, k, span))
    for fam in sorted({m.family for m in L.memberships.values()}):
        keys = [k for k in L.slots.get(fam, {}) if "§" not in k]
        if len(keys) < 2:
            continue
        for q in L.members(fam):
            f = L.facts[q]
            if f.instrument.kind in ("base", "restatement"):
                for a in f.assertions:
                    w = f" {T.norm(a.span.quote)} "
                    for k in _named(w, keys):
                        if not f" {k} " in f" {T.norm(a.label)} ":
                            add(fam, slot_of_assertion(L, q, a.key, a.clause), k, a.span)
            for pr in f.provisions:
                body = pr.span.quote
                if not _DERIVES.search(body):
                    continue
                for s, e, sent in T.sentences(body, pr.span.start):
                    m = _DERIVES.search(sent)
                    if m is None:
                        continue
                    span = Span(pr.span.path, pr.span.sha256, s, e, sent)
                    after = _named(f" {T.norm(sent[m.end():])} ", keys)
                    if not after:
                        continue
                    if _ANAPHOR.match(sent[_CLAUSE_LEAD.match(sent).end():]):
                        # the figures its clause stated before it; failing those, both the clause's own caption and the
                        # figures of the nearest clause before it that stated one ("1.3 CALCULATION: Such fee equals …")
                        derived = [slot_of_assertion(L, q, a.key, a.clause) for a in f.assertions
                                   if a.clause == pr.clause and a.span.start < s]
                        if not derived:
                            cap = T.norm(pr.caption)
                            before = [a for a in f.assertions if a.span.start < pr.span.start]
                            last = max((a.span.start for a in before), default=None)
                            near = next((a.clause for a in before if a.span.start == last), None)
                            derived = [slot_of_assertion(L, q, a.key, a.clause) for a in before if a.clause == near] + \
                                ([cap] if cap in keys else [])
                    else:
                        derived = _named(f" {T.norm(sent[:m.start()])} ", keys)
                    for d in derived:
                        for k in after:
                            add(fam, d, k, span)
    seen, uniq = set(), []
    for x in sorted(out, key=lambda x: (x[0], x[1], x[2], x[3].path, x[3].start)):
        if (x[0], x[1], x[2]) not in seen:
            seen.add((x[0], x[1], x[2]))
            uniq.append(x)
    return uniq


def family_dollars(L: Linked) -> Dict[str, str]:
    """Per member path that writes a bare ``$``: the currency it stands for, when the family's documents name exactly one currency
    and that currency is written with a bare ``$`` (USD, AUD, CAD, …). Any other family (none named, several, or one that is
    not a dollar) gets nothing, so its bare ``$`` amounts stay without a value (task 4: the family's stated currency, or
    withheld)."""
    from runtime_contracts.graph.typed_value import DOLLAR_CURRENCIES
    out: Dict[str, str] = {}
    for fam in sorted({m.family for m in L.memberships.values()}):
        members = L.members(fam)
        named = {c for q in members for c in L.facts[q].currencies}
        if len(named) != 1:
            continue
        cur = next(iter(named))
        if cur not in DOLLAR_CURRENCIES:
            continue
        for q in members:
            if L.facts[q].bare_dollar:
                out[q] = cur
    return out


def dollar_conflicts(L: Linked) -> List[str]:
    """Families whose bare ``$`` was read as a currency the family, as linked now, does not name as its only currency (a reader
    scope can join documents that were read in another set): every figure of such a family is withheld."""
    bad = []
    for fam in sorted({m.family for m in L.memberships.values()}):
        members = L.members(fam)
        used = {L.facts[q].dollar for q in members if L.facts[q].dollar}
        named = {c for q in members for c in L.facts[q].currencies}
        if used and (len(used) > 1 or named != used):
            bad.append(fam)
    return bad


def link(facts: Sequence[DocumentFacts], policy: Optional[LinkPolicy] = None) -> Linked:
    """Link the documents of one set (a registration, or later a reader scope). Deterministic in any input order."""
    L = Linked({f.document_path: f for f in sorted(facts, key=lambda f: f.document_path)}, policy or LinkPolicy())
    _membership(L)
    _slots(L)
    _changes(L)
    _conditions(L)
    _statements(L)
    _precedence(L)
    _registers(L)
    return L
