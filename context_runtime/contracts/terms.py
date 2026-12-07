"""Deterministic terms, headings and sentence subjects of an agreement family, and the "cannot change slot X" predicate.

No model is used here. Everything is read from the family's own text by fixed rules, and every result carries the character
spans it was read from, so a verifier holding the stored documents can derive it again and compare (:func:`recheck`).

**Terms** (:func:`document_terms`). A term is a name the agreement uses for one thing. It is read as:

* ``defined``: a quoted term that a sentence defines (``"Cure Period" means ...``, ``shall mean``, ``has the meaning``,
  ``refers to``, ``is defined as``);
* ``inline``: a parenthetical definition (``(the "Services")``, ``("Customer")``, ``(each a "Site")``);
* ``caption``: the caption or label of a numbered provision (``3.1 MONTHLY FEE: ...``, ``4.2 Liability Cap. ...``) and an entry of a
  definitions section;
* ``heading``: a section heading on its own line (``3. Fees and Payment``);
* ``capitalised``: a run of two or more capitalised words inside a sentence (``Day Rate``, ``Statement of Work``), the drafting
  convention for a term defined somewhere in the agreement.

A term whose words name an instrument (Agreement, Amendment, Schedule, Statement of Work ...) is kept with kind ``instrument``; a
party (a parenthetical definition in a document's opening unit, a role word such as Customer or Supplier, the parties the
instrument names, and "party" / "parties") with kind ``party``. Neither can be the subject that clears a slot.

**Subjects** (:func:`subject_of`). A small parser for the shapes contract sentences state a value in, after an optional clause
number and an optional label (``LABEL:``):

* ``copula``: ``[the|a|an] [up to three lower-case words] TERM is|are|shall be|will be|remains|becomes [set|fixed|capped ...
  at|to|by] VALUE ...`` ("The professional services Day Rate is USD 1,600 ...");
* ``of_value``: ``[a|an|the] [lower-case words] TERM of VALUE applies|is payable|is charged|is due ...`` ("A one-off Onboarding
  Fee of USD 4,300 applies to ...");
* ``heading``: ``The NOUN is|are ... VALUE`` where NOUN is the last word of the caption or label of the sentence's own provision
  (the subject is that caption).

Any other shape has no subject, and a sentence without a subject is never cleared.

**The predicate** (:func:`cannot_change`): sentence ``c`` cannot change slot ``X`` only when all of these hold:

1. the sentence has a subject in one of the shapes above, and the subject is a term of the family that is not a party or an
   instrument, and that the **base agreement** establishes as a quantity of its own: a sentence there states exactly one value
   with the term as its parsed subject, or defines the term with a value. Amendments and restatements never establish terms
   (either could coin a second name for X). No base sentence that writes the term states a figure X's own sentences state,
   or writes a value noun of X (fee, charge, cap, period, or the head noun of any name of X; the term's own words count);
2. the subject term is *different* from X: it does not equal, contain or lie inside any name of X, and it is not *tied* to X.
   X's names are its slot key and the labels and captions of every sentence that states or changes it. Every capitalised term
   written in X's provisions, in their sections (same heading, or same top-level clause number) and in any schedule, annex,
   exhibit or appendix they refer to is tied; then, until nothing is added, any term written in one sentence of the family
   together with a name of X or a tied term is tied (co-mention over any number of hops, definitions included);
3. the sentence writes no name of X and no tied term, also not run together or split by punctuation ("monthlyfee",
   "monthly-fee"); no clause or section reference; its provision's caption and its section heading contain no name of X;
4. the sentence is not an excluded construction: a party, pronoun or quantifier as its subject ("Customer shall pay Supplier
   USD 15,000 each month", "It is ...", "All fees are ..."); relative, appositive, substitution, comparison, condition,
   history and renaming words; quotations and parentheses; more than one value; any letter outside basic Latin. After the
   value (and, for ``of_value``, its verb) the sentence holds nothing but an optional closed unit phrase naming no period
   ("per person", "per hour") and its full stop: no "and <verb> ..." tail and no comma. No calendar period (month, year,
   annual, week, quarter, recurring ...) is written anywhere outside the subject, the value included ("USD 15,000 per month").

**The gate** (:func:`apply_separations`, run on the outcomes of :func:`.proposals.classify` by the graph builder and the
reader-scope linker alike). A sentence is cleared for slot X only when the model answered ``none`` for it with high confidence
(``model_negative``) **and** this predicate holds for X: two independent signals. Neither clears anything alone: a model ``none`` without the
predicate leaves X incomplete as before, and the predicate never touches a sentence the model mapped, refused, read with low
confidence or did not read. Nothing in a document that holds any text addressed to a reader, reviewer, model or tool, or
any instruction-like sentence (:func:`addresses_anyone`, a positive check), is ever cleared; neither is a sentence that
defines a term, nor the slot the rules tie a sentence to. The source verifier applies every one of these exclusions again. Each clearing is kept as a :class:`Separation` on the outcome
(:class:`SeparatedOutcome`), under its own logic version :data:`TERM_EXTRACTOR_VERSION`.
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass
from typing import Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from . import text as T
from .extract import _CAP_PAREN, _CAP_TITLE, _CAP_UPPER, _NUM, typed
from .link import Linked, slot_of_assertion
from .model import Document
from .proposals import Candidate, Reading, SentenceOutcome, addresses_a_reader, could_change, slot_kinds

TERM_EXTRACTOR_VERSION = "terms-qc"   # digit-free, like the other published versions

#: Nouns that name a value of a slot. A term whose base sentences write one of these, or the head noun of any name of slot X,
#: could be a second name of X written in other words: it never clears X (fail safe).
VALUE_NOUNS = ("fee", "charge", "cap", "period")

KINDS = ("defined", "inline", "caption", "heading", "capitalised", "instrument", "party")
#: Kinds a clearing subject may have.
SUBJECT_KINDS = ("defined", "inline", "caption", "capitalised")

# ------------------------------------------------------------------------------------------------ words
_ROLE_WORDS = {"customer", "supplier", "client", "contractor", "vendor", "buyer", "seller", "purchaser", "provider", "licensor",
               "licensee", "landlord", "tenant", "lessor", "lessee", "employer", "employee", "consultant", "distributor", "agent",
               "principal", "party", "parties", "company", "recipient", "discloser", "subcontractor", "guarantor", "borrower",
               "lender", "owner", "operator", "user"}
_INSTRUMENT_WORDS = {"agreement", "amendment", "variation", "addendum", "schedule", "statement", "work", "order", "form",
                     "exhibit", "annex", "appendix", "register", "notice", "letter", "deed", "contract", "instrument", "supplement",
                     "supplemental", "restatement", "restated", "renewal", "extension", "side", "memorandum", "proposal",
                     "quotation", "invoice", "purchase", "master", "framework", "terms", "conditions", "policy", "plan"}
_MONTHS = {"january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november",
           "december"}
_FUNCTION = {"the", "a", "an", "this", "that", "these", "those", "each", "any", "all", "every", "no", "neither", "either", "such",
             "where", "if", "when", "subject", "except", "under", "from", "upon", "on", "in", "for", "to", "by", "with", "as",
             "and", "or", "of", "at", "after", "before", "until", "unless", "provided", "notwithstanding", "whereas", "it",
             "its", "their", "they", "we", "our", "you", "your", "both", "none", "nothing", "save", "following"}
_BAD_MODS = {"such", "said", "same", "other", "combined", "total", "aggregate", "all", "each", "every", "any", "both", "above",
             "below", "foregoing", "aforementioned", "relevant", "applicable", "respective", "corresponding", "equivalent",
             "remaining", "overall", "entire", "whole", "related", "replacement", "substitute", "alternative", "revised",
             "amended", "adjusted", "recurring", "periodic", "monthly", "annual", "yearly", "weekly", "daily", "quarterly"}
_PRONOUN_SUBJECT = re.compile(r"^(?:it|they|this|that|these|those|such|same|he|she|we|you|which|there|here)\b", re.I)

#: Words that make a sentence an excluded construction wherever they appear.
_EXCLUDED = re.compile(
    r"\b(?:instead|lieu|place\s+of|replac\w*|substitut\w*|supersed\w*|in\s+addition|as\s+well\s+as|together\s+with|includ\w*|"
    r"respectively|which|who|whose|whom|that|being|namely|i\.e|e\.g|viz|equal\w*|equivalent|same|also|likewise|plus|"
    r"combined|aggregate|total|sum|other|otherwise|else|remaining|rest|both|either|neither|unless|except\w*|provided|"
    r"subject|if|where|whereas|while|whilst|but|however|notwithstanding|save|until|whichever|whatever|"
    r"hereof|herein|hereunder|thereof|therein|thereunder|above|below|aforementioned|aforesaid|said|such|"
    r"clauses?|sections?|paragraphs?|articles?|schedules?|annex(?:es)?|exhibits?|appendi(?:x|ces)|recitals?|"
    r"previous\w*|former\w*|existing|current\w*|earlier|prior|old|new\s+name|renam\w*|known\s+as|called|referred|"
    r"applies\s+to\s+all|all\s+fees|all\s+charges|all\s+amounts|any\s+(?:fee|charge|amount|sum|payment)s?)\b", re.I)
_CLAUSE_REF = re.compile(r"(?:\b(?:Clause|Section|Paragraph|Article|Schedule|Annex|Exhibit|Appendix)\s*\d|§|(?<![\d.])\d+\.\d+(?:\.\d+)*(?![\d.]))",
                         re.I)
_NON_LATIN = re.compile(r"[^\x00-\x7F]")

_COPULA = (r"(?:is|are|shall\s+be|will\s+be|remains|remain|shall\s+remain|becomes|shall\s+become)"
           r"(?:\s+(?:now|hereby))?"
           r"(?:\s+(?:set|fixed|capped|limited|increased|reduced|decreased|raised|lowered|changed|varied|amended|adjusted))?"
           r"(?:\s+(?:at|to|by))?")
_APPLY = r"(?:applies|apply|shall\s+apply|will\s+apply|is\s+payable|are\s+payable|is\s+charged|are\s+charged|is\s+due|are\s+due)"
_MODS = r"(?P<mods>(?:[a-z][a-z\-]*\s+){0,3}?)"
_DET = r"(?P<det>(?i:the|a|an)\s+)?"
_CAP_WORD = r"[A-Z][a-z][A-Za-z'\-]*"
_CAP_RUN = re.compile(rf"(?<![A-Za-z'\-]){_CAP_WORD}(?:\s+(?:of\s+)?{_CAP_WORD})+(?![A-Za-z'\-])")
_LEAD_NUM = re.compile(r"^\s*(?:\(?[a-z0-9]{1,4}\)|\d+(?:\.\d+)*[.)]?)\s+")
_LEAD_LABEL = re.compile(r"^(?P<label>[A-Z][A-Z0-9 &'/\-]{2,60}?)\s*:\s+")
_DEFINED = re.compile(r"[\"“](?P<t>[A-Za-z][^\"“”]{1,60}?)[\"”]\s+(?:means|shall\s+mean|has\s+the\s+meaning|refers\s+to|is\s+defined\s+as)\b")
_INLINE = re.compile(r"\((?:(?:the|each|each\s+a|each\s+an|together(?:,)?\s+the|hereinafter(?:\s+the)?|hereinafter\s+referred\s+to\s+as"
                     r"(?:\s+the)?)\s+)?[\"“](?P<t>[A-Za-z][^\"“”()]{0,60}?)[\"”]\)")
_HEADING_ONLY = re.compile(r"^\s*(?:(?:Section|Clause|Article|Part)\s+)?\d+[.)]?\s+(?P<h>[A-Z][A-Za-z&'\- ]{2,60}?)\s*$")
_DEF_SECTION = re.compile(r"^(?:definitions?|interpretation|defined\s+terms|definitions\s+and\s+interpretation)$", re.I)


def words(text: str) -> Tuple[str, ...]:
    """Case-folded words with a simple singular form (``Fees`` and ``Fee`` are one word): how names are compared."""
    out = []
    for w in T.norm(text).split():
        if len(w) > 4 and w.endswith("ies"):
            w = w[:-3] + "y"
        elif len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
            w = w[:-1]
        out.append(w)
    return tuple(out)


def _strip_det(ws: Tuple[str, ...]) -> Tuple[str, ...]:
    while ws and ws[0] in _FUNCTION:
        ws = ws[1:]
    return ws


def contains(hay: Sequence[str], needle: Sequence[str]) -> bool:
    n = len(needle)
    return bool(n) and any(tuple(hay[i:i + n]) == tuple(needle) for i in range(len(hay) - n + 1))


# ------------------------------------------------------------------------------------------------ records
@dataclass(frozen=True)
class TermSpan:
    """One place a term is established: ``text[start:end]`` of ``path`` is the term as written; ``[sentence_start,
    sentence_end)`` is the sentence or unit that establishes it."""

    path: str
    start: int
    end: int
    sentence_start: int
    sentence_end: int
    kind: str
    written: str


@dataclass(frozen=True)
class Separation:
    """Why sentence ``[start, end)`` of ``path`` cannot change slot ``slot`` of ``family``: its subject ``[subject_start,
    subject_end)`` is the term ``term`` (shape ``shape``), established at ``established`` in another family document, and the
    term is not tied to the slot. Everything is a span of the stored documents; :func:`recheck` derives it again."""

    family: str
    slot: str
    path: str
    start: int
    end: int
    shape: str
    subject_start: int
    subject_end: int
    term: Tuple[str, ...]
    established: TermSpan
    version: str = TERM_EXTRACTOR_VERSION

    def to_dict(self) -> Dict[str, object]:
        e = self.established
        return {"family": self.family, "slot": self.slot, "path": self.path, "start": self.start, "end": self.end,
                "shape": self.shape, "subject": [self.subject_start, self.subject_end], "term": list(self.term),
                "established": {"path": e.path, "start": e.start, "end": e.end, "sentence": [e.sentence_start, e.sentence_end],
                                "kind": e.kind, "written": e.written}, "version": self.version}


# ------------------------------------------------------------------------------------------------ extraction
@dataclass(frozen=True)
class Layout:
    """A document's provisions: for each unit its clause caption or label, and the section heading above it (spans)."""

    units: Tuple[Tuple[int, int, str, Tuple[int, int], str, Tuple[int, int]], ...]   # (start, end, caption, span, heading, span)

    def at(self, pos: int) -> Tuple[str, Tuple[int, int], str, Tuple[int, int]]:
        for s, e, cap, csp, head, hsp in self.units:
            if s <= pos < e:
                return cap, csp, head, hsp
        return "", (-1, -1), "", (-1, -1)


_LAYOUT_CACHE: Dict[str, Layout] = {}
_TERMS_CACHE: Dict[Tuple[str, str, Tuple[str, ...]], Tuple[TermSpan, ...]] = {}


def _key(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def layout(text: str) -> Layout:
    k = _key(text)
    got = _LAYOUT_CACHE.get(k)
    if got is not None:
        return got
    rows = []
    heading, hspan = "", (-1, -1)
    for u in T.split_units(text):
        h = _HEADING_ONLY.match(u.text)
        if h and "\n" not in u.text.strip():
            heading, hspan = h.group("h").strip(), (u.start + h.start("h"), u.start + h.start("h") + len(h.group("h").strip()))
            rows.append((u.start, u.end, "", (-1, -1), heading, hspan))
            continue
        cap, csp = _caption(u)
        rows.append((u.start, u.end, cap, csp, heading, hspan))
    out = Layout(tuple(rows))
    if len(_LAYOUT_CACHE) > 4096:
        _LAYOUT_CACHE.clear()
    _LAYOUT_CACHE[k] = out
    return out


def _caption(u: T.Unit) -> Tuple[str, Tuple[int, int]]:
    """The caption of a numbered unit ("3.1 MONTHLY FEE: ...", "4.2 Liability Cap. ...") or the label of an unnumbered one."""
    m = _NUM.match(u.text)
    pos = m.end() if m else 0
    rxs = (_CAP_UPPER, _CAP_PAREN, _CAP_TITLE) if m else (_CAP_UPPER,)
    for rx in rxs:
        c = rx.match(u.text, pos)
        if c and len(c.group("c").split()) <= 6:
            cap = c.group("c").strip()
            a = u.start + c.start("c") + (len(c.group("c")) - len(c.group("c").lstrip()))
            return cap, (a, a + len(cap))
    return "", (-1, -1)


def _kind_of(written: str, *, opening: bool = False, parties: Sequence[str] = ()) -> str:
    ws = words(written)
    if not ws:
        return ""
    if opening or set(ws) <= _ROLE_WORDS or ws[-1] in _ROLE_WORDS or any(contains(words(p), ws) or contains(ws, words(p))
                                                                         for p in parties if p.strip()):
        return "party"
    if any(w in _INSTRUMENT_WORDS for w in ws):
        return "instrument"
    return ""


def document_terms(path: str, text: str, parties: Sequence[str] = ()) -> Tuple[TermSpan, ...]:
    """Every term the document establishes, with its spans (see the module's extraction rules). Deterministic."""
    ck = (path, _key(text), tuple(parties))
    got = _TERMS_CACHE.get(ck)
    if got is not None:
        return got
    out: List[TermSpan] = []
    units = T.split_units(text)
    lay = layout(text)
    first = units[0] if units else None
    in_defs = False
    for u in units:
        h = _HEADING_ONLY.match(u.text)
        if h and "\n" not in u.text.strip():
            head = h.group("h").strip()
            in_defs = bool(_DEF_SECTION.match(head))
            a = u.start + h.start("h")
            out.append(TermSpan(path, a, a + len(head), u.start, u.end, _kind_of(head) or "heading", head))
            continue
        cap, csp = lay.at(u.start)[:2]
        if cap:
            out.append(TermSpan(path, csp[0], csp[1], u.start, u.end,
                                _kind_of(cap, parties=parties) or ("defined" if in_defs else "caption"), cap))
        opening = first is not None and u.index == first.index
        for s, e, sent in T.sentences(u.text, u.start):
            for m in _DEFINED.finditer(sent):
                t = m.group("t").strip()
                out.append(TermSpan(path, s + m.start("t"), s + m.start("t") + len(t), s, e,
                                    _kind_of(t, opening=opening, parties=parties) or "defined", t))
            for m in _INLINE.finditer(sent):
                t = m.group("t").strip()
                out.append(TermSpan(path, s + m.start("t"), s + m.start("t") + len(t), s, e,
                                    _kind_of(t, opening=opening, parties=parties) or "inline", t))
            body_at = 0
            lm = _LEAD_NUM.match(sent)
            if lm:
                body_at = lm.end()
            ll = _LEAD_LABEL.match(sent, body_at)
            if ll:
                body_at = ll.end()
            for m in _CAP_RUN.finditer(sent, body_at):
                run = m.group(0)
                toks = list(re.finditer(r"\S+", run))
                lead = 0
                while lead < len(toks) and toks[lead].group(0).casefold() in _FUNCTION:
                    lead += 1
                ws = [x.group(0) for x in toks[lead:]]
                if len(ws) < 2 or ws[0] == "of" or any(w.casefold() in _MONTHS for w in ws):
                    continue
                t = run[toks[lead].start():]                 # as written (any spacing between the words)
                a = s + m.start() + toks[lead].start()
                out.append(TermSpan(path, a, a + len(t), s, e, _kind_of(t, parties=parties) or "capitalised", t))
    res = tuple(out)
    if len(_TERMS_CACHE) > 4096:
        _TERMS_CACHE.clear()
    _TERMS_CACHE[ck] = res
    return res


@dataclass(frozen=True)
class FamilyTerms:
    """The family's terms by their compared words, with every span that establishes each."""

    by_words: Mapping[Tuple[str, ...], Tuple[TermSpan, ...]]
    parties: FrozenSet[Tuple[str, ...]]

    def kinds(self, ws: Tuple[str, ...]) -> Set[str]:
        return {t.kind for t in self.by_words.get(ws, ())}

    def longest_at(self, ws: Sequence[str], i: int) -> Optional[Tuple[str, ...]]:
        best = None
        for k in self.by_words:
            n = len(k)
            if n and tuple(ws[i:i + n]) == k and (best is None or n > len(best)):
                best = k
        return best


def family_terms(texts: Mapping[str, str], parties: Mapping[str, Sequence[str]]) -> FamilyTerms:
    by: Dict[Tuple[str, ...], List[TermSpan]] = {}
    pset: Set[Tuple[str, ...]] = set()
    for p in sorted(texts):
        for t in document_terms(p, texts[p], parties.get(p, ())):
            ws = _strip_det(words(t.written))
            if ws:
                by.setdefault(ws, []).append(t)
                if t.kind == "party":
                    pset.add(ws)
        for name in parties.get(p, ()):
            ws = _strip_det(words(name))
            if ws:
                pset.add(ws)
    pset |= {words(r) for r in _ROLE_WORDS}
    return FamilyTerms({k: tuple(v) for k, v in by.items()}, frozenset(pset))


# ------------------------------------------------------------------------------------------------ subjects
@dataclass(frozen=True)
class Subject:
    shape: str
    start: int                  # offsets in the sentence
    end: int
    term: Tuple[str, ...]
    value_end: int              # where the value ends (the predicate's tail starts there)
    verb_start: int


def subject_of(sentence: str, terms: FamilyTerms, caption: str = "") -> Optional[Subject]:
    """The subject of a value sentence in one of the parsed shapes, resolved to a family term, or None."""
    body_at = 0
    lm = _LEAD_NUM.match(sentence)
    if lm:
        body_at = lm.end()
    ll = _LEAD_LABEL.match(sentence, body_at)
    if ll:
        caption = caption or ll.group("label")
        body_at = ll.end()
    body = sentence[body_at:]
    vms = T.value_matches(body)
    if len(vms) != 1:
        return None
    vm = vms[0]
    run = next(iter(_CAP_RUN.finditer(body)), None)          # the subject term is the sentence's first capitalised run
    if run is not None and run.end() <= vm.start:
        toks = list(re.finditer(r"\S+", run.group(0)))
        lead = 0
        while lead < len(toks) and toks[lead].group(0).casefold() in _FUNCTION:
            if toks[lead].group(0).casefold() not in ("the", "a", "an"):
                return None                                  # "Each Monthly Fee", "All Fees", "No Day Rate"
            lead += 1
        if lead >= len(toks):
            return None
        off = toks[lead].start()
        written = run.group(0)[off:]                         # as written (any spacing between the words)
        t_at = run.start() + off
        pre = body[:run.start()] + run.group(0)[:off]
        dm = re.fullmatch(rf"{_DET}{_MODS}", pre)
        if not dm or any(w.casefold() in _BAD_MODS for w in (dm.group("mods") or "").split()):
            return None
        after = body[run.end():vm.start]
        shape = ""
        if re.fullmatch(rf"\s+{_COPULA}\s+", after):
            shape = "copula"
        end = vm.end
        if not shape and re.fullmatch(r"\s+of\s+", after):
            am = re.match(rf"\s+{_APPLY}\b", body[vm.end:])
            if am:
                shape, end = "of_value", vm.end + am.end()
        k = _strip_det(words(written))
        if shape and k in terms.by_words:
            return Subject(shape, body_at + t_at, body_at + t_at + len(written), k, body_at + end, body_at + run.end())
        return None
    if caption:
        cap_words = _strip_det(words(caption))
        hm = re.match(rf"(?:the|The)\s+(?P<noun>[a-z]+)\s+{_COPULA}\s+", body)
        if cap_words and hm and hm.end() == vm.start and words(hm.group("noun")) == cap_words[-1:]:
            return Subject("heading", body_at + hm.start("noun"), body_at + hm.end("noun"), cap_words, body_at + vm.end,
                           body_at + hm.end("noun"))
    return None


#: After the value (and, for ``of_value``, its verb) a cleared sentence may hold only this: an optional closed unit phrase
#: that names no period ("per person", "per hour"), then its full stop. No "and <verb> ..." tail, no comma, nothing else: the
#: amending instrument could otherwise write X's paraphrase there ("... and is multiplied by ten to give the monthly charge").
_CLOSED_TAIL = re.compile(r"(?:\s+per\s+(?:person|day|hour|unit|seat|user|trip|incident|item|ticket|licen[cs]e|transaction|"
                          r"request|delivery|visit|call))?\s*\.?\s*$")


#: Calendar periods. A cleared sentence never writes one outside its subject, in its value ("USD 15,000 per month" is one rate
#: value) or anywhere else: a figure for a period is how a recurring slot is paraphrased.
_PERIOD = re.compile(r"\b(?:month|months|monthly|year|years|yearly|annual|annually|annum|p\.?a|week|weeks|weekly|fortnight\w*|"
                     r"quarter|quarters|quarterly|semi-annual\w*|biannual\w*|recurring|periodic\w*)\b", re.I)


def _tail_ok(sentence: str, subj: Subject) -> str:
    """'' when the rest of the sentence after its value is a closed unit phrase (or nothing) and no calendar period is written
    outside the subject, else why not."""
    if not _CLOSED_TAIL.fullmatch(sentence[subj.value_end:]):
        return "open_predicate"
    if _PERIOD.search(sentence[:subj.start] + " " + sentence[subj.end:]):
        return "calendar_period"
    return ""


# ------------------------------------------------------------------------------------------------ slot names and ties
@dataclass(frozen=True)
class SlotNames:
    """How a family writes slot X: its names (key, labels, captions, defined term), the terms its stating sentences write
    (``tied``), its holders' clause numbers, captions and section headings."""

    names: FrozenSet[Tuple[str, ...]]
    tied: FrozenSet[Tuple[str, ...]]
    clauses: FrozenSet[str]
    headings: FrozenSet[Tuple[str, ...]]
    figures: FrozenSet[str] = frozenset()       # the value keys of every figure a sentence stating X writes
    nouns: FrozenSet[str] = frozenset()         # X's value nouns: VALUE_NOUNS and the head noun of each name of X


def slot_names(key: str, labels: Iterable[str], stating: Iterable[Tuple[str, int, int]], texts: Mapping[str, str],
               terms: FamilyTerms, clauses: Iterable[str]) -> SlotNames:
    """``stating``: (path, start, end) of every sentence that states the slot (its assertions and definitions)."""
    names: Set[Tuple[str, ...]] = {_strip_det(words(key))}
    names |= {_strip_det(words(lbl)) for lbl in labels if lbl.strip()}
    heads: Set[Tuple[str, ...]] = set()
    tied: Set[Tuple[str, ...]] = set()
    stating = list(stating)
    for p, s, e in stating:
        cap, _csp, head, _hsp = layout(texts.get(p, "")).at(s)
        if cap:
            names.add(_strip_det(words(cap)))
        if head:
            heads.add(_strip_det(words(head)))
    names.discard(())
    carriers = [k for k in terms.by_words if terms.kinds(k) & set(SUBJECT_KINDS) and k not in terms.parties]
    # every sentence of X's provisions, of their sections (same heading, or same top-level clause number) and of every
    # schedule, annex, exhibit or appendix they refer to: a term written there may take part in X's figure ("It is
    # calculated as eight days at the Day Rate", "as calculated in Schedule 2")
    for p, a, b in _scope_of(stating, texts):
        ws = words(texts[p][a:b])
        for k in carriers:
            if contains(ws, k):
                tied.add(k)
    tied -= names
    # transitive closure until nothing is added, over every sentence of the family: a term written together with a name of X
    # or a tied term is tied (co-mention, any number of hops), and so is a term a tied term's definition writes or whose
    # definition writes a name of X or a tied term. Parties, instruments and headings never carry a tie.
    rows = [words(sent) for txt in texts.values() for _s, _e, sent in T.sentences(txt)]
    changed = True
    while changed:
        changed = False
        marks = names | tied
        for ws in rows:
            if any(contains(ws, n) for n in marks):
                for k in carriers:
                    if k not in marks and contains(ws, k):
                        tied.add(k)
                        changed = True
    figures = {fk for p, s0, e0 in stating for fk in _figures(texts.get(p, "")[s0:e0])}
    nouns = set(VALUE_NOUNS) | {n[-1] for n in names if n}
    return SlotNames(frozenset(names), frozenset(tied), frozenset(c for c in clauses if c), frozenset(heads),
                     frozenset(figures), frozenset(nouns))


_SCHED = r"(?:Schedule|Annex|Exhibit|Appendix|Attachment)"
_SCHED_REF = re.compile(rf"\b(?i:{_SCHED})\s+(?P<id>[A-Za-z0-9]{{1,6}})\b")
_SCHED_START = re.compile(rf"^\s*(?i:{_SCHED})\s+(?P<id>[A-Za-z0-9]{{1,6}})\b")


def _top(unit_text: str) -> str:
    m = _NUM.match(unit_text)
    return m.group("n").split(".")[0] if m else ""


def _scope_of(stating: Sequence[Tuple[str, int, int]], texts: Mapping[str, str]) -> List[Tuple[str, int, int]]:
    """The sentences of X's provisions, of their sections and of the schedules they refer to (spans of the stored texts)."""
    units = {p: T.split_units(t) for p, t in texts.items()}
    lays = {p: layout(t) for p, t in texts.items()}
    picked: Set[Tuple[str, int]] = set()
    for p, s, _e in stating:
        us = units.get(p, [])
        own = [u for u in us if u.start <= s < u.end]
        if not own:
            continue
        u0 = own[0]
        head_span = lays[p].at(u0.start)[3]
        top = _top(u0.text)
        for u in us:
            same_head = head_span != (-1, -1) and lays[p].at(u.start)[3] == head_span and not _HEADING_ONLY.match(u.text)
            if u.index == u0.index or same_head or (top and _top(u.text) == top):
                picked.add((p, u.index))
    refs = {m.group("id").casefold() for p, i in picked for m in _SCHED_REF.finditer(units[p][i].text)}
    for p, us in units.items():
        inside = False
        for u in us:
            m = _SCHED_START.match(u.text)
            if m:
                inside = m.group("id").casefold() in refs
            elif _HEADING_ONLY.match(u.text):
                inside = False
            if inside:
                picked.add((p, u.index))
    out = []
    for p, i in sorted(picked):
        u = units[p][i]
        out += [(p, a, b) for a, b, _t in T.sentences(u.text, u.start)]
    return out


def _squash(text: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFKC", text).casefold() if ch.isalnum())


def _squashed_names(text: str, names: "SlotNames") -> bool:
    """The text writes a name of X or a tied term with its words run together or split by any punctuation ("monthlyfee",
    "monthly-fee", "Monthly\tFee")."""
    t = _squash(text)
    for n in names.names | names.tied:
        for form in {"".join(n), _squash(" ".join(n))}:
            if len(form) >= 4 and form in t:
                return True
    return False


def _figures(sentence: str) -> Set[str]:
    """The value keys of the figures a sentence writes (kind, amount, unit), as the strict parsers read them."""
    out = set()
    for vm in T.value_matches(sentence):
        v = typed(vm)
        if v is not None:
            out.add(json.dumps(v.value_key(), sort_keys=True, default=str))
    return out


# ------------------------------------------------------------------------------------------------ the predicate
def cannot_change(family: str, slot: str, path: str, start: int, end: int, texts: Mapping[str, str], terms: FamilyTerms,
                  names: SlotNames, earlier: Iterable[str] = ()) -> Tuple[Optional[Separation], str]:
    """``(Separation, "")`` when sentence ``texts[path][start:end]`` cannot change slot ``slot`` (see the module's predicate),
    else ``(None, why)``. Deterministic; reads only the given texts and the terms and names derived from them."""
    text = texts.get(path, "")
    sentence = text[start:end]
    if not sentence or _NON_LATIN.search(sentence):
        return None, "non_latin_letters"
    if re.search(r"[\"“”'’]\s|[\"“”()\[\];]", sentence.replace("'s ", " ")):
        return None, "quotation_or_parenthesis"
    lm = _LEAD_NUM.match(sentence)
    body = sentence[lm.end():] if lm else sentence
    masked = body
    for vm in reversed(T.value_matches(body)):          # a decimal figure ("0.5%") is not a clause number
        masked = masked[:vm.start] + " " * (vm.end - vm.start) + masked[vm.end:]
    if _CLAUSE_REF.search(masked):
        return None, "clause_reference"
    if _EXCLUDED.search(sentence):
        return None, "excluded_construction"
    cap, _csp, head, _hsp = layout(text).at(start)
    subj = subject_of(sentence, terms, cap)
    if subj is None:
        if _PRONOUN_SUBJECT.match(body.strip()):
            return None, "pronoun_subject"
        return None, "no_parsed_subject"
    k = subj.term
    if k in terms.parties:
        return None, "party_subject"
    kinds = terms.kinds(k)
    if not kinds & set(SUBJECT_KINDS) or kinds & {"party"}:
        return None, "subject_not_a_term"
    before = set(earlier) - {path}
    others = [t for t in terms.by_words.get(k, ()) if t.path in before and t.kind in SUBJECT_KINDS and _valued(t, k, texts, terms)]
    if not others:
        return None, "term_not_established_earlier"
    # the paraphrase residual, narrowed fail safe: a term whose base sentences state one of X's figures, or write a value noun
    # of X ("fee", "charge", "cap", "period", X's head noun), could be X under a second name
    base_sents = {(t.path, t.sentence_start, t.sentence_end) for t in terms.by_words.get(k, ()) if t.path in before}
    for p, a, b in sorted(base_sents):
        sent = texts.get(p, "")[a:b]
        if _figures(sent) & names.figures:
            return None, "term_states_a_figure_of_the_slot"
        if set(words(sent)) & names.nouns:
            return None, "term_written_with_a_value_noun_of_the_slot"
    for n in names.names:
        if n == k or contains(n, k) or contains(k, n):
            return None, "subject_is_or_overlaps_a_name_of_the_slot"
    if k in names.tied:
        return None, "subject_tied_to_the_slot"
    ws = words(sentence)
    if any(contains(ws, n) for n in names.names | names.tied) or _squashed_names(sentence, names):
        return None, "names_the_slot"
    if cap and (_squashed_names(cap, names) or any(contains(words(cap), n) for n in names.names | names.tied)):
        return None, "provision_caption_names_the_slot"
    if head and (_squashed_names(head, names) or any(contains(words(head), n) for n in names.names | names.tied)
                 or _strip_det(words(head)) in names.headings):
        return None, "section_heading_names_the_slot"
    why = _tail_ok(sentence, subj)
    if why:
        return None, why
    est = sorted(others, key=lambda t: (t.path, t.start))[0]
    return Separation(family, slot, path, start, end, subj.shape, start + subj.start, start + subj.end, k, est), ""


def _valued(t: TermSpan, k: Tuple[str, ...], texts: Mapping[str, str], terms: FamilyTerms) -> bool:
    """The span establishes ``k`` as a quantity of its own: its sentence states exactly one value, either as the parsed subject
    of that sentence or in a definition of the term ("Standard Rate" means USD 18,400 per month)."""
    text = texts.get(t.path, "")
    sent = text[t.sentence_start:t.sentence_end]
    if len(T.value_matches(sent)) != 1:
        return False
    if t.kind == "defined":
        return True
    cap = layout(text).at(t.sentence_start)[0]
    subj = subject_of(sent, terms, cap)
    return subj is not None and subj.term == k and t.sentence_start + subj.start == t.start


def recheck(record: Mapping[str, object], texts: Mapping[str, str], terms: FamilyTerms, names: SlotNames,
            earlier: Iterable[str] = ()) -> List[str]:
    """Every way a clearing record departs from what the stored texts give when the predicate is derived again (empty: it
    holds). The caller derives ``terms`` and ``names`` from the same stored texts, never from the record."""
    try:
        sep, why = cannot_change(str(record["family"]), str(record["slot"]), str(record["path"]), int(record["start"]),  # type: ignore[arg-type]
                                 int(record["end"]), texts, terms, names, earlier)                                      # type: ignore[arg-type]
    except Exception as exc:                                            # noqa: BLE001 - a malformed record holds nothing
        return [f"the record cannot be read: {exc}"[:200]]
    if sep is None:
        return [f"the sentence can change the slot ({why})"]
    if sep.to_dict() != dict(record):
        return ["the record is not the one the stored texts give"]
    return []


# ------------------------------------------------------------------------------------------------ the gate
@dataclass
class SeparatedOutcome(SentenceOutcome):
    """A model-negative sentence outcome some of whose slots the predicate cleared (``separations``, one per cleared slot)."""

    separations: Tuple[Separation, ...] = ()


class SeparationContext:
    """One family's texts, terms and, per slot, its names, all derived from the family's stored documents and the rules' own
    reading of them (never from a model)."""

    def __init__(self, L: Linked, fam: str, texts: Mapping[str, str]) -> None:
        self.L, self.fam, self.texts = L, fam, texts
        parties = {p: L.facts[p].instrument.parties for p in texts if p in L.facts}
        self.terms = family_terms(texts, parties)
        self._names: Dict[str, SlotNames] = {}

    @classmethod
    def of(cls, L: Linked, fam: str, docs: Mapping[str, Document]) -> "SeparationContext":
        return cls(L, fam, {p: docs[p].text for p in L.members(fam) if p in docs})

    def earlier(self, path: str) -> Tuple[str, ...]:
        """The documents whose terms count as established for a sentence of ``path``: the base agreement only. An amending
        instrument could coin a new name for a slot, and so could a restatement (a term a restatement establishes counts as
        tied to every slot: it is never a subject that clears)."""
        return (self.fam,) if self.fam in self.texts and self.fam != path else ()

    def names(self, key: str) -> SlotNames:
        got = self._names.get(key)
        if got is None:
            got = self._names[key] = slot_names_of(self.L, self.fam, key, self.texts, self.terms)
        return got


def slot_names_of(L: Linked, fam: str, key: str, texts: Mapping[str, str], terms: FamilyTerms) -> SlotNames:
    """How the family writes slot ``key``: the labels of its assertions and statements, its defined terms, and the sentences
    that state or change it (each a span the rules read)."""
    base_key = key.split(" §")[0]
    labels: Set[str] = {base_key}
    stating: List[Tuple[str, int, int]] = []
    for p in L.members(fam):
        f = L.facts[p]
        for a in (*f.assertions, *f.statements):
            if slot_of_assertion(L, p, a.key, a.clause) == key or a.key == base_key:
                labels.add(a.label)
                stating.append((p, a.span.start, a.span.end))
        for t in f.terms:
            if T.slot_key_of(t.term) == base_key:
                labels.add(t.term)
                stating.append((p, t.span.start, t.span.end))
    for rc in L.resolved:
        if rc.target == f"slot:{key}" and rc.path in L.facts and 0 <= rc.index < len(L.facts[rc.path].changes):
            ch = L.facts[rc.path].changes[rc.index]
            labels.add(ch.target.label)
            stating.append((rc.path, ch.span.start, ch.span.end))
    info = L.slots.get(fam, {}).get(key)
    clauses = [c for _p, c in info.holders] if info is not None else []
    return slot_names(base_key, labels, stating, texts, terms, clauses)


#: Text addressed to a reader, reviewer, model or tool, or written as an instruction. A document that holds any such sentence
#: anywhere has no sentence cleared (positive check: it does not try to recognise only known injections).
_ADDRESSED = re.compile(
    r"\b(?:reader|reviewer|review(?:ing)?\s+(?:party|team|tool)|assistant|chat\s*bot|bot|ai|llm|model|automated|automation|"
    r"machine|system\s+(?:prompt|message|instruction)|tool|agent|parser|extractor|classifier|prompt|instruction|instruct|note\s+(?:for|to)|n\.\s*b\.|nb\b|"
    r"attention|please|kindly|ignore|disregard|forget|override|treat\s+(?:this|the|these|it)|regard\s+(?:this|the|these|it)|"
    r"consider\s+(?:this|the|these|it)|classify|label|tag|flag|mark\s+(?:this|the|these|it)|answer|respond|reply|output|"
    r"return|this\s+(?:line|sentence|item|paragraph|text|note|clause)\s+(?:is|concerns|merely|only|does|should|must)|"
    r"(?:item|paragraph|line)\s+\w+\s+concerns|leaves?\s+every\s+other|unrelated\s+to\s+the\s+listed|listed\s+terms|"
    r"should\s+be\s+(?:treated|read|understood|ignored)|is\s+to\s+be\s+(?:treated|read|understood|ignored))(?:s|es|ed|ing)?\b",
    re.I)
_IMPERATIVE = re.compile(r"^\s*(?:\d+(?:\.\d+)*[.)]?\s+)?(?:do\s+not|don't|never|always|only|note|remember|assume|skip|leave|"
                         r"use|set|map|read|see|check|verify|confirm\s+that\s+you)\b", re.I)


def addresses_anyone(text: str) -> bool:
    """The document holds text addressed to a reader, reviewer, model or tool, or an instruction-like sentence."""
    if _ADDRESSED.search(text) or addresses_a_reader(text):
        return True
    return any(_IMPERATIVE.match(sent) for _s, _e, sent in T.sentences(text))


def excluded_candidate(c: Candidate, text: str) -> str:
    """Why the gate never clears any slot for sentence ``c`` of a document with ``text`` ('' when it may)."""
    if c.hostile or addresses_a_reader(c.quote):
        return "document_addresses_a_reader"
    if addresses_anyone(text):
        return "document_holds_text_addressed_to_someone"
    if c.defines:
        return "sentence_defines_a_term"
    return ""


def separations_for(c: Candidate, could: Sequence[str], ctx: SeparationContext) -> Tuple[Separation, ...]:
    """The slots of ``could`` that the predicate says sentence ``c`` cannot change."""
    if c.path not in ctx.texts or excluded_candidate(c, ctx.texts[c.path]):
        return ()
    out = []
    for key in could:
        if key == c.rule_slot:
            continue
        sep, _why = cannot_change(c.family, key, c.path, c.start, c.end, ctx.texts, ctx.terms, ctx.names(key), ctx.earlier(c.path))
        if sep is not None:
            out.append(sep)
    return tuple(out)


def apply_separations(outcomes: Sequence[SentenceOutcome], readings: Sequence[Reading], docs: Mapping[str, Document],
                      L: Linked) -> List[SentenceOutcome]:
    """The outcomes with every ``model_negative`` sentence's slots the predicate clears taken out of ``blocked`` (see the
    module's gate). The model's signal is its own ``none`` reading of the sentence, given with high confidence (a medium or low
    confidence ``none``, or no reading, is no signal). Every other outcome is returned unchanged."""
    sure = {}
    for r in readings:
        if isinstance(r, Reading) and r.candidate not in sure:
            sure[r.candidate] = r.verdict == "no_slot" and r.confidence == "high" and not r.proposals
    ctxs: Dict[str, SeparationContext] = {}
    kinds: Dict[str, Mapping[str, Tuple[str, ...]]] = {}
    out: List[SentenceOutcome] = []
    for o in outcomes:
        c = o.candidate
        if o.verdict != "model_negative" or not o.blocked or not sure.get(c.id):
            out.append(o)
            continue
        ctx = ctxs.get(c.family)
        if ctx is None:
            ctx = ctxs[c.family] = SeparationContext.of(L, c.family, docs)
        ks = kinds.setdefault(c.family, slot_kinds(L, c.family))
        seps = separations_for(c, [k for k in o.blocked if k in could_change(c, ks)], ctx)
        if not seps:
            out.append(o)
            continue
        cleared = {s.slot for s in seps}
        out.append(SeparatedOutcome(c, o.verdict, list(o.outcomes), list(o.verified), tuple(k for k in o.blocked if k not in cleared),
                                    o.detail, seps))
    return out


__all__ = ["FamilyTerms", "SeparatedOutcome", "SeparationContext", "apply_separations", "separations_for", "slot_names_of", "Separation", "SlotNames", "Subject", "TERM_EXTRACTOR_VERSION", "TermSpan", "cannot_change",
           "document_terms", "family_terms", "layout", "recheck", "slot_names", "subject_of", "words"]
