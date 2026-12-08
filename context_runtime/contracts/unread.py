"""Fail-closed reading of what the rules did not read (third #117 review HIGH-1/HIGH-2; the tenth #55 decision, I13's principle).

Two rules, shared by the scope builder and the source verifier:

* **Unread references.** A sentence of a family document that no rule read (no extracted statement, change, effect, condition,
  precedence, satisfaction, heading, recital or party span lies in it) and that refers to a family instrument (a member's title,
  a kind word or its plural, a self-word such as "this Amendment", or a paragraph, clause, section or article locator) keeps
  every slot of the family incomplete; one that names a slot's term or label keeps that slot incomplete. In the base agreement,
  its own "this Agreement" and its own clause numbers do not count: a base sentence counts when it names another family
  instrument, or names a slot's term together with change or lifecycle wording. A short list of non-operative drafting forms
  (the saving clause, counterparts, governing law, defined-terms meaning) is read as stating nothing.
* **Unknown members.** A document of the reader scope that is not a member of a family but could belong to it (the same
  parties, a reference to the base agreement by title, initials or date, a reference to one of the base's numbered clauses, or
  a slot's term or label) keeps the family incomplete: the slots it names, or every slot. Only a document provably about another
  agreement (other parties and no reference to the family's terms or base) is left out.

Neither rule is a vocabulary of verbs: a reference is enough. Both withhold; neither ever sets a value.
"""
from __future__ import annotations

import functools
import re
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from . import text as T

#: The words an instrument is called by (and their plurals): "the Variation", "all prior Amendments", "this Addendum".
KIND_WORDS = ("agreement", "amendment", "variation", "revocation", "deed", "letter", "addendum", "contract", "order",
              "document", "instrument", "supplement", "memorandum", "novation", "extension", "renewal", "restatement",
              "rider", "modification", "sow", "schedule", "annex", "appendix", "exhibit")
_KINDS = set(KIND_WORDS) | {k + "s" for k in KIND_WORDS} | {"addenda", "memoranda"}
#: The parts of an agreement (in the base's own text they are the base itself).
_BASE_PARTS = {"schedule", "schedules", "annex", "annexes", "appendix", "appendices", "exhibit", "exhibits", "agreement",
               "agreements"}
_LOCATOR = re.compile(r"\b(?:clause|paragraph|para|section|article|schedule|annex|appendix|exhibit|item)s?\.?\s*\(?\s*\d", re.I)
_CHANGE_OR_LIFE = re.compile(
    r"\b(?:amend\w*|vari\w*|replac\w*|substitut\w*|increas\w*|decreas\w*|reduc\w*|rais\w*|lower\w*|extend\w*|shorten\w*|"
    r"doubl\w*|halv\w*|revert\w*|restor\w*|reinstat\w*|chang\w*|becom\w*|expir\w*|terminat\w*|laps\w*|ceas\w*|revok\w*|"
    r"rescind\w*|withdr[ae]w\w*|annul\w*|cancel\w*|void\w*|delet\w*|repeal\w*|suspen\w*|waiv\w*|supersed\w*|until|no\s+longer|"
    r"notwithstanding)\b", re.I)
#: Non-operative drafting forms read as stating nothing about any figure (general forms, not any corpus's sentences).
NON_OPERATIVE = tuple(re.compile(p, re.I) for p in (
    r"(?:save|except)\s+as\s+(?:expressly\s+)?(?:modified|amended|varied|set\s+out|provided)\s+(?:by|in|herein)[^.;]*,\s*"
    r"(?:all\s+(?:other\s+)?(?:terms|provisions)[^.;]*|the\s+\w+(?:\s+\w+){0,3})\s+(?:remain|remains|continue|continues|shall\s+remain|"
    r"shall\s+continue)\s+(?:unchanged\s+and\s+)?in\s+(?:full\s+)?force(?:\s+and\s+effect)?\.?",
    r"this\s+\w+\s+may\s+be\s+executed\s+in\s+(?:any\s+number\s+of\s+)?counterparts[^.;]*\.?",
    r"this\s+\w+\s+(?:is|shall\s+be)\s+governed\s+by[^.;]*\.?",
    r"(?:capitali[sz]ed|defined)\s+terms\s+[^.;]*\bhave\s+the\s+meanings?\s+given[^.;]*\.?",
    r"in\s+witness\s+whereof[^.;]*\.?", r"signed\s+(?:for\s+and\s+on\s+behalf\s+of|by)\b[^.;]*\.?"))


def _words(text: str) -> str:
    return " " + T.norm(text) + " "


def refers(sentence: str, titles: Iterable[str], *, base_self: bool) -> bool:
    """Whether a sentence refers to a family instrument: a member's title, a kind word or plural, or a numbered locator. In
    the base's own text (``base_self``), "this Agreement", "the Agreement" and numbered locators are the base itself."""
    w = _words(sentence)
    if any(t and f" {t} " in w for t in titles):
        return True
    if base_self:
        # the base's own words for itself and its own parts: "this Agreement", its schedules, exhibits, annexes, appendices
        w = w.replace(" this agreement ", " ").replace(" the agreement ", " ").replace(" agreement ", " ")
        return any(f" {k} " in w for k in _KINDS - _BASE_PARTS)
    elif _LOCATOR.search(sentence):
        return True
    return any(f" {k} " in w for k in _KINDS)


def names_terms(sentence: str, terms: Dict[str, Sequence[str]]) -> List[str]:
    """The slot keys whose term or label the sentence names (whole words)."""
    w = _words(sentence)
    return sorted(k for k, forms in terms.items() if any(f and f" {f} " in w for f in forms))


def non_operative(sentence: str) -> bool:
    s = " ".join(sentence.split())
    s = re.sub(r"^\(?[0-9]+(?:\.[0-9]+)*[.)]?\s+", "", s)
    return any(p.fullmatch(s) for p in NON_OPERATIVE)


def covered_spans(f, text: str = "") -> List[Tuple[int, int]]:
    """Every span a rule read in one document (its DocumentFacts). A base reference counts only in the document's opening (before
    its first numbered paragraph): one inside the operative text only names an instrument."""
    out: List[Tuple[int, int]] = []
    inst = f.instrument
    m = re.search(r"(?:^|\n)\s*\(?[0-9]+[.)]\s", text) if text else None
    head_end = m.start() if m else len(text or "") or 10 ** 9
    # a base reference read in the heading or a recital is read; a mention elsewhere ("Paragraph 1 of Amendment No. 1 ... shall
    # not apply") only names an instrument, and the sentence around it is still unread
    for sp in (inst.title_span, inst.executed_span, inst.parties_span,
               *(b.span for b in inst.base_refs if b.evidence in ("heading", "recital", "contract_id") and b.span is not None
                 and b.span.start < head_end)):
        if sp is not None:
            out.append((sp.start, sp.end))
    for coll in (f.assertions, f.changes, f.effects, f.conditions, f.satisfactions, f.precedences, f.statements,
                 f.unresolved, f.register_entries):
        for x in coll:
            sp = getattr(x, "span", None)
            if sp is not None:
                out.append((sp.start, sp.end))
    return out


def unread_sentences(text: str, covered: Sequence[Tuple[int, int]]) -> List[Tuple[int, int, str]]:
    """The sentences of ``text`` no rule read (no read span overlaps them), non-operative forms left out. Linear in the text:
    the read spans are merged once and walked alongside the sentences."""
    import bisect
    merged: List[List[int]] = []
    for a, b in sorted(covered):
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    starts = [m[0] for m in merged]

    def overlapped(s: int, e: int) -> bool:
        i = bisect.bisect_left(starts, e) - 1          # the last merged span starting before the sentence ends
        return i >= 0 and merged[i][1] > s
    out = []
    pos = 0
    for para in re.split(r"(\n\s*\n)", text):                # paragraphs: a line wrapped inside a sentence stays in it
        if para and not para.isspace() and not re.fullmatch(r"\n\s*\n", para):
            for s, e, sent in T.sentences(para, pos):
                if overlapped(s, e):
                    continue
                if non_operative(sent) or not re.search(r"[A-Za-z]", sent):
                    continue
                out.append((s, e, sent))
        pos += len(para)
    return out


def initials(title: str) -> str:
    ws = [w for w in T.norm(title).split() if w not in ("of", "and", "the", "for", "to")]
    return "".join(w[0] for w in ws) if len(ws) >= 2 else ""


@functools.lru_cache(maxsize=1024)
def _doc_profile(text: str) -> Tuple[str, frozenset, frozenset]:
    """One document's words, the dates it states and the numbered clauses it cites (read once, however many families ask)."""
    refs = frozenset(m.group(1) for m in re.finditer(r"\b(?:clause|paragraph|section|article)s?\.?\s*([0-9]+(?:\.[0-9]+)*)\b",
                                                     text, re.I))
    return _words(text), frozenset(iso for _s, _e, iso in T.dates_in(text)), refs


#: A heading that says the document was never executed ("DRAFT …", "FORM OF …", "… (NOT EXECUTED)", "SPECIMEN …"): the general form
#: of an unsigned draft or a form, which has no effect on any contract. Only the heading's own words count.
_NOT_EXECUTED_HEADING = re.compile(r"\b(?:draft|form\s+of|not\s+executed|not\s+for\s+signature|specimen|template)\b", re.I)


def never_executed(inst) -> bool:
    """The document's own heading says it is a draft or a form that was never executed."""
    return not inst.is_executed and inst.title_source == "heading" and bool(_NOT_EXECUTED_HEADING.search(inst.title or ""))


def names_base(doc_text: str, base_title: str, base_date: str, own_heading: Optional[Tuple[int, int]] = None) -> bool:
    """The document names the base: its title, its initials or its signing date (the document's own heading left out when
    ``own_heading`` is given: another agreement of the same kind is not this one)."""
    if own_heading is not None:
        doc_text = doc_text[:own_heading[0]] + " " + doc_text[own_heading[1]:]
    w, dates, _refs = _doc_profile(doc_text)
    bt = T.norm_title(base_title)
    ini = initials(base_title)
    return bool(bt and f" {bt} " in w) or bool(ini and len(ini) >= 2 and f" {ini} " in w) or bool(base_date and base_date in dates)


def foreign_by_folder(doc_folder: str, base_folder: str, doc_text: str, inst, base_inst) -> bool:
    """Decision S2's intent, kept with parties and the reader scope (I7/I11 need no folder restriction on links): a document in
    another folder than the base's is another contract's, and never casts doubt on this family, only when it is about another
    contract in substance:

    * it does not name the base (title, initials, signing date; an executed agreement's own heading is not a reference to it),
    * every party it states and every party of the base is a clean name (:func:`.link.clean_parties`: list numbers, roles, list
      joiners, the agreement a recital is about and dotted company forms set aside; anything else unparsed fails the test), and
    * each side has a party the other does not (a document between the same parties, a subset or a superset of them can be
      this contract's: a party left out of a parse, a party joining by novation).

    Anything else is read by :func:`could_belong` exactly as in the base's own folder (fail closed). Shared by the scope
    builder and the source verifier."""
    from .link import clean_parties
    if doc_folder == base_folder:
        return False
    own = inst.title_span if is_other_base(inst, base_inst) else None
    if names_base(doc_text, base_inst.title, base_inst.executed or "", (own.start, own.end) if own is not None else None):
        return False
    a, b = clean_parties(inst.parties), clean_parties(base_inst.parties)
    if a is None or b is None:
        return False
    return bool(set(a) - set(b)) and bool(set(b) - set(a))


def is_other_base(inst, base_inst) -> bool:
    """The document is itself the base of another contract (decision 2 of 2026-12-08): an executed agreement with its own heading
    naming a different agreement title, its own signing date and its own parties block, and no reference to any agreement it
    belongs to."""
    if inst.kind != "base" or not inst.is_executed or not inst.executed or inst.title_source != "heading" or \
            any(b.evidence != "mention" for b in inst.base_refs):
        return False
    if not [p for p in inst.parties if T.norm(p)]:
        return False
    return T.norm_title(inst.title) != T.norm_title(base_inst.title)


def could_belong(doc_text: str, doc_parties: Sequence[str], base_title: str, base_parties: Sequence[str], base_date: str,
                 base_clauses: Iterable[str], terms: Dict[str, Sequence[str]],
                 own_heading: Optional[Tuple[int, int]] = None, other_base: bool = False) -> Tuple[bool, Optional[List[str]]]:
    """Whether a non-member document could belong to a family, and the slot keys it names (None: every slot). The document's own
    heading (``own_heading``: its title span) is not a reference: another agreement of the same kind is not this one.

    ``other_base`` (:func:`is_other_base`): the document is itself the base of another contract. It is left out only when it
    contains no reference to this family's base (its title, initials or signing date) and none of this family's slot terms; the
    same parties never decide either way, and neither do its own clause numbers (decision 2 of 2026-12-08)."""
    if own_heading is not None:
        doc_text = doc_text[:own_heading[0]] + " " + doc_text[own_heading[1]:]
    w, dates, refs = _doc_profile(doc_text)
    own = {T.norm(p) for p in doc_parties if T.norm(p)}
    fam = {T.norm(p) for p in base_parties if T.norm(p)}
    same_parties = bool(own and fam and own == fam) or bool(fam and all(f" {p} " in w for p in fam))
    bt = T.norm_title(base_title)
    ini = initials(base_title)
    names_base = bool(bt and f" {bt} " in w) or bool(ini and len(ini) >= 2 and f" {ini} " in w) or \
        bool(base_date and base_date in dates)
    clause_refs = bool(refs & {c for c in base_clauses if c})
    keys = sorted(k for k, forms in terms.items() if any(f and f" {f} " in w for f in forms))
    if other_base:
        same_parties = clause_refs = False
    if not (same_parties or names_base or clause_refs or keys):
        return False, []
    return True, (keys or None) if not (same_parties or names_base or clause_refs) else None
