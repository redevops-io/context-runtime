"""Rules-first extraction of one document: :func:`extract_document` reads instrument identity, provisions, defined terms,
assertions of slot values, changes, effects, conditions, satisfactions, precedence clauses and register listings.

Pure: one :class:`~.model.Document` in, one :class:`~.model.DocumentFacts` out, no I/O, no model, no other document. The same
text gives the same facts whatever else is registered, so the result can be cached by content digest and recomputed only for a
changed document. Links to other documents (which family, which slot, which provision) are made by :mod:`.link`; nothing here
guesses one.

Rules, in the order they are tried on each sentence, are listed in :data:`CHANGE_FORMS`. A sentence that reads like a change
(:func:`.text.change_signals`) and that no rule reads is kept as :class:`~.model.LocalUnresolved` (``unparsed``), never dropped.
Values are only ever produced by the strict runtime-contracts parsers (``parse_money``, ``parse_duration``, ``parse_percent``) or
the ``TypedValue`` constructors on digit forms, so words for numbers, ambiguous currency symbols and other scripts are not read.
"""
from __future__ import annotations

import contextvars
import re
from dataclasses import replace
from time import monotonic as _monotonic
from typing import Dict, List, Optional, Sequence, Tuple

from runtime_contracts.graph.typed_value import (
    TypedValue,
    TypedValueError,
    parse_duration,
    parse_money,
    parse_percent,
)

from . import text as T
from .model import (
    Assertion,
    BaseRef,
    Change,
    Condition,
    Document,
    DocumentFacts,
    Effect,
    Instrument,
    LocalUnresolved,
    Precedence,
    Provision,
    RegisterEntry,
    Satisfaction,
    Span,
    Target,
    Term,
)

MAX_FACTS_PER_DOCUMENT = 2_000
#: Deterministic work budget for one document: the number of rule attempts (one per form tried on one sentence, plus one per
#: unit). Exceeding it stops the reading and marks the coverage partial; the same text always gives the same facts.
MAX_DOCUMENT_WORK = 250_000
#: A wall-clock watchdog that only guards against a crash-like stall. When it fires the coverage is partial and the result
#: is marked not cacheable (``DocumentFacts.cacheable``), so it never stands for the text. Ordinary documents take milliseconds.
WATCHDOG_SECONDS = 120.0

#: The change forms this extractor reads (documentation and tests; the order is the order they are tried).
CHANGE_FORMS = (
    "same_as", "equals_ref", "revoke_instrument", "revoke_by_date", "void_paragraph", "patch_replace", "patch_reads",
    "patch_by_date", "restate_instrument", "defined_term", "locator", "relative", "delete_by_name", "reinstate_by_name",
    "set_two", "varied_from_to", "amended_to_read", "notwithstanding", "now_is", "becomes",
)

# ------------------------------------------------------------------------------------------------ titles and kinds
#: One word of a title. Each word is an atomic group (the first alternative that matches is kept; "No." is tried before a plain
#: capitalised word), so a title pattern cannot backtrack inside a word and its cost stays linear in the text.
_TITLE_WORD = r"(?>No\.|[A-Z][A-Za-z'’&\-]*|of|and|for|the|to|in|on|\d+[A-Za-z]?|\((?:[A-Za-z0-9][A-Za-z0-9 \-]{0,24})\))"
TITLE = rf"(?:{_TITLE_WORD})(?:\s+{_TITLE_WORD}){{0,8}}"
_KIND_WORDS = (
    ("restatement", r"\bamended\s+and\s+restated\b|\brestated\b"),
    ("register", r"\bregister\b"),
    ("notice", r"\bnotice\b"),
    ("exhibit", r"^(?:exhibit|schedule|appendix|annex|rate\s+card|price\s+list|pricing\s+schedule)\b"),
    ("amendment", r"\b(?:amendment|variation|side\s+letter|change\s+order|supplemental|supplement|addendum|deed\s+of\s+variation|"
                  r"(?:deed|letter|notice)\s+of\s+revocation|deed\s+reinstating)\b"),
    ("base", r"\b(?:agreement|licen[cs]e|lease|contract|terms\s+and\s+conditions|charter|deed|promissory\s+note|facility\s+letter|"
             r"(?:master|general|standard)\s+(?:\w+\s+){0,2}terms)\b"),
)
_NOT_EXECUTED = re.compile(r"\b(?:form\s+of|draft|not\s+executed|unsigned|not\s+for\s+signature|proposal|template|specimen)\b", re.I)
_TITLE_STOP = re.compile(r"\s+(?:between|made|dated|executed|signed|relating\s+to|to\s+the|under\s+the|for\s+the|issued|entered|with|is|are|by\s+and)\b|"
                         r"\s*\((?=[^)]*(?:/|\band\b|\"))|\s*[,;:]|(?<!\bNo)(?<!\bLtd)(?<!\bInc)(?<!\bCo)\.\s|\.$|\s+[-–—]\s+", re.I)
_SIGNED = re.compile(r"\b(?:executed|signed|dated|made|entered\s+into|concluded|issued|date)\b[\s:*]*(?:on\s+|as\s+of\s+|"
                     r"(?:effective\s+)?as\s+of\s+(?:this\s+)?|effective\s+(?:on\s+)?)?", re.I)
_PARTIES_BETWEEN = re.compile(r"\bbetween\s+(?:the\s+parties\s+)?(?P<a>.+?)\s+and\s+(?P<b>.+?)(?=\s*(?:,|;|\.\s|\.$|\.\.|\bdated\b|\bmade\b|\bsigned\b|"
                              r"\bto\s+be\b|\beffective\b|\bhereby\b|\n|$))", re.I)
_PARTIES_BY = re.compile(r"\b(?i:signed|made|executed|entered\s+into)\b[^.\n]{0,40}?\bby\s+(?P<a>[A-Z].+?)\s+and\s+(?P<b>[A-Z].+?)(?=\s*(?:,|;|\.\s|\.$|\n|$))")
_PARTIES_SLASH = re.compile(r"\((?P<a>[^()/\n]{3,80}?)\s*/\s*(?P<b>[^()/\n]{3,80}?)\)")
#: Party blocks in their usual drafting forms: "Parties: X and Y", a numbered list "(1) X … (2) Y", a letter's "From X to Y" or
#: sender line followed by "To: Y", and role lines naming each party ("Owner: X", "Supplier: X. Customer: Y.").
_PARTIES_COLON = re.compile(r"\bParties\s*:\s*(?P<a>[A-Z].+?)\s+and\s+(?P<b>[A-Z].+?)(?=\s*(?:\.\s|\.$|\n|$|;))")
_PARTIES_LIST = re.compile(r"(?:^|\n)\s*\((?:1|i|a)\)\s+(?P<a>[^\n]{3,120})\n\s*\((?:2|ii|b)\)\s+(?P<b>[^\n]{3,120})")
_PARTIES_LETTER = re.compile(r"\bFrom:?\s+(?P<a>[A-Z][^\n:]{2,80}?)\s*(?:\n\s*|\s+)[Tt]o:?\s+(?P<b>[A-Z][^\n]{2,80}?)(?=\s*(?:\n|$))")
_PARTIES_SENDER = re.compile(r"^\s*(?P<a>[A-Z][^\n:]{2,80}?)\s*\n\s*To:?\s+(?P<b>[A-Z][^\n]{2,80}?)(?=\s*(?:\n|$))")
_ROLE_WORDS = (r"(?:Owner|Charterer|Supplier|Customer|Client|Service\s+Provider|Provider|Contractor|Employer|Employee|Consultant|Company|"
               r"Lender|Borrower|Licensor|Licensee|Landlord|Tenant|Lessor|Lessee|Hirer|Buyer|Seller|Vendor|Purchaser|Franchisor|"
               r"Franchisee|Maker|Payee|Executive|Concessionaire|Grantor|Grantee|Laboratory|Reseller|Distributor|Manager)")
_PARTIES_ROLES = re.compile(rf"(?:^|\n|\.\s+)\s*{_ROLE_WORDS}\s*:\s*(?P<n>[A-Z][^\n:]{{2,80}}?)(?=\s*(?:\.\s|\.$|\n|$|;))")
_ROLE = re.compile(r"\s*\((?:[\"“]?(?:the\s+)?[\w\- ]{1,30}[\"”]?)\)\s*$|\s*,\s*(?:as\s+)?[\w ]{1,20}$")
_CONTRACT_ID = re.compile(r"\b(?:contract|agreement|reference|ref\.?)\s*(?:no\.?|number|id)?\s*[:#]\s*(?P<id>[A-Z0-9][A-Z0-9\-/]{3,40})", re.I)
#: An identifier written after the word contract or agreement without a colon: letters, a hyphen or slash, and a digit
#: ("Contract reference MPS-2291", "Agreement no. LTR-5520"); a bare year or number is never an identifier.
_CONTRACT_ID_WORDS = re.compile(r"\b(?i:contract|agreement)\s+(?:(?i:reference|ref\.?|no\.?|number)\s*)?"
                                r"(?P<id>[A-Z]{2,}[A-Z0-9]*[\-/][A-Z0-9\-/]*\d[A-Z0-9\-/]*)\b")


def _kind_of(title: str) -> str:
    low = title.casefold()
    if re.search(r"\b(?:amendment|variation|addendum|supplement|side\s+letter|change\s+order|rider|modification)\b[^,;]*?\s+(?:to|of)\s+"
                 r"(?:the\s+)?amended\s+and\s+restated\b", low):
        return "amendment"        # "FIRST AMENDMENT TO AMENDED AND RESTATED …" amends the restatement, it does not restate
    for kind, rx in _KIND_WORDS:
        if re.search(rx, low):
            return kind
    return "other"


def _span(doc: Document, sha: str, start: int, end: int) -> Span:
    return Span(doc.path, sha, start, end, doc.text[start:end])


def _filename_title(path: str) -> str:
    base = re.split(r"[\\/]", path)[-1]
    base = re.sub(r"\.[A-Za-z0-9]{1,5}$", "", base)
    base = re.sub(r"^DOC-[0-9A-Fa-f]+[_\- ]", "", base)
    base = re.sub(r"^\d{1,3}[_\- ]+", "", base)
    return " ".join(base.replace("_", " ").split())


#: An appositive that describes a party rather than naming it ("…, a Nevada corporation", "…, an individual resident of …"):
#: the general form of a party description in a parties clause.
_APPOSITIVE = re.compile(r",\s*(?:an?|the)\s+(?:[A-Za-z][\w\-]*\s+){0,6}(?:corporation|company|partnership|individual|entity|"
                         r"association|trust|bank|limited\s+liability\s+company|resident\b)[^,]*.*$", re.I)


def _clean_party(p: str) -> str:
    p = re.sub(r"\s+", " ", p).strip(" ,;\"“”")
    p = _APPOSITIVE.sub("", p).strip(" ,;")
    for _ in range(2):
        p = _ROLE.sub("", p).strip(" ,;")
    return p


#: The lines a securities filing wraps around an exhibit before the instrument's own heading: the exhibit type ("EX-10.27"), its
#: sequence number, its file name and the "EXHIBIT 10.27 (…)" caption. They are the filing's, not the instrument's (a general
#: filing form).
_WRAPPER_LINE = re.compile(r"^\s*(?:EX-\d+(?:\.\d+)*[A-Z]?|\d{1,3}|[\w\-.]+\.html?|EXHIBIT\s+\d+(?:\.\d+)*[A-Z]?(?:\s*\(.*\))?|"
                           r"Exhibit\s+\d+(?:\.\d+)*[A-Z]?|(?i:execution\s+(?:version|copy)|final(?:\s+version)?|confidential))\s*$")
#: A heading line that ends in a linking word continues on the next heading line ("FIRST AMENDMENT TO" / "CONSULTING AGREEMENT").
_HEAD_CONTINUES = re.compile(r"\b(?:TO|OF|AND|FOR|UNDER)\s*$")


def _heading_lines(text: str, units: Sequence[T.Unit]) -> Tuple[int, int]:
    """(start, end) of the instrument's heading: the first line that is not a filing wrapper line, joined with the next heading
    line when it ends in a linking word. Offsets into the document."""
    for u in units[:8]:
        pos = u.start
        for ln in u.text.split("\n"):
            a, b = pos, pos + len(ln)
            pos = b + 1
            if not ln.strip() or _WRAPPER_LINE.match(ln):
                continue
            if _HEAD_CONTINUES.search(ln) and ln.strip().isupper():
                m = re.match(r"\s*\n(?:\s*\n)*\s*([^\n]{3,80})", text[b:b + 200])
                if m and m.group(1).strip().isupper() and not _WRAPPER_LINE.match(m.group(1)):
                    return a, b + m.end(1)
            return a, b
    return (units[0].start, units[0].end) if units else (0, 0)


def _title_of_head(head: str) -> Tuple[str, int, int]:
    """(title, start, end) from the heading of a document (a heading over two lines reads as one)."""
    first = re.sub(r"\s*\n\s*", " ", head) if "\n" in head and head.split("\n", 1)[0].strip().isupper() and \
        _HEAD_CONTINUES.search(head.split("\n", 1)[0]) else head.split("\n", 1)[0]
    lead = len(first) - len(first.lstrip(" #*\t"))
    body = first[lead:]
    m = _TITLE_STOP.search(body)
    title = body[:m.start()] if m else body
    title = title.rstrip(" .*#")
    t = re.match(r"(?i:this|the)\s+", title)
    if t and len(title.split()) >= 2:
        # "THIS AGREEMENT is dated …": the instrument's own words for itself; its title is what follows the article
        lead, title = lead + t.end(), title[t.end():]
    if "\n" not in head or first == head.split("\n", 1)[0]:
        return title, lead, lead + len(title)
    # a two-line heading: the title's end in the original text (line breaks between its words kept verbatim)
    words, pos, end = title.split(), lead, lead
    for w in words:
        i = head.find(w, pos)
        if i < 0:
            break
        pos = end = i + len(w)
    return title, lead, end


def _instrument(doc: Document, sha: str, units: Sequence[T.Unit]) -> Instrument:
    text = doc.text
    ha, hb = _heading_lines(text, units)
    k = next((i for i, u in enumerate(units) if u.end >= ha), 0)
    head_end = units[min(k + 2, len(units) - 1)].end if units else 0
    head_end = min(max(head_end, hb), T.HEAD_CHARS + ha, len(text))
    head = text[:head_end]
    title, ts, te = _title_of_head(text[ha:hb])
    base0 = ha
    words = title.split()
    if not title or len(words) > 12 or not re.search(r"[A-Za-z]{3}", title) or T.dates_in(title):
        title, source, tspan = _filename_title(doc.path), "filename", None
    else:
        source, tspan = "heading", _span(doc, sha, base0 + ts, base0 + te)
    first_unit = text[ha:max(hb, next((u.end for u in units if u.start <= ha < u.end + 1), hb))] if units else ""
    kind = _kind_of(title)
    executed_ok = not (_NOT_EXECUTED.search(first_unit[:400]) or _NOT_EXECUTED.search(title))

    base_refs, base_spans = _base_refs(doc, sha, head, units, (ha, hb))
    executed, executed_span = "", None
    stated = set()
    for m in _SIGNED.finditer(head):
        if any(a <= m.start() < b for a, b in base_spans):
            continue
        for s, e, iso in T.dates_in(head[m.end():m.end() + 40]):
            if s == 0:
                if m.start() < len(first_unit) + base0:
                    stated.add(iso)           # a signing date the heading states (the first unit), not a date in the body
                if not executed:
                    executed, executed_span = iso, _span(doc, sha, m.end() + s, m.end() + e)
                break
    ambiguous = len(stated) > 1
    if ambiguous:
        # N7: "dated X and executed on Y": which date it was signed on cannot be told; no signing date is taken
        executed, executed_span = "", None
    parties: Tuple[str, ...] = ()
    pspan = None
    for rx in (_PARTIES_BETWEEN, _PARTIES_BY, _PARTIES_SLASH, _PARTIES_COLON, _PARTIES_LIST, _PARTIES_LETTER, _PARTIES_SENDER):
        m = rx.search(first_unit[:600]) or (rx.search(head[:800]) if rx is not _PARTIES_SLASH else None)
        if m:
            got = tuple(p for p in (_clean_party(m.group("a")), _clean_party(m.group("b"))) if 2 < len(p) <= 80)
            if len(got) == 2 and T.norm(got[0]) != T.norm(got[1]):
                off = base0 if rx.search(first_unit[:600]) else 0
                parties, pspan = got, _span(doc, sha, off + m.start(), off + m.end())
                break
    if not parties:
        # a parties block on its own lines after the heading: "PARTIES" / "(1) …" / "(2) …"
        m = _PARTIES_LIST.search(text[ha:ha + 900])
        if m:
            got = tuple(p for p in (_clean_party(m.group("a")), _clean_party(m.group("b"))) if 2 < len(p) <= 80)
            if len(got) == 2 and T.norm(got[0]) != T.norm(got[1]):
                parties, pspan = got, _span(doc, sha, ha + m.start(), ha + m.end())
    if not parties:
        # a parties block of role lines ("Owner: …" / "Charterer: …", "Supplier: …. Customer: ….")
        roles = list(_PARTIES_ROLES.finditer(text[ha:ha + 900]))
        got = tuple(dict.fromkeys(p for p in (_clean_party(r.group("n")) for r in roles[:2]) if 2 < len(p) <= 80))
        if len(roles) >= 2 and len(got) == 2:
            parties, pspan = got, _span(doc, sha, ha + roles[0].start("n"), ha + roles[1].end("n"))
    own_ids: List[str] = []
    for rx in (_CONTRACT_ID, _CONTRACT_ID_WORDS):
        for m in rx.finditer(head):
            if not any(r.contract_id == m.group("id") for r in base_refs) and m.group("id") not in own_ids:
                own_ids.append(m.group("id"))
    # the document's own title with its own words ("This Consulting Agreement, dated …") is not a reference to another one
    own = T.norm_title(title)
    base_refs = [b for b in base_refs if T.norm_title(b.title) != own]
    if kind == "base" and any(b.evidence != "mention" for b in base_refs):
        # an agreement that names another instrument it belongs to is not a base (a statement of work, an SLA that forms part of
        # the MSA); a title merely mentioned in its opening ("Subject to the Data Processing Schedule") does not make it one
        kind = "other"
    return Instrument(doc.path, sha, title, source, tspan, kind, executed, executed_span, executed_ok, parties, pspan,
                      tuple(own_ids), tuple(base_refs), tuple(_mentions(doc, sha)), ambiguous)


_BASE_DATED = re.compile(
    rf"(?:\b(?:the|THE)\s+|\b(?:to|TO|of|OF|under|UNDER|Further\s+to|further\s+to)\s+(?:the\s+|THE\s+|that\s+certain\s+)?)(?P<t>{TITLE}?(?:,\s+{TITLE}?)?)\s*,?\s+"
    rf"(?:made\s+(?:on\s+|as\s+of\s+)?|dated\s+(?:on\s+|as\s+of\s+)?|DATED\s+|of\s+|entered\s+into\s+(?:on\s+|as\s+of\s+)?|signed\s+(?:on\s+)?|"
    rf"issued\s+(?:on\s+)?|effective\s+(?:as\s+of\s+|on\s+)?)"
    rf"(?P<d>{T.DATE_RE.pattern})")
_BASE_PARTIES = re.compile(rf"\b(?:to|under|relating\s+to)\s+the\s+(?P<t>{TITLE}?)\s+between\s+(?P<a>.+?)\s+and\s+(?P<b>.+?)(?=\s*(?:,|;|\.\s|\.$|\.\.|\n|$|\bmade\b|\bdated\b))")
_BASE_TITLE_ONLY = re.compile(rf"\b(?:to|under|relating\s+to|with|for)\s+the\s+(?P<t>{TITLE}?)(?=\s*(?:[.,;(]|\s+(?:and|is|which)\b|$))")


def _title_ok(t: str) -> bool:
    w = t.split()
    return 1 <= len(w) <= 10 and bool(re.search(r"[A-Z]", t)) and not re.fullmatch(r"(?:this|that|the)\b.*", t, re.I) and \
        _kind_of(t) != "other" or bool(re.search(r"\b(?:Notice|Letter|Exhibit|Schedule|Order|Agreement|Licen[cs]e|Lease)\b", t, re.I))


#: An instrument's heading that names the agreement it belongs to: "AMENDMENT No. 1 TO RIG CHARTER AGREEMENT", "FIRST AMENDMENT
#: TO CONSULTING AGREEMENT", "STATEMENT OF WORK No. 1 under the Master Services Agreement", "EXHIBIT A … to the MSA" (the general
#: "<instrument> to / under / pursuant to <agreement>" heading form).
_HEAD_REF = re.compile(r"^\s*(?P<k>.{0,80}?\b(?:amendment|variation|addendum|supplement|side\s+letter|change\s+order|rider|"
                       r"modification|extension|exhibit|schedule|annex|appendix|statement\s+of\s+work|sow|work\s+order|order\s+form|"
                       r"rate\s+card|price\s+list|notice|letter|certificate)\b.{0,40}?)\s+(?:to|under|pursuant\s+to|relating\s+to|"
                       r"issued\s+under)\s+(?:the\s+|that\s+certain\s+|an?\s+)?(?P<t>[A-Za-z][^\n.;,()]{1,80}?)"
                       r"(?=\s*(?:\(|\.|,|;|$|\n|\s+(?:between|dated|made|with|of\s+\d|for\s+the|effective)\b))", re.I)
#: A dated reference described in words rather than by its title: "the parties entered into a testing services agreement dated
#: 9 January 2024", "parties to that certain Consulting Agreement, effective as of July 11, 2016", "Facility letter dated 11
#: July 2023". Its words name only the kind of instrument; the linker needs the date to resolve it to exactly one base.
_BASE_DESCRIBED = re.compile(
    rf"(?:\b(?:the|a|an|that\s+certain|to|of|under)\s+|^\s*)(?P<t>(?:[A-Za-z][\w&'’\-]*\s+){{0,6}}?(?i:agreement|contract|"
    rf"letter|licen[cs]e|lease|note|terms|charter|deed))\s*,?\s*(?:\((?:as\s+)?[^()]{{0,120}}\)\s*,?\s*)?"
    rf"(?i:made|dated|entered\s+into|signed|effective|executed|issued)(?:\s+(?i:on|as\s+of))?\s+(?:(?i:this)\s+)?"
    rf"(?P<d>{T.DATE_RE.pattern})", re.M)
#: A reference that makes the instrument a part of another ("This SLA forms part of the MSA", "is incorporated into the …").
_PART_OF = re.compile(rf"\b(?:forms?\s+(?:a\s+)?part\s+of|is\s+incorporated\s+(?:in|into)|is\s+(?:issued|entered\s+into|made)\s+"
                      rf"(?:under|pursuant\s+to))\s+(?:the\s+|that\s+certain\s+)?(?P<t>{TITLE}?)(?=\s*(?:[.,;(]|\s+(?:and|between|dated|made)\b|$))")


#: "<instrument> TO <agreement> dated <date>": the date is the instrument's own, not the agreement's (the heading form).
_OWN_DATE_BEFORE = re.compile(r"\b(?i:amendment|variation|addendum|supplement|side\s+letter|change\s+order|rider|modification)\b[^\n.;]{0,30}?"
                              r"\s(?i:to|of)\s+(?:(?i:the|that\s+certain|an?)\s+)?$")


def _base_refs(doc: Document, sha: str, head: str, units: Sequence[T.Unit],
               heading: Tuple[int, int] = (0, 0)) -> Tuple[List[BaseRef], List[Tuple[int, int]]]:
    out: List[BaseRef] = []
    spans: List[Tuple[int, int]] = []
    first_end = max(units[0].end if units else 0, heading[1])
    ha, hb = heading
    if hb > ha:
        line = re.sub(r"\s*\n\s*", " ", doc.text[ha:hb])
        m = _HEAD_REF.match(line)
        t = m.group("t").strip() if m else ""
        if m and t and not T.dates_in(t) and _kind_of(t) in ("base", "restatement", "other") and len(t.split()) <= 10:
            # the heading names the agreement this instrument belongs to (by title, initials or a defined short name)
            i = doc.text.find(t.split()[0], ha)
            j = doc.text.find(t.split()[-1], i) + len(t.split()[-1]) if i >= 0 else -1
            if 0 <= i < j <= hb:
                out.append(BaseRef(t, "", (), "", "heading", _span(doc, sha, i, j)))
                spans.append((i, j))
    for m in _BASE_DATED.finditer(head):
        t = m.group("t").strip()
        ds = T.dates_in(m.group("d"))
        if not t or not ds or not _title_ok(t) or "\n\n" in m.group(0) or \
                _OWN_DATE_BEFORE.search(head[max(0, m.start("t") - 80):m.start("t")]):
            continue
        ev = "heading" if m.start() < first_end else "recital"
        out.append(BaseRef(t, ds[0][2], (), "", ev, _span(doc, sha, m.start("t"), m.end())))
        spans.append((m.start(), m.end()))
    for m in _BASE_PARTIES.finditer(head):
        t = m.group("t").strip()
        if not _title_ok(t) or any(a <= m.start("t") < b for a, b in spans):
            continue
        ps = tuple(p for p in (_clean_party(m.group("a")), _clean_party(m.group("b"))) if p)
        ev = "heading" if m.start() < first_end else "recital"
        out.append(BaseRef(t, "", ps, "", ev, _span(doc, sha, m.start("t"), m.end())))
        spans.append((m.start(), m.end()))
    for m in _BASE_DESCRIBED.finditer(head):
        t = " ".join(m.group("t").split())
        ds = T.dates_in(m.group("d"))
        if not ds or any(a <= m.start("t") < b or a <= m.start("d") < b for a, b in spans) or \
                re.fullmatch(r"(?i:this|the)\b.*", t) or "\n\n" in m.group(0) or _OWN_DATE_BEFORE.search(head[max(0, m.start("t") - 80):m.start("t")]):
            continue
        ev = "heading" if m.start() < first_end else "recital"
        out.append(BaseRef(t, ds[0][2], (), "", ev, _span(doc, sha, m.start("t"), m.end())))
        spans.append((m.start(), m.end()))
    for m in _PART_OF.finditer(head):
        t = m.group("t").strip()
        if not t or any(a <= m.start("t") < b for a, b in spans):
            continue
        out.append(BaseRef(t, "", (), "", "heading" if m.start() < first_end else "recital",
                           _span(doc, sha, m.start("t"), m.end("t"))))
        spans.append((m.start("t"), m.end("t")))
    for m in _BASE_TITLE_ONLY.finditer(head[:first_end + 400]):
        t = m.group("t").strip()
        if not _title_ok(t) or any(a <= m.start("t") < b for a, b in spans):
            continue
        out.append(BaseRef(t, "", (), "", "mention", _span(doc, sha, m.start("t"), m.end("t"))))
    return out, spans


_MENTION = re.compile(rf"\b(?:the|of|in|by|to)\s+(?P<t>(?:(?:{_TITLE_WORD})(?:\s+{_TITLE_WORD}){{0,6}}?\s+)?"
                      rf"(?:Agreement|Notice|Letter|Exhibit\s+[A-Z](?:-\d+)?|Schedule(?:\s+\d+)?|Order(?:\s+No\.?\s*\d+)?|Licen[cs]e|Lease)"
                      rf"(?:\s+No\.?\s*\d+)?(?:\s*\([A-Za-z0-9 \-]{{1,24}}\))?)")


def _mentions(doc: Document, sha: str) -> List[BaseRef]:
    out: List[BaseRef] = []
    seen = set()
    for m in _MENTION.finditer(doc.text[:T.MAX_DOCUMENT_CHARS]):
        t = m.group("t").strip()
        k = T.norm_title(t)
        if k in seen or len(out) >= 200:
            continue
        seen.add(k)
        out.append(BaseRef(t, "", (), "", "mention", _span(doc, sha, m.start("t"), m.end("t"))))
    return out


# ------------------------------------------------------------------------------------------------ values
#: The currency a bare ``$`` stands for while one document is read: the one currency its contract family states (set by
#: :func:`extract_document`'s ``dollar``; :func:`.graph.build` decides it from the family's own documents). Unset: a bare ``$``
#: amount has no typed value.
_DOLLAR: "contextvars.ContextVar[Optional[str]]" = contextvars.ContextVar("contracts_dollar", default=None)


class reading_dollar:
    """Read bare ``$`` amounts as ``currency`` inside the ``with`` block (a verifier re-reading values of a set whose documents
    were read with that one currency). ``None``: unchanged."""

    def __init__(self, currency: Optional[str]) -> None:
        self.currency, self.tok = currency, None

    def __enter__(self) -> None:
        if self.currency:
            self.tok = _DOLLAR.set(self.currency)

    def __exit__(self, *exc) -> None:
        if self.tok is not None:
            _DOLLAR.reset(self.tok)


def one_dollar(facts) -> Optional[str]:
    """The one currency the documents' bare ``$`` amounts were read as, or ``None`` (none, or several: a value read as one
    dollar is then not confirmed when re-read, so it is withheld)."""
    used = {f.dollar for f in facts if f.dollar}
    return next(iter(used)) if len(used) == 1 else None


def typed(vm: T.ValueMatch, dollar: Optional[str] = None) -> Optional[TypedValue]:
    """The strict typed value of a value match (``None`` when the strict parser refuses it). ``raw`` is the verbatim text.
    ``dollar``: the currency a bare ``$`` stands for (else the one of the document being read, else none)."""
    dollar = dollar or _DOLLAR.get()
    try:
        if vm.kind == "money":
            v = parse_money(vm.canonical, dollar=dollar)
            return TypedValue.money(v.major_amount, v.currency, raw=vm.raw)
        if vm.kind == "percent":
            return TypedValue.percent(parse_percent(vm.canonical).amount, raw=vm.raw)
        if vm.kind == "duration":
            v = parse_duration(vm.canonical)
            return TypedValue.duration(v.amount, v.unit, raw=vm.raw)
        if vm.kind == "count":
            return TypedValue.count(int(vm.canonical), raw=vm.raw)
        if vm.kind == "rate":
            inner = vm.canonical
            q = parse_money(inner, dollar=dollar) if re.search(r"[A-Z]{3}|[€£$₹₩]", inner) else parse_percent(inner)
            return TypedValue.rate(q, vm.per, raw=vm.raw)
    except (TypedValueError, ValueError):
        return None
    return None


def one_value(doc: Document, sha: str, start: int, end: int) -> Tuple[Optional[TypedValue], Optional[Span], int]:
    """The single typed value written in ``text[start:end]`` (value, its span, number of values found)."""
    found = [(vm, typed(vm)) for vm in T.value_matches(doc.text[start:end])]
    found = [(vm, v) for vm, v in found if v is not None]
    if len(found) != 1:
        return None, None, len(found)
    vm, v = found[0]
    return v, _span(doc, sha, start + vm.start, start + vm.end), 1


# ------------------------------------------------------------------------------------------------ provisions
_NUM = re.compile(r"^\s*(?:(?P<kind>Section|Clause|Paragraph|Article)\s+)?(?P<n>\d+(?:\.\d+)*)[.)]?(?=\s)", re.I)
_CAP_UPPER = re.compile(r"\s*(?P<c>[A-Z][A-Z0-9 \-'’/&]{2,60}?)\s*:\s+")
_CAP_PAREN = re.compile(r"\s*\((?P<c>[A-Za-z][A-Za-z0-9 \-'’/&]{2,60})\)\s*[.:]\s+")
_CAP_TITLE = re.compile(r"\s*(?P<c>(?:[A-Z][a-z'’\-]+)(?:\s+(?:[A-Z][a-z'’\-]+|of|and|for)){0,4})\s*[.:]\s+(?=[A-Z])")
_BULLET = re.compile(r"^\s*(?:[-*•]\s+)?(?:\*\*)?(?P<c>[A-Za-z][A-Za-z0-9 \-'’/&()]{1,50}?)(?:\*\*)?\s*:\s+(?=\S)")
_DEFINES = re.compile(r"[\"“](?P<t>[A-Za-z][^\"“”]{1,60}?)[\"”]\s+(?:means|shall\s+mean|has\s+the\s+meaning(?:\s+of)?|is|refers\s+to)\b")


def _provision(doc: Document, sha: str, u: T.Unit) -> Tuple[Provision, int]:
    """The provision of a unit and the offset (in the unit) where its body starts."""
    m = _NUM.match(u.text)
    caption = ""
    pos = 0
    numbered = bool(m)
    clause = m.group("n") if m else f"u{u.index}"
    if m:
        pos = m.end()
        for rx in (_CAP_UPPER, _CAP_PAREN, _CAP_TITLE):
            c = rx.match(u.text, pos)
            if c and len(c.group("c").split()) <= 6:
                caption, pos = c.group("c").strip(), c.end()
                break
    else:
        b = _BULLET.match(u.text)
        if b and not T.dates_in(b.group("c")) and len(b.group("c").split()) <= 6 and u.text.lstrip()[:1] in "-*•" + "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
            if len(u.text) < 300:
                caption, pos = b.group("c").strip(" *"), b.end()
    return Provision(clause, caption, _span(doc, sha, u.start, u.end), numbered), pos


_SUBJECT_OF = re.compile(r"\b(?i:a|an|the)\s+(?P<np>(?:[A-Za-z][\w'’\-]*\s+){0,3}[A-Za-z][\w'’\-]*)\s+(?:of\s+this\s+\w+\s+)?"
                         r"(?:of|is|shall\s+be|will\s+be|at|equals?)\s+(?:the\s+sum\s+of\s+)?$")
_SKIP_NP = re.compile(r"^(?:rebate|day\s+rate|fee\s+for|period\s+of|sum|total|amount|figure|rate\s+of|maximum|minimum|term\s+of)\b", re.I)


#: Sentences that do not state the instrument's own current value: history, quotations of or remarks about other contracts,
#: references, comparisons and examples. They never become assertions.
_NON_ASSERTING = re.compile(
    r"\b(?:previously|formerly|originally|original|initial(?:ly)?|historic(?:al|ally)?|earlier|old|superseded|existing|"
    r"at\s+signing|was|were|had\s+been|used\s+to|before\s+(?:this|the)\b|prior\s+to|until\s+now|"
    r"for\s+(?:reference|comparison|information|illustration)(?:\s+only)?|by\s+way\s+of\s+(?:example|illustration)|for\s+example|e\.g\.|"
    r"example|illustrat\w*|notes?\s+that|reads?\s*:|(?:contract|agreement|arrangement)\s+with|under\s+(?:its|their|a|an|another)\s+"
    r"(?:contract|agreement)|under\s+the\s+(?:[A-Z][\w&.\-]*\s+){1,4}(?:agreement|contract)|proposed|draft|quoted?)\b", re.I)
#: Instruments whose own statements are facts of the family: the base and an instrument that says it restates it.
ASSERTING_KINDS = ("base", "restatement")


def _asserting(sentence: str, defined: str = "", key: str = "") -> bool:
    """The sentence states its instrument's own current value: no history, reference, example or quotation marker. Words that
    are part of the slot's own name ("Initial Term") are not markers."""
    s = sentence.replace(f'"{defined}"', "").replace(f"“{defined}”", "") if defined else sentence
    for w in (key or "").split():
        s = re.sub(rf"\b{re.escape(w)}\b", " ", s, flags=re.I)
    return not _NON_ASSERTING.search(s) and not re.search(r"[\"“”]", s)


#: A slot whose name says it is a date ("Expiry Date", "Maturity Date", "Commencement Date", "Termination Date", "End Date",
#: "Completion Deadline"): a calendar date is its value. The general drafting form of a defined date.
_DATE_TERM = re.compile(r"\b(?:date|deadline|expiry|expiration|maturity)\b", re.I)


def _date_value(doc: Document, sha: str, start: int, end: int) -> Tuple[Optional[TypedValue], Optional[Span]]:
    """The one calendar date written in ``text[start:end]`` when no other typed value is (a date slot's value), in a form the
    runtime-contracts date check reads ("30 April 2026", "April 30, 2026", ISO); else nothing."""
    text = doc.text[start:end]
    if T.value_matches(text):
        return None, None
    ds = T.dates_in(text)
    if len(ds) != 1:
        return None, None
    s, e, iso = ds[0]
    raw = text[s:e]
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}|\d{1,2} [A-Za-z]+ \d{4}|[A-Za-z]+ \d{1,2}, \d{4}", " ".join(raw.split())):
        return None, None
    return TypedValue.of_date(iso, raw=raw), _span(doc, sha, start + s, start + e)


def _assertions(doc: Document, sha: str, prov: Provision, body_at: int, u: T.Unit,
                terms: List[Term], out: List[Assertion], kind: str = "", refs: Optional[List[Change]] = None,
                statement: bool = False) -> None:
    """Assertions of a base or restatement provision. With ``statement``, the same reading of another instrument's provision,
    kept only so an unread statement of a family slot can be reported (never a fact)."""
    if kind not in ASSERTING_KINDS:
        return
    body_start = u.start + body_at
    vals = [(vm, typed(vm)) for vm in T.value_matches(doc.text[body_start:u.end])]
    vals = [(vm, v) for vm, v in vals if v is not None]
    # defined terms (each definition sentence)
    for s, e, sent in T.sentences(doc.text[u.start:u.end], u.start):
        for m in _DEFINES.finditer(sent):
            if T.change_signals(sent) and not re.search(r"\b(?:means|has\s+the\s+meaning)\b", sent):
                continue
            term = m.group("t").strip()
            terms.append(Term(prov.clause, term, _span(doc, sha, s, e)))
            v, vspan, n = one_value(doc, sha, s + m.end(), e)
            if v is None and n == 0 and _DATE_TERM.search(m.group("t")):
                v, vspan = _date_value(doc, sha, s + m.end(), e)
            if v is not None and not T.change_signals(T.BOILERPLATE.sub(" ", sent)) and _asserting(sent, m.group("t"), T.slot_key_of(m.group("t"))):
                out.append(Assertion(prov.clause, T.slot_key_of(term), term, "term", v, vspan, _span(doc, sha, s, e)))
                return
    if not vals and prov.caption and _DATE_TERM.search(prov.caption):
        dv, dspan = _date_value(doc, sha, body_start, u.end)
        if dv is not None:
            sent = next(((s, e) for s, e, _ in T.sentences(doc.text[u.start:u.end], u.start) if s <= dspan.start < e), None)
            if sent is not None and not T.change_signals(doc.text[sent[0]:sent[1]]) and \
                    _asserting(doc.text[sent[0]:sent[1]], key=T.slot_key_of(prov.caption)):
                out.append(Assertion(prov.clause, T.slot_key_of(prov.caption), prov.caption, "caption" if prov.numbered else "label",
                                     dv, dspan, _span(doc, sha, *sent)))
            return
    if not vals:
        if refs is not None and prov.caption and prov.numbered and kind in ("base", "restatement"):
            _caption_ref(doc, sha, prov, body_start, u, refs)
        return
    if len(vals) != 1:
        return                      # several values in one provision: which one states the fact cannot be told
    vm, v = vals[0]
    vstart = body_start + vm.start
    sent = next(((s, e) for s, e, _ in T.sentences(doc.text[u.start:u.end], u.start) if s <= vstart < e), (u.start, u.end))
    sentence = doc.text[sent[0]:sent[1]]
    if T.change_signals(sentence):
        return                      # a change is read as a change
    vspan = _span(doc, sha, vstart, body_start + vm.end)
    if prov.caption:
        if not _asserting(sentence, key=T.slot_key_of(prov.caption)):
            return                  # history, quotes, references and examples state nothing
        out.append(Assertion(prov.clause, T.slot_key_of(prov.caption), prov.caption, "caption" if prov.numbered else "label",
                             v, vspan, _span(doc, sha, *sent)))
        return
    if not prov.numbered and not statement:
        return
    before = doc.text[sent[0]:vstart]
    m = _SUBJECT_OF.search(before[-120:])
    if m and not _SKIP_NP.match(m.group("np")):
        np_ = re.sub(r"\s+of\s+this\s+\w+$", "", m.group("np"))
        if not _asserting(sentence, key=T.slot_key_of(np_)):
            return
        out.append(Assertion(prov.clause, T.slot_key_of(np_), np_, "subject" if prov.numbered else "subject_unnumbered", v, vspan,
                             _span(doc, sha, *sent)))


_TERM_USE = re.compile(r"\b(?:the|The)\s+(?P<t>[A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,3})\b(?!\s+(?:of|to|and)\b)")


def _caption_ref(doc: Document, sha: str, prov: Provision, body_start: int, u: T.Unit, out: List["Change"]) -> None:
    """A captioned clause that states no value of its own and names exactly one capitalised term ("6.2 CURE RIGHT: ... within the
    Cure Period"; "3.1 MONTHLY FEE: The Monthly Fee is the Standard Rate.") takes that term's value: a set by reference. The
    linker keeps it only if the term is a slot of the family."""
    body = doc.text[body_start:u.end]
    cap_key = T.slot_key_of(prov.caption)
    uses = [m for m in _TERM_USE.finditer(body) if T.slot_key_of(m.group("t")) != cap_key]
    if len({T.slot_key_of(m.group("t")) for m in uses}) != 1 or T.change_signals(body) or re.search(r"\d", body):
        return                      # several terms, a change, or a figure ("24 times the Monthly Fee") are not read here
    m = uses[0]
    sent = next(((s, e) for s, e, _ in T.sentences(body, body_start) if s <= body_start + m.start() < e), None)
    if sent is None:
        return
    label = m.group("t")
    out.append(Change(prov.clause, "setref", Target("slot", cap_key, prov.caption), _span(doc, sha, *sent), "caption_ref",
                      ref=Target("slot", T.slot_key_of(label), label,
                                 anchor=_span(doc, sha, body_start + m.start("t"), body_start + m.end("t")))))


# ------------------------------------------------------------------------------------------------ changes
_NP = r"(?:[A-Za-z][\w'’\-]*)(?:\s+[A-Za-z][\w'’\-]*){0,5}?"
_LOCWORD = r"(?:Section|Clause|Paragraph|Article)"
_LOC_RE = re.compile(rf"(?:\b(?P<kind>{_LOCWORD})s?\s+|(?P<para>§)\s*)(?P<n>\d+(?:\.\d+)*)(?:\s*\((?P<cap>[^()]{{2,60}})\))?"
                     rf"(?:\s+of\s+(?:the\s+)?(?P<t>(?!this\b|that\b)(?:{TITLE}?))(?:\s+dated\s+(?P<d>{T.DATE_RE.pattern}))?(?=\s+(?:is|are|and|has|shall|was)\b|\s*[,:;.]|$))?", re.I)
#: Wording that limits a change to part of what it changes (some orders, some parties, a period, a subset). Such a change
#: cannot be represented as a change of the whole slot, so it is left unresolved (``partial_scope``).
_QUALIFIED = re.compile(
    r"\bfor\s+(?:orders|purchases|services|work|deliveries|invoices|customers|users)\s+(?:placed|made|provided|issued|by|of|under)\b"
    r"|\b(?:only\s+)?for\s+(?:the\s+)?(?:affiliates?|subsidiar(?:y|ies))\b|\bin\s+respect\s+of\b|\bwith\s+respect\s+to\b|\bin\s+relation\s+to\b"
    r"|\bto\s+the\s+extent\b|\bfor\s+the\s+(?:period|duration|term)\s+of\b|\bduring\b|\bonly\s+(?:for|to|in|where|as\s+regards)\b"
    r"|\bexcept\b|\bsave\s+(?:for|that|as)\b|\bother\s+than\b|\bno\s+longer\s+appl(?:y|ies)\s+(?:to|at|in|for)\b|\bin\s+the\s+case\s+of\b"
    r"|\bexcluding\b|\bapart\s+from\b|\bas\s+regards\b|\bwith\s+the\s+exception\s+of\b|\bat\s+(?:the\s+)?site\b|\bfor\s+site\b", re.I)
#: Words that make a change wait for something ("subject to ...", "if ...", "unless ...", "upon ..."). The change is read with its
#: condition recorded verbatim (``Change.conditions``); a resolver can then never treat it as unconditional.
_CONDITION = re.compile(r"\b(?:subject\s+to|if|unless|upon|on\s+condition\s+that|provided\s+(?:that|always)|conditional\s+(?:on|upon)|"
                        r"until|once|when|whenever|in\s+the\s+event\s+(?:of|that)|as\s+soon\s+as|after)\b", re.I)
#: What may follow a value at the end of a change sentence: nothing, the place of the provision, "respectively", or an effective date.
_ALLOWED_TAIL = re.compile(rf"^\s*(?:in\s+the\s+Agreement)?\s*(?:for\s+all\s+purposes\s+of\s+the\s+Agreement)?\s*(?:respectively)?"
                           rf"\s*(?:,?\s*with\s+effect\s+from\s+(?:{T.DATE_RE.pattern}|the\s+date\s+of\s+(?:this\s+\w+|signature)))?\s*[.;]?\s*$")




#: What may follow "is deleted" / "is removed" / "no longer applies": nothing, "in its entirety", a "[Reserved]" marker, "from the
#: Agreement", or an effective date. Anything else ("for Site B", "excluding ...", "at Site B") limits the deletion.
_DELETE_TAIL = re.compile(rf"^\s*(?:in\s+(?:its|their)\s+entirety)?\s*(?:and\s+(?:is\s+)?(?:replaced\s+with|marked)\s+[\"“]\[?Reserved\]?[\"”])?"
                          rf"\s*(?:and\s+is\s+removed\s+from\s+the\s+Agreement|from\s+the\s+Agreement)?"
                          rf"\s*(?:,?\s*with\s+effect\s+from\s+(?:{T.DATE_RE.pattern}|the\s+date\s+of\s+(?:this\s+\w+|signature)))?\s*[.;]?\s*$", re.I)
#: A tail that starts with a condition word: the condition is recorded on the change (``_conditions``), so the value stands.
_CONDITION_TAIL = re.compile(rf"^\s*,?\s*(?:{_CONDITION.pattern})", re.I)
#: A leading condition clause ("If the Customer exercises the option, the Monthly Fee is now ...").
_LEADING_CONDITION = re.compile(rf"^(?:{_CONDITION.pattern})[^,;]{{3,300}},\s+", re.I)


def _without_quotes(s: str) -> str:
    """``s`` with every quotation blanked (same length): words inside a quoted new text are not conditions of the change."""
    out = list(s)
    for a, b, _ in T.quoted(s):
        for i in range(a, b):
            out[i] = " "
    return "".join(out)


def _v(doc: Document, sha: str, sent_start: int, rel_a: int, rel_b: int) -> Tuple[Optional[TypedValue], Optional[Span], int]:
    return one_value(doc, sha, sent_start + rel_a, sent_start + rel_b)


class _SentenceReader:
    """Reads the changes of one sentence. Each ``form_*`` method returns the changes it read, or ``None`` if it does not apply."""

    def __init__(self, doc: Document, sha: str, clause: str, start: int, end: int, base_titles: Sequence[BaseRef],
                 kind: str = "", numbered: bool = True) -> None:
        self.doc, self.sha, self.clause, self.kind, self.numbered = doc, sha, clause, kind, numbered
        self.work = 0
        raw = doc.text[start:end]
        lead = re.match(r"^\s*(?:\d+(?:\.\d+)*[.)]?\s+|\([a-z0-9]{1,4}\)\s+|[-*•]\s+)?", raw)
        self.start = start + (lead.end() if lead else 0)
        self.end = end
        self.s = doc.text[self.start:end]
        self.base_titles = base_titles

    @property
    def span(self) -> Span:
        return _span(self.doc, self.sha, self.start, self.end)

    def sp(self, a: int, b: int) -> Span:
        return _span(self.doc, self.sha, self.start + a, self.start + b)

    def val_any(self, a: int, b: int) -> Tuple[Optional[TypedValue], Optional[Span], int]:
        """The single value in ``s[a:b]``, whatever follows it (a stated old value)."""
        return _v(self.doc, self.sha, self.start, a, b)

    def val(self, a: int, b: int) -> Tuple[Optional[TypedValue], Optional[Span], int]:
        """The single value in ``s[a:b]``. The text after it, to the end of the sentence (or of the quotation that holds it),
        must be empty or an allowed tail (:data:`_ALLOWED_TAIL`); anything else ("... USD 15,000 for the Transition") means the
        sentence says more than this rule reads, and no value is returned."""
        v, vs, n = _v(self.doc, self.sha, self.start, a, b)
        if v is None:
            return v, vs, n
        end = vs.end - self.start
        quote = next(((qa, qb) for qa, qb, _ in T.quoted(self.s) if qa <= vs.start - self.start < qb), None)
        tail = self.s[end:quote[1]] if quote else self.s[end:]
        if quote:
            tail = self.s[quote[1] + 1:]
        if not self._tail_ok(tail) and not _CONDITION_TAIL.match(tail):
            return None, None, n
        return v, vs, n

    def _tail_ok(self, tail: str) -> bool:
        """An allowed tail; "in the <title>" only when the title is the instrument this document's own opening names (its
        dated base reference) or "the Agreement". A figure stated "in the Cedar Supply Agreement" is about another contract."""
        m = re.match(rf"^\s*in\s+the\s+(?P<t>{TITLE}?)(?=\s*(?:,|\.|;|$|\s+for\s+all|\s+respectively|\s+with\s+effect))", tail)
        if m and T.norm_title(m.group("t")) != "agreement":
            own = {T.norm_title(b.title) for b in self.base_titles if b.date}
            if T.norm_title(m.group("t")) not in own:
                return False
            tail = tail[m.end():]
        return bool(_ALLOWED_TAIL.match(tail))

    def change(self, op: str, target: Target, form: str, value=None, vspan=None, old=None, ospan=None, ref=None) -> Change:
        return Change(self.clause, op, target, self.span, form, value, vspan, old, ospan, ref)

    def name_target(self, m: re.Match, group: str = "s") -> Target:
        label = re.sub(r"\s+provision$", "", re.sub(r",?\s+as\s+amended\s+to\s+date,?$", "", m.group(group).strip()), flags=re.I)
        label = re.sub(r"^(?:the|a|an)\s+", "", label, flags=re.I)
        return Target("slot", T.slot_key_of(label), label, anchor=self.sp(m.start(group), m.end(group)))

    def that_title(self, word: str) -> Tuple[str, str]:
        """``that Variation``: the one instrument this document's own opening names whose title contains ``word``."""
        hits = [b for b in self.base_titles if b.date and word.casefold() in b.title.casefold()]
        return (hits[0].title, hits[0].date) if len(hits) == 1 else ("", "")

    # -- forms -------------------------------------------------------------------------------------------------
    def read(self) -> Tuple[List[Change], Optional[str]]:
        s = self.s
        if len(s) > T.MAX_SENTENCE_CHARS:
            return [], "unread"
        sig = T.change_signals(s)
        # only explicit change wording makes a change. A plain "The Monthly Fee is USD 15,000." or "... shall be ..." in an
        # amending instrument is not read as one (its provision may be a recital, an example or about another contract); it
        # is kept as a statement, recorded as unread by the linker when it names a family slot
        names: Tuple[str, ...] = CHANGE_FORMS if sig else ("same_as", "equals_ref")   # a reference needs no word of change
        bare = _without_quotes(s)
        if sig and _QUALIFIED.search(bare):
            return [], "partial_scope"
        lead = _LEADING_CONDITION.match(bare)
        reader = self
        if lead:                                          # read the forms after the condition; the condition is kept below
            reader = _SentenceReader(self.doc, self.sha, self.clause, self.start + lead.end(), self.end, self.base_titles, self.kind)
        for name in names:
            self.work += 1
            got = getattr(reader, "form_" + name)()
            if got is None:
                continue
            if not got:
                return [], "unparsed"                     # the form applies but its value cannot be read exactly
            if _QUALIFIED.search(bare):
                return [], "partial_scope"
            conds = self._conditions(bare)
            if conds is None:
                return [], "unparsed_condition"
            return [replace(c, span=self.span, conditions=conds) for c in got], None
        return [], ("unparsed" if sig else None)

    def _conditions(self, bare: str) -> Optional[Tuple[Span, ...]]:
        """The verbatim condition clauses of the sentence (quotations excluded), or None when one cannot be delimited."""
        out: List[Span] = []
        for m in _CONDITION.finditer(bare):
            if bare[m.start():m.start() + 5].casefold() == "after" and re.match(r"after\s+the\s+date\s+of\s+(?:signature|this)", bare[m.start():], re.I):
                continue
            stop = re.compile(r",\s|;|\.\s|\.?$")
            e = stop.search(bare, m.end())
            end = e.start() if e else len(bare)
            if end - m.start() < len(m.group(0)) + 2:
                return None
            out.append(self.sp(m.start(), end))
        return tuple(out)

    def form_same_as(self):
        m = re.match(rf"^(?:The\s+)?(?P<s>{_NP})\s+(?:shall\s+be|is|are|will\s+be)\s+(?:the\s+same\s+as|equal\s+to|equivalent\s+to|identical\s+to)\s+"
                     rf"(?:the\s+)?(?P<r>{_NP})\s*\.?$", self.s, re.I)
        if not m:
            return None
        ref = self.name_target(m, "r")
        return [self.change("setref", self.name_target(m), "same_as", ref=ref)]

    def form_equals_ref(self):
        m = _LOC_RE.match(self.s)
        if not m:
            return None
        r = re.search(rf"\bso\s+that\s+(?:the\s+\w+\s+)?(?:equals?|is\s+the\s+same\s+as)\s+(?:the\s+)?(?P<r>{_NP})\s*\.?$", self.s, re.I)
        if not r:
            return None
        return [self.change("setref", self._loc_target(m), "equals_ref", ref=self.name_target(r, "r"))]

    def _loc_target(self, m: re.Match) -> Target:
        title, date = (m.group("t") or "").strip(), ""
        if m.group("d"):
            ds = T.dates_in(m.group("d"))
            date = ds[0][2] if ds else ""
        return Target("locator", clause=m.group("n"), caption=(m.group("cap") or "").strip(), title=title, date=date,
                      anchor=self.sp(m.start(), m.end()))

    def form_revoke_instrument(self):
        m = re.match(rf"^(?P<t>{TITLE}?)(?:\s+dated\s+(?P<d>{T.DATE_RE.pattern}))?\s+(?:is|are)\s+(?:hereby\s+)?(?:revoked|withdrawn|rescinded|cancelled|terminated)\b",
                     self.s)
        if not m or not _title_ok(m.group("t")) or re.match(rf"^(?:The\s+)?{_LOCWORD}\b", m.group("t"), re.I):
            return None
        if _kind_of(m.group("t")) not in ("amendment", "exhibit", "notice", "restatement"):
            return None
        ds = T.dates_in(m.group("d") or "")
        return [self.change("revoke", Target("instrument", title=m.group("t"), date=ds[0][2] if ds else "",
                                             anchor=self.sp(m.start("t"), m.end("t"))), "revoke_instrument")]

    def form_revoke_by_date(self):
        m = re.search(rf"\b(?:change|changes|variation|amendment)\s+made\s+by\s+the\s+(?:instrument|agreement|letter|document)\s+(?:signed|executed|dated)\s+(?:on\s+)?"
                      rf"(?P<d>{T.DATE_RE.pattern})\s+(?:is|are)\s+(?:hereby\s+)?(?:revoked|withdrawn|rescinded|cancelled)\b", self.s, re.I)
        if not m:
            return None
        # "the change made by the instrument signed on <date>": the one change that instrument makes (void); if it makes several,
        # which one is meant cannot be told and the linker leaves it unresolved
        return [self.change("patch", Target("provision_of", date=T.dates_in(m.group("d"))[0][2], anchor=self.sp(m.start("d"), m.end("d"))),
                            "void_by_date")]

    def _para_of(self) -> Optional[Tuple[re.Match, str, str]]:
        m = re.search(rf"\b(?:paragraph|clause|section)\s+(?P<n>\d+(?:\.\d+)*)\s+of\s+(?:(?:that|the\s+said)\s+(?P<w>[A-Z][A-Za-z]+)|(?:the\s+)?(?P<t>{TITLE}?))"
                      rf"(?:\s+dated\s+(?P<d>{T.DATE_RE.pattern}))?(?=\s+(?:is|are|has)\b|\s*[,:;]|\s+so\b)", self.s, re.I)
        if not m:
            return None
        if m.group("w"):
            title, date = self.that_title(m.group("w"))
            if not title:
                return None
        else:
            title = (m.group("t") or "").strip()
            ds = T.dates_in(m.group("d") or "")
            date = ds[0][2] if ds else ""
            if _kind_of(title) not in ("amendment", "notice", "exhibit", "restatement"):
                return None
        return m, title, date

    def form_void_paragraph(self):
        p = self._para_of()
        if not p or not re.search(r"\b(?:withdrawn|revoked|of\s+no\s+effect|void|rescinded)\b", self.s, re.I):
            return None
        m, title, date = p
        return [self.change("patch", Target("provision_of", clause=m.group("n"), title=title, date=date, anchor=self.sp(m.start(), m.end())),
                            "void_paragraph")]

    def form_patch_replace(self):
        p = self._para_of()
        if not p:
            return None
        m, title, date = p
        r = re.search(r"\breplacing\s+[\"“](?P<o>[^\"”]{1,200})[\"”]\s+with\s+[\"“](?P<n>[^\"”]{1,200})[\"”]", self.s, re.I)
        if not r:
            return None
        v, vs, _ = self.val(r.start("n"), r.end("n"))
        o, os_, _ = self.val_any(r.start("o"), r.end("o"))
        if v is None:
            return None
        return [self.change("patch", Target("provision_of", clause=m.group("n"), title=title, date=date, anchor=self.sp(m.start(), m.end())),
                            "patch_replace", v, vs, o, os_)]

    def form_patch_reads(self):
        p = self._para_of()
        if not p:
            return None
        m, title, date = p
        r = re.search(r"\b(?:so\s+that\s+(?:it|the\s+\w+(?:\s+\w+){0,3}?\s+it\s+states)\s+(?:reads|is|states)|now\s+reads|to\s+read)\s+(?P<n>[^;]{1,120}?)\s*(?:,\s*with\s+effect|\.?$)", self.s, re.I)
        if not r:
            return None
        v, vs, n = self.val(r.start("n"), r.end("n"))
        if v is None:
            return None
        out = [self.change("patch", Target("provision_of", clause=m.group("n"), title=title, date=date, anchor=self.sp(m.start(), m.end())),
                           "patch_reads", v, vs)]
        return out

    def form_patch_by_date(self):
        m = re.search(rf"\bprovision\s+of\s+the\s+(?:instrument|agreement|letter|document)\s+(?:signed|executed|dated)\s+(?:on\s+)?(?P<d>{T.DATE_RE.pattern})"
                      rf"\s+is\s+(?:changed|amended|varied|corrected)\s+so\s+that\s+its\s+(?:figure|amount|period|value)\s+reads\s+(?P<n>.+?)\.?$", self.s, re.I)
        if not m:
            return None
        v, vs, _ = self.val(m.start("n"), m.end("n"))
        if v is None:
            return None
        return [self.change("patch", Target("provision_of", clause="", date=T.dates_in(m.group("d"))[0][2], anchor=self.sp(m.start("d"), m.end("d"))),
                            "patch_by_date", v, vs)]

    def form_restate_instrument(self):
        m = re.search(rf"\b(?:amends,\s+restates\s+and\s+supersedes|restates\s+and\s+supersedes|replaces\s+in\s+its\s+entirety|in\s+substitution\s+for,?\s+and\s+replaces\s+in\s+its\s+entirety,?)\s+"
                      rf"(?:the\s+)?(?P<t>{TITLE}?)(?:\s+(?:issued|signed|dated|made)\s+(?:with\s+the\s+{TITLE}?\s+)?(?:dated\s+|on\s+)?(?P<d>{T.DATE_RE.pattern}))?(?=\s+and\b|\s*[,.;]|$)", self.s, re.I)
        if not m or not _title_ok(m.group("t")):
            return None
        ds = T.dates_in(m.group("d") or "")
        return [self.change("restate", Target("instrument", title=m.group("t").strip(), date=ds[0][2] if ds else "",
                                              anchor=self.sp(m.start("t"), m.end("t"))), "restate_instrument")]

    def form_defined_term(self):
        pats = (
            rf"\bthe\s+definition\s+of\s+[\"“](?P<t>[^\"”]{{2,60}})[\"”](?:\s+in\s+the\s+{_NP})?\s+is\s+amended\s+to\s+mean\s+(?P<n>.+?)\.?$",
            r"\bso\s+that\s+the\s+definition\s+of\s+[\"“](?P<t>[^\"”]{2,60})[\"”]\s+means\s+(?P<n>.+?)\.?$",
            r"^[\"“](?P<t>[^\"”]{2,60})[\"”]\s+is\s+redefined\s+as\s+(?P<n>.+?)(?:\s+for\s+all\s+purposes.*)?\.?$",
            r"\bthe\s+term\s+[\"“](?P<t>[^\"”]{2,60})[\"”],\s+the\s+term\s+now\s+stands\s+for\s+(?P<n>.+?)\.?$",
            r"^[\"“](?P<t>[^\"”]{2,60})[\"”]\s+(?:now\s+)?(?:means|shall\s+mean|stands\s+for)\s+(?P<n>.+?)\.?$",
        )
        for p in pats:
            m = re.search(p, self.s, re.I)
            if m:
                v, vs, _ = self.val(m.start("n"), m.end("n"))
                if v is None:
                    return []
                t = m.group("t").strip()
                return [self.change("set", Target("slot", T.slot_key_of(t), t, anchor=self.sp(m.start("t"), m.end("t"))), "defined_term", v, vs)]
        return None

    def form_locator(self):
        locs = [m for m in _LOC_RE.finditer(self.s) if not re.search(r"(?:pursuant\s+to|subject\s+to|in\s+accordance\s+with|as\s+set\s+out\s+in|"
                                                                     r"referred\s+to\s+in|under|see|notwithstanding)\s*$", self.s[:m.start()], re.I)]
        if not locs:
            return None
        s = self.s
        # two provisions revised to two values ("... read 30 days and 180 days respectively")
        if len(locs) == 2:
            r = re.search(r"\bread\s+(?P<a>.+?)\s+and\s+(?P<b>.+?)\s+respectively\b", s, re.I)
            if r:
                va, sa, _ = self.val_any(r.start("a"), r.end("a"))
                vb, sb, _ = self.val(r.start("b"), r.end("b"))
                if va is None or vb is None:
                    return []
                return [self.change("set", self._loc_target(locs[0]), "locator_pair", va, sa),
                        self.change("set", self._loc_target(locs[1]), "locator_pair", vb, sb)]
        if len(locs) != 1:
            return []
        m = locs[0]
        tgt = self._loc_target(m)
        if re.search(r"\b(?:deleted|struck\s+out|removed)\b", s, re.I) and not re.search(r"\b(?:substituted|replaced\s+(?:it\s+)?with\s+[\"“](?!\[?Reserved)|inserted|to\s+read)\b", s, re.I):
            d = re.search(r"\b(?:is|are)\s+(?:hereby\s+)?(?:deleted|struck\s+out|removed)(?P<tail>.*)$", s, re.I | re.S)
            if not d or d.start() < m.end() or not _DELETE_TAIL.match(d.group("tail")):
                return []                              # a deletion limited to part of the provision is not read
            return [self.change("delete", tgt, "locator_delete")]
        q = T.quoted(s)
        r = re.search(r"\bdeleting\s+[\"“](?P<o>[^\"”]+)[\"”]\s+and\s+replacing\s+it\s+with\s+[\"“](?P<n>[^\"”]+)[\"”]", s, re.I) or \
            re.search(r"\breplacing\s+[\"“](?P<o>[^\"”]+)[\"”]\s+with\s+[\"“](?P<n>[^\"”]+)[\"”]", s, re.I) or \
            re.search(r"\bthe\s+(?:figure|amount|sum|period|rate)\s+(?P<o>.+?)\s+is\s+replaced\s+by\s+(?P<n>.+?)\.?$", s, re.I) or \
            re.search(r"\bthat\s+read\s+(?P<o>.+?)\s+in\s+.+?\s+now\s+reads\s+(?P<n>.+?)\.?$", s, re.I)
        if r:
            v, vs, _ = self.val(r.start("n"), r.end("n"))
            o, os_, _ = self.val_any(r.start("o"), r.end("o"))
            if v is None:
                return []
            return [self.change("set", tgt, "locator_replace", v, vs, o, os_)]
        if re.search(r"\b(?:to\s+read|substituted|reinstated|restated|now\s+reads?)\b", s, re.I) and q:
            a, b, _inner = q[-1]
            v, vs, _ = self.val(a, b)
            if v is None:
                return []
            return [self.change("set", tgt, "locator_restate", v, vs)]
        r = re.search(r"\b(?:so\s+that\s+the\s+operative\s+(?:figure|amount|period)\s+is|(?:is|are)\s+changed\s+to|(?:is|are)\s+amended\s*(?::|to\s+read)|now\s+reads?|"
                      r"(?:is|are)\s+(?:revised|varied|amended)\s+so\s+that\s+(?:it|the\s+\w+)\s+(?:reads|is))\s+(?P<n>.+?)\.?$", s, re.I)
        if r and r.start() >= m.start():
            v, vs, _ = self.val(r.start("n"), r.end("n"))
            if v is None:
                return []
            return [self.change("set", tgt, "locator_set", v, vs)]
        return []

    _REL_VERB = r"(?P<verb>increased|decreased|reduced|raised|lowered)"

    def form_relative(self):
        s = self.s
        pats = (
            rf"^(?:The\s+)?(?P<s>{_NP})(?:,\s*as\s+amended\s+to\s+date,)?\s+(?:shall\s+be|is|are|will\s+be)\s+{self._REL_VERB}\s+by\s+(?P<p>\d+(?:\.\d+)?)\s*(?:%|per\s?cent)",
            rf"^An?\s+(?P<p>\d+(?:\.\d+)?)\s*%\s+adjustment\s+\({self._REL_VERB}\)\s+applies\s+to\s+the\s+(?P<s>{_NP})\s+then\s+(?:payable|applicable|in\s+force)",
        )
        for p in pats:
            m = re.search(p, s, re.I)
            if m:
                sign = "-" if m.group("verb").lower() in ("decreased", "reduced", "lowered") else ""
                unit = re.match(r"\s*(?:%|per\s?cent\b|percent\b)", s[m.end("p"):])
                pe = m.end("p") + (unit.end() if unit else 0)
                pct = TypedValue.percent(sign + m.group("p"), raw=s[m.start("p"):pe])
                to = re.match(r"\s+to\s+(?P<n>.+?)\.?$", s[pe:])
                if to:
                    # "increased by 5% to USD 14,280": a set of the stated figure, the percentage kept as corroboration; the
                    # linker refuses it when the figures disagree with the value it replaces
                    v, vs, _ = self.val(pe + to.start("n"), pe + to.end("n"))
                    if v is None:
                        return []
                    return [Change(self.clause, "set", self.name_target(m), self.span, "relative_to", v, vs,
                                   delta=pct, delta_span=self.sp(m.start("p"), pe))]
                if p is pats[0] and not self._tail_ok(s[pe:]) and not re.match(r"\s+over\s+the\s+(?P<x>.+)$", s[pe:]):
                    return []
                return [self.change("relative", self.name_target(m), "relative", pct, self.sp(m.start("p"), pe))]
        return None

    def form_delete_by_name(self):
        m = re.match(rf"^(?:The\s+)?(?P<s>{_NP})\s+(?:provision\s+)?(?:no\s+longer\s+applies|is\s+(?:hereby\s+)?(?:deleted|removed))(?P<tail>.*)$", self.s, re.I | re.S)
        if not m or re.search(r"\bpreviously\b", self.s, re.I):
            return None
        if not _DELETE_TAIL.match(m.group("tail")):
            return []                                  # "... is deleted for Site B": not a deletion of the whole slot
        return [self.change("delete", self.name_target(m), "delete_by_name")]

    def form_reinstate_by_name(self):
        m = re.match(rf"^(?:The\s+)?(?P<s>{_NP})\s+provision,\s+previously\s+(?:removed|deleted),\s+is\s+(?:restored|reinstated)\b", self.s, re.I)
        if not m:
            return None
        q = T.quoted(self.s)
        if not q:
            return []
        v, vs, _ = self.val(q[-1][0], q[-1][1])
        return [self.change("set", self.name_target(m), "reinstate_by_name", v, vs)] if v is not None else []

    def form_set_two(self):
        m = re.match(rf"^(?:The\s+)?(?P<s>{_NP})\s+is\s+set\s+at\s+(?P<a>.+?)\s+and\s+the\s+(?P<s2>{_NP})\s+at\s+(?P<b>.+?)\.?$", self.s, re.I)
        if not m:
            return None
        va, sa, _ = self.val_any(m.start("a"), m.end("a"))
        vb, sb, _ = self.val(m.start("b"), m.end("b"))
        if va is None or vb is None:
            return []
        return [self.change("set", self.name_target(m), "set_two", va, sa), self.change("set", self.name_target(m, "s2"), "set_two", vb, sb)]

    def form_varied_from_to(self):
        m = re.match(rf"^(?:The\s+)?(?P<s>{_NP})\s+(?:is|are|shall\s+be)\s+(?:hereby\s+)?(?:varied|changed|amended|increased|decreased|reduced|raised|lowered|extended|"
                     rf"shortened)\s+from\s+(?P<o>.+?)\s+to\s+(?P<n>.+?)(?:,\s*with\s+effect.*)?\.?$", self.s, re.I)
        if not m:
            return None
        v, vs, _ = self.val(m.start("n"), m.end("n"))
        o, os_, _ = self.val_any(m.start("o"), m.end("o"))
        if v is None:
            return []
        return [self.change("set", self.name_target(m), "varied_from_to", v, vs, o, os_)]

    def form_amended_to_read(self):
        m = re.match(rf"^(?:The\s+)?(?P<s>{_NP})\s+(?:is|are|shall\s+be)\s+(?:hereby\s+)?(?:amended|changed|varied|increased|decreased|reduced|raised|lowered|"
                     rf"extended|shortened|set)\s+to\s+(?:read\s+)?"
                     rf"(?P<n>.+?)(?:\s+in\s+the\s+{_NP})?(?:,\s*with\s+effect.*)?\.?$", self.s, re.I)
        if not m:
            return None
        v, vs, _ = self.val(m.start("n"), m.end("n"))
        return [self.change("set", self.name_target(m), "amended_to_read", v, vs)] if v is not None else []

    def form_notwithstanding(self):
        pats = (
            rf"^(?:Notwithstanding\s+anything\s+to\s+the\s+contrary(?:\s+in\s+the\s+{_NP})?|Despite\s+any\s+earlier\s+provision),\s+the\s+(?P<s>{_NP})\s+"
            rf"(?:shall\s+be|is\s+now|is)\s+(?P<n>.+?)\.?$",
            rf"^Any\s+contrary\s+term\s+notwithstanding,\s+(?P<n>.+?)\s+is\s+the\s+(?P<s>{_NP})\.?$",
        )
        for k, p in enumerate(pats):
            m = re.match(p, self.s, re.I)
            if m:
                # the second form states the value before its subject: the subject ends the sentence
                v, vs, _ = self.val(m.start("n"), m.end("n")) if k == 0 else self.val_any(m.start("n"), m.end("n"))
                return [self.change("set", self.name_target(m), "notwithstanding", v, vs)] if v is not None else []
        return None

    def form_becomes(self):
        m = re.match(rf"^(?:The\s+)?(?P<s>{_NP})\s+(?:becomes|shall\s+become|will\s+become)\s+(?P<n>.+?)\.?$", self.s, re.I)
        if not m:
            return None
        v, vs, _ = self.val(m.start("n"), m.end("n"))
        return [self.change("set", self.name_target(m), "becomes", v, vs)] if v is not None else []

    def form_now_is(self):
        m = re.match(rf"^(?:From\s+now\s+on|Going\s+forward),\s+the\s+(?P<s>{_NP})\s+(?:is|shall\s+be|will\s+be)\s+(?P<n>.+?)\.?$", self.s, re.I) or \
            re.match(rf"^(?:The\s+)?(?P<s>{_NP})\s+(?:is|are)\s+now\s+(?P<n>.+?)\.?$", self.s, re.I)
        if not m:
            return None
        v, vs, n = self.val(m.start("n"), m.end("n"))
        return [self.change("set", self.name_target(m), "now_is", v, vs)] if v is not None else []


# ------------------------------------------------------------------------------------------------ effects, conditions, precedence
_EFFECT_PHRASE = re.compile(r"\b(?:with\s+effect\s+from|effective(?:\s+as\s+of|\s+from|\s+on)?|the\s+changes\s+below\s+apply\s+from|takes?\s+effect\s+(?:on|from)|"
                            r"appl(?:y|ies)\s+from)\s+(?P<e>[^.;\n]{3,200}?)(?=\s*(?:[.;\n]|$))", re.I)
_EVENT_TITLE = r"(?P<et>(?:[A-Z][A-Za-z\-]*\s+){0,4}(?:Notice|Certificate|Letter|Acceptance|Completion|Consent)(?:\s+of\s+[A-Z][A-Za-z]+)?(?:\s*\([A-Za-z0-9 \-]{1,12}\))?)"


def _effects(doc: Document, sha: str, inst_executed: str, units: Sequence[T.Unit], changes: List[Change],
             effects: List[Effect], conditions: List[Condition]) -> None:
    head_units = units[:3]
    for u in head_units:
        for m in _EFFECT_PHRASE.finditer(u.text):
            _effect_of(doc, sha, u.start + m.start("e"), u.start + m.end("e"), inst_executed, -1, effects, conditions)
        if effects:
            break
    for u in units:
        for m in re.finditer(rf"\b(?:ceases?\s+to\s+apply|expires?|shall\s+cease\s+to\s+have\s+effect)\s+on\s+(?P<d>{T.DATE_RE.pattern})", u.text):
            iso = T.dates_in(m.group("d"))[0][2]
            effects.append(Effect("until", _span(doc, sha, u.start + m.start(), u.start + m.end()),
                                  TypedValue.of_date(iso, raw=m.group("d"))))
    for i, c in enumerate(changes):
        m = re.search(rf",?\s*with\s+effect\s+from\s+(?P<d>{T.DATE_RE.pattern})", c.span.quote)
        if m:
            iso = T.dates_in(m.group("d"))[0][2]
            effects.append(Effect("on_date", _span(doc, sha, c.span.start + m.start("d"), c.span.start + m.end("d")),
                                  TypedValue.of_date(iso, raw=m.group("d")), applies_to=i))


def _effect_of(doc: Document, sha: str, a: int, b: int, executed: str, applies: int, effects: List[Effect],
               conditions: List[Condition]) -> None:
    e = doc.text[a:b]
    sp = _span(doc, sha, a, b)
    if re.fullmatch(r"(?:the\s+)?date\s+of\s+(?:signature|execution)(?:\s+of\s+this\s+\w+)?", e.strip(), re.I):
        effects.append(Effect("on_signature", sp, counts_from="signature", applies_to=applies))
        return
    m = re.fullmatch(r"(?P<n>\d+)\s+days\s+after\s+the\s+date\s+of\s+(?:signature|execution)", e.strip(), re.I)
    if m:
        effects.append(Effect("after", sp, TypedValue.duration(m.group("n"), "day", raw=e.strip()), "signature", applies))
        return
    if re.fullmatch(r"the\s+first\s+day\s+of\s+the\s+month\s+following\s+(?:signature|execution)", e.strip(), re.I):
        if executed:
            effects.append(Effect("on_date", sp, TypedValue.of_date(T.first_of_next_month(executed), raw=e.strip()), applies_to=applies))
        return
    m = re.fullmatch(rf"(?P<n>\d+)\s+days\s+after\s+the\s+date\s+of\s+the\s+{_EVENT_TITLE}", e.strip())
    if m:
        effects.append(Effect("after", sp, TypedValue.duration(m.group("n"), "day", raw=e.strip()), m.group("et"), applies))
        off = a + (len(e) - len(e.lstrip()))
        conditions.append(Condition(m.group("et"), _span(doc, sha, off + m.start("et"), off + m.end("et")), len(effects) - 1))
        return
    m = re.match(rf"the\s+later\s+of\s+(?P<d>{T.DATE_RE.pattern})\s+and\s+(?P<rest>.+)$", e.strip(), re.I)
    if m:
        off = a + (len(e) - len(e.lstrip()))
        effects.append(Effect("later_of", sp, applies_to=applies))
        later = len(effects) - 1
        iso = T.dates_in(m.group("d"))[0][2]
        effects.append(Effect("on_date", _span(doc, sha, off + m.start("d"), off + m.end("d")), TypedValue.of_date(iso, raw=m.group("d")),
                              applies_to=applies))
        for c in re.finditer(rf"the\s+date\s+of\s+the\s+{_EVENT_TITLE}", m.group("rest")):
            s0 = off + m.start("rest") + c.start("et")
            conditions.append(Condition(c.group("et"), _span(doc, sha, s0, s0 + len(c.group("et"))), later))
        return
    m = re.fullmatch(rf"(?P<d>{T.DATE_RE.pattern}),?\s+with\s+(?:retroactive|retrospective)\s+effect", e.strip(), re.I)
    if m:
        iso = T.dates_in(m.group("d"))[0][2]
        effects.append(Effect("retroactive", sp, TypedValue.of_date(iso, raw=m.group("d")), applies_to=applies))
        return
    ds = T.dates_in(e)
    if ds and ds[0][0] == len(e) - len(e.lstrip()):
        # "Effective 2022-06-06 the Standard Rate is ...": the date the phrase starts with
        effects.append(Effect("on_date", _span(doc, sha, a + ds[0][0], a + ds[0][1]),
                              TypedValue.of_date(ds[0][2], raw=e[ds[0][0]:ds[0][1]]), applies_to=applies))


_SATISFIED = re.compile(rf"\b(?:the\s+)?(?:event|condition)\s+(?:required|described|set\s+out)\s+(?:by|in)\s+(?:the\s+)?(?P<t>{TITLE}?)\s+"
                        rf"(?:occurred|was\s+satisfied|has\s+been\s+satisfied|was\s+met|was\s+fulfilled)\s+on\s+(?P<d>{T.DATE_RE.pattern})")
_PREC_ORDER = re.compile(r"\b(?:the\s+)?(?:(?P<w1>earlier|later)(?:-|\s+)(?:signed|dated)\s+(?:instrument|variation|amendment|document)|"
                         r"(?:variation|instrument|amendment|document)\s+bearing\s+the\s+(?P<w2>later|earlier)\s+date)\s+(?:prevails|shall\s+prevail|controls|takes\s+precedence)\b", re.I)
_PREC_RANKED = re.compile(rf"\bIn\s+the\s+event\s+of\s+(?:any\s+)?conflict\s+between\s+this\s+(?:instrument|letter|agreement|order|variation)\s+and\s+(?:the\s+)?(?P<o>{TITLE}?),\s+"
                          rf"(?:the\s+)?(?P<o2>{TITLE}?)\s+(?:controls|prevails|shall\s+prevail)\b")


_PREC_QUALIFIED = re.compile(r"\b(?:not|no|never|neither|nor|nothing|none|without|whether|rejected|except|excepting|unless|save|other\s+than|excluding|but\s+not|"
                             r"notwithstanding|only|solely|until|until|before|after|limited\s+to|in\s+respect\s+of|for\s+(?:fees|the\s+period)|"
                             r"provided\s+that|subject\s+to|if|where\s+(?!two\s+instruments\b))\b", re.I)


def precedence_ambiguous(sentence: str) -> bool:
    """Whether a sentence with precedence wording cannot be read as one order: it names an order more than once, or qualifies
    it (a negation, an exception, a scope, a time limit or a condition). Read by the extractor and the source verifier alike."""
    hits = len(list(_PREC_ORDER.finditer(sentence))) + len(list(_PREC_RANKED.finditer(sentence)))
    if hits == 0:
        return False
    return hits > 1 or bool(_PREC_QUALIFIED.search(sentence))


_PREC_WORDS = re.compile(r"\b(?:prevail\w*|precedence|priority|controls|satisf\w+|occurred|conflict)\b", re.I)


def _precedence_and_satisfaction(doc: Document, sha: str, prov: Provision, u: T.Unit,
                                 precs: List[Precedence], sats: List[Satisfaction]) -> List[LocalUnresolved]:
    """Precedence clauses and satisfaction statements of a unit; an over-long sentence that may be one is returned unread."""
    unread: List[LocalUnresolved] = []
    for s, e, sent in T.sentences(u.text, u.start):
        if len(sent) > T.MAX_SENTENCE_CHARS:
            if _PREC_WORDS.search(sent[:20_000]):
                unread.append(LocalUnresolved(_span(doc, sha, s, min(e, s + 200)), "unread", "precedence"))
            continue
        if re.search(r"\b(?:neither|not|no)\b[^.;]{0,40}\bprevails?\b", sent, re.I):
            continue
        if precedence_ambiguous(sent):
            # N3: precedence wording with a negation, an exception, a scope or a time limit (or naming more than one order)
            # is not read as an order: the sentence stays unread and the family is incomplete
            unread.append(LocalUnresolved(_span(doc, sha, s, min(e, s + 200)), "unread", "precedence"))
            continue
        m = _PREC_ORDER.search(sent)
        if m:
            w = (m.group("w1") or m.group("w2")).lower()
            precs.append(Precedence(prov.clause, "later_prevails" if w == "later" else "earlier_prevails", _span(doc, sha, s, e)))
            continue
        m = _PREC_RANKED.search(sent)
        if m and T.norm_title(m.group("o")) == T.norm_title(m.group("o2")):
            precs.append(Precedence(prov.clause, "ranked", _span(doc, sha, s, e), higher=m.group("o").strip(), lower=""))
            continue
        m = _SATISFIED.search(sent)
        if m:
            ds = T.dates_in(m.group("d"))
            sats.append(Satisfaction(prov.clause, m.group("t").strip(), ds[0][2], _span(doc, sha, s, e),
                                     _span(doc, sha, s + m.start("d"), s + m.end("d"))))
    return unread


_REGISTER_ROW = re.compile(rf"^(?P<id>[A-Z]{{2,6}}-[0-9A-Fa-f]{{3,12}}|[A-Z][\w .()\-]{{2,60}}?):\s*(?P<what>[^;\n]{{1,80}});\s*(?:executed|signed)\s+(?P<d>{T.DATE_RE.pattern})", re.M)


# ------------------------------------------------------------------------------------------------ the document
def extract_document(doc: Document, *, dollar: Optional[str] = None) -> DocumentFacts:
    """Everything one document says, read by rules only. Deterministic; no other document is consulted. ``dollar``: the currency a
    bare ``$`` stands for (the one its contract family states, decided by :func:`.graph.build`); without it a bare ``$`` amount
    has no value."""
    tok = _DOLLAR.set(dollar)
    try:
        f = _extract_document(doc)
    finally:
        _DOLLAR.reset(tok)
    cur, bare = T.stated_currencies(doc.text)
    return replace(f, currencies=cur, bare_dollar=bare, dollar=dollar or "")


def _extract_document(doc: Document) -> DocumentFacts:
    sha = doc.sha256
    partial: List[str] = []
    if len(doc.text) > T.MAX_DOCUMENT_CHARS:
        partial.append(f"document longer than {T.MAX_DOCUMENT_CHARS} characters: read up to that point")
    units = T.split_units(doc.text)
    if len(units) >= T.MAX_UNITS:
        partial.append(f"more than {T.MAX_UNITS} units: read up to that point")
    inst = _instrument(doc, sha, units)
    if inst.signing_ambiguous:
        partial.append("the heading states two different signing dates: which one it was signed on cannot be told")
    provisions: List[Provision] = []
    terms: List[Term] = []
    assertions: List[Assertion] = []
    changes: List[Change] = []
    unresolved: List[LocalUnresolved] = []
    precs: List[Precedence] = []
    sats: List[Satisfaction] = []
    regs: List[RegisterEntry] = []
    deadline = _monotonic() + WATCHDOG_SECONDS
    work = 0
    cacheable = True
    statements: List[Assertion] = []
    for u in units:
        work += 1
        if work > MAX_DOCUMENT_WORK:
            partial.append(f"work budget of {MAX_DOCUMENT_WORK} rule attempts exceeded: read up to unit {u.index}")
            break
        if _monotonic() >= deadline:
            partial.append(f"watchdog of {WATCHDOG_SECONDS} s fired: read up to unit {u.index}")
            cacheable = False
            break
        if len(u.text) > T.MAX_UNIT_CHARS:
            unresolved.append(LocalUnresolved(_span(doc, sha, u.start, u.start + 200), "unread"))
            partial.append(f"unit {u.index} longer than {T.MAX_UNIT_CHARS} characters was not read")
            continue
        prov, body_at = _provision(doc, sha, u)
        provisions.append(prov)
        if inst.kind == "register":
            for m in _REGISTER_ROW.finditer(u.text):
                regs.append(RegisterEntry(prov.clause, m.group("id"), T.dates_in(m.group("d"))[0][2],
                                          _span(doc, sha, u.start + m.start(), u.start + m.end())))
            continue
        long_ = _precedence_and_satisfaction(doc, sha, prov, u, precs, sats)
        unresolved.extend(long_)
        read_change = False
        for s, e, _sent in T.sentences(u.text, u.start):
            r = _SentenceReader(doc, sha, prov.clause, s, e, inst.base_refs, inst.kind, numbered=prov.numbered)
            got, why = r.read()
            work += r.work
            if got:
                changes.extend(got)
                read_change = True
            elif why and not _is_identity_sentence(r.s) and not any(x.span.start == s or r.start <= x.span.start < e
                                                                     for x in (*precs, *sats)):
                unresolved.append(LocalUnresolved(r.span, why, (T.change_signals(r.s) or [""])[0]))
                read_change = True          # a sentence that reads like a change is never also read as a statement
        if not read_change:
            if inst.kind in ASSERTING_KINDS:
                _assertions(doc, sha, prov, body_at, u, terms, assertions, inst.kind, changes)
            else:
                # an amending instrument that states a value with no change wording: kept as a statement; the linker records
                # it as unread when it names a slot of the family, so it never passes silently
                _assertions(doc, sha, prov, body_at, u, [], statements, "base", None, statement=True)
        if len(assertions) + len(changes) > MAX_FACTS_PER_DOCUMENT:
            partial.append(f"more than {MAX_FACTS_PER_DOCUMENT} facts: read up to that point")
            break
    effects: List[Effect] = []
    conditions: List[Condition] = []
    if inst.kind != "register":
        _effects(doc, sha, inst.executed, units, changes, effects, conditions)
    if inst.kind not in ("base", "register"):
        more, named = _unread_sentences(doc, sha, units, inst, (*changes, *unresolved, *statements, *assertions, *terms, *effects,
                                                                *conditions, *sats, *precs, *regs))
        unresolved.extend(more)
        statements.extend(named)
    unread = list(unresolved)
    if unread:
        # change wording no rule could read: the document's coverage is partial, so nothing it may change is complete
        partial.append(f"{len(unread)} sentence(s) with change wording were not read ({', '.join(sorted({x.reason for x in unread}))})")
    return DocumentFacts(doc.path, sha, inst, tuple(provisions), tuple(terms), tuple(assertions), tuple(changes), tuple(effects),
                         tuple(conditions), tuple(sats), tuple(precs), tuple(regs), tuple(unresolved), tuple(dict.fromkeys(partial)),
                         cacheable, tuple(statements))


#: Words that change a document's structure or end its terms: an instrument that uses them and is not read by a rule cannot be
#: told to leave the family's facts alone (a renumbering moves every later clause reference).
_STRUCTURAL = re.compile(r"\b(?:insert(?:ed|s)?|renumber\w*|re-?numbered|moved\s+to|added\s+as|ceases?\s+to\s+(?:apply|have\s+effect)|"
                         r"shall\s+cease|supersed\w+|substitut\w+|in\s+(?:its|their)\s+entirety|terminat\w+\s+and\s+replac\w+|"
                         r"(?:is|are)\s+(?:hereby\s+)?(?:added|inserted|included)|new\s+(?:Section|Clause|Article|Paragraph|Schedule)s?\b|"
                         r"(?:Section|Clause|Article|Paragraph)\s+\d+(?:\.\d+)*\s+becomes)\b", re.I)


_SUBJECT_START = re.compile(r"^(?:(?:A|An|The)\s+)?(?P<np>[A-Za-z][\w'’\-]*(?:\s+[A-Za-z][\w'’\-]*){0,6}?)"
                            r"(?:\s*,[^,]{1,40},)?\s+(?:is|are|applies|apply|shall|will|must|may|bears?|accrues?|of|at)\b")


def _unread_sentences(doc: Document, sha: str, units: Sequence[T.Unit], inst: Instrument, items
                      ) -> Tuple[List[LocalUnresolved], List[Assertion]]:
    """Sentences of an instrument other than a base that state a typed value or change the structure (insert, renumber,
    supersede, cease to apply) and that no rule read. A structural sentence, any such value sentence of a restatement, and a value
    sentence whose subject cannot be told, is kept unread: the instrument's coverage is partial, so nothing of its family is complete. A value sentence whose subject
    can be told ("The professional services Day Rate is USD 1,200") is kept as a statement of that subject; the linker counts it
    unread when the subject names a slot of the family. The heading unit, identity sentences ("WHEREAS ...", "Except as
    expressly modified ...") and every sentence a read item overlaps are left out."""
    spans: List[Tuple[int, int]] = []
    timing: List[Tuple[int, int]] = []
    for x in items:
        if isinstance(x, (Effect, Condition)):
            # an effect or condition phrase reads when a change applies, not the change: the rest of its sentence is unread
            # unless another rule read it ("Effective July 1, 2025, the monthly fee … shall be $24,100.")
            if isinstance(x.span, Span):
                timing.append((x.span.start, x.span.end))
            continue
        for name in ("span", "value_span", "date_span"):
            sp = getattr(x, name, None)
            if isinstance(sp, Span):
                spans.append((sp.start, sp.end))
    read = list(spans)                    # what a rule read; an identity span (a title, a named base) excuses values only
    for sp in (inst.title_span, inst.executed_span, inst.parties_span, *(b.span for b in inst.base_refs)):
        if sp is not None:
            spans.append((sp.start, sp.end))
    out: List[LocalUnresolved] = []
    named: List[Assertion] = []
    for u in units[1:]:
        if len(u.text) > T.MAX_UNIT_CHARS:
            continue
        for s, e, sent in T.sentences(u.text, u.start):
            if len(sent) > T.MAX_SENTENCE_CHARS or any(a < e and s < b for a, b in read) or _is_identity_sentence(sent):
                continue
            if _STRUCTURAL.search(sent):
                out.append(LocalUnresolved(_span(doc, sha, s, e), "unread_structure"))
                continue
            if any(a < e and s < b for a, b in spans):
                continue
            vals = [vm for vm in T.value_matches(sent) if not any(a <= s + vm.start and s + vm.end <= b for a, b in timing)]
            if not vals:
                continue
            body = re.sub(r"^\s*(?:(?:Section|Clause|Paragraph)\s+)?\d+(?:\.\d+)*[.)]?\s+", "", sent)
            off = len(sent) - len(body)
            m = _SUBJECT_START.match(body)
            v = typed(vals[0])
            if inst.kind == "restatement" or m is None or v is None or not T.slot_key_of(m.group("np")):
                # a restatement restates the family's terms: any value it states and no rule reads is unread
                out.append(LocalUnresolved(_span(doc, sha, s, e), "unread_value"))
                continue
            vs = _span(doc, sha, s + vals[0].start, s + vals[0].end)
            del off
            named.append(Assertion(f"u{u.index}", T.slot_key_of(m.group("np")), m.group("np"), "unread_subject", v, vs, _span(doc, sha, s, e)))
    return out, named


def _is_identity_sentence(s: str) -> bool:
    """Opening words that name the instrument and its base ("WHEREAS the parties ... agree as follows", "Except as expressly
    modified ... remain in full force") use words of change without changing anything."""
    return bool(re.search(r"\b(?:whereas|background|agree\s+as\s+follows|agree\s+these\s+changes|remain\s+in\s+full\s+force|continues?\s+unchanged|"
                          r"ceases?\s+to\s+apply\s+on|"
                          r"wish\s+to\s+(?:vary|amend)|as\s+set\s+out\s+below|continue\s+unchanged|"
                          r"order\s+of\s+precedence\s+between\s+instruments\s+is\s+set\s+out)\b", s, re.I))


def facts_by_path(facts: Sequence[DocumentFacts]) -> Dict[str, DocumentFacts]:
    return {f.document_path: f for f in facts}
