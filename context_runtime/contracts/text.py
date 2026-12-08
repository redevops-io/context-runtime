"""Text primitives of the contract extractor: units, sentences, dates, values and the words of change.

Pure and deterministic: text in, offsets and strings out. Every offset is a character offset into the document text exactly
as registered, so a span can always be re-read verbatim (``text[start:end]``). Nothing here decides what a document means;
:mod:`.extract` does, from these pieces. Several patterns are carried over from the agentic-os passage-level detector (#1060):
the clause-aware units, the sentence splitter, the date forms, the boilerplate filter and the words of change.

Hostile input is bounded: a document longer than :data:`MAX_DOCUMENT_CHARS` is read only up to it (the caller records the
coverage as partial), a unit longer than :data:`MAX_UNIT_CHARS` and a sentence longer than :data:`MAX_SENTENCE_CHARS` are not
read for facts (they are reported), and every pattern is applied to bounded text only.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from datetime import date, timedelta
from typing import List, Optional, Tuple

MAX_DOCUMENT_CHARS = 400_000
MAX_UNIT_CHARS = 20_000
MAX_SENTENCE_CHARS = 1_200
MAX_UNITS = 5_000
HEAD_CHARS = 1_500            # the part of a document its identity (title, date, parties, base) is read from


# ------------------------------------------------------------------------------------------------ units
@dataclass(frozen=True)
class Unit:
    """One provision-sized piece of a document: a paragraph, or one clause when a paragraph is laid out one clause per line."""

    index: int
    start: int                # character offsets into the document
    end: int
    first_line: int           # 1-based
    last_line: int
    text: str                 # exactly ``document[start:end]``


_MARKER = re.compile(r"^\s*(?:(?:Section|Clause|Paragraph|Article|Schedule|Appendix|Annex|Exhibit)\s+)?"
                     r"(?:\d+(?:\.\d+)*[.)]?|\([a-z0-9]{1,4}\))(?=\s)|^\s*[-*•]\s+\S", re.I)


def split_units(text: str) -> List[Unit]:
    """Paragraphs (text between blank lines); a paragraph with at least two lines that start with a clause marker (``1.``, ``3.1``,
    ``(a)``, ``Section 4``, a bullet) is split into one unit per marked line. Offsets are exact."""
    text = text[:MAX_DOCUMENT_CHARS]
    lines = text.split("\n")
    starts, pos = [], 0
    for ln in lines:
        starts.append(pos)
        pos += len(ln) + 1
    out: List[Unit] = []

    def add(a: int, b: int) -> None:                 # lines a..b-1
        s = starts[a]
        e = starts[b - 1] + len(lines[b - 1].rstrip("\r"))
        while s < e and text[s] in " \t\r":
            s += 1
        if s < e and len(out) < MAX_UNITS:
            out.append(Unit(len(out), s, e, a + 1, b, text[s:e]))

    i, n = 0, len(lines)
    while i < n:
        if not lines[i].strip():
            i += 1
            continue
        j = i
        while j < n and lines[j].strip():
            j += 1
        marked = [k for k in range(i, j) if _MARKER.match(lines[k])]
        if j - i > 1 and len(marked) >= 2:
            cuts = sorted({i, *marked, j})
            for a, b in zip(cuts, cuts[1:]):
                add(a, b)
        else:
            add(i, j)
        i = j
    return out


# ------------------------------------------------------------------------------------------------ sentences
_SENT_END = re.compile(r"(?<=[a-z0-9\)\"”’%\]])\.\s+(?=[A-Z\"“(\[])|;\s+(?=\S)|(?<=[.;:?!])[ \t]*\r?\n|\r?\n(?=\s*(?:\d+(?:\.\d+)*[.)]?|[-*•])\s)")


def sentences(text: str, base: int = 0) -> List[Tuple[int, int, str]]:
    """``(start, end, sentence)`` of each sentence of ``text`` (offsets shifted by ``base``); ``sentence`` is verbatim."""
    out: List[Tuple[int, int, str]] = []
    pos = 0
    for m in _SENT_END.finditer(text):
        _emit(text, pos, m.start() + (1 if text[m.start()] in ".;" else 0), base, out)
        pos = m.end()
    _emit(text, pos, len(text), base, out)
    return out


def _emit(text: str, a: int, b: int, base: int, out: List[Tuple[int, int, str]]) -> None:
    while a < b and text[a].isspace():
        a += 1
    while b > a and text[b - 1].isspace():
        b -= 1
    if b > a:
        out.append((base + a, base + b, text[a:b]))


# ------------------------------------------------------------------------------------------------ normalisation
_WORD = re.compile(r"[^\W_]+", re.UNICODE)


def norm(text: str) -> str:
    """Words only, case-folded, single-spaced: how titles and captions are compared."""
    return " ".join(_WORD.findall(unicodedata.normalize("NFC", text or "").casefold()))


def norm_title(text: str) -> str:
    t = norm(text)
    return re.sub(r"^(?:the|this|that)\s+", "", t)


def slot_key_of(text: str) -> str:
    """A caption or term as a slot key: words only, case-folded, no leading article."""
    return norm_title(text)


# ------------------------------------------------------------------------------------------------ dates
_MONTHS = {m: i for i, m in enumerate("january february march april may june july august september october november "
                                         "december".split(), 1)}
_MON = "(?:" + "|".join(m.capitalize() for m in _MONTHS) + "|" + "|".join(m.upper() for m in _MONTHS) + ")"
DATE_RE = re.compile(
    rf"\b(?:(?P<y1>\d{{4}})-(?P<m1>\d{{2}})-(?P<d1>\d{{2}})|(?P<mon2>{_MON})\s+(?P<d2>\d{{1,2}}),?\s+(?P<y2>\d{{4}})"
    rf"|(?P<d3>\d{{1,2}})(?:st|nd|rd|th)?(?:\s+day)?(?:\s+of)?\s+(?P<mon3>{_MON}),?\s+(?P<y3>\d{{4}}))\b")


def dates_in(text: str) -> List[Tuple[int, int, str]]:
    """``(start, end, ISO date)`` of every full calendar date (2022-08-18, August 18, 2022, 18 August 2022, 1st of June 2026)."""
    out = []
    for m in DATE_RE.finditer(text or ""):
        if m.group("y1"):
            y, mo, d = int(m.group("y1")), int(m.group("m1")), int(m.group("d1"))
        elif m.group("mon2"):
            y, mo, d = int(m.group("y2")), _MONTHS[m.group("mon2").lower()], int(m.group("d2"))
        else:
            y, mo, d = int(m.group("y3")), _MONTHS[m.group("mon3").lower()], int(m.group("d3"))
        try:
            iso = date(y, mo, d).isoformat()
        except ValueError:
            continue
        out.append((m.start(), m.end(), iso))
    return out


def first_of_next_month(iso: str) -> str:
    d = date.fromisoformat(iso)
    return date(d.year + (d.month == 12), d.month % 12 + 1, 1).isoformat()


def add_days(iso: str, n: int) -> str:
    return (date.fromisoformat(iso) + timedelta(days=n)).isoformat()


# ------------------------------------------------------------------------------------------------ values
_CUR = r"(?:[A-Z]{3}|€|£|US\$|A\$|C\$|NZ\$|HK\$|S\$|₹|₩|\$)"   # a bare $ is read; which dollar it is, the family decides
_AMT = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?"
_WORDNUM = r"(?:[A-Za-z]+(?:[- ][A-Za-z]+)?\s+)?"
MONEY_RE = re.compile(rf"(?<![\w.])(?:(?P<c1>{_CUR})\s?(?P<a1>{_AMT})|(?P<a2>{_AMT})\s?(?P<c2>[A-Z]{{3}}))(?![\w])")
PERCENT_RE = re.compile(r"(?<![\w.])(?P<a>\d+(?:\.\d+)?)\s?(?:%|per\s?cent\b|percent\b)")
DURATION_RE = re.compile(r"(?<![\w.])(?:\((?P<p>\d+(?:\.\d+)?)\)|(?P<a>\d+(?:\.\d+)?))\s*(?P<u>(?:calendar|business|working)\s+days?|days?|weeks?|"
                         r"months?|years?|hours?)\b", re.I)
COUNT_RE = re.compile(r"(?<![\w.$€£])(?P<a>\d+)\s+(?P<u>(?:named\s+)?(?:seats?|users?|licen[cs]es?|employees|vehicles|sites|units|pallets|"
                      r"locations|devices))\b", re.I)
RATE_PER_RE = re.compile(r"^\s*(?:per\s+(?P<p>month|year|annum|week|day|hour)|(?P<adv>monthly|annually|yearly|weekly|daily))\b", re.I)


@dataclass(frozen=True)
class ValueMatch:
    start: int            # offsets within the text searched
    end: int
    kind: str             # money | percent | duration | count | rate
    raw: str              # verbatim
    canonical: str        # the surface handed to the strict parser (digits only; e.g. "(24) months" -> "24 months")
    per: str = ""         # rate period (month, year, ...)


def value_matches(text: str) -> List[ValueMatch]:
    """Every typed value written with digits in ``text``, longest first where they overlap. A percent or money followed by
    ``per month`` (``monthly``, ``per annum`` ...) is a rate. Words for numbers are not read (they are not digits)."""
    found: List[ValueMatch] = []
    for m in MONEY_RE.finditer(text):
        found.append(ValueMatch(m.start(), m.end(), "money", m.group(0), " ".join(m.group(0).split())))
    for m in PERCENT_RE.finditer(text):
        found.append(ValueMatch(m.start(), m.end(), "percent", m.group(0), m.group("a") + "%"))
    for m in DURATION_RE.finditer(text):
        amount = m.group("p") or m.group("a")
        found.append(ValueMatch(m.start(), m.end(), "duration", m.group(0), f"{amount} {' '.join(m.group('u').split())}"))
    for m in COUNT_RE.finditer(text):
        found.append(ValueMatch(m.start(), m.end(), "count", m.group(0), m.group("a")))
    found.sort(key=lambda v: (v.start, -(v.end - v.start)))
    out: List[ValueMatch] = []
    for v in found:
        if out and v.start < out[-1].end:
            continue
        out.append(v)
    rated: List[ValueMatch] = []
    for v in out:
        if v.kind in ("percent", "money"):
            r = RATE_PER_RE.match(text[v.end:v.end + 20])
            if r:
                per = {"annum": "year", "monthly": "month", "annually": "year", "yearly": "year", "weekly": "week",
                       "daily": "day"}.get((r.group("p") or r.group("adv")).lower(), (r.group("p") or "").lower())
                end = v.end + r.end()
                rated.append(ValueMatch(v.start, end, "rate", text[v.start:end], v.canonical, per))
                continue
        rated.append(v)
    return rated


# ------------------------------------------------------------------------------------------------ stated currencies
_CURRENCY_NAMES = (
    (r"(?:united\s+states|u\.\s?s\.|us)\s+dollars?", "USD"), (r"australian\s+dollars?", "AUD"), (r"canadian\s+dollars?", "CAD"),
    (r"new\s+zealand\s+dollars?", "NZD"), (r"hong\s+kong\s+dollars?", "HKD"), (r"singapore\s+dollars?", "SGD"),
    (r"euros?", "EUR"), (r"pounds?\s+sterling|sterling", "GBP"), (r"swiss\s+francs?", "CHF"))
_CURRENCY_NAME_RE = re.compile(r"\b(?:" + "|".join(f"(?P<c{i}>{p})" for i, (p, _c) in enumerate(_CURRENCY_NAMES)) + r")\b", re.I)
_SYMBOL_CURRENCY = {"€": "EUR", "£": "GBP", "US$": "USD", "A$": "AUD", "C$": "CAD", "NZ$": "NZD", "HK$": "HKD", "S$": "SGD",
                    "₹": "INR", "₩": "KRW"}


def stated_currencies(text: str) -> Tuple[Tuple[str, ...], bool]:
    """(the currencies a document names explicitly, whether it writes a bare ``$`` amount). Explicit: an ISO code written with an
    amount ("USD 18,400", "1,250 EUR"), a symbol that names one currency ("€", "US$"), or a currency's name ("United States
    dollars", "pounds sterling"). A bare ``$`` names no currency."""
    text = text[:MAX_DOCUMENT_CHARS]
    from runtime_contracts.graph.typed_value import CURRENCY_EXPONENTS, TWO_DECIMAL_CURRENCIES
    codes = set(CURRENCY_EXPONENTS) | set(TWO_DECIMAL_CURRENCIES)
    out = set()
    bare = False
    for m in MONEY_RE.finditer(text):
        c = m.group("c1") or m.group("c2")
        if c == "$":
            bare = True
        elif c in _SYMBOL_CURRENCY:
            out.add(_SYMBOL_CURRENCY[c])
        elif c in codes:
            out.add(c)
    for m in _CURRENCY_NAME_RE.finditer(text):
        out.add(next(_CURRENCY_NAMES[int(k[1:])][1] for k, v in m.groupdict().items() if v))
    return tuple(sorted(out)), bare


# ------------------------------------------------------------------------------------------------ change words (from #1060)
BOILERPLATE = re.compile(
    r"\b(?:is|are|be)\s+\w+ed\s+(?:from\s+time\s+to\s+time|yearly|annually|periodically|regularly)\b|"
    r"\b(?:except|save|other\s+than)\s+(?:only\s+)?(?:as\s+)?(?:expressly\s+|specifically\s+|otherwise\s+)?(?:amended|modified|varied|"
    r"supplemented|restated|revised|updated|replaced|extended)(?:\s+(?:from\s+time\s+to\s+time|by\s+this\s+\w+|herein|hereby))*"
    r"|\bas\s+(?:expressly\s+|otherwise\s+)?(?:amended|modified|varied|supplemented|restated|revised|updated|replaced|extended)"
    r"(?:\s+from\s+time\s+to\s+time)?(?!\s+(?:(?:by|in|under)\s+this\b|herein\b|hereby\b))"
    r"|\b(?:may|might|can|could|must|should|would|cannot|may\s+not|will\s+not|shall\s+not)\s+(?:(?:also|only|not|later|further|then)\s+)*"
    r"(?:be\s+(?:\w+ly\s+)?)?(?:amend|vary|varie|chang|modif|replac|revis|waiv|delet|restat|supersed|cancel|terminat|extend|increas|reduc|"
    r"suspend|withdr|updat|correct|remov|add|insert|move|revok|rais|lower|decreas|shorten)\w*"
    r"|\bno\s+(?:amendment|variation|waiver|modification|change)\b[^.;]*"
    r"|\b(?:amendments?|variations?|waivers?|modifications?|changes?)\b[^.;]{0,60}?\b(?:in\s+writing|signed\s+by)\b"
    r"|\bsupersedes?\s+(?:all|any)\s+(?:prior|previous|earlier)\b[^.;]*|\bfrom\s+time\s+to\s+time\b"
    r"|\b(?:shall|will|may|can)\s+only\s+be\s+\w+"
    r"|\bdeemed\s+to\s+(?:have\s+been|be)\s+\w+"
    r"|\b(?:all\s+(?:other\s+)?terms|the\s+remaining\s+provisions)\b[^.;]{0,80}\b(?:remain|continue)\w*\b[^.;]*", re.I)

SIGNAL = re.compile(
    r"\b(?:is|are|be|shall\s+be|will\s+be|has\s+been|have\s+been)(?:\s+(?:hereby|further|now|each|also))*\s+(?:(?:amended|revised|varied|replaced|"
    r"deleted|restated|substituted|superseded|revoked|changed|modified|rescinded|withdrawn|overridden|waived|disapplied|struck|reinstated|"
    r"restored|corrected|redefined|removed)\b|(?:increased|reduced|raised|lowered|decreased|extended|shortened)\b|(?:updated|set)\s+(?:from|to|by|at)\s+(?:[A-Z]{3}\s?|[€£$]\s?)?\(?\d)"
    r"|\b(?:amends|varies|restates|supersedes|revokes|rescinds|modifies|overrides|replaces|deletes)\b"
    r"|\b(?:hereby)\s+(?:amend|vary|replace|delete|restate|substitute|supersede|revoke|modify)\w*"
    r"|\bin\s+(?:place|lieu|substitution)\s+(?:of|for)\b|\bno\s+longer\s+appl\w+|\bfrom\s+now\s+on\b|\bgoing\s+forward\b"
    r"|\bnow\s+(?:reads?|stands?)\b|\bshall\s+now\b|\b(?:is|are)\s+now\b|\bnotwithstanding\b|\bdespite\s+any\b|\badjustment\b"
    r"|\b(?:takes?\s+(?:priority|precedence)|prevails?)\b|\bceases?\s+to\s+apply\b|\bredefined\b|\bno\s+longer\s+applies\b"
    r"|\b(?:becomes|shall\s+become|will\s+become)\b|^\s*with\s+effect\s+from\b", re.I)


def change_signals(sentence: str) -> List[str]:
    """The words of change in a sentence once its boilerplate is removed. Empty: nothing reads like a change."""
    return [m.group(0) for m in SIGNAL.finditer(BOILERPLATE.sub(" ", sentence))]


def is_boilerplate_only(sentence: str) -> bool:
    return not change_signals(sentence)


def quoted(text: str) -> List[Tuple[int, int, str]]:
    """``(start, end, inner)`` of each double-quoted string (straight or curly quotes)."""
    return [(m.start(1), m.end(1), m.group(1)) for m in re.finditer(r"[\"“]([^\"“”]{1,400})[\"”]", text)]


def find_ci(haystack: str, needle: str, start: int = 0) -> Optional[int]:
    """Offset of ``needle`` in ``haystack`` ignoring case (offsets are those of ``haystack`` itself)."""
    m = re.compile(re.escape(needle), re.I).search(haystack, start)
    return None if m is None else m.start()
