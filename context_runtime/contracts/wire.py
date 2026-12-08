"""How a value is written on the runtime-contracts wire: a raw form that states the value exactly, sign included.

The extractor keeps a value's raw form as its value span ("10%" of "reduced by 10%"), with the sign taken from the verb.
The contract requires a raw form that states the sign (``runtime_contracts.graph.resolved.raw_states_value``), and that the
raw form is in the item's controlling text. So a negative value whose span states no sign is written with the sign words that
precede it in that text ("reduced by 10%"), or that follow it ("10% adjustment (decreased)"); a value whose text gives no such words keeps its span, and the contract refuses it
(the fact is then withheld, never shown with a sign the text does not state).
"""
from __future__ import annotations

import hashlib
from typing import Optional

from runtime_contracts.graph import Extractor
from runtime_contracts.graph.resolved import SIGN_SUFFIXES, SIGN_WORDS, digit_free, free_text_problem, raw_states_value, strip_figures
from runtime_contracts.graph.typed_value import TypedValue


def letters(text: str, n: int = 16) -> str:
    """A digit-free name for ``text``: its sha256 in the letters a-p (the contract's free-text rule refuses digits in a
    locator or a reference a consumer may show)."""
    return "".join("abcdefghijklmnop"[int(c, 16)] for c in hashlib.sha256(text.encode("utf-8")).hexdigest()[:n])


def wire_locator(path: str, start: int, end: int) -> str:
    """The locator a span carries on the wire: digit-free, and unique per document span (the offsets themselves travel in the
    item's ``EvidenceText``)."""
    return f"span-{letters(f'{path}#c{start}-{end}')}"


def wire_extractor(ex: Extractor) -> Extractor:
    """The extractor as the wire carries it: its id and version are free text a consumer may show, so digits are spelled
    losslessly (``resolved.digit_free``: versions 1 and 2 stay distinct)."""
    eid = ex.id if not free_text_problem(ex.id) else digit_free(ex.id)
    ver = ex.version if not free_text_problem(ex.version) else digit_free(ex.version)
    if free_text_problem(eid) or free_text_problem(ver):
        # a word the free-text rule refuses (a number word, a currency name): a digit-free name of it (lossy, never shown)
        eid = eid if not free_text_problem(eid) else f"{ex.kind.value}-{letters(ex.id, 16)}"
        ver = ver if not free_text_problem(ver) else f"v-{letters(ex.version, 16)}"
    return Extractor(ex.kind, eid, ver)


def safe_text(text: str, limit: int = 480) -> str:
    """Free text for the wire (a label, a basis detail, a gap, a path) under the contract's strict free-text rule: every word
    that states or could state a figure is replaced by "..."."""
    if not text or not text.strip():
        return ""
    # whitespace (tabs, newlines) and any control or invisible character become single spaces, deterministically: free text
    # never raises on a document's layout (the evidence texts keep their verbatim characters and offsets)
    import unicodedata as _u
    text = "".join(" " if (ch.isspace() or _u.category(ch) in ("Cc", "Cf", "Co", "Cs", "Cn")) else ch for ch in text)
    text = " ".join(text.split())
    return strip_figures(text)[:limit].strip() or "..."


def wire_value(value: Optional[TypedValue], text: str) -> Optional[TypedValue]:
    """``value`` with the raw form the wire carries, taken from ``text`` (the item's controlling text)."""
    if value is None:
        return value
    if raw_states_value(value) and value.kind.value not in ("money", "duration", "percent", "count"):
        return value
    # a delta whose text states its direction carries the sign words in its raw form ("increased by 5%"): runtime-contracts
    # ties the sign to the controlling text (ninth #55 review)
    low = text.lower()
    raw_low = value.raw.lower()
    for words in sorted(SIGN_WORDS, key=len, reverse=True):
        phrase = f"{words} {raw_low}"
        at = low.find(phrase)
        if at >= 0:
            candidate = TypedValue.from_dict({**value.to_dict(), "raw": text[at:at + len(phrase)]})
            if raw_states_value(candidate):
                return candidate
    for words in sorted(SIGN_SUFFIXES, key=len, reverse=True):      # "50% adjustment (decreased)": the sign follows the figure
        phrase = f"{raw_low} {words}"
        at = low.find(phrase)
        if at >= 0:
            candidate = TypedValue.from_dict({**value.to_dict(), "raw": text[at:at + len(phrase)]})
            if raw_states_value(candidate):
                return candidate
    return value if raw_states_value(value) else value


__all__ = ["letters", "safe_text", "wire_extractor", "wire_locator", "wire_value"]
