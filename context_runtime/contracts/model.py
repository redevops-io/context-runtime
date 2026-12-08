"""The extractor's own records: what one document says, before it is linked to other documents or written to a graph.

Every record carries the :class:`Span` it was read from, so it can be re-read verbatim. Values are runtime-contracts
``TypedValue`` objects built by the strict parsers. Nothing here refers to another document by identity: a reference to another
instrument, provision or slot is kept as the words that name it (:class:`Target`, :class:`BaseRef`) until :mod:`.link`
resolves it inside an established family, or leaves it unresolved.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Optional, Tuple

from runtime_contracts.graph.typed_value import TypedValue

RULE_EXTRACTOR_ID = "context_runtime.contracts.rules"
RULE_EXTRACTOR_VERSION = "extractor-qd"   # "3", spelled digit-free (runtime-contracts resolved.digit_free): shown on the wire


@dataclass(frozen=True)
class Document:
    """One registered document version: its path inside the registration and its text exactly as indexed."""

    path: str
    text: str

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Span:
    """``text[start:end] == quote`` in the document ``path`` at version ``sha256``."""

    path: str
    sha256: str
    start: int
    end: int
    quote: str

    @property
    def locator(self) -> str:
        return f"{self.path}#c{self.start}-{self.end}"


@dataclass(frozen=True)
class BaseRef:
    """Words of an instrument that name another instrument it belongs to or refers to.

    ``evidence``: ``heading`` (the instrument's first unit), ``recital`` (an opening unit), ``contract_id``, or ``mention`` (a title
    named without a date, parties or id: it can only establish membership together with a reference back, see :mod:`.link`)."""

    title: str
    date: str = ""
    parties: Tuple[str, ...] = ()
    contract_id: str = ""
    evidence: str = "recital"
    span: Optional[Span] = None


@dataclass(frozen=True)
class Instrument:
    path: str
    sha256: str
    title: str
    title_source: str                     # heading | filename
    title_span: Optional[Span]
    kind: str                             # x-contracts instrument kind
    executed: str = ""                    # ISO date the instrument says it was signed, made or dated
    executed_span: Optional[Span] = None
    is_executed: bool = True              # False for forms, drafts and unsigned proposals
    parties: Tuple[str, ...] = ()
    parties_span: Optional[Span] = None
    own_ids: Tuple[str, ...] = ()         # contract identifiers the instrument declares for itself
    base_refs: Tuple[BaseRef, ...] = ()
    mentions: Tuple[BaseRef, ...] = ()    # instrument titles named anywhere in the text (for references back)
    signing_ambiguous: bool = False       # the heading states two different signing dates ("dated X and executed on Y")


@dataclass(frozen=True)
class Provision:
    clause: str                           # the number as written ("3.1"), or "u<index>" for an unnumbered unit
    caption: str
    span: Span
    numbered: bool


@dataclass(frozen=True)
class Term:
    clause: str
    term: str
    span: Span


@dataclass(frozen=True)
class Assertion:
    """One statement of a slot's value at one span (an original clause, a definition, a restatement in an order form ...)."""

    clause: str
    key: str                              # slot key: the caption, defined term or subject that names the fact
    label: str                            # the key as written
    via: str                              # caption | term | subject | label
    value: TypedValue
    value_span: Span
    span: Span                            # the sentence


@dataclass(frozen=True)
class Target:
    """What a change names as its object, in the words it uses. ``kind``:

    * ``slot``: a captioned subject or defined term by name (``key``);
    * ``locator``: a numbered provision (``clause``) of an instrument named by ``title`` (and ``date``), or of the base when no
      title is given; ``caption`` is the parenthetical caption if one is written;
    * ``instrument``: a whole instrument by ``title`` (and ``date``), or by ``date`` alone (the instrument signed on that date);
    * ``provision_of``: a numbered paragraph (``clause``) of another amending instrument named by ``title`` or ``date`` (a patch)."""

    kind: str
    key: str = ""
    label: str = ""
    clause: str = ""
    caption: str = ""
    title: str = ""
    date: str = ""
    anchor: Optional[Span] = None


@dataclass(frozen=True)
class Effect:
    kind: str                             # on_signature | on_date | after | later_of | until | retroactive
    span: Span
    value: Optional[TypedValue] = None
    counts_from: str = ""                 # "signature" or the title of the event document it counts from
    applies_to: int = -1                  # -1: the instrument; else the index of the change in ``DocumentFacts.changes``


@dataclass(frozen=True)
class Condition:
    title: str                            # the event document named ("Consent Notice (A2)")
    span: Span
    effect: int                           # index in ``DocumentFacts.effects``


@dataclass(frozen=True)
class Change:
    clause: str
    op: str                               # set | relative | delete | setref | patch | revoke | restate
    target: Target
    span: Span
    form: str                             # which rule read it
    value: Optional[TypedValue] = None
    value_span: Optional[Span] = None
    old: Optional[TypedValue] = None
    old_span: Optional[Span] = None
    ref: Optional[Target] = None          # setref: the slot whose value it takes
    conditions: Tuple[Span, ...] = ()     # the conditions it waits for ("subject to ...", "if ...", "unless ..."), verbatim
    delta: Optional[TypedValue] = None    # "increased by 5% to USD 14,280": the percentage the stated figure must agree with
    delta_span: Optional[Span] = None


@dataclass(frozen=True)
class Satisfaction:
    """A statement that the event or condition another instrument waits for happened on a date."""

    clause: str
    names_title: str
    date: str
    span: Span
    date_span: Span


@dataclass(frozen=True)
class Precedence:
    clause: str
    kind: str                             # later_prevails | earlier_prevails | ranked
    span: Span
    higher: str = ""                      # ranked: titles ("" = this instrument)
    lower: str = ""


@dataclass(frozen=True)
class RegisterEntry:
    clause: str
    listed: str                           # a document identifier (file-name prefix) or a title
    date: str
    span: Span


@dataclass(frozen=True)
class LocalUnresolved:
    """A sentence that reads like a change and that no rule reads, or reads only in part."""

    span: Span
    reason: str                           # unparsed | qualified | unread | ambiguous_value
    signal: str = ""


@dataclass(frozen=True)
class DocumentFacts:
    document_path: str
    sha256: str
    instrument: Instrument
    provisions: Tuple[Provision, ...] = ()
    terms: Tuple[Term, ...] = ()
    assertions: Tuple[Assertion, ...] = ()
    changes: Tuple[Change, ...] = ()
    effects: Tuple[Effect, ...] = ()
    conditions: Tuple[Condition, ...] = ()
    satisfactions: Tuple[Satisfaction, ...] = ()
    precedences: Tuple[Precedence, ...] = ()
    register_entries: Tuple[RegisterEntry, ...] = ()
    unresolved: Tuple[LocalUnresolved, ...] = ()
    partial_reasons: Tuple[str, ...] = field(default=())   # non-empty: the document was not read in full
    cacheable: bool = True                                 # False when a wall-clock watchdog stopped the reading
    statements: Tuple["Assertion", ...] = ()               # values an amending instrument states without change wording
    currencies: Tuple[str, ...] = ()                       # currencies the document names explicitly (codes, symbols, names)
    bare_dollar: bool = False                              # it writes an amount with a bare "$"
    dollar: str = ""                                       # the currency its bare "$" was read as ("" = not read)
