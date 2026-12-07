"""A person's confirmation of a model-proposed reading (decision D-A7: "allow, after a person confirms").

A model proposal never sets a figure in force by itself. Context Runtime decides what a confirmation activates; the agentic-os
identity and approvals layer decides who may confirm, issues the approval record and signs it. The lifecycle:

* **Cards.** :meth:`ConfirmationService.pending` lists the confirmable readings of the current reader-scope snapshot, each a
  :class:`Shown` record: exactly what a person is shown (the sentence span and text, the document's content hash, the slot,
  the operation and value, the model extractor with its revision and artifact, the verifier version, and the content hash of
  every document of the contract family). Two kinds are confirmable: a ``verified_model`` set or delete (its slot named by the
  sentence's own words), and a model's "no change" reading of a sentence (``op == "no_change"``), which otherwise keeps every
  slot the sentence could change withheld.
* **Binding.** :attr:`Shown.binding` follows the runtime-contracts recipe (``runtime_contracts.graph.analysis.binding_of``):
  the slot, the value, the span, the document's content hash, the extractor, the verifier version and every family document
  hash. Anything that changes gives another binding.
* **Submission.** :meth:`ConfirmationService.submit` takes the binding of a card, the decision, the person and the approval
  record reference. It refuses (:class:`NotAuthorised`) unless the approvals layer's ``authorise`` callback accepts the person
  and the record; it refuses (:class:`StaleConfirmation`) a binding that is not a card of the *current* snapshot (a document,
  the verifier or the model changed since the card was shown); and it refuses (:class:`DecisionConflict`) a second decision on
  a binding: the first committed decision wins, also across processes sharing a :class:`JsonlConfirmationStore`.
* **Effect.** The linker applies an acceptance only while its binding is current; an accepted change becomes an event of its slot
  whose evidence keeps the ``model`` extractor, is ``verified_human`` and carries the runtime-contracts ``HumanConfirmation``.
  Effective dates, conditions, conflicts, precedence, coverage and the reader scope still apply. A rejection never makes the
  earlier figure current: the slot stays withheld unless a complete analysis resolves it independently. Only ``set``, ``delete``
  and ``no_change`` can be accepted.
* **Invalidation.** Nothing caches a confirmation's effect apart from the binding: a changed document gives new bindings, so the
  reader-scope snapshot, the graph's activation and every resolved context built after the change stop applying it.
"""
from __future__ import annotations

import json
import os
import threading
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple, Mapping

from runtime_contracts.graph import EvidenceSpan
from runtime_contracts.graph import x_contracts as X
from runtime_contracts.graph.analysis import HumanConfirmation
from runtime_contracts.graph.analysis import binding_of as rc_binding_of
from runtime_contracts.graph.typed_value import TypedValue

from . import text as T

from .verify import VERIFIED_MODEL, VERIFIER_VERSION
from .wire import letters, wire_value

DECISIONS = ("accept", "reject")
CONFIRMABLE_OPS = ("set", "delete")
#: A model's "this sentence sets none of the offered terms": a person may confirm it, and only then is the sentence cleared.
NO_CHANGE = "no_change"
MAX_PERSON_CHARS = 200


class ConfirmationError(ValueError):
    """A confirmation cannot be recorded."""


class StaleConfirmation(ConfirmationError):
    """The card is not current: a document of the family, the verifier or the model changed since it was shown."""


class DecisionConflict(ConfirmationError):
    """A decision on this binding is already recorded; the first committed decision stands."""


class NotAuthorised(ConfirmationError):
    """The approvals layer did not authorise this person and approval record."""


@dataclass(frozen=True)
class Shown:
    """What a person is shown for one model reading, and the binding that ties a decision to it."""

    registration_id: str
    path: str
    sha256: str                                  # the content hash of the document that holds the sentence
    start: int
    end: int
    quote: str                                   # the sentence, verbatim
    slot_ref: str                                # "" for a no-change reading
    slot_key: str
    slot_label: str
    op: str                                      # set | delete | no_change
    value: str                                   # the value as written ("" for a delete or no change)
    value_key: str                               # the typed value's canonical key (JSON), "" for none
    extractor: Tuple[str, str, str]              # the model extractor (kind, id, version: prompt, revision, artifact)
    verifier_version: str
    family_documents: Tuple[Tuple[str, str, str], ...]   # (registration, path, content hash) of every family document
    content_hash: str                            # the evidence document's content hash (rcv1)
    target_evidence: str = ""                    # label | clause_reference | model_negative
    value_wire: str = ""                         # the value's wire form (JSON, raw included) as the evidence item carries it
    slot_wire: str = ""                          # binding v3: the slot's wire form (JSON)
    item_wire: str = ""                          # binding v3: the evidence item's content (JSON, runtime-contracts item_content)
    relation_wire: str = ""                      # binding v3: the chain step's content that applies it (JSON, step_content)
    binding: str = ""

    @property
    def locator(self) -> str:
        return f"{self.path}#c{self.start}-{self.end}"

    @staticmethod
    def bind(**fields) -> "Shown":
        s = Shown(**{**fields, "binding": ""})
        return Shown(**{**fields, "binding": binding_of(s)})

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _shown_consistent(s: Shown) -> bool:
    """What the card displays (``value``, ``value_key``) is what its bound wire value says."""
    if not s.value_wire:
        return not s.value and not s.value_key
    try:
        v = TypedValue.from_dict(json.loads(s.value_wire))
    except (ValueError, TypeError, KeyError):
        return False
    return json.dumps(v.value_key(), sort_keys=True) == s.value_key and bool(s.value) and s.value in v.raw


def binding_of(s: Shown) -> str:
    """The runtime-contracts binding (v3) of a card: the slot, the evidence item and the relationship the resolver will emit
    for it. A card without an item (a no-change reading) binds the sentence itself."""
    if s.item_wire:
        return rc_binding_of(slot=json.loads(s.slot_wire), item=json.loads(s.item_wire),
                             relation=json.loads(s.relation_wire) if s.relation_wire else None,
                             verifier_version=s.verifier_version, documents=[d[2] for d in s.family_documents])
    sentence = {"registration_id": s.registration_id, "path": s.path, "sha256": s.sha256, "start": s.start, "end": s.end,
                "quote": s.quote, "op": s.op, "content_hash": s.content_hash,
                "extractor": {"kind": s.extractor[0], "id": s.extractor[1], "version": s.extractor[2]}}
    return rc_binding_of(slot={"ref": s.slot_ref}, item=sentence, relation=None, verifier_version=s.verifier_version,
                         documents=[d[2] for d in s.family_documents])


def same_reading(a: Shown, b: Shown) -> bool:
    """Two cards show the same model reading (document, sentence, operation, value, model), whatever they bind it to."""
    keys = ("registration_id", "path", "sha256", "start", "end", "quote", "op", "value_wire", "extractor", "verifier_version")
    return all(getattr(a, k) == getattr(b, k) for k in keys)


@dataclass(frozen=True)
class Confirmation:
    binding: str
    decision: str                                # accept | reject
    person: str
    at: str                                      # ISO 8601 UTC
    shown: Shown
    approval_ref: str = ""
    note: str = ""
    signature_ref: str = ""                      # the approvals layer's signature over the binding

    def record(self) -> HumanConfirmation:
        """The runtime-contracts record carried by the evidence it activates."""
        return HumanConfirmation(self.person, self.at, self.binding, self.shown.verifier_version,
                                 tuple(sorted({d[2] for d in self.shown.family_documents})), self.approval_ref,
                                 self.signature_ref, json.loads(self.shown.relation_wire) if self.shown.relation_wire else None)

    def to_dict(self) -> dict:
        d = {"binding": self.binding, "decision": self.decision, "person": self.person, "at": self.at,
             "approval_ref": self.approval_ref, "note": self.note, "signature_ref": self.signature_ref,
             "shown": asdict(self.shown)}
        d["record_digest"] = _digest(d)
        return d

    @staticmethod
    def from_dict(d: dict) -> "Confirmation":
        d = dict(d)
        if d.pop("record_digest", None) != _digest(d):
            raise ConfirmationError("the decision record was altered after it was written")
        sh = dict(d["shown"])
        sh["family_documents"] = tuple(tuple(x) for x in sh["family_documents"])
        sh["extractor"] = tuple(sh["extractor"])
        return Confirmation(d["binding"], d["decision"], d["person"], d["at"], Shown(**sh), d.get("approval_ref", ""),
                            d.get("note", ""), d.get("signature_ref", ""))


class ConfirmationStore:
    """Decisions in memory; one decision per binding, the first committed wins (:class:`DecisionConflict` for the next).
    :class:`JsonlConfirmationStore` also appends each to a file shared by processes."""

    def __init__(self, verify_record: Optional[Callable[["Confirmation"], bool]] = None) -> None:
        self._latest: Dict[str, Confirmation] = {}
        self._count = 0
        self._lock = threading.Lock()
        #: the approvals layer's check of a record's signature (N6): a record applies only when it returns True; without it no
        #: record applies, and an "unsigned:" record never does
        self.verify_record = verify_record

    def applies(self, c: "Confirmation") -> bool:
        """Whether an acceptance may take effect: signed by the approvals layer and verified by it (fail closed)."""
        if c.decision != "accept" or not c.signature_ref or c.signature_ref.startswith("unsigned:"):
            return False
        if self.verify_record is None:
            return False
        try:
            return self.verify_record(c) is True
        except Exception:                                   # noqa: BLE001 - a verifier that fails refuses
            return False

    def record(self, c: Confirmation) -> None:
        with self._lock:
            self._commit(c)

    def _commit(self, c: Confirmation) -> None:
        if c.binding in self._latest:
            raise DecisionConflict(f"a decision on this reading is already recorded ({self._latest[c.binding].decision} by "
                                   f"{self._latest[c.binding].person})")
        self._latest[c.binding] = c
        self._count += 1

    def latest(self, binding: str) -> Optional[Confirmation]:
        return self._latest.get(binding)

    def all(self) -> List[Confirmation]:
        return list(self._latest.values())

    @property
    def version(self) -> int:
        """Changes whenever a decision is recorded (a reader scope's snapshot is rebuilt then)."""
        return self._count


class JsonlConfirmationStore(ConfirmationStore):
    """Append-only JSON lines at ``path``, shared by processes: a decision is committed under an exclusive file lock after the
    file is read again, so two processes deciding on one binding get one success and one :class:`DecisionConflict`."""

    def __init__(self, path: str, verify_record: Optional[Callable[["Confirmation"], bool]] = None) -> None:
        super().__init__(verify_record)
        self.path = path
        self._load()

    def _load(self) -> None:
        self._latest, self._count = {}, 0
        if not os.path.isfile(self.path):
            return
        with open(self.path, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    c = Confirmation.from_dict(json.loads(line))
                except (ConfirmationError, ValueError, KeyError, TypeError):
                    continue                                     # an altered or malformed record is ignored
                if c.binding == binding_of(c.shown) and _shown_consistent(c.shown) and c.binding not in self._latest:
                    self._latest[c.binding] = c
                    self._count += 1

    def record(self, c: Confirmation) -> None:
        from ..platform_services import file_lock, locked_append
        # one decision lock across processes (the platform's cross-platform file lock), then the platform's locked append:
        # the file is read again under the lock, so two processes deciding on one binding get one success and one conflict
        with self._lock, file_lock(self.path + ".decide.lock", timeout=10.0):
            self._load()                                         # another process may have committed since
            self._commit(c)
            locked_append(self.path, json.dumps(c.to_dict(), sort_keys=True) + "\n")

    @property
    def version(self) -> int:
        try:
            with open(self.path, encoding="utf-8") as fh:
                n = sum(1 for line in fh if line.strip())
        except OSError:
            n = 0
        if n != self._count:
            with self._lock:
                self._load()
        return self._count


def _digest(d: dict) -> str:
    import hashlib
    return hashlib.sha256(json.dumps({k: v for k, v in d.items() if k != "record_digest"}, sort_keys=True,
                                     default=list).encode("utf-8")).hexdigest()


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def decide(store: ConfirmationStore, shown: Shown, person: str, decision: str, *, at: Optional[str] = None,
           approval_ref: str = "", note: str = "", signature_ref: str = "") -> Confirmation:
    """Record a decision on a card. Prefer :meth:`ConfirmationService.submit`, which also refuses stale cards and asks the
    approvals layer; this records what it is given after checking the card itself."""
    person = (person or "").strip()
    if not person or len(person) > MAX_PERSON_CHARS:
        raise ConfirmationError("a decision needs the name of the person who takes it")
    if decision not in DECISIONS:
        raise ConfirmationError(f"decision must be one of {DECISIONS}")
    if shown.binding != binding_of(shown) or not _shown_consistent(shown):
        raise ConfirmationError("the record shown was altered: its binding does not match it")
    if decision == "accept" and shown.op not in (*CONFIRMABLE_OPS, NO_CHANGE):
        raise ConfirmationError(f"only {CONFIRMABLE_OPS} proposals and no-change readings can be accepted")
    if decision == "accept" and not shown.target_evidence:
        raise ConfirmationError("only a verified_model proposal or a no-change reading can be accepted")
    # without the approvals layer the record is marked unsigned: a consumer that verifies signatures refuses it
    c = Confirmation(shown.binding, decision, person, at or _now(), shown, approval_ref or f"local:{letters(shown.binding)}",
                     note[:500], signature_ref or f"unsigned:{letters(shown.binding)}")
    store.record(c)
    return c


def accepted(store: Optional[ConfirmationStore], shown: Shown) -> Tuple[Optional[Confirmation], str]:
    """The applying decision for ``shown`` (an acceptance whose binding is current), and the decision's kind."""
    if store is None:
        return None, ""
    c = store.latest(shown.binding)
    if c is None:
        return None, ""
    return (c if store.applies(c) else None), c.decision


def accepted_reading(store: Optional[ConfirmationStore], shown: Shown, documents: Optional[Mapping[str, str]] = None,
                     verifier_version: str = "") -> Optional[Confirmation]:
    """The acceptance that activates this model reading's edge in a registration's graph (N1), or None: the reading's latest
    decision on its binding is an acceptance that applies (signed and verified, N6); no later decision on the same reading
    rejects it; it was given under the current verifier; and every family document the binding names is the current version
    (``documents``: path -> content sha256 of this registration; a document of another registration cannot be checked here, so
    the edge stays inactive). The graph re-evaluates this on every build: after any decision or document change."""
    if store is None:
        return None
    same = [c for c in store.all() if same_reading(c.shown, shown)]
    if not same:
        return None
    last = max(same, key=lambda c: c.at)
    if last.decision != "accept" or not store.applies(last):
        return None
    if verifier_version and last.shown.verifier_version != verifier_version:
        return None
    if documents is not None:
        for reg, path, sha in last.shown.family_documents:
            if reg != shown.registration_id or documents.get(path) != sha:
                return None
    return last


def pending(snapshot) -> List[Shown]:
    """The cards of a linked reader scope that no decision answers yet."""
    return [s for s, decided in getattr(snapshot, "confirmable", ()) if not decided]


def family_slot_ref(L, fam: str, key: str, locate: Callable[[str], Tuple[str, str, str]]) -> str:
    """The slot ref the resolver gives ``key`` of family ``fam`` (the base instrument's ref, its parties and date)."""
    reg, path, sha = locate(fam)
    base = L.facts[fam].instrument
    return X.slot_ref(X.family_ref(X.instrument_ref(reg, path, sha), [T.norm(p) for p in base.parties], base.executed), key)


def shown_for(o, L, locate: Callable[[str], Tuple[str, str, str]], content_hash: Callable[[str], str],
              slot_label: str = "") -> Optional[Shown]:
    """The card for an admitted model proposal ``o``, or None when it cannot be confirmed (not ``verified_model``, or a
    relative change). ``locate(path)`` gives (registration, path, content hash) of a linked document; ``content_hash(path)``
    its rcv1 content hash."""
    ch = o.change
    if ch is None or o.state != VERIFIED_MODEL or ch.change.op not in CONFIRMABLE_OPS:
        return None
    reg, path, sha = locate(o.proposal.path)
    span, v = ch.change.span, ch.change.value
    ex = o.proposal.proposer
    return Shown.bind(registration_id=reg, path=path, sha256=sha, start=span.start, end=span.end, quote=span.quote,
                      slot_ref=family_slot_ref(L, ch.family, ch.target_key, locate), slot_key=ch.target_key,
                      slot_label=slot_label or ch.change.target.label or ch.target_key, op=ch.change.op,
                      value=v.raw if v is not None else "",
                      value_key=json.dumps(v.value_key(), sort_keys=True) if v is not None else "",
                      value_wire=json.dumps(wire_value(v, span.quote).to_dict(), sort_keys=True) if v is not None else "",
                      extractor=(ex.kind.value, ex.id, ex.version), verifier_version=VERIFIER_VERSION,
                      family_documents=tuple(sorted(locate(q) for q in L.members(ch.family))),
                      content_hash=content_hash(o.proposal.path), target_evidence=o.target_evidence)


def shown_for_negative(c, L, locate: Callable[[str], Tuple[str, str, str]], content_hash: Callable[[str], str],
                       extractor) -> Shown:
    """The card for a model's "no change" reading of candidate sentence ``c``: accepting it clears the sentence (a person,
    not the model, decides that it changes none of the family's terms)."""
    reg, path, sha = locate(c.path)
    return Shown.bind(registration_id=reg, path=path, sha256=sha, start=c.start, end=c.end, quote=c.quote, slot_ref="",
                      slot_key="", slot_label="(none of the contract's terms)", op=NO_CHANGE, value="", value_key="",
                      extractor=(extractor.kind.value, extractor.id, extractor.version), verifier_version=VERIFIER_VERSION,
                      family_documents=tuple(sorted(locate(q) for q in L.members(c.family))),
                      content_hash=content_hash(c.path), target_evidence="model_negative")


Authorise = Callable[[str, Shown, str], bool]


class ConfirmationService:
    """The confirmation API P3a calls. ``resolver`` is the reader scope's :class:`.context.ReaderScopeResolver` (linked with a
    proposer and this ``store``); ``authorise(person, shown, approval_ref)`` is the approvals layer's check. Without it every
    submission is refused."""

    def __init__(self, resolver, store: ConfirmationStore, authorise: Optional[Authorise] = None) -> None:
        self.resolver, self.store, self.authorise = resolver, store, authorise

    def pending(self) -> List[Shown]:
        return pending(self.resolver.snapshot())

    def submit(self, binding: str, decision: str, *, person: str, approval_ref: str, signature_ref: str = "",
               at: Optional[str] = None, note: str = "") -> Confirmation:
        """Record a decision on the current card with ``binding``. Errors: :class:`NotAuthorised`,
        :class:`StaleConfirmation`, :class:`DecisionConflict`, :class:`ConfirmationError` (a malformed decision)."""
        card = next((s for s, _d in self.resolver.snapshot().confirmable if s.binding == binding), None)
        if card is None:
            raise StaleConfirmation("this reading is not current: a document of the contract, the verifier or the model "
                                    "changed since it was shown; show the current card")
        if not approval_ref or self.authorise is None or not self.authorise(person, card, approval_ref):
            raise NotAuthorised("the approvals layer did not authorise this decision")
        if self.store.latest(binding) is not None:
            raise DecisionConflict("a decision on this reading is already recorded")
        return decide(self.store, card, person, decision, at=at, approval_ref=approval_ref, note=note,
                      signature_ref=signature_ref)


__all__ = ["CONFIRMABLE_OPS", "Confirmation", "ConfirmationError", "ConfirmationService", "ConfirmationStore", "DECISIONS",
           "DecisionConflict", "JsonlConfirmationStore", "NO_CHANGE", "NotAuthorised", "Shown", "StaleConfirmation", "accepted",
           "accepted_reading", "binding_of", "decide", "same_reading", "family_slot_ref", "pending", "shown_for", "shown_for_negative"]
