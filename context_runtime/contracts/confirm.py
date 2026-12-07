"""A person's confirmation of a model-proposed change (decision D-A7: "allow, after a person confirms").

A model proposal never sets a value in force by itself. A ``verified_model`` proposal (every deterministic check passed and the
sentence's own words name its slot, :mod:`.proposals`) may control a fact only after a named person accepts it, and only while
everything that person was shown still holds:

* :func:`pending` lists the confirmable candidates of a linked reader scope, each as a :class:`Shown` record: exactly what a
  person is shown (the sentence span and its verbatim text, the document's content hash, the slot, the operation and value,
  the model id and revision, the prompt version, the verifier version, and the content hash of every document of the
  contract family);
* :func:`decide` records an ``accept`` or a ``reject`` by a named person, with the time and that record, in a
  :class:`ConfirmationStore` (append-only; a later decision on the same candidate replaces an earlier one);
* the linker (:func:`.scope.link_scope` with ``confirmations=``) applies an acceptance only when the candidate's
  :attr:`Shown.binding` is unchanged. The binding is a digest of everything shown, so a change of any family document, of the
  verifier version, of the model revision or of the prompt voids the confirmation by itself: the slot is withheld again with its
  candidate, until someone confirms the new candidate.

A model's "no change" reading of a sentence (``none``) is confirmable too (:func:`shown_for_negative`): until a person accepts
it, the sentence keeps every slot it could change incomplete; once accepted, it is cleared. An accepted change candidate becomes
an event of its slot whose evidence keeps the ``model`` extractor and carries the runtime-contracts
verification state ``verified_human`` (v0.3.19 lets a person-verified item of any extractor control a fact). A rejection keeps
the slot withheld (the sentence may still change it in a way nobody has confirmed) and says so. Only ``set`` and ``delete``
proposals can be accepted; a relative change stays withheld.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Callable, Dict, List, Optional, Tuple

from .verify import VERIFIED_MODEL, VERIFIER_VERSION


DECISIONS = ("accept", "reject")
CONFIRMABLE_OPS = ("set", "delete")
#: A model's "this sentence sets none of the offered terms": a person may confirm it, and only then is the sentence cleared.
NO_CHANGE = "no_change"
MAX_PERSON_CHARS = 200


@dataclass(frozen=True)
class Shown:
    """What a person is shown for one model-proposed change, and the binding that ties a decision to it."""

    registration_id: str
    path: str
    sha256: str                                  # the content hash of the document that holds the sentence
    start: int
    end: int
    quote: str                                   # the sentence, verbatim
    slot_key: str
    slot_label: str
    op: str
    value: str                                   # the value as written ("" for a delete)
    value_key: str                               # the typed value's canonical key (JSON)
    model_id: str                                # the model extractor id (names the model root)
    model_version: str                           # the model extractor version (prompt version + model revision)
    verifier_version: str
    family_documents: Tuple[Tuple[str, str, str], ...]   # (registration, path, content hash) of every family document
    target_evidence: str = ""                    # label | clause_reference
    binding: str = ""

    @staticmethod
    def bind(**fields) -> "Shown":
        s = Shown(**{**fields, "binding": ""})
        return Shown(**{**fields, "binding": binding_of(s)})


def binding_of(s: Shown) -> str:
    """A digest of what identifies the candidate and everything it depends on (the slot label is shown, not bound: it is
    derived from the family documents, which are bound)."""
    d = asdict(s)
    d.pop("binding", None)
    d.pop("slot_label", None)
    d["family_documents"] = sorted(list(x) for x in d["family_documents"])
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Confirmation:
    binding: str
    decision: str                                # accept | reject
    person: str
    at: str                                      # ISO 8601 UTC
    shown: Shown
    note: str = ""

    def to_dict(self) -> dict:
        return {"binding": self.binding, "decision": self.decision, "person": self.person, "at": self.at,
                "note": self.note, "shown": asdict(self.shown)}

    @staticmethod
    def from_dict(d: dict) -> "Confirmation":
        sh = dict(d["shown"])
        sh["family_documents"] = tuple(tuple(x) for x in sh["family_documents"])
        return Confirmation(d["binding"], d["decision"], d["person"], d["at"], Shown(**sh), d.get("note", ""))


class ConfirmationStore:
    """Decisions in memory; :class:`JsonlConfirmationStore` also appends each to a file. The latest decision per binding wins."""

    def __init__(self) -> None:
        self._latest: Dict[str, Confirmation] = {}
        self._count = 0
        self._lock = threading.Lock()

    def record(self, c: Confirmation) -> None:
        with self._lock:
            self._write(c)
            self._latest[c.binding] = c
            self._count += 1

    def _write(self, c: Confirmation) -> None:
        pass

    def latest(self, binding: str) -> Optional[Confirmation]:
        return self._latest.get(binding)

    def all(self) -> List[Confirmation]:
        return list(self._latest.values())

    @property
    def version(self) -> int:
        """Changes whenever a decision is recorded (a reader scope's snapshot is rebuilt then)."""
        return self._count


class JsonlConfirmationStore(ConfirmationStore):
    """Append-only JSON lines at ``path``: every decision is kept, and the latest per binding applies."""

    def __init__(self, path: str) -> None:
        super().__init__()
        self.path = path
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        c = Confirmation.from_dict(json.loads(line))
                        if c.binding == binding_of(c.shown):          # a record altered after it was written is ignored
                            self._latest[c.binding] = c
                            self._count += 1

    def _write(self, c: Confirmation) -> None:
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(c.to_dict(), sort_keys=True) + "\n")
            fh.flush()
            os.fsync(fh.fileno())


def shown_for(o, L, locate: Callable[[str], Tuple[str, str, str]], slot_label: str = "") -> Optional[Shown]:
    """The record a person is shown for an admitted model proposal ``o`` (a :class:`.proposals.ProposalOutcome`), or None
    when it cannot be confirmed (not ``verified_model``, or a relative change). ``locate(path)`` gives (registration, path,
    content hash) of a linked document."""
    ch = o.change
    if ch is None or o.state != VERIFIED_MODEL or ch.change.op not in CONFIRMABLE_OPS:
        return None
    reg, path, sha = locate(o.proposal.path)
    span, v = ch.change.span, ch.change.value
    return Shown.bind(registration_id=reg, path=path, sha256=sha, start=span.start, end=span.end, quote=span.quote,
                      slot_key=ch.target_key, slot_label=slot_label or ch.change.target.label or ch.target_key, op=ch.change.op,
                      value=v.raw if v is not None else "",
                      value_key=json.dumps(v.value_key(), sort_keys=True) if v is not None else "",
                      model_id=o.proposal.proposer.id, model_version=o.proposal.proposer.version,
                      verifier_version=VERIFIER_VERSION,
                      family_documents=tuple(sorted(locate(q) for q in L.members(ch.family))),
                      target_evidence=o.target_evidence)


def shown_for_negative(c, L, locate: Callable[[str], Tuple[str, str, str]], extractor) -> Shown:
    """The record a person is shown for a model's "no change" reading of candidate sentence ``c``: accepting it clears the
    sentence (a person, not the model, decides that it changes none of the family's terms)."""
    reg, path, sha = locate(c.path)
    return Shown.bind(registration_id=reg, path=path, sha256=sha, start=c.start, end=c.end, quote=c.quote, slot_key="",
                      slot_label="(none of the contract's terms)", op=NO_CHANGE, value="", value_key="",
                      model_id=extractor.id, model_version=extractor.version, verifier_version=VERIFIER_VERSION,
                      family_documents=tuple(sorted(locate(q) for q in L.members(c.family))), target_evidence="model_negative")


def decide(store: ConfirmationStore, shown: Shown, person: str, decision: str, *, at: Optional[str] = None,
           note: str = "") -> Confirmation:
    """Record a named person's decision on exactly what they were shown."""
    person = (person or "").strip()
    if not person or len(person) > MAX_PERSON_CHARS:
        raise ValueError("a decision needs the name of the person who takes it")
    if decision not in DECISIONS:
        raise ValueError(f"decision must be one of {DECISIONS}")
    if shown.binding != binding_of(shown):
        raise ValueError("the record shown was altered: its binding does not match it")
    if decision == "accept" and shown.op not in (*CONFIRMABLE_OPS, NO_CHANGE):
        raise ValueError(f"only {CONFIRMABLE_OPS} proposals and no-change readings can be accepted; a {shown.op} change "
                         "stays withheld")
    if decision == "accept" and not shown.target_evidence:
        raise ValueError("only a verified_model proposal (its slot named by the sentence's own words) can be accepted")
    c = Confirmation(shown.binding, decision, person, at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), shown,
                     note[:500])
    store.record(c)
    return c


def accepted(store: Optional[ConfirmationStore], shown: Shown) -> Tuple[Optional[Confirmation], str]:
    """The applying decision for ``shown`` (an acceptance whose binding is current), and the latest decision's kind
    (accept | reject | "")."""
    if store is None:
        return None, ""
    c = store.latest(shown.binding)
    if c is None:
        return None, ""
    return (c if c.decision == "accept" else None), c.decision


def pending(snapshot) -> List[Shown]:
    """The confirmable candidates of a linked reader scope (``verified_model`` set or delete proposals not yet accepted under
    their current binding)."""
    return [s for s, applied in getattr(snapshot, "confirmable", ()) if not applied]


__all__ = ["CONFIRMABLE_OPS", "Confirmation", "ConfirmationStore", "DECISIONS", "JsonlConfirmationStore", "Shown", "accepted",
           "NO_CHANGE", "binding_of", "decide", "pending", "shown_for", "shown_for_negative"]

