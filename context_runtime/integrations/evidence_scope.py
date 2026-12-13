"""Evidence scope: which evidence a chat tenant may serve, checked on every retrieval hop.

A chat tenant answers from its own corpus only. The scope says what "its own" is: the corpus directories it indexed, the
file names it indexed, and an optional document policy (allow / deny patterns per tenant). It is applied to every hit a
retrieval step produces: the first pass, each DIVER round (the question and every sub-query), the union handed to the
listwise rerank, the rerank's output and the final evidence. A hit that is not provably the tenant's is dropped and
counted, so nothing from another tenant can reach the answer, the rerank prompt sent upstream or a trace.

What a hit is checked by:

* a document path (DIVER rows carry one): it must lie under one of the tenant's corpus roots, when the roots are known;
* a file name (the in-process retrievers' hits carry one): it must be one the tenant indexed, when the names are known;
* a derived hit (a community summary): every member it was built from must pass, and with a document policy configured a
  summary is admitted only when all its members are allowed (a summary can quote a denied document);
* the document policy, when one is configured: an allow list (if any) must match and no deny pattern may match.

A hit that carries neither a path nor a file name is admitted only while the scope is unbounded (no roots and no names
known, e.g. a test tenant built without a corpus directory) and no policy is configured.

No learned state is involved: the scope is configuration plus what the tenant itself indexed.
"""
from __future__ import annotations

import fnmatch
import json
import os
import threading
from dataclasses import dataclass, field
from typing import Any, Iterable

# environment: a JSON file of per-tenant document policies, {"<tenant id>" | "*": {"allow": [glob...], "deny": [glob...]}}
POLICY_FILE_ENV = "CR_DOCUMENT_POLICY_FILE"


@dataclass(frozen=True)
class DocumentPolicy:
    """Allow / deny glob patterns over a document's path and its file name. Empty allow = everything not denied."""

    allow: tuple[str, ...] = ()
    deny: tuple[str, ...] = ()

    def allows(self, document: str | None, filename: str | None) -> bool:
        names = [n for n in (document, filename) if n]
        if not names:
            return False
        if any(fnmatch.fnmatchcase(n, p) for n in names for p in self.deny):
            return False
        if self.allow and not any(fnmatch.fnmatchcase(n, p) for n in names for p in self.allow):
            return False
        return True

    @property
    def configured(self) -> bool:
        return bool(self.allow or self.deny)


def load_document_policies(path: str | None = None) -> dict[str, DocumentPolicy]:
    """The per-tenant document policies from ``CR_DOCUMENT_POLICY_FILE`` (or ``path``). Missing setting: no policies. A file
    that is set but cannot be read or parsed stops start-up: a permission file silently ignored would serve denied documents."""
    path = path if path is not None else os.getenv(POLICY_FILE_ENV, "").strip()
    if not path:
        return {}
    try:
        with open(path, encoding="utf-8") as fh:
            raw = json.load(fh)
    except Exception as exc:  # noqa: BLE001 — reported, then start-up stops
        raise RuntimeError(f"{POLICY_FILE_ENV} is set but cannot be read as JSON ({type(exc).__name__})") from None
    if not isinstance(raw, dict):
        raise RuntimeError(f"{POLICY_FILE_ENV} must hold an object of tenant -> {{allow, deny}}")
    out: dict[str, DocumentPolicy] = {}
    for tenant, spec in raw.items():
        if not isinstance(spec, dict):
            raise RuntimeError(f"{POLICY_FILE_ENV}: the policy for {tenant!r} must be an object")
        allow, deny = spec.get("allow", []) or [], spec.get("deny", []) or []
        if not all(isinstance(p, str) for p in [*allow, *deny]):
            raise RuntimeError(f"{POLICY_FILE_ENV}: patterns for {tenant!r} must be strings")
        out[str(tenant)] = DocumentPolicy(tuple(allow), tuple(deny))
    return out


def _norm(path: str) -> str:
    return os.path.normpath(path)


@dataclass
class EvidenceScope:
    """What one tenant may serve. Built from configuration and from what the tenant indexed; never from learned state."""

    tenant: str
    roots: set[str] = field(default_factory=set)            # normalized corpus directories (as given and as resolved)
    filenames: set[str] | None = None                       # file names indexed for the tenant; None = not known
    policy: DocumentPolicy = field(default_factory=DocumentPolicy)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    # ── building ──
    def add_corpus(self, directory: str) -> None:
        """Record a corpus directory the tenant indexed and every file name in it (the walker the stores use)."""
        from ..ingest.corpus_files import iter_corpus_files
        names: set[str] | None = set()
        try:
            for cf in iter_corpus_files(directory, None, warn_duplicates=False):
                names.add(cf.name)
        except Exception:  # noqa: BLE001 — a corpus the walker cannot list leaves the names unknown
            names = None
        if any(n.endswith(".parquet") for n in _safe_listdir(directory)):
            names = None              # a columnar corpus names its rows inside the file: names stay unknown, roots still hold
        with self._lock:
            self.roots.add(_norm(os.path.abspath(directory)))
            self.roots.add(_norm(os.path.realpath(directory)))
            if names is None:
                self._names_unknown = True
                self.filenames = None
            elif not getattr(self, "_names_unknown", False):
                self.filenames = (self.filenames or set()) | names

    @property
    def bounded(self) -> bool:
        return bool(self.roots) or self.filenames is not None

    def describe(self) -> dict:
        return {"tenant": self.tenant, "bounded": self.bounded, "corpus_roots": len({*self.roots}),
                "indexed_names": None if self.filenames is None else len(self.filenames),
                "document_policy": "configured" if self.policy.configured else "none"}

    # ── checks ──
    def _under_root(self, document: str) -> bool:
        if not self.roots:
            return True
        doc = _norm(document)
        return any(doc == r or doc.startswith(r.rstrip(os.sep) + os.sep) for r in self.roots)

    def _name_known(self, filename: str) -> bool:
        return self.filenames is None or filename in self.filenames

    def admits_document(self, document: str | None, filename: str | None) -> bool:
        if document and os.path.isabs(document):
            if not self._under_root(document):
                return False
            name = filename or os.path.basename(document)
        elif filename:
            name = filename
            if self.filenames is not None and not self._name_known(filename):
                return False
        else:
            return not self.bounded and not self.policy.configured
        if self.policy.configured and not self.policy.allows(document, name):
            return False
        return True

    def admits_hit(self, hit: Any) -> bool:
        """A context_runtime Hit."""
        meta = getattr(hit, "meta", None) or {}
        members = meta.get("members")
        if isinstance(members, (list, tuple)) and members:        # a derived hit: every source must pass
            return all(self.admits_document(None, _name_of(m)) for m in members)
        document = meta.get("document_id") or _path_of(getattr(hit, "chunk_id", "") or "")
        return self.admits_document(document, getattr(hit, "filename", None) or None)

    def admits_row(self, row: dict) -> bool:
        """A redevops-rag result row (DIVER's stores): ``document_id`` is the file path it was ingested from."""
        document = row.get("document_id") or _path_of(str(row.get("chunk_id") or ""))
        filename = row.get("filename") or (os.path.basename(document) if document else None)
        return self.admits_document(document, filename)

    def filter_hits(self, hits: Iterable[Any]) -> tuple[list, int]:
        kept, dropped = [], 0
        for h in hits:
            if self.admits_hit(h):
                kept.append(h)
            else:
                dropped += 1
        return kept, dropped

    def filter_rows(self, rows: Iterable[dict]) -> tuple[list[dict], int]:
        kept, dropped = [], 0
        for r in rows:
            if self.admits_row(r):
                kept.append(r)
            else:
                dropped += 1
        return kept, dropped


def _path_of(chunk_id: str) -> str | None:
    """``/corpus/a.txt::abc`` -> ``/corpus/a.txt``; a relative id (``a.txt::0``) names no path."""
    head = chunk_id.split("::", 1)[0]
    return head if head and os.path.isabs(head) else None


def _name_of(member: Any) -> str | None:
    s = str(member or "")
    head = s.split("::", 1)[0]
    return os.path.basename(head) if head else None


def _safe_listdir(directory: str) -> list[str]:
    try:
        return os.listdir(directory)
    except OSError:
        return []
