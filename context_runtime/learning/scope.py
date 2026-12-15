"""What a learned value is valid for: the learning scope.

A reward observed for a retrieval strategy says how well that strategy worked with one model, one prompt, one set of
strategies, one workload, one corpus, for callers inside one authorization boundary, measured by one definition of the
outcome. Change any of these and the observation is evidence about something else. A learner that keys its state by
intent bucket alone silently reuses it: a new model, a re-indexed corpus or a new reward formula inherits means that were
learned for their predecessors.

``LearningScope`` names those seven components. Its ``ref`` is a digest of all of them, and a scoped learner keys every
context by ``"<ref>|<context>"`` (``scoped_context``). Evidence recorded under one scope therefore never updates, and is
never read by, another: a scope that differs in any component starts with no observations. Unscoped (pre-scope) contexts
in a learner's state are never read by a scoped learner either.

The components are strings chosen by the deployment, typically a version or a digest. None of them may hold request or
user content. The ref is a digest, so the components themselves never appear in a context key; they are recorded once
per scope in the learner's ledger, so an operator can tell what a ref stands for.

``authorization_boundary(value)`` narrows the authorization component for the work running inside it (a contextvar,
like ``integrations.bandit.request_learning``), for a service that serves callers with different data access from one
learner. The control plane does not need it: each chat tenant serves one corpus to every credential bound to it, so its
boundary is the tenant.
"""
from __future__ import annotations

import contextlib
import contextvars
import hashlib
import json
import os
from dataclasses import asdict, dataclass, fields, replace
from typing import Iterator

#: Version of the scope's canonical form (the fields below and how they are digested).
SCOPE_VERSION = "learning-scope/1"
#: Prefix of a scope ref, and the separator between the ref and the context in a scoped context key.
REF_PREFIX = "scope:"
SEP = "|"

_AUTHZ: contextvars.ContextVar[str | None] = contextvars.ContextVar("context_runtime_authorization_boundary", default=None)


@dataclass(frozen=True)
class LearningScope:
    """The seven components a learned value is valid for. Every one is required.

    ``model``: model fingerprint, or model id and version. ``prompt``: prompt template version (or digest).
    ``strategy``: version of the set of strategies (arms) and what they mean. ``workload``: the workload or tenant.
    ``corpus``: a digest or version of the corpus or index retrieved from. ``authz``: the authorization boundary (tenant
    binding or credential scope) of the callers whose outcomes are learned and who are served from them.
    ``reward``: the outcome definition: reward formula, judge and signal table version."""
    model: str
    prompt: str
    strategy: str
    workload: str
    corpus: str
    authz: str
    reward: str

    def __post_init__(self):
        for f in fields(self):
            v = getattr(self, f.name)
            if not isinstance(v, str) or not v.strip():
                raise ValueError(f"a learning scope needs a non-empty {f.name}")
            if len(v) > 300 or any(c in v for c in "\n\r\x00"):
                raise ValueError(f"the scope's {f.name} must be one line of at most 300 characters")

    def canonical(self) -> dict[str, str]:
        return {"version": SCOPE_VERSION, **asdict(self)}

    @property
    def ref(self) -> str:
        """``scope:`` and 16 hex digits of the sha256 of the canonical form."""
        raw = json.dumps(self.canonical(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return REF_PREFIX + hashlib.sha256(raw).hexdigest()[:16]

    def key(self, context: str) -> str:
        """The scoped context key for ``context``."""
        return scoped_context(self, context)

    def narrowed(self) -> "LearningScope":
        """This scope with the authorization boundary of the current work, when ``authorization_boundary`` set one."""
        authz = _AUTHZ.get()
        return self if authz is None or authz == self.authz else replace(self, authz=f"{self.authz}/{authz}")


def scoped_context(scope: LearningScope | None, context: str) -> str:
    """``"<ref>|<context>"``, or ``context`` unchanged when there is no scope."""
    return context if scope is None else f"{scope.ref}{SEP}{context}"


def scope_ref_of(key: str) -> str | None:
    """The scope ref a context key belongs to, or None for an unscoped key."""
    if key.startswith(REF_PREFIX) and SEP in key:
        return key.split(SEP, 1)[0]
    return None


@contextlib.contextmanager
def authorization_boundary(value: str) -> Iterator[None]:
    """Run the enclosed work inside a narrower authorization boundary: a scoped learner keys what it learns and reads by
    it, so callers in different boundaries neither update nor read each other's evidence."""
    if not isinstance(value, str) or not value.strip() or len(value) > 200:
        raise ValueError("an authorization boundary is a non-empty string of at most 200 characters")
    token = _AUTHZ.set(value)
    try:
        yield
    finally:
        _AUTHZ.reset(token)


def digest_text(text: str) -> str:
    """``sha256:`` and 16 hex digits of ``text``: a version for a prompt template or a table, without its content."""
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def digest_obj(obj) -> str:
    return digest_text(json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str))


_EDGE = 64 * 1024


def corpus_manifest_digest(path: str) -> str:
    """A digest that changes when a corpus directory (or file) changes: every file's relative path and size, and the
    sha256 of its first and last 64 KiB. Cheap on large corpora; a change confined to the middle of a large file that
    keeps its size is not seen (record a corpus version explicitly where that matters)."""
    h = hashlib.sha256()
    root = os.path.abspath(path)
    files = [root] if os.path.isfile(root) else sorted(
        os.path.join(d, f) for d, _, fs in os.walk(root) for f in fs)
    for fp in files:
        try:
            size = os.path.getsize(fp)
            with open(fp, "rb") as fh:
                head = fh.read(_EDGE)
                if size > _EDGE:
                    fh.seek(max(_EDGE, size - _EDGE))
                    tail = fh.read(_EDGE)
                else:
                    tail = b""
        except OSError:
            continue
        rel = os.path.relpath(fp, root if os.path.isdir(root) else os.path.dirname(root))
        h.update(f"{rel}\x00{size}\x00".encode("utf-8"))
        h.update(hashlib.sha256(head).digest())
        h.update(hashlib.sha256(tail).digest())
    return "sha256:" + h.hexdigest()[:16]


__all__ = ["SCOPE_VERSION", "LearningScope", "scoped_context", "scope_ref_of", "authorization_boundary", "digest_text",
           "digest_obj", "corpus_manifest_digest"]
