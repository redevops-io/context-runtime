"""Index-time writing of contract facts into one registration's ``session_document`` graph scope.

:class:`ContractIndexer` keeps the per-document extraction cache, so re-indexing a registration re-reads only documents whose
content changed. The scope's content is replaced as a whole, because ``x-contracts`` refs name a document version and a node
cannot change its value in place. After an update the old version's refs are gone; after a deletion the deleted document's
items, relations and status effects are gone; after a revocation (:meth:`ContractIndexer.revoke`) the scope itself is gone.

How the replacement is made atomic:

* a provider that offers ``replace_scope`` (the Context Runtime DuckDB provider) replaces the content in one transaction: on
  any failure the previous facts stay;
* on a provider of the plain port (the runtime-contracts SQLite and in-memory providers) the new content is first committed
  to a staging scope, which catches every validation, row and storage failure before the live scope is touched; only then is
  the live scope dropped and written. If that write still fails, the previous content is written back and the error is
  raised. A process killed between that drop and that commit leaves the scope empty, which readers see as a registration
  to re-index, never as stale facts. (A port-level ``replace`` would close that window; it needs a runtime-contracts release.)

Rebuilding the scope from the full document set keeps the links between documents of one registration exact (a family can span
files). Links across registrations belong to the reader-scope linker (:mod:`.scope`), not here.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, List, Optional, Tuple

from runtime_contracts.graph import GraphProvider, GraphScope

from .graph import ContractGraph, FactsCache, build
from .graph import now_iso as _now_iso
from .model import Document
from .confirm import ConfirmationStore
from .proposals import RelationProposer

#: Registration ids ending in this suffix are reserved: the indexer stages a replacement there (and refuses such an id).
STAGING_SUFFIX = "~contract-index-staging"


@dataclass(frozen=True)
class IndexReport:
    snapshot_id: str
    nodes: int
    edges: int
    extracted: Tuple[str, ...]            # documents read in this run (the others came from the cache)
    refuted: int
    unresolved: int
    partial: Tuple[str, ...] = ()         # documents not read in full
    skipped: Tuple[Tuple[str, str], ...] = field(default=())


class ContractIndexer:
    """Builds and writes one registration's contract facts. Not thread-safe; one indexer per registration."""

    def __init__(self, registration_id: str, *, proposer: Optional[RelationProposer] = None,
                 confirmations: Optional[ConfirmationStore] = None) -> None:
        if registration_id.endswith(STAGING_SUFFIX):
            raise ValueError(f"registration ids ending in {STAGING_SUFFIX!r} are reserved for index staging")
        self.registration_id = registration_id
        self.cache = FactsCache()
        self.proposer = proposer
        self.confirmations = confirmations
        self.last: Optional[ContractGraph] = None
        self._previous: Optional[Tuple[list, list, list]] = None
        self._digests: Tuple[Tuple[str, str], ...] = ()
        self._recorded_at = ""
        self._written: Optional[Tuple[ContractGraph, str]] = None    # the graph this indexer last committed, and its snapshot id

    def build(self, documents: Iterable[Document]) -> ContractGraph:
        self.last = build(self.registration_id, list(documents), proposer=self.proposer, cache=self.cache,
                          confirmations=self.confirmations)
        return self.last

    def index(self, provider: GraphProvider, scope: GraphScope, documents: Iterable[Document], *,
              recorded_at: Optional[str] = None) -> IndexReport:
        """Extract (changed documents only), link, verify, then replace the scope's content in one transaction."""
        if scope.registration_id != self.registration_id:
            raise ValueError("the scope belongs to another registration")
        docs = list(documents)
        g = self.build(docs)
        digests = tuple(sorted((d.path, d.sha256) for d in docs))
        if recorded_at is None:
            # custody time: kept while the documents are unchanged, so an idle re-index writes identical items
            recorded_at = self._recorded_at if digests == self._digests and self._recorded_at else _now()
        nodes, edges, coverage = g.items(scope.ref, recorded_at=recorded_at)
        replace_scope = getattr(provider, "replace_scope", None)
        if callable(replace_scope):
            res = replace_scope(scope, nodes, edges, coverage)
        else:
            res = self._staged_replace(provider, scope, g, recorded_at, nodes, edges, coverage)
        self._previous = (nodes, edges, coverage)
        self._digests, self._recorded_at = digests, recorded_at
        self._written = (g, res.snapshot_id)
        partial = tuple(sorted(p for p, f in g.linked.facts.items() if f.partial_reasons))
        return IndexReport(res.snapshot_id, len(nodes), len(edges), tuple(self.cache.extracted), len(g.refuted()),
                           len(g.linked.unresolved) + sum(len(f.unresolved) for f in g.linked.facts.values()), partial,
                           tuple(g.skipped_documents))

    @staticmethod
    def _write(provider: GraphProvider, scope: GraphScope, nodes, edges, coverage):
        provider.open_scope(scope)
        tx = provider.begin(scope)
        try:
            tx.upsert_nodes(nodes)
            tx.upsert_edges(edges)
            tx.record_coverage(coverage)
            return tx.commit()
        except BaseException:
            tx.rollback()
            raise

    def _staged_replace(self, provider: GraphProvider, scope: GraphScope, g: ContractGraph, recorded_at: str,
                        nodes, edges, coverage):
        staging = GraphScope(scope.tenant, scope.kind, registration_id=f"{scope.registration_id}{STAGING_SUFFIX}")
        provider.drop(staging)
        try:
            self._write(provider, staging, *g.items(staging.ref, recorded_at=recorded_at))
        finally:
            provider.drop(staging)
        previous = self._previous if self._previous is not None else self._exported(provider, scope)
        provider.drop(scope)
        try:
            return self._write(provider, scope, nodes, edges, coverage)
        except BaseException:
            provider.drop(scope)
            if previous is not None:
                try:
                    self._write(provider, scope, *previous)
                except BaseException:                          # noqa: BLE001 - the original error is the one to report
                    pass
            raise

    @staticmethod
    def _exported(provider: GraphProvider, scope: GraphScope):
        """The scope's active items, when this indexer has not written them itself (a restart). Coverage is not exported, so a
        restored scope reads as of unknown coverage: incomplete, never as a stale complete answer."""
        try:
            n, e = provider.export_pack(scope).verify()
        except Exception:                                      # noqa: BLE001 - no scope yet, or unreadable: nothing to restore
            return None
        return list(n), list(e), []

    def revoke(self, provider: GraphProvider, scope: GraphScope):
        """The registration is revoked: drop its graph scope and forget every cached extraction."""
        self.cache = FactsCache()
        self.last = None
        self._previous, self._digests, self._recorded_at, self._written = None, (), "", None
        return provider.drop(scope)

    def registration(self, provider: GraphProvider, scope: GraphScope):
        """This registration for the reader-scope linker (:func:`.scope.link_scope`): the facts this indexer last committed, when
        the provider's scope still holds exactly that commit. Otherwise (never indexed by this process, a failed or interrupted
        re-index, an emptied scope, a write by another process, a dropped scope) it is reported unavailable, which makes every
        fact of a reader scope containing it ``incomplete``."""
        from runtime_contracts.canonical import content_hash

        from .scope import RegistrationFacts
        if scope.registration_id != self.registration_id:
            raise ValueError("the scope belongs to another registration")
        try:
            current = provider.snapshot_id(scope)
        except Exception:                                      # noqa: BLE001 - no scope (dropped, never written): unavailable
            current = None
        written = self._written                                # read once: a concurrent index() cannot mix two commits
        if written is None or current != written[1]:
            return RegistrationFacts.unavailable(scope.ref, current or content_hash({"no_scope": scope.ref.canonical_form()}),
                                                 "the folder's index does not match its last complete indexing")
        return RegistrationFacts.from_graph(written[0], scope.ref, current)


def _now() -> str:
    return _now_iso()


def documents_of(pairs: Iterable[Tuple[str, str]]) -> List[Document]:
    return [Document(p, t) for p, t in pairs]
