"""Index-time writing of contract facts into one registration's ``session_document`` graph scope.

:class:`ContractIndexer` keeps the per-document extraction cache, so re-indexing a registration re-reads only documents whose
content changed. Every write is snapshot-bound: the registration's scope is dropped and rebuilt in **one** provider transaction
(nodes, edges and coverage together), because ``x-contracts`` refs name a document version and a node cannot change its value in
place. After an update the old version's refs are gone; after a deletion the deleted document's items, relations and
status effects are gone; after a revocation (:meth:`ContractIndexer.revoke`) the scope itself is gone. Each of these changes the
scope's ``snapshot_id``.

Rebuilding the scope from the full document set keeps the links between documents of one registration exact (a family can span
files). Links across registrations belong to the reader-scope linker (phase P2c), not here.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, List, Optional, Tuple

from runtime_contracts.graph import GraphProvider, GraphScope

from .graph import ContractGraph, FactsCache, build
from .model import Document
from .proposals import RelationProposer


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

    def __init__(self, registration_id: str, *, proposer: Optional[RelationProposer] = None) -> None:
        self.registration_id = registration_id
        self.cache = FactsCache()
        self.proposer = proposer
        self.last: Optional[ContractGraph] = None

    def build(self, documents: Iterable[Document]) -> ContractGraph:
        self.last = build(self.registration_id, list(documents), proposer=self.proposer, cache=self.cache)
        return self.last

    def index(self, provider: GraphProvider, scope: GraphScope, documents: Iterable[Document], *,
              recorded_at: Optional[str] = None) -> IndexReport:
        """Extract (changed documents only), link, verify, then replace the scope's content in one transaction."""
        if scope.registration_id != self.registration_id:
            raise ValueError("the scope belongs to another registration")
        g = self.build(documents)
        nodes, edges, coverage = g.items(scope.ref, recorded_at=recorded_at)
        provider.drop(scope)
        provider.open_scope(scope)
        tx = provider.begin(scope)
        try:
            tx.upsert_nodes(nodes)
            tx.upsert_edges(edges)
            tx.record_coverage(coverage)
            res = tx.commit()
        except BaseException:
            tx.rollback()
            raise
        partial = tuple(sorted(p for p, f in g.linked.facts.items() if f.partial_reasons))
        return IndexReport(res.snapshot_id, len(nodes), len(edges), tuple(self.cache.extracted), len(g.refuted()),
                           len(g.linked.unresolved) + sum(len(f.unresolved) for f in g.linked.facts.values()), partial,
                           tuple(g.skipped_documents))

    def revoke(self, provider: GraphProvider, scope: GraphScope):
        """The registration is revoked: drop its graph scope and forget every cached extraction."""
        self.cache = FactsCache()
        self.last = None
        return provider.drop(scope)


def documents_of(pairs: Iterable[Tuple[str, str]]) -> List[Document]:
    return [Document(p, t) for p, t in pairs]
