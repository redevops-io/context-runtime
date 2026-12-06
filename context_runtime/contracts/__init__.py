"""Contract facts: a rules-first extractor and a deterministic verifier for contractual documents (phase P2b, CD-3).

From the text of registered documents it builds the ``x-contracts`` graph items of runtime-contracts v0.3.19 (instruments,
families, parties, provisions, defined terms, slots, assertions with ``TypedValue`` values, changes, effects, conditions,
precedence clauses and register listings), each grounded in a verbatim evidence span.

* :func:`extract_document` (``extract``): one document, rules only, pure and cacheable by content digest.
* :func:`link` (``link``): families and targets inside one document set; unique explicit evidence only, else unresolved.
* :func:`verify_linked` (``verify``): re-grounding, strict value parsing, membership and unique-target checks.
* :mod:`.proposals`: the seam for model-proposed relations; they pass the same verifier and never become active.
* :func:`build` / :class:`ContractGraph` (``graph``): the pipeline and the graph items; :class:`ContractIndexer` (``index``):
  writing one registration's scope in one transaction, re-reading changed documents only.

Nothing here resolves which value is in force (that is the resolver, phase P2c) or calls a model. Needs the optional ``graph``
extra (runtime-contracts with ``runtime_contracts.graph``).
"""
from __future__ import annotations

try:
    import runtime_contracts.graph.x_contracts  # noqa: F401
except ImportError as exc:                                   # pragma: no cover - exercised without the extra
    from ..graphcontracts import GraphContractsUnavailable
    raise GraphContractsUnavailable(
        "context_runtime.contracts needs runtime-contracts >= 0.3.19 (runtime_contracts.graph.x_contracts): "
        "`pip install context-runtime[graph]`") from exc

from .extract import CHANGE_FORMS, extract_document
from .graph import ContractGraph, FactsCache, build
from .index import ContractIndexer, IndexReport
from .link import LinkPolicy, Linked, link
from .model import Document, DocumentFacts, Span
from .proposals import ProposalOutcome, ProposedRelation, RelationProposer, admit
from .verify import PROPOSED, REFUTED, VERIFIED_RULE, VerifiedAssertion, VerifiedChange, verify_linked

__all__ = [
    "CHANGE_FORMS", "ContractGraph", "ContractIndexer", "Document", "DocumentFacts", "FactsCache", "IndexReport", "LinkPolicy", "Linked",
    "PROPOSED", "ProposalOutcome", "ProposedRelation", "REFUTED", "RelationProposer", "Span", "VERIFIED_RULE",
    "VerifiedAssertion", "VerifiedChange", "admit", "build", "extract_document", "link", "verify_linked",
]
