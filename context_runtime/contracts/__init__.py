"""Contract facts: a rules-first extractor and a deterministic verifier for contractual documents (phase P2b, CD-3).

From the text of registered documents it builds the ``x-contracts`` graph items of runtime-contracts v0.3.19 (instruments,
families, parties, provisions, defined terms, slots, assertions with ``TypedValue`` values, changes, effects, conditions,
precedence clauses and register listings), each grounded in a verbatim evidence span.

* :func:`extract_document` (``extract``): one document, rules only, pure and cacheable by content digest.
* :func:`link` (``link``): families and targets inside one document set; unique explicit evidence only, else unresolved.
* :func:`verify_linked` (``verify``): re-grounding, strict value parsing, membership and unique-target checks.
* :mod:`.proposals`: model-proposed relations (phase P5) and their deterministic verification; :mod:`.relations`: the
  local-model proposer (one approved endpoint); :mod:`.confirm`: a named person's confirmation (decision D-A7), the only way a
  model proposal ever becomes active (``context_runtime.activation`` decides).
* :func:`build` / :class:`ContractGraph` (``graph``): the pipeline and the graph items; :class:`ContractIndexer` (``index``):
  writing one registration's scope in one transaction, re-reading changed documents only.

The resolver (phase P2c) reads these facts back per reader scope and decides which value of each slot is in force as of a date:

* :func:`link_scope` (``scope``): one reader's registrations linked together (a cross-folder amendment counts only for a reader of
  both folders), every slot's verified events, doubts and coverage indexed once;
* :func:`resolve_events` (``resolve``): one slot's status and value as of a date (the ER-01 rules under the runtime-contracts
  chain rules);
* :func:`resolve_context` (``context``): the runtime-contracts ``ResolvedContext`` every consumer renders from, touching only the
  slots a question names or its passages show; :class:`ReaderScopeResolver` binds each answer to one snapshot.

The rules call no model; the optional P5 proposer calls only a local model endpoint. Needs the optional ``graph`` extra (runtime-contracts with ``runtime_contracts.graph``).
"""
from __future__ import annotations

try:
    import runtime_contracts.graph.x_contracts  # noqa: F401
except ImportError as exc:                                   # pragma: no cover - exercised without the extra
    from ..graphcontracts import GraphContractsUnavailable
    raise GraphContractsUnavailable(
        "context_runtime.contracts needs runtime-contracts >= 0.3.19 (runtime_contracts.graph.x_contracts): "
        "`pip install context-runtime[graph]`") from exc

from .context import PassageRef, ReaderScopeResolver, SnapshotChanged, resolution_response, resolve_context, resolve_response
from .source_verify import fact_problems, source_verifier, verify_response_against_sources
from .extract import CHANGE_FORMS, extract_document
from .graph import ContractGraph, FactsCache, build
from .index import ContractIndexer, IndexReport
from .link import LINKER_VERSION, LinkPolicy, Linked, link
from .model import RULE_EXTRACTOR_VERSION, Document, DocumentFacts, Span
from .proposals import (Candidate, OutcomeCache, ProposalOutcome, ProposedRelation, Reading, RelationProposer, SentenceOutcome,
                        SentenceProposer, admit, classify)
from .resolve import Doubt, Event, Outcome, Rule, resolve_events
from .scope import RegistrationFacts, ScopeError, ScopeSnapshot, link_scope
from .verify import PROPOSED, REFUTED, VERIFIED_MODEL, VERIFIED_RULE, VERIFIER_VERSION, VerifiedAssertion, VerifiedChange, verify_linked

__all__ = [
    "CHANGE_FORMS", "LINKER_VERSION", "RULE_EXTRACTOR_VERSION", "Candidate", "ContractGraph", "ContractIndexer", "Document", "DocumentFacts", "Doubt", "Event", "FactsCache", "IndexReport",
    "LinkPolicy", "Linked", "Outcome", "OutcomeCache", "PROPOSED", "PassageRef", "ProposalOutcome", "ProposedRelation", "REFUTED", "ReaderScopeResolver", "Reading",
    "RegistrationFacts", "RelationProposer", "Rule", "ScopeError", "ScopeSnapshot", "SentenceOutcome", "SentenceProposer", "SnapshotChanged", "Span",
    "VERIFIED_MODEL", "VERIFIED_RULE", "VERIFIER_VERSION",
    "VerifiedAssertion", "VerifiedChange", "admit", "build", "classify", "extract_document", "link", "link_scope", "resolve_context",
    "fact_problems", "resolution_response", "resolve_events", "resolve_response", "source_verifier", "verify_linked",
    "verify_response_against_sources",
]
