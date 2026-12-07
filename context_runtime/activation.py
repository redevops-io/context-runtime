"""Relationship activation: the one place that decides whether a graph item or a contract relationship is active.

Every reader and writer of activation goes through this module (a guard test refuses any other spelling of it):

* **writing**: :func:`contract_item_status` gives the status a contract item is written with (``contracts.graph``);
* **traversal and retrieval**: :func:`is_active` for items in memory (``context_planning.closure``) and :data:`SQL_ACTIVE` /
  :func:`sql_active` for stored ones (``adapters.store_graph_duckdb``: traversal, eligibility, export, statistics);
* **review**: :data:`SQL_SET_ACTIVE` is the one statement that activates a reviewed import;
* **effective-state resolution, caching and rendering**: :func:`admits_event` decides whether a contract relationship may
  change a fact (``contracts.scope``), and :func:`verification_state` how its evidence is rendered (``contracts.context``).

The rules (decision D-A7, owner directive 2026-12-06):

* a rule item is active once the deterministic verifier passed it;
* a model item is active only after a named, authorised person accepted it under its current binding (a confirmation
  that no longer matches the documents, the verifier or the model is void). An unconfirmed model proposal is inactive,
  whatever its verification state: it never enters a traversal, a closure, a retrieval or an effective-state resolution;
* a person's own item (``human`` extractor) is active once verified;
* an imported claim is inactive until reviewed;
* activation establishes the relationship only: effective dates, conditions, conflicts and authorization still apply to it.
"""
from __future__ import annotations

from typing import Any, Optional

ACTIVE = "active"
DISABLED = "disabled"

#: The SQL predicate of an active stored item (columns named ``status``), and the statement that activates one.
SQL_ACTIVE = "status = 'active'"
SQL_SET_ACTIVE = "SET status = 'active'"


#: The edge a traversal may follow (runtime-contracts ``traversable``): active, and not extracted by a model. A confirmed model
#: relationship is the confirming person's edge (extractor kind ``human``); an active model edge is never walked.
SQL_TRAVERSABLE = "status = 'active' AND extractor_kind <> 'model'"


def sql_traversable(alias: Optional[str] = None) -> str:
    """The traversable-edge predicate for a table alias (``e`` -> ``e.status = 'active' AND e.extractor_kind <> 'model'``)."""
    return f"{alias}.status = 'active' AND {alias}.extractor_kind <> 'model'" if alias else SQL_TRAVERSABLE


def is_traversable(edge: Any) -> bool:
    """An in-memory edge a traversal may follow: active, and not extracted by a model."""
    prov = getattr(edge, "provenance", None)
    kind = getattr(getattr(getattr(prov, "extractor", None), "kind", None), "value", None)
    return is_active(edge) and kind != "model"


def sql_active(alias: Optional[str] = None) -> str:
    """The active-item predicate for a table alias (``e`` -> ``e.status = 'active'``)."""
    return f"{alias}.{SQL_ACTIVE}" if alias else SQL_ACTIVE


def is_active(item: Any) -> bool:
    """An in-memory item (an ``Edge``, a ``Node``, or anything with a ``status``) is active. No status means inactive."""
    status = getattr(item, "status", None)
    return getattr(status, "value", status) == ACTIVE


def is_active_status(status: Any) -> bool:
    """A stored status value (an ``ItemStatus`` or its string) is the active one."""
    return getattr(status, "value", status) == ACTIVE


def contract_item_status(extractor_kind: Any, *, verified: bool, confirmed: bool = False, imported: bool = False):
    """The status a contract item is written with (an ``ItemStatus``)."""
    from runtime_contracts.graph import ItemStatus
    return ItemStatus.ACTIVE if admits_event(extractor_kind, verified=verified, confirmed=confirmed, imported=imported) \
        else ItemStatus.DISABLED


def imported_status():
    """The status an imported claim arrives with: inactive until reviewed."""
    from runtime_contracts.graph import ItemStatus
    return ItemStatus.DISABLED


def admits_event(extractor_kind: Any, *, verified: bool, confirmed: bool = False, imported: bool = False) -> bool:
    """Whether a relationship may take part in traversal and effective-state resolution."""
    kind = getattr(extractor_kind, "value", extractor_kind)
    if imported or not verified:
        return False
    if kind == "model":
        return confirmed
    return kind in ("rule", "human")


def verification_state(extractor_kind: Any, *, verified: bool, confirmed: bool = False):
    """How a relationship's evidence is rendered (a runtime-contracts ``VerificationState``)."""
    from runtime_contracts.graph.resolved import VerificationState
    kind = getattr(extractor_kind, "value", extractor_kind)
    if confirmed:
        return VerificationState.VERIFIED_HUMAN
    if verified and kind == "rule":
        return VerificationState.VERIFIED_RULE
    if verified and kind == "human":
        return VerificationState.VERIFIED_HUMAN
    return VerificationState.PROPOSED


__all__ = ["ACTIVE", "DISABLED", "SQL_ACTIVE", "SQL_SET_ACTIVE", "SQL_TRAVERSABLE", "admits_event", "contract_item_status",
           "imported_status", "is_active", "is_active_status", "is_traversable", "sql_active", "sql_traversable",
           "verification_state"]
