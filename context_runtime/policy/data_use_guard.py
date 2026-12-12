"""Provider data-use enforcement for the Context Runtime: model egress, learning and persistence (deterministic, no model in the path).

The engine (``data_use.py``) is the same standard-library file agentic-os ships; this module adapts it to what the runtime handles:
retrieved :class:`~context_runtime.types.Hit` objects and the model plugins that receive them.

A retrieved hit carries its provenance label in ``meta["data_use"]`` (put there by whatever produced it: a connector, a store loader, the
agentic-os gate). The guard reads it; it never lowers it.

  * a hit with a label  -> its provider policy applies; the answer derived from it inherits every label (strictest wins);
  * a hit whose ``meta`` names a provider (``provider`` / ``connector`` / ``source_provider``) but has NO label -> the label was stripped:
    denied at every gate;
  * a hit with neither is local data and is not gated, unless ``strict=True`` (then a hit with no label is untagged, which is denied).

Nothing here is consulted for runs whose hits carry no provider data: behaviour for those is unchanged.
"""
from __future__ import annotations

import contextlib
import contextvars
from dataclasses import dataclass, replace
from typing import Any, Callable, Iterable, Iterator, Mapping, Optional, Sequence, Tuple

from .data_use import (
    DataUseDecision, DataUseRequest, Label, LabelError, PolicyRegistry, Purpose, Tagged, decide, local_label, merge_labels)

LABEL_KEY = "data_use"
PROVIDER_HINTS = ("provider", "connector", "source_provider")


class DataUseDenied(PermissionError):
    def __init__(self, decision: DataUseDecision):
        super().__init__(f"[{decision.code}] {decision.reason}")
        self.decision = decision


@dataclass(frozen=True)
class ModelDestination:
    """Where a model plugin sends what it is given. The default is the most cautious reading: an external model provider."""
    kind: str = "external_model"          # external_model | in_boundary_model
    id: str = ""
    conditions: Tuple[str, ...] = ()      # attestations for this destination, e.g. destination_no_training, destination_zero_retention


def model_name(model: Any) -> str:
    try:
        name = model.info().name
    except Exception:  # noqa: BLE001 - an unnameable model is treated as unknown (external)
        return ""
    while name.startswith("guarded:") or name.startswith("data_use:"):
        name = name.split(":", 1)[1]
    return name


def tag_hit(hit: Any, label: Label) -> Any:
    """A copy of ``hit`` carrying ``label`` (so provenance survives retrieval)."""
    return replace(hit, meta={**(hit.meta or {}), LABEL_KEY: label.to_dict()})


class DataUseGuard:
    def __init__(self, registry: Optional[PolicyRegistry] = None, *, seal_key: Optional[bytes] = None,
                 sink: Optional[Callable[[dict], None]] = None, destinations: Optional[Mapping[str, ModelDestination]] = None,
                 default_destination: ModelDestination = ModelDestination(), strict: bool = False, tenant: Optional[str] = None,
                 conditions: Iterable[str] = ()):
        self.registry, self._key, self._sink = registry, seal_key, sink
        self.destinations = dict(destinations or {})
        self.default_destination = default_destination
        self.strict, self.tenant, self.conditions = strict, tenant, frozenset(conditions)
        self.receipts: list[dict] = []

    # ── reading provenance off retrieved hits ───────────────────────────────────────────────────────────
    def classify(self, hits: Sequence[Any]) -> Tuple[list[Label], list[str], int]:
        """(labels, ids of hits whose label was stripped, count of plain local hits)."""
        labels, stripped, plain = [], [], 0
        for h in hits:
            meta = getattr(h, "meta", None) or {}
            raw = meta.get(LABEL_KEY)
            if raw is not None:
                try:
                    labels.append(Label.from_dict(raw) if not isinstance(raw, Label) else raw)
                except LabelError:
                    stripped.append(getattr(h, "chunk_id", "?"))          # an unreadable label is no label
            elif any(meta.get(k) for k in PROVIDER_HINTS):
                stripped.append(getattr(h, "chunk_id", "?"))
            else:
                plain += 1
        return labels, stripped, plain

    def applies(self, hits: Sequence[Any]) -> bool:
        labels, stripped, plain = self.classify(hits)
        return bool(labels or stripped or (self.strict and plain))

    def label_of(self, hits: Sequence[Any]) -> Optional[Label]:
        """The union label of the hits, or None when the data is to be treated as untagged. A label that fails its seal is returned
        as is, so the decision denies it (merging would otherwise re-seal and launder it)."""
        labels, stripped, plain = self.classify(hits)
        if stripped or (self.strict and plain):
            return None
        if not labels:
            return local_label(self._key)
        bad = next((lb for lb in labels if not lb.verify(self._key)), None)
        return bad if bad is not None else merge_labels(labels, key=self._key)

    # ── decisions ───────────────────────────────────────────────────────────────────────────────────────
    def _run(self, req: DataUseRequest) -> DataUseDecision:
        d = decide(req, registry=self.registry, seal_key=self._key)
        r = d.receipt()
        self.receipts.append(r)
        if self._sink is not None:
            self._sink(r)
        return d

    def destination_of(self, model: Any) -> ModelDestination:
        return self.destinations.get(model_name(model), self.default_destination)

    def check_model(self, hits: Sequence[Any], model: Any, *, point: str = "context-runtime.model-egress") -> Optional[DataUseDecision]:
        """Before the hits (or text built from them) go to ``model``. None = not applicable (no provider data in the hits)."""
        if not self.applies(hits):
            return None
        dest = self.destination_of(model)
        return self._run(DataUseRequest(
            Purpose.MODEL_INFERENCE, self.label_of(hits), point=point, destination_kind=dest.kind,
            destination_id=dest.id or model_name(model), conditions=frozenset(dest.conditions) | self.conditions, tenant=self.tenant))

    def check_learning(self, hits: Sequence[Any], *, kind: str = "adaptive", store_id: str = "online-optimizer",
                       scope: str = "single_customer", point: str = "context-runtime.learning") -> Optional[DataUseDecision]:
        """Before an outcome derived from answering over these hits enters a learner. ``adaptive`` = runtime-level adaptation (no weight
        change); ``training`` = weights; ``pooling`` = across customers."""
        if not self.applies(hits):
            return None
        purpose = {"adaptive": Purpose.ADAPTIVE_LEARNING, "training": Purpose.TRAINING, "pooling": Purpose.CROSS_CUSTOMER_POOL}[kind]
        return self._run(DataUseRequest(purpose, self.label_of(hits), point=point, destination_kind="dataset", destination_id=store_id,
                                        retention_class="persistent", scope=scope, tenant=self.tenant, conditions=self.conditions,
                                        produces_derived=True))

    def check_telemetry(self, hits: Sequence[Any], *, point: str = "context-runtime.telemetry") -> Optional[DataUseDecision]:
        """Content-free cost and latency statistics about a run over these hits."""
        if not self.applies(hits):
            return None
        return self._run(DataUseRequest(Purpose.TELEMETRY, self.label_of(hits), point=point, data_form="content_free",
                                        tenant=self.tenant, conditions=self.conditions))

    def check_persist(self, subject: Any, *, retention_class: str, store_id: str = "", point: str = "context-runtime.persist") -> DataUseDecision:
        """Before keeping ``subject`` (a Tagged, a Label, a RunResult.provenance, or hits) beyond the request. A bare value is untagged."""
        label = subject.label if isinstance(subject, Tagged) else subject if isinstance(subject, Label) else None
        if label is None and isinstance(subject, (list, tuple)) and all(hasattr(h, "meta") for h in subject) and subject:
            label = self.label_of(subject)
        return self._run(DataUseRequest(Purpose.RETAIN, label, point=point, destination_id=store_id, retention_class=retention_class,
                                        tenant=self.tenant, conditions=self.conditions))

    def answer_label(self, hits: Sequence[Any]) -> Optional[Label]:
        """The label an answer built from these hits carries (derived: every hit's leaves). None when no provider data was involved."""
        if not self.applies(hits):
            return None
        lb = self.label_of(hits)
        if lb is None or not lb.verify(self._key):
            return lb
        return merge_labels([lb], derived=True, transform="model:answer", key=self._key)


# ── the model plugin wrapper: a second line of defence at the call itself ─────────────────────────────────
_SCOPE: contextvars.ContextVar = contextvars.ContextVar("data_use_scope", default=None)


@contextlib.contextmanager
def provenance_scope(label: Optional[Label], *, declared: bool = True) -> Iterator[None]:
    """Declare the provenance of what model calls inside this block are about to be given. ``label=None`` inside a scope means the
    data is untagged (denied by the wrapper)."""
    tok = _SCOPE.set((label, declared))
    try:
        yield
    finally:
        _SCOPE.reset(tok)


class DataUseGuardedModel:
    """Wrap any ``ModelPlugin``: a call made inside a :func:`provenance_scope` is checked against that scope's label before it is
    sent. Outside any scope the call passes (or is denied when the guard is ``strict``)."""

    def __init__(self, model: Any, guard: DataUseGuard, destination: Optional[ModelDestination] = None):
        self.model, self.guard = model, guard
        self.destination = destination or guard.destination_of(model)

    def complete(self, req):
        scope = _SCOPE.get()
        if scope is None:
            if self.guard.strict:
                raise DataUseDenied(self.guard._run(DataUseRequest(
                    Purpose.MODEL_INFERENCE, None, point="context-runtime.model-call", destination_kind=self.destination.kind,
                    destination_id=self.destination.id)))
        else:
            label, _ = scope
            d = self.guard._run(DataUseRequest(
                Purpose.MODEL_INFERENCE, label, point="context-runtime.model-call", destination_kind=self.destination.kind,
                destination_id=self.destination.id or model_name(self.model),
                conditions=frozenset(self.destination.conditions) | self.guard.conditions, tenant=self.guard.tenant))
            if not d.allowed:
                raise DataUseDenied(d)
        return self.model.complete(req)

    def capabilities(self, model: str):
        return self.model.capabilities(model)

    def count_tokens(self, text: str, model: str) -> int:
        return self.model.count_tokens(text, model)

    def info(self):
        inner = self.model.info()
        return replace(inner, name=f"data_use:{inner.name}")

    def __getattr__(self, name: str):                 # anything else a model plugin exposes passes through
        return getattr(self.model, name)
