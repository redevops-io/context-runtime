"""Producer-side runner of the shared fact-resolution conformance pack (runtime-contracts golden/conformance, vendored in
``tests/fact_conformance``).

Context Runtime produces the answers every consumer renders, so its responses must pass the shared validator fact by fact:
no fact refused, nothing presented that the independent rules forbid, and the same verdicts on the full-context path.

API (P5 wires the real producer in :func:`producer_response`):

* ``producer_response(ctx, inputs_of=None) -> dict``: the ``aos.resolution-response/v1`` envelope for a resolved context.
* ``producer_violations(response, verifier_version) -> list[str]``: every way the response departs from the contract.
* ``assert_producer_conforms(response, verifier_version)``.
* ``run_source_cases(documents, verify=None) -> runner.Report``: the pack's cases that only the document text can expose
  (``requires: source``), run through ``context_runtime.contracts.verify_response_against_sources(response_wire, documents)``
  (``documents``: content hash -> stored text); a verifier that raises or returns None refuses the answer. Cases built on
  Context Runtime's own answers (``base_origin: context-runtime``) are checked in full; cases on synthetic bases check that
  nothing wrong is shown.
* ``honest_bases_pass(verify=None) -> dict``: the honest floor, Context Runtime's own answers pass its own verifier.
"""
from __future__ import annotations

import importlib
import importlib.util
from collections.abc import Callable, Mapping
from typing import Any

from fact_conformance import runner, spec

#: What the producer names as its extractor and linker in every decision's inputs (P5: replace with the real versions).
EXTRACTOR_VERSION = "context_runtime.contracts.extract/1"
LINKER_VERSION = "context_runtime.contracts.link/1"


def has_decisions() -> bool:
    """True when the installed runtime-contracts carries the decision contract (runtime_contracts.graph.decision)."""
    return importlib.util.find_spec("runtime_contracts.graph.decision") is not None


def _inputs_of(fact: Any) -> Any:
    from runtime_contracts.graph.decision import ResolutionInputs
    docs = {e.source_version for e in fact.evidence}
    if fact.analysis is not None:
        docs |= {x.source_version for x in fact.analysis.documents}
    bindings = sorted({e.confirmation.binding for e in fact.evidence if e.confirmation is not None})
    if fact.analysis is not None:
        verifier = fact.analysis.verifier_version
    else:
        from context_runtime.contracts import VERIFIER_VERSION as verifier
    return ResolutionInputs(tuple(sorted(docs)), EXTRACTOR_VERSION, LINKER_VERSION, verifier, tuple(bindings))


def producer_response(ctx: Any, inputs_of: Callable[[Any], Any] | None = None) -> dict[str, Any]:
    """The envelope for ``ctx``: Context Runtime's own builder when it has one (``context_runtime.contracts.response``),
    otherwise the contract's ``response`` over ``decide`` for every fact."""
    try:
        own = importlib.import_module("context_runtime.contracts").__dict__.get("resolution_response")
    except ImportError:
        own = None
    if own is not None:
        return own(ctx)
    from runtime_contracts.graph.decision import decide
    from runtime_contracts.graph.validate_resolved import response
    inputs_of = inputs_of or _inputs_of
    return response(ctx, [decide(f, inputs_of(f)) for f in ctx.facts])


def producer_violations(resp: dict[str, Any], verifier_version: str) -> list[str]:
    from runtime_contracts.graph.validate_resolved import REASON_CLASSES, present, validate_context
    out: list[str] = []
    p = present(resp, verifier_version=verifier_version)
    if p.withheld_all is not None:
        return [f"the response is refused as a whole: {p.withheld_all} ({p.detail})"]
    failures = set(REASON_CLASSES) - {"conflict"}
    for ref, v in p.facts.items():
        bad = failures & set(v.reasons)
        if bad:
            out.append(f"{ref}: refused ({sorted(bad)})")
        if v.presentable:
            why = spec.violations(resp, ref)
            if why:
                out.append(f"{ref}: presented although {why}")
    try:
        validate_context(resp["context"], verifier_version=verifier_version)
    except Exception as exc:  # noqa: BLE001
        out.append(f"the full-context path refuses the context: {exc}")
    return out


def assert_producer_conforms(resp: dict[str, Any], verifier_version: str) -> None:
    problems = producer_violations(resp, verifier_version)
    assert not problems, problems


def source_verifier() -> Callable[[dict[str, Any], Mapping[str, str]], dict[str, Any]] | None:
    """Context Runtime's source verifier, when it exists:
    ``context_runtime.contracts.verify_response_against_sources(response_wire, documents) -> response_wire``, where
    ``documents`` maps a content hash to the stored document text."""
    try:
        return getattr(importlib.import_module("context_runtime.contracts"), "verify_response_against_sources", None)
    except ImportError:
        return None


def run_source_cases(documents: Mapping[str, str] | None = None, verify: Callable[..., Any] | None = None,
                     verifier_version: str = "verifier-qc") -> runner.Report:
    """Run the pack's source-only cases (``requires: source``: lies written consistently into the producer's own evidence
    records, with their stored documents under real hashes) through the source verifier, and check the lie is never
    presented afterwards while every honest figure beside it still is. ``documents`` overrides each case's own; a verifier
    that raises or returns None refuses the answer (nothing is shown)."""
    from fact_conformance.check import _options
    from runtime_contracts.graph.validate_resolved import present
    verify = verify or source_verifier()
    if verify is None:
        raise RuntimeError("context_runtime.contracts.verify_response_against_sources is not available")
    pack = runner.load(runner.FIXTURES)
    raw = {c["id"]: c for c in pack["cases"]}
    report = runner.Report()
    for case in runner.cases(pack, include_source=True):
        if case.requires != "source":
            continue
        docs = documents if documents is not None else raw[case.id].get("documents", pack.get("documents", {}))
        try:
            checked = verify(case.response, docs)
        except Exception:  # noqa: BLE001 - a verifier that raises refuses the answer: nothing is shown
            checked = None
        if checked is None:
            report.results[case.id] = []
            continue
        p = present(checked, **{"verifier_version": verifier_version, **_options(raw[case.id])})
        current = {} if p.withheld_all else {r: v.value.to_dict() for r, v in p.facts.items() if v.presentable}
        problems = runner.check(case.expected, {"current": current})
        if raw[case.id].get("base_origin") != "context-runtime":
            # a lie on a synthetic base: its documents are not Context Runtime's own, so the verifier may refuse more than the
            # lie; what must hold is that nothing wrong is shown
            problems = [x for x in problems if "presentable but not shown" not in x]
        report.results[case.id] = problems
    return report


def honest_bases_pass(verify: Callable[..., Any] | None = None) -> dict[str, list[str]]:
    """The honest floor: every honest base Context Runtime produced for the source cases (``base_origin: context-runtime``)
    keeps every figure through the verifier, over its own stored documents."""
    from runtime_contracts.graph.validate_resolved import present
    verify = verify or source_verifier()
    pack = runner.load(runner.FIXTURES)
    own = {c["base"] for c in pack["cases"] if c.get("base_origin") == "context-runtime"} - \
        {c["base"] for c in pack["cases"] if c["id"].endswith(".honest")}       # review scenarios are cases of their own
    out: dict[str, list[str]] = {}
    if not own:
        return {"pack": ["no source case is built on a Context Runtime answer"]}
    for name, base in pack["bases"].items():
        if name not in own:
            continue
        before = present(base, verifier_version="verifier-qc", confirmation_verifier=lambda c, b: True)
        import json as _json
        text = _json.dumps(base)
        docs = {h: t for h, t in pack["documents"].items() if h in text}     # the documents this answer cites
        after = present(verify(base, docs), verifier_version="verifier-qc", confirmation_verifier=lambda c, b: True)
        lost = [r for r, v in before.facts.items() if v.presentable and not (after.facts.get(r) and after.facts[r].presentable)]
        if lost:
            out[name] = lost
    return out


__all__ = ["assert_producer_conforms", "has_decisions", "producer_response", "producer_violations", "honest_bases_pass", "run_source_cases", "source_verifier"]
