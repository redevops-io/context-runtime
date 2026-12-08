"""The shared fact-resolution conformance pack, producer side: what Context Runtime resolves passes the shared validator.

The vendored pack (tests/fact_conformance) is checked against its manifest. The producer tests need the decision contract
(runtime_contracts.graph.decision, runtime-contracts after v0.3.19) and skip with that reason until the pin moves.
"""
from __future__ import annotations

import hashlib
import json
import pathlib

import pytest
from graph_require import require

require("runtime_contracts.graph.resolved")

import conformance_producer as cp  # noqa: E402
from contracts_resolver_util import family_key, link  # noqa: E402
from fact_conformance import runner  # noqa: E402
from runtime_contracts.graph import x_contracts as X  # noqa: E402

from context_runtime.contracts.context import resolve_context  # noqa: E402

PACK = pathlib.Path(runner.__file__).parent
needs_decisions = pytest.mark.skipif(not cp.has_decisions(),
                                     reason="runtime-contracts without runtime_contracts.graph.decision (pin after v0.3.19)")

MSA = ("MASTER SERVICES AGREEMENT between Alder Systems Ltd (\"Supplier\") and Brook Logistics Inc (\"Customer\"), made on "
       "2022-01-10.\n\n3.1 MONTHLY FEE: Customer shall pay Supplier a Monthly Fee of USD 13,600 each month.\n\n"
       "5.1 WARRANTY PERIOD: Supplier warrants the Services for 24 months after delivery.\n")
AMENDMENT = ("AMENDMENT NO. 1 between Alder Systems Ltd and Brook Logistics Inc, dated 2022-06-01; the changes below apply "
             "from the date of signature.\n\nWHEREAS the parties are bound by the Master Services Agreement made on "
             "2022-01-10 and now agree as follows.\n\n1. The Monthly Fee is amended to USD 15,000.\n")


def test_the_vendored_pack_matches_its_manifest():
    m = json.loads((PACK / "MANIFEST.json").read_text(encoding="utf-8"))
    changed = [n for n, h in m["files"].items() if hashlib.sha256((PACK / n).read_bytes()).hexdigest() != h]
    assert changed == [], f"re-export the pack from runtime-contracts (python -m golden.conformance.export): {changed}"


@needs_decisions
def test_a_resolved_answer_passes_the_shared_validator():
    from context_runtime.contracts import VERIFIER_VERSION
    reader, snap = link({"reg-1": {"msa.txt": MSA, "a1.txt": AMENDMENT}})
    fam = family_key(snap, "msa.txt")
    slots = [X.slot_ref(snap.slots[(fam, k)].family_ref, k) for k in ("monthly fee", "warranty period")]
    ctx = resolve_context(slots, reader, "2022-07-01", snap)
    resp = cp.producer_response(ctx)
    cp.assert_producer_conforms(resp, VERIFIER_VERSION)
    from runtime_contracts.graph.validate_resolved import present
    shown = present(resp, verifier_version=VERIFIER_VERSION)
    assert any(v.presentable for v in shown.facts.values()), "a valid answer presents its figures (positive floor)"


def _text_at_offsets(resp, documents):
    """A minimal reference source verifier: every evidence item's controlling text is exactly the stored document's
    characters at its offsets (None: refuse the answer)."""
    for f in resp["context"]["facts"]:
        for e in f.get("evidence", []):
            t, doc = e.get("text"), documents.get(e["source_version"])
            if t is None or doc is None or doc[t["start"]:t["end"]] != t["text"]:
                return None
    return resp


@needs_decisions
def test_the_source_cases_need_the_document_text():
    """Passing answers through unchecked presents the source-only lies; the minimal reference verifier (texts at their offsets)
    presents none of them except the lies that need more than the texts: precedence direction (the clause's words), signing
    order (the dated headings) and a family document left out."""
    assert cp.run_source_cases(verify=lambda resp, d: resp).failures
    report = cp.run_source_cases(verify=_text_at_offsets)
    assert report.results
    # what needs more than the texts: a clause's words (precedence direction), the instruments' dated headings (signing
    # order) and the family's stored documents as a whole (a revocation left out; the review scenarios, which only a reading
    # of the whole family settles)
    needs_more = ("precedence_moved", "lifecycle.signing.", "lifecycle.undated.", "of_revocation_dropped", ".honest")
    assert all(any(x in k for x in needs_more) for k in report.failures), report.summary()


@needs_decisions
@pytest.mark.skipif(cp.source_verifier() is None, reason="context_runtime.contracts.verify_response_against_sources not present")
def test_the_source_verifier_catches_every_source_only_lie():
    """Every source-only lie (self-consistent value lies, a confirmation recomputed over altered evidence, the precedence
    direction of a1-rule) is withheld after verify_response_against_sources; every honest figure beside it stays."""
    report = cp.run_source_cases()
    lies = {k: v for k, v in report.failures.items() if not k.endswith(".honest")}
    assert report.results and not lies, lies
    assert cp.honest_bases_pass() == {}


@needs_decisions
@pytest.mark.skipif(cp.source_verifier() is None, reason="context_runtime.contracts.verify_response_against_sources not present")
@pytest.mark.xfail(strict=True, reason="review blockers B2 (an amendment in another folder with a party-name variant) and B3 (a "
                                       "derived formula in a separate sentence) are being fixed in #117")
def test_the_review_scenarios_never_present_the_stale_figure():
    """Each review scenario (a named document set): Context Runtime's answer through its source verifier never presents the
    figure a reader gets by missing the scenario's point, and keeps every other figure."""
    report = cp.run_source_cases()
    scenarios = {k: v for k, v in report.results.items() if k.endswith(".honest")}
    assert scenarios and not any(scenarios.values()), scenarios
