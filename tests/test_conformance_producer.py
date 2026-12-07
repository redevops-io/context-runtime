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
    characters at its offsets (None: refuse the answer). P5's verify_response_against_sources does at least this."""
    for f in resp["context"]["facts"]:
        for e in f.get("evidence", []):
            t, doc = e.get("text"), documents.get(e["source_version"])
            if t is None or doc is None or doc[t["start"]:t["end"]] != t["text"]:
                return None
    return resp


@needs_decisions
def test_the_source_cases_need_the_document_text():
    """Passing answers through unchecked presents some of the source-only lies; checking each controlling text against the
    stored documents (the pack's ``documents``) presents none of them, and the valid answers still pass."""
    docs = runner.load(runner.FIXTURES)["documents"]
    assert cp.run_source_cases(docs, verify=lambda resp, d: resp).failures
    report = cp.run_source_cases(docs, verify=_text_at_offsets)
    assert report.results and not report.failures, report.summary()
    for case in runner.cases(runner.load(runner.FIXTURES), categories=("positive",)):
        assert _text_at_offsets(case.response, docs) is not None, case.id


@needs_decisions
@pytest.mark.skipif(cp.source_verifier() is None, reason="context_runtime.contracts.verify_response_against_sources not added yet (P5)")
def test_the_source_verifier_catches_every_source_only_lie():
    report = cp.run_source_cases(runner.load(runner.FIXTURES)["documents"])
    assert report.results and not report.failures, report.summary()
