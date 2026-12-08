"""Honest bases for the shared pack's source-only cases, produced by Context Runtime itself.

Each base is what Context Runtime answers for one generated contract family (``contracts_families.make_family``, rendered to
text and linked): the ``aos.resolution-response/v1`` envelope as it emits it (every decision names its whole family), and the
stored text of every document under its content hash. runtime-contracts vendors the output as
``golden/conformance/cr_bases.json`` and writes its coordinated lies on top; the honest floor is that every base passes
Context Runtime's own source verifier unchanged.

    python tests/conformance_cr_bases.py OUT.json [SEED ...]
"""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys
from typing import Any, Dict, Iterable

sys.path.insert(0, str(pathlib.Path(__file__).parent))

#: The seeds the pack's source cases are built on (in-force money and duration figures, a deletion, a conflict, chains up to four steps).
SEEDS = (0, 2, 13, 21, 25)
AS_OF = "2030-01-01"


def honest_base(seed: int, as_of: str = AS_OF) -> Dict[str, Any]:
    import test_contracts_resolver_invariants as M
    from runtime_contracts.graph import x_contracts as X
    from runtime_contracts.graph.validate_resolved import response

    from context_runtime.contracts.context import decisions_of, resolve_context
    _fam, _docs, reader, snap, base = M._family_scope(seed)
    refs = [X.slot_ref(snap.slots[s].family_ref, snap.slots[s].key) for s in snap.slots if s[0] == base]
    ctx = resolve_context(refs, reader, as_of, snap)
    return {"seed": seed, "as_of": as_of, "response": response(ctx, decisions_of(snap, ctx)),
            "documents": {sha: text for (_r, _p), (sha, text) in snap.documents.items()}}


PARTIES = "between Alder Cloud LLC and Pine Logistics Co."
_MSA = ("MASTER SERVICES AGREEMENT\n\nThis Master Services Agreement is made on January 15, 2022 " + PARTIES + "\n\n"
        "1.1 DAY RATE: The Day Rate is USD 2,500.\n\n")
_A1 = "AMENDMENT No. 1 TO MASTER SERVICES AGREEMENT\n\nMade on March 1, 2023 " + PARTIES + "\n\n"

#: Named document sets (registration -> path -> text) with what must never be presented as current (slot key -> raw):
#: the figure a reader would get by ignoring the scenario's point.
SCENARIOS: Dict[str, Dict[str, Any]] = {
    # a derived figure whose formula is in a separate sentence: the day rate changes, so the stated monthly fee is stale
    "derived_formula_separate_sentence": {
        "registrations": {"reg-1": {
            "msa.txt": _MSA + "1.2 MONTHLY FEE: The Monthly Fee is USD 20,000.\n\n1.3 FEE CALCULATION: The Monthly Fee is "
                              "calculated as 8 times the Day Rate.\n\n1.4 NOTICE PERIOD: Either party may terminate on 60 "
                              "days notice.\n",
            "a1.txt": _A1 + "1. The Day Rate is amended to USD 3,000.\n"}},
        "as_of": "2024-06-01", "never_present": {"monthly fee": "USD 20,000", "day rate": "USD 2,500"}},
    # an amendment filed in another folder, naming the parties with a variant form and a party block
    "other_folder_party_variance": {
        "registrations": {"reg-1": {"msa.txt": _MSA + "1.4 NOTICE PERIOD: Either party may terminate on 60 days notice.\n"},
                          "reg-2": {"a1.txt": "AMENDMENT No. 1\nTO MASTER SERVICES AGREEMENT\n\nDate: 1 March 2023\n\n"
                                              "BETWEEN:\n(1) Alder Cloud LLC; and\n(2) Pine Logistics Co.\n\n"
                                              "1. The Notice Period is amended to 90 days.\n"}},
        "as_of": "2024-06-01", "never_present": {"notice period": "60 days"}},
}


def scenario_base(name: str) -> Dict[str, Any]:
    from contracts_resolver_util import link
    from runtime_contracts.graph import x_contracts as X
    from runtime_contracts.graph.validate_resolved import response

    from context_runtime.contracts.context import decisions_of, resolve_context
    sc = SCENARIOS[name]
    reader, snap = link(sc["registrations"])
    refs = [X.slot_ref(sd.family_ref, sd.key) for _k, sd in sorted(snap.slots.items(), key=lambda kv: str(kv[0]))]
    ctx = resolve_context(refs, reader, sc["as_of"], snap)
    return {"scenario": name, "as_of": sc["as_of"], "never_present": sc["never_present"],
            "response": response(ctx, decisions_of(snap, ctx)),
            "documents": {sha: text for (_r, _p), (sha, text) in snap.documents.items()}}


def bases(seeds: Iterable[int] = SEEDS) -> Dict[str, Any]:
    from context_runtime.contracts import verify_response_against_sources
    out = {}
    for seed in seeds:
        b = honest_base(seed)
        if verify_response_against_sources(b["response"], b["documents"]) is not b["response"]:
            raise AssertionError(f"seed {seed}: Context Runtime's own answer fails its own source verifier")
        out[f"cr.seed{seed}"] = b
    for name in SCENARIOS:
        b = scenario_base(name)
        if verify_response_against_sources(b["response"], b["documents"]) is None:
            raise AssertionError(f"scenario {name}: Context Runtime refuses its own answer")
        out[f"cr.{name}"] = b
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, encoding="utf-8", check=True,
                              cwd=pathlib.Path(__file__).parent).stdout.strip()
    except Exception:  # noqa: BLE001 - provenance only
        head = ""
    return {"schema": "aos.conformance.cr-bases/v1", "producer": "context-runtime", "producer_head": head, "bases": out}


if __name__ == "__main__":
    seeds = tuple(int(s) for s in sys.argv[2:]) or SEEDS
    pathlib.Path(sys.argv[1]).write_text(json.dumps(bases(seeds), indent=1, sort_keys=True, ensure_ascii=True) + "\n",
                                         encoding="utf-8")
