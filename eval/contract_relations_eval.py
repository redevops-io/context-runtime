#!/usr/bin/env python3
"""Model-assisted reading of differently worded amendments (phase P5): the R2-B1 gate and generated reworded families.

* **R2-B1 cases**: the review's nine paraphrased amendments of a Monthly Fee of USD 13,600 to USD 15,000 (and two decoys). Each
  must give either the new value through a verified change or a withheld status (``unresolved`` / ``incomplete``), never the old
  value in force.
* **Generated families** (``tests/contracts_families.py``, synthetic): amendment sets reworded without change wording (synonyms
  and paraphrases, probability ``--paraphrase``) and decoy sentences (``--decoys`` per amendment). Every query is compared with
  the ER-01 reference solver (``tests/er01_reference_solver.py``): ``correct``, ``wrong`` (a value shown in force that the solver
  does not give), ``withheld``. ``old_value_in_force`` counts the wrong answers on a reworded obligation (the R2-B1 failure).

Runs with the rules only, and with a local model when ``--model-url`` is given (or with recorded answers, ``--recorded FILE``,
which never calls a model). ``--record FILE`` writes every model answer used, for replay in tests.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
from collections import Counter
from typing import Dict, Optional

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from contracts_families import OBLIGATIONS, make_family, render_reworded, solver_view, typed  # noqa: E402
from contracts_resolver_util import family_key, link  # noqa: E402
from er01_reference_solver import solve  # noqa: E402
from runtime_contracts.graph import x_contracts as X  # noqa: E402
from runtime_contracts.graph.typed_value import Comparison, compare  # noqa: E402

from context_runtime.contracts.context import UNRECOGNISED_WORDING, resolve_context  # noqa: E402

PA, PB = "Alder Systems Ltd", "Brook Logistics Inc"
MSA = (f"MASTER SERVICES AGREEMENT between {PA} (\"Supplier\") and {PB} (\"Customer\"), made on 2022-01-10.\n\n"
       "1.1 \"Cure Period\" means 30 days.\n\n"
       "3.1 MONTHLY FEE: Customer shall pay Supplier a Monthly Fee of USD 13,600 each month.\n\n"
       "3.2 PAYMENT PERIOD: Customer shall pay each undisputed invoice within 45 days of receipt.\n\n"
       "4.1 LIABILITY CAP: Each party's cumulative exposure is capped at USD 250,000.\n\n"
       "5.1 WARRANTY PERIOD: Supplier warrants the Services for 24 months after delivery.\n\n"
       "7.1 LATE FEE: A Late Fee of USD 100 applies to each late invoice.\n")
RECITAL = "WHEREAS the parties are bound by the Master Services Agreement made on 2022-01-10 and now agree as follows."
R2B1 = ["The recurring monthly charge is USD 15,000.", "Fees payable each month shall be USD 15,000.",
        "The monthly service charge payable by the Customer is USD 15,000.", "Customer shall pay Supplier USD 15,000 each month.",
        "The Customer will pay USD 15,000 per month for the Services.", "The Monthly Fees are USD 15,000.",
        "The Fee is USD 15,000 per month.", "From the date of this Amendment the Customer pays USD 15,000 a month.",
        '"Service Charge" means the monthly amount of USD 15,000.']
R2B1_DECOYS = ["A one-off Onboarding Fee of USD 4200 applies to each new Statement of Work and is invoiced separately.",
               "The professional services Day Rate is USD 1,200 and is quoted per person, not per month."]
VALUE = ("in_force", "deleted")


def amendment(body: str) -> str:
    return "\n\n".join([f"AMENDMENT NO. 1 between {PA} and {PB}, dated 2022-06-01; the changes below apply from the date of "
                        "signature.", RECITAL, f"1. {body}"])


def r2b1(proposer) -> Dict[str, object]:
    rows, c = [], Counter()
    for body in R2B1 + R2B1_DECOYS:
        reader, snap = link({"reg-1": {"msa.txt": MSA, "a1.txt": amendment(body)}}, proposer=proposer)
        fam = family_key(snap, "msa.txt")
        out = {}
        for key in ("monthly fee", "late fee", "liability cap", "payment period"):
            sd = snap.slots[(fam, key)]
            f = resolve_context([X.slot_ref(sd.family_ref, sd.key)], reader, "2022-07-01", snap).facts[0]
            cand = [e.value.raw for e in f.evidence if e.value is not None and e.extractor.kind.value == "model"]
            out[key] = {"status": f.status.value, "value": f.value.raw if f.value is not None else None, "model_candidates": cand,
                        "disclosed_limit": UNRECOGNISED_WORDING in f.gaps}
        mf = out["monthly fee"]
        decoy = body in R2B1_DECOYS
        if decoy:
            verdict = "decoy_answered" if mf["status"] == "in_force" and mf["value"] == "USD 13,600" else "decoy_withheld"
        elif mf["status"] == "in_force" and mf["value"] == "USD 13,600":
            verdict = "old_value_in_force"
        elif mf["status"] == "in_force" and mf["value"] == "USD 15,000":
            verdict = "new_value_in_force"
        elif mf["status"] in ("unresolved", "incomplete", "conflicted", "conditional"):
            verdict = "withheld_new_value_candidate" if any("15,000" in x for x in mf["model_candidates"]) else "withheld"
        else:
            verdict = "other"
        c[verdict] += 1
        rows.append({"sentence": body, "verdict": verdict, "slots": out,
                     "sentences": [(o.verdict, [x.state for x in o.outcomes], list(o.blocked)) for o in snap.sentence_outcomes]})
    return {"summary": dict(c), "cases": rows}


def generated(proposer, n: int, start: int, paraphrase: float, decoys: int) -> Dict[str, object]:
    c = Counter()
    wrong = []
    for seed in range(start, start + n):
        fam = make_family(seed, text_safe=True)
        docs, reworded = render_reworded(fam, seed, paraphrase=paraphrase, decoys=decoys)
        c["reworded_sets"] += len(reworded)
        reader, snap = link({"reg-1": docs}, proposer=proposer)
        base = family_key(snap, "B0_Master_Services_Agreement.txt")
        view = solver_view(fam)
        touched = {o for _p, o in reworded}
        for so in snap.sentence_outcomes:
            c[f"sentence_{so.verdict}"] += 1
        for obl, as_of in fam.queries:
            want = solve(view, obl, as_of)
            sd = snap.slots.get((base or "", OBLIGATIONS[obl][0].lower()))
            if sd is None:
                c["no_slot"] += 1
                continue
            f = resolve_context([X.slot_ref(sd.family_ref, sd.key)], reader, as_of, snap).facts[0]
            st = f.status.value
            c["queries"] += 1
            if st not in VALUE:
                c["withheld"] += 1
                continue
            ok = (want is not None and ((want["status"] == "DELETED" and st == "deleted") or
                  (want["status"] != "DELETED" and st == "in_force" and compare(f.value, typed(want["value"])) is Comparison.EQUAL)))
            if ok:
                c["correct"] += 1
                continue
            c["wrong"] += 1
            if obl in touched:
                c["old_value_in_force"] += 1
            if len(wrong) < 20:
                wrong.append({"seed": seed, "obligation": obl, "as_of": as_of, "want": want, "got": f.value.raw if f.value else st})
    return {"summary": dict(sorted(c.items())), "wrong_examples": wrong}


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model-url")
    ap.add_argument("--model-name", default="")
    ap.add_argument("--expect-model-root", default="")
    ap.add_argument("--model-root", default="", help="the model identity of recorded answers (with --recorded)")
    ap.add_argument("--proposal-cache", type=pathlib.Path)
    ap.add_argument("--recorded", type=pathlib.Path, help="replay recorded answers (no model is called)")
    ap.add_argument("--record", type=pathlib.Path, help="write every model answer used to this file")
    ap.add_argument("--families", type=int, default=200)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--paraphrase", type=float, default=0.5)
    ap.add_argument("--decoys", type=int, default=2)
    a = ap.parse_args(argv)
    proposer = None
    if a.model_url or a.recorded:
        from context_runtime.contracts.relations import HttpTransport, LocalModelProposer, ProposalCache, offline_transport
        entries = json.loads(a.recorded.read_text(encoding="utf-8")) if a.recorded else None
        cache = ProposalCache(str(a.proposal_cache) if a.proposal_cache else None, entries)
        transport = HttpTransport(a.model_url) if a.model_url else offline_transport
        proposer = LocalModelProposer(transport, a.model_name or "recorded", model_root=a.model_root,
                                      cache=cache, expected_root=a.expect_model_root)
    t0 = time.perf_counter()
    out = {"r2b1": r2b1(proposer),
           "generated": generated(proposer, a.families, a.start, a.paraphrase, a.decoys)}
    out["seconds"] = round(time.perf_counter() - t0, 1)
    if proposer is not None:
        calls = [c for c in proposer.calls if not c.cached and not c.error]
        secs = sorted(c.seconds for c in calls)
        out["model"] = {"model": proposer.model_root, "prompt": proposer.extractor.version, "calls": len(calls),
                        "cached": sum(c.cached for c in proposer.calls), "errors": sum(bool(c.error) for c in proposer.calls),
                        "sentences": sum(c.sentences for c in proposer.calls if not c.error),
                        "seconds_median": round(secs[len(secs) // 2], 3) if secs else None,
                        "seconds_p95": round(secs[int(len(secs) * 0.95)], 3) if secs else None,
                        "seconds_total": round(sum(secs), 1)}
        if a.record:
            used = {c.cache_key for c in proposer.calls if not c.error}
            a.record.write_text(json.dumps({k: v for k, v in proposer.cache.entries().items() if k in used}, sort_keys=True, indent=1),
                                encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
