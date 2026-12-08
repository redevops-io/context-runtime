"""Run a case corpus laid out as ``families/<F>/docs/*.txt`` and ``families/<F>/cases/legal/*.json`` through the resolver, one
registration per family folder, and record what is presented. The answer fields of a case (``expect``, ``gold``) are dropped
before anything reads it, so the run never sees them; scoring is a separate step.

  python eval/corpus_cases_eval.py ROOT OUT.json [--p5 off|recorded --recorded FILE]

Every fact is recorded with its status, value and analysis reasons. The analysis instant is never the wall clock (no clock
is injected: the resolver's fixed epoch)."""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))

from runtime_contracts.graph import ScopeKind, ScopeRef  # noqa: E402
from runtime_contracts.graph import x_contracts as X  # noqa: E402

from context_runtime.contracts import Document, build  # noqa: E402
from context_runtime.contracts.context import resolve_context  # noqa: E402
from context_runtime.contracts.scope import RegistrationFacts, link_scope  # noqa: E402

ANSWER_FIELDS = ("expect", "gold")


def load_case(path: pathlib.Path) -> dict:
    """A case without its answer fields: they are removed before the case is used."""
    c = json.loads(path.read_text(encoding="utf-8"))
    return {k: v for k, v in c.items() if k not in ANSWER_FIELDS}


def proposer_of(a):
    if a.p5 != "recorded":
        return None
    import contract_p5
    from context_runtime.contracts.relations import LocalModelProposer, ProposalCache, offline_transport
    doc = contract_p5.load_recorded(a.recorded)
    m = doc["meta"]
    return LocalModelProposer(offline_transport, m["model"], model_root=m["model_root"], model_revision=m["revision"],
                              artifact_digest=m["artifact_digest"], cache=ProposalCache(entries=doc["answers"]))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=pathlib.Path)
    ap.add_argument("out", type=pathlib.Path)
    ap.add_argument("--p5", choices=("off", "recorded"), default="off")
    ap.add_argument("--recorded", type=pathlib.Path)
    a = ap.parse_args(argv)
    proposer = proposer_of(a)
    rows, members = [], {}
    t0 = time.perf_counter()
    for fam_dir in sorted((a.root / "families").iterdir()):
        files = sorted((fam_dir / "docs").glob("*.txt"))
        docs = [Document(f.name, f.read_text(encoding="utf-8")) for f in files]
        g = build(fam_dir.name, docs)
        scope = ScopeRef("corpus", ScopeKind.SESSION_DOCUMENT, fam_dir.name)
        rs = X.ReaderScope((scope,))
        snap = link_scope(rs, [RegistrationFacts.from_graph(g, scope, "rcv1:" + "0" * 64)], proposer=proposer)
        members[fam_dir.name] = {p: [m.family, m.evidence, m.role] for p, m in sorted(g.linked.memberships.items())}
        for cf in sorted((fam_dir / "cases" / "legal").glob("*.json")):
            case = load_case(cf)
            ctx = resolve_context(case.get("question", ""), rs, case["as_of"], snap)
            facts = []
            for f in ctx.facts:
                an = getattr(f, "analysis", None)
                facts.append({"slot": f.slot.key, "status": f.status.value,
                              "value": f.value.to_dict() if f.value is not None else None,
                              "raw": f.value.raw if f.value is not None else None,
                              "reasons": sorted(r.value for r in an.all_reasons) if an is not None else [],
                              "gaps": list(f.gaps)[:6]})
            rows.append({"id": case["id"], "family": fam_dir.name, "as_of": case["as_of"], "facts": facts})
    a.out.write_text(json.dumps({"p5": a.p5, "cases": rows, "members": members,
                                 "seconds": round(time.perf_counter() - t0, 2)}, indent=1, default=str), encoding="utf-8")
    print(json.dumps({"cases": len(rows), "with_in_force": sum(any(f["status"] in ("in_force", "deleted") for f in r["facts"])
                                                               for r in rows)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
