"""What a consolidated per-document review of the doc-level maps would start from, measured against the corpus gold (after the
freeze). Per question:
* ``controlling_located``: some map entry covers the gold controlling span, and its value is the gold figure (or the
  controlling sentence's figure, for a computed answer or a withhold);
* ``chain_located``: every gold chain step's span is covered by a map entry;
* ``decoys_read_as_change``: gold decoy spans that the map reads as ``set``, ``states``, ``relative`` or ``delete`` of a quantity.
  The reviewer must reject these.
Effort: map rows per document (all rows), and value rows per document.

  python eval/doclevel_indep_review.py ROOT MAPALL_DUMP.json
"""
import collections
import json
import pathlib
import re
import statistics
import sys


def num(s):
    s = re.sub(r"[^0-9.]", "", str(s or ""))
    return re.sub(r"\.0+$", "", s)


def covers(text, span, entries):
    span = span.strip()
    i = text.find(span)
    if i < 0:
        return []
    j = i + len(span)
    return [e for e in entries if e["start"] < j and i < e["end"]]


def main(root, dump):
    root = pathlib.Path(root)
    maps = json.load(open(dump))
    c = collections.Counter()
    rows, vrows, toks, secs = [], [], [], []
    for p, m in maps.items():
        if m:
            rows.append(m["review_items"])
            vrows.append(len(m["entries"]))
            toks.append(m["tokens"])
            secs.append(m["seconds"])
    for cf in sorted(root.glob("families/*/cases/legal/*.json")):
        case = json.loads(cf.read_text())
        g, fam = case["gold"], case["family"]
        kind = case["expect"]["kind"]
        c[f"questions_{kind}"] += 1

        def ents(doc):
            m = maps.get(f"{fam}/{doc}")
            return (m or {}).get("entries", [])

        def text(doc):
            return (root / "families" / fam / "docs" / doc).read_text(encoding="utf-8")
        cd = g.get("controlling_document")
        if cd and g.get("controlling_span"):
            es = covers(text(cd), g["controlling_span"], ents(cd))
            if es:
                c[f"controlling_covered_{kind}"] += 1
                if kind == "answer" and any(num(e["value"]) == num(g["answer"]) for e in es):
                    c["controlling_value_exact_answer"] += 1
                if kind == "abstain" and any(e["operation"] == "condition" or "unclear" in e["about"].lower() for e in es):
                    c["withhold_centre_flagged_condition_or_unclear"] += 1
        steps = g.get("chain") or []
        if steps and all(covers(text(s["document"]), s["span"], ents(s["document"])) for s in steps if s.get("span")):
            c[f"chain_covered_{kind}"] += 1
        for dcy in g.get("decoys") or []:
            if not dcy.get("span"):
                continue
            c["decoys"] += 1
            es = covers(text(dcy["document"]), dcy["span"], ents(dcy["document"]))
            if any(e["operation"] in ("set", "states", "relative", "delete") and e["about"].lower() not in ("none", "unclear")
                   for e in es):
                c["decoys_read_as_value"] += 1
    out = dict(sorted(c.items()))
    out.update({"documents_mapped": len(rows), "documents": len(maps),
                "rows_per_document_mean": round(statistics.mean(rows), 1), "rows_per_document_max": max(rows),
                "value_rows_per_document_mean": round(statistics.mean(vrows), 1),
                "prompt_tokens_mean": round(statistics.mean(t[0] for t in toks)), "completion_tokens_mean":
                round(statistics.mean(t[1] for t in toks)), "seconds_per_document_median": round(statistics.median(secs), 1),
                "seconds_per_document_p95": round(sorted(secs)[int(len(secs) * .95)], 1)})
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:3])
