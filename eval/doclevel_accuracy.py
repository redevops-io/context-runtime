"""Map accuracy against an ER-01 key (measurement only; the key is never read by the extraction).

  python eval/doclevel_accuracy.py FAMILIES.json MAPS_DUMP.json

For each value sentence of each amending document that the map read:
* ``gold_change``: the key has an operation of an obligation at that sentence;
* ``mapped_right``: the map names that obligation, with a changing operation;
* ``missed``: the map reads it as another term or none (a misleading "none" a gate must never clear);
* ``spurious``: the map names an obligation where the key has none.

Review effort per document: blocking rows (gold or map value sentences in amending documents) and all map rows.
"""
import hashlib
import json
import re
import statistics
import sys


def words(s):
    return tuple(w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in ("the", "a", "an"))


def main(fams_path, dump_path):
    fams = json.load(open(fams_path))["families"]
    dump = json.load(open(dump_path))
    c = dict(entries=0, gold_change=0, mapped_right=0, mapped_wrong_slot=0, missed=0, spurious=0, docs=0)
    rows_per_doc, blocking_per_doc = [], []
    for f in fams:
        names = {o["obligation_id"]: words(o["name"]) for o in f["obligations"]}
        for d in f["documents"]:
            sha = hashlib.sha256(d["text"].encode()).hexdigest()
            m = dump.get(sha)
            if m is None:
                continue
            c["docs"] += 1
            rows_per_doc.append(m["review_items"])
            if d["kind"] == "base":
                continue
            blocking = 0
            for e in m["entries"]:
                c["entries"] += 1
                gold = [op for op in d.get("ops", []) if op.get("span") and op.get("obligation_id") in names and op.get("op") in ("set", "relative", "delete", "setref", "patch") and op["span"][0] < e["end"] and e["start"] < op["span"][1]]
                a = words(e["about"])
                named = [k for k, n in names.items() if n and n == a]
                blocking += 1
                if gold:
                    c["gold_change"] += 1
                    if any(op["obligation_id"] in named for op in gold) and e["operation"] in ("set", "relative", "delete"):
                        c["mapped_right"] += 1
                    elif named:
                        c["mapped_wrong_slot"] += 1
                    else:
                        c["missed"] += 1
                elif named and e["operation"] in ("set", "relative", "delete"):
                    c["spurious"] += 1
            blocking_per_doc.append(blocking)
    out = {**c, "rows_per_document_mean": round(statistics.mean(rows_per_doc), 1) if rows_per_doc else 0,
           "amending_documents": len(blocking_per_doc),
           "value_rows_per_amending_document_mean": round(statistics.mean(blocking_per_doc), 1) if blocking_per_doc else 0,
           "value_rows_per_amending_document_max": max(blocking_per_doc or [0])}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:3])
