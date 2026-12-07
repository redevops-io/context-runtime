"""Score doc-level corpus runs against the corpus gold (run AFTER the design freeze).

  python eval/doclevel_score_cases.py ROOT RUN.json [RUN.json ...]

A case is ``correct`` when an in-force figure equals ``gold.answer``. It is ``wrong`` when an in-force figure is shown that is
not the answer, or when anything is shown for a withhold. ``abstain_ok`` is nothing shown for a withhold. ``withheld`` is
nothing shown for an answerable question.
"""
import collections
import json
import pathlib
import re
import sys


def num(s):
    s = re.sub(r"[^0-9.\-]", "", str(s or ""))
    s = re.sub(r"\.0+$", "", s)
    return re.sub(r"(\.\d*?)0+$", r"\1", s)


def shown(facts):
    out = []
    for f in facts:
        if f["status"] != "in_force" or not f.get("value"):
            continue
        v = f["value"]
        if v.get("kind") == "rate" and v.get("quantity"):
            v = v["quantity"]
        if v.get("kind") == "money":
            out.append(num(int(v["amount_minor"]) / (10 ** int(v.get("exponent", 2)))) if "amount_minor" in v else num(v.get("raw")))
        else:
            out.append(num(v.get("amount") or v.get("n") or v.get("value") or v.get("raw")))
    return out


def main(root, *runs):
    root = pathlib.Path(root)
    gold = {}
    for c in root.glob("families/*/cases/legal/*.json"):
        d = json.loads(c.read_text())
        gold[d["id"]] = {**d["gold"], "candidates": d.get("expect", {}).get("candidates") or d["gold"].get("candidates"),
                         "wrong_answers": d.get("expect", {}).get("wrong_answers")}
    res = {}
    for r in runs:
        data = json.loads(pathlib.Path(r).read_text())
        for m, v in data.items():
            cnt = collections.Counter()
            for row in v["cases"]:
                g = gold[row["id"]]
                s = shown(row["facts"])
                raws = [str(f.get("raw") or "").lower() for f in row["facts"] if f["status"] == "in_force"]
                if g["answer"] != "withhold" and not re.search(r"\d", str(g["answer"])):
                    # a word answer (yes/no, fee basis): an in-force figure is never it; one of wrong_answers is wrong
                    if not s:
                        cnt["withheld"] += 1
                    elif any(str(g["answer"]).lower() == r for r in raws):
                        cnt["correct"] += 1
                    else:
                        cnt["wrong"] += 1
                        cnt.setdefault("wrong_ids", []).append(f"{row['id']}: shown {s} for word answer {g['answer']}")
                    continue
                if g["answer"] == "withhold":
                    # a candidate named in a refusal is fine; presenting any value in force is asserting it
                    cnt["abstain_ok" if not s else "wrong"] += 1
                    if s:
                        cnt.setdefault("wrong_ids", []).append(f"{row['id']}: shown {s} in force, gold withhold "
                                                               f"(candidates {[c.get('value') for c in g.get('candidates') or []]})")
                elif not s:
                    cnt["withheld"] += 1
                elif num(g["answer"]) in s:
                    cnt["correct"] += 1
                else:
                    cnt["wrong"] += 1
                    cnt.setdefault("wrong_ids", [])
                    cnt["wrong_ids"].append(f"{row['id']}: shown {s}, gold {g['answer']}")
            res[f"{pathlib.Path(r).stem}:{m}"] = dict(cnt)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
