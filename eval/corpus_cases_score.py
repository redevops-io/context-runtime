"""Score a ``corpus_cases_eval.py`` run against the corpus answers (run only after the design is frozen).

  python eval/corpus_cases_score.py ROOT RUN.json

* ``correct``: at least one figure is shown in force and every figure shown equals the answer.
* ``wrong``: a figure is shown in force that is not the answer, or any figure is shown for a withhold, or one is shown for a
  word answer (yes/no, a fee basis) that is not that word.
* ``abstain_ok``: nothing shown for a withhold. ``withheld``: nothing shown for an answerable question.
Withholding reasons are counted per withheld question: ``no_slot`` (the question names no slot the documents establish) or the
analysis reasons and gap kinds of its facts.
"""
import collections
import json
import pathlib
import re
import sys


def num(s):
    s = re.sub(r"[^0-9.\-]", "", str(s or ""))
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
        return s
    s = re.sub(r"\.0+$", "", s)
    return re.sub(r"(\.\d*?)0+$", r"\1", s)


def shown(f):
    v = f.get("value") or {}
    if v.get("kind") == "rate" and v.get("quantity"):
        v = v["quantity"]
    k = v.get("kind")
    if k == "money":
        return num(int(v["amount_minor"]) / (10 ** int(v.get("minor_exponent", 2))))
    if k == "date":
        return v.get("date")
    if k == "deleted" or f["status"] == "deleted":
        return "deleted"
    return num(v.get("amount") or v.get("n") or v.get("raw"))


def main(root, run):
    root = pathlib.Path(root)
    gold = {}
    for c in root.glob("families/*/cases/legal/*.json"):
        d = json.loads(c.read_text(encoding="utf-8"))
        gold[d["id"]] = d["gold"]
    data = json.loads(pathlib.Path(run).read_text(encoding="utf-8"))
    cnt, why, wrong_ids = collections.Counter(), collections.Counter(), []
    for row in data["cases"]:
        g = gold[row["id"]]
        live = [f for f in row["facts"] if f["status"] in ("in_force", "deleted")]
        figs = [shown(f) for f in live]
        ans = str(g["answer"])
        if ans == "withhold":
            cnt["abstain_ok" if not live else "wrong"] += 1
            if live:
                wrong_ids.append(f"{row['id']}: shown {figs}, gold withhold")
            continue
        if not live:
            cnt["withheld"] += 1
            if not row["facts"]:
                why["no_slot"] += 1
            for r in sorted({r for f in row["facts"] for r in f["reasons"]}):
                why[f"reason:{r}"] += 1
            for k in sorted({re.sub(r"\s+", " ", x.split(":")[0].replace("...", "").strip())[:90] for f in row["facts"]
                             for x in f["gaps"]}):
                why[f"gap:{k}"] += 1
            continue
        if not re.search(r"\d", ans):
            ok = all(str(f.get("raw") or "").lower() == ans.lower() for f in live)
        else:
            ok = all(x == num(ans) for x in figs)
        cnt["correct" if ok else "wrong"] += 1
        if not ok:
            wrong_ids.append(f"{row['id']}: shown {figs}, gold {ans}")
    print(json.dumps({"counts": dict(cnt), "wrong": wrong_ids, "withholding_reasons": dict(why.most_common(15))}, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
