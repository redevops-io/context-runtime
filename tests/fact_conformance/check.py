"""Staleness check of a (vendored) pack: run the installed runtime-contracts ``present()`` over every case and fail on any
disagreement with the case's ``expected`` outcome or its recorded reference ``verdict``.

``python check.py <dir with fixtures.json and generated.json>``; exit 1 with the disagreeing cases listed. A pack exported from
another contract head than the installed one shows up here at once (a stale pack cannot pass). Standard library plus
``runtime_contracts``; the patch rules are restated so the file runs on its own.
"""
from __future__ import annotations

import copy
import json
import pathlib
import sys
from typing import Any, Dict, List


def _apply(base: Any, ops: List[Dict[str, Any]]) -> Any:
    doc = copy.deepcopy(base)
    for op in ops:
        path = op["path"]
        if not path:
            doc = copy.deepcopy(op["value"])
            continue
        parent = doc
        for k in path[:-1]:
            parent = parent[k]
        last = path[-1]
        if op["op"] == "replace":
            parent[last] = copy.deepcopy(op["value"])
        elif op["op"] == "remove":
            del parent[last]
        elif isinstance(parent, list):
            parent.insert(len(parent) if last == -1 else last, copy.deepcopy(op["value"]))
        else:
            parent[last] = copy.deepcopy(op["value"])
    return doc


def _verdict(p: Any) -> Dict[str, Any]:
    if p.withheld_all is not None:
        return {"withheld_all": p.withheld_all, "facts": {}}
    return {"withheld_all": None, "facts": {r: {"presentable": bool(v.presentable), "reasons": list(v.reasons),
                                                 "resolution_version": getattr(v.decision, "resolution_version", None)}
                                             for r, v in sorted(p.facts.items())}}


#: The JSON tokens of a case's ``confirmation_verifier`` option (the consumer's check of a person's record).
VERIFIERS = {"trust": lambda c, b: True, "refuse": lambda c, b: False, "truthy": lambda c, b: 1,
             "raises": lambda c, b: (_ for _ in ()).throw(RuntimeError("approvals layer unavailable"))}


def _options(case: Dict[str, Any]) -> Dict[str, Any]:
    opts = dict(case.get("options", {}))
    token = opts.pop("confirmation_verifier", None)
    if token is not None:
        opts["confirmation_verifier"] = VERIFIERS[token]
    return opts


def check_case(case: Dict[str, Any], response: Any) -> List[str]:
    from runtime_contracts.graph.validate_resolved import present
    out: List[str] = []
    try:
        p = present(response, **_options(case))
    except Exception as exc:  # noqa: BLE001
        return [f"present() raised {type(exc).__name__}: {exc}"[:300]]
    exp = case["expected"]
    if p.withheld_all != exp["withheld_all"]:
        out.append(f"withheld_all {p.withheld_all!r} != expected {exp['withheld_all']!r}")
    if p.withheld_all is None and exp["withheld_all"] is None:
        for ref, fe in exp["facts"].items():
            v = p.facts.get(ref)
            got = bool(v and v.presentable)
            if got != fe["presentable_current"]:
                out.append(f"{ref}: presentable {got} != expected {fe['presentable_current']} ({v.reasons if v else 'absent'})")
            elif got and v.value.to_dict() != fe["value"]:
                out.append(f"{ref}: value {v.value.to_dict()!r} != expected {fe['value']!r}")
            elif not got and v is not None and not set(fe.get("reasons_include", [])) <= set(v.reasons):
                out.append(f"{ref}: reasons {list(v.reasons)} lack {fe['reasons_include']}")
        for ref in exp.get("absent", []):
            if ref in p.facts:
                out.append(f"{ref}: expected absent")
        shown = {r for r, v in p.facts.items() if v.presentable}
        extra = shown - {r for r, f in exp["facts"].items() if f["presentable_current"]}
        if extra:
            out.append(f"presented but not expected: {sorted(extra)}")
    if "verdict" in case and case["verdict"] != _verdict(p):
        out.append("the recorded reference verdict is not what present() gives now (re-export the pack)")
    return out


def check_pack(path: pathlib.Path) -> Dict[str, List[str]]:
    pack = json.loads(path.read_text(encoding="utf-8"))
    bad: Dict[str, List[str]] = {}
    for c in pack["cases"]:
        if c.get("requires") == "source":
            continue
        problems = check_case(c, _apply(pack["bases"][c["base"]], c["patch"]))
        if problems:
            bad[c["id"]] = problems
    return bad


def main(argv: List[str]) -> int:
    root = pathlib.Path(argv[1] if len(argv) > 1 else pathlib.Path(__file__).parent)
    total = 0
    failed: Dict[str, List[str]] = {}
    for name in ("fixtures.json", "generated.json"):
        p = root / name
        if p.exists():
            total += sum(1 for c in json.loads(p.read_text(encoding="utf-8"))["cases"] if c.get("requires") != "source")
            failed.update({f"{name}:{k}": v for k, v in check_pack(p).items()})
    for k, v in list(failed.items())[:50]:
        print(f"FAIL {k}: {'; '.join(v)}")
    print(f"{total - len(failed)}/{total} cases agree with present()")
    return 1 if failed or total == 0 else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
