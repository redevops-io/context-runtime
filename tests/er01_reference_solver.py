"""Test-only port of the ER-01 reference solver (amendment-effective-state workload of redevops-benchmarks, ``solver.py``).

It is the differential oracle of the contract resolver (``context_runtime.contracts.resolve``): given a family as structured
instruments (each with its machine-readable operations) it answers "what is the state of obligation O as of date D" by scanning
the effective operations **backwards** from D, which is a different algorithm from the resolver's forward fold. It shares no code
with the resolver or the extractor. The workload's forward simulation (``gold.py``) stays in redevops-benchmarks as the
independent oracle; ``eval/contract_extraction_eval.py --oracle`` runs it against the development families.

Resolution rules (the workload's R1-R10):

* R1 an operation applies when its instrument is effective on or before the as-of date; a conditional effective date waits for a
  notice; a notice that is missing makes the instrument possibly effective from its earliest date (``min_eff``);
* R2 operations apply in (effective date, rank, operation index) order; the last absolute one (set or delete) decides;
* R3 rank is execution order; if an order-of-precedence letter in force says ``earlier_wins`` the rank of same-date instruments
  is reversed;
* R4 relative operations change the value in force; with none in force the answer is indeterminate;
* R5 a restatement's operations are absolute sets;
* R6 a deletion gives DELETED; a later set reinstates;
* R7 a patch replaces (or voids) the value of an earlier instrument's own set from the patch's effective date;
* R8 an instrument with ``expires`` stops applying on that date;
* R9 a ``setref`` takes the referenced obligation's value as of the as-of date (times ``mult``);
* R10 two same-date absolute operations marked ``unresolved_with`` each other are indeterminate.

Only the parts the generated families use are ported (no hidden-subject observer semantics, no exhibits). Values are strings
("USD 13600", "30 days", "24 months"); the arithmetic is the workload's.

Extensions for the owner decisions and shapes ER-01 does not generate (each marked ``EXT`` below):

* S1, later-signed wins: of two operations of instruments that take effect on different days, the later-signed one applies
  later (ER-01 orders by effective date); same-day operations keep R3/R10 (a precedence letter orders them, else
  ``unresolved_with`` is indeterminate);
* ``revoke``: an instrument revoked by a revocation that holds has no operations; a revocation of a revocation reinstates;
* ``end``: a restatement that restates and supersedes ends an obligation it does not state again (the answer is ABSTAIN: not
  stated).
"""
from __future__ import annotations

from functools import cmp_to_key
from typing import Dict, List, Optional

STATE_OPS = ("set", "delete", "relative", "setref")
EVENT_KINDS = ("notice", "precedence_letter")


def parse_num(v: str) -> float:
    return float(v.replace("USD", "").replace("%", "").split()[0])


def apply_pct(value: str, pct: int, direction: str) -> str:
    n = parse_num(value)
    new = n * (100 + pct) / 100 if direction == "up" else n * (100 - pct) / 100
    assert abs(new - round(new)) < 1e-9, (value, pct, direction)
    return f"USD {int(round(new))}"


def mult_value(value: str, k: int) -> str:
    unit = value.split()[1] if len(value.split()) > 1 and not value.startswith("USD") else ""
    if value.startswith("USD"):
        return f"USD {int(round(parse_num(value) * k))}"
    return f"{int(round(parse_num(value) * k))} {unit}"


def _ranks(register: List[dict], present=None, flip: bool = False) -> Dict[str, float]:
    chain = [r for r in register if r["kind"] in ("base", "amendment", "restatement")]
    chain.sort(key=lambda r: (r["executed"], r["doc_id"]))
    rank = {r["doc_id"]: float(i) for i, r in enumerate(chain)}
    if flip:
        return {k: -v for k, v in rank.items()}
    for r in chain:
        if r.get("yields_to") and (present is None or r["doc_id"] in present):
            rank[r["doc_id"]] = min(rank[y] for y in r["yields_to"]) - 0.5
    return rank


def _revoked(docs: Dict[str, dict], asof: str) -> set:
    """EXT: instruments revoked by a revocation that holds (a revocation is void when its own instrument is revoked)."""
    revs = [(d["doc_id"], o["target_doc"]) for d in docs.values() if (d.get("effective") or "") <= asof
            and not any(n not in docs for n in d.get("eff_needs", [])) for o in d["ops"] if o["op"] == "revoke"]
    memo: Dict[str, bool] = {}

    def holds(rev_doc: str, depth: int = 0) -> bool:
        if rev_doc in memo:
            return memo[rev_doc]
        out = depth < 16 and not any(t == rev_doc and holds(src, depth + 1) for src, t in revs)
        memo[rev_doc] = out
        return out
    return {t for src, t in revs if holds(src)}


def _events(view: dict, docs: Dict[str, dict], asof: str):
    rules = [((d.get("effective") or ""), d.get("exec_rank", 0), o["rule"]) for d in docs.values() for o in d["ops"]
             if o["op"] == "precedence_rule" and (d.get("effective") or "") <= asof]
    flip = bool(rules) and max(rules)[2] == "earlier_wins"
    rank = _ranks(view["register"], set(docs), False)
    revoked = _revoked(docs, asof)
    evs = []
    for r in view["register"]:
        k = r["kind"]
        if k not in ("base", "amendment", "restatement", "notice", "precedence_letter"):
            continue
        d = docs.get(r["doc_id"])
        if d is None:
            eff = r.get("min_eff") or (r["effective"] or r["executed"])
            if eff <= asof:
                evs.append(((eff, -1e9 if k in EVENT_KINDS else rank[r["doc_id"]], -1), "missing", r))
            continue
        if k in EVENT_KINDS or r["doc_id"] in revoked:
            continue
        if any(n not in docs for n in d.get("eff_needs", [])):
            if d.get("min_eff", d["effective"]) <= asof:
                evs.append(((d.get("min_eff", d["effective"]), rank[r["doc_id"]], -1), "missing", r))
            continue
        eff = d.get("effective") or r["effective"]
        if d.get("eff_needs") and d["min_eff"] <= asof < eff:
            evs.append(((d["min_eff"], rank[r["doc_id"]], -1), "pending", None))
            continue
        if eff > asof:
            continue
        expired = d.get("expires") is not None and d["expires"] <= asof
        for op in d["ops"]:
            if expired:
                continue
            if op["op"] in STATE_OPS or op["op"] in ("patch", "end"):
                evs.append(((eff, rank[r["doc_id"]], op["i"]), "op", (r["doc_id"], op)))

    def cmp(x, y):                                   # EXT (S1): signing order across days; R3 within one day
        (ex, rx, ix), (ey, ry, iy) = x[0], y[0]
        if rx == ry:
            return (ix > iy) - (ix < iy)
        if ex == ey:
            a, b = (-rx, -ry) if flip else (rx, ry)
            return (a > b) - (a < b)
        return (rx > ry) - (rx < ry)
    evs.sort(key=cmp_to_key(cmp), reverse=True)
    return evs


def _scan(view: dict, obl: str, asof: str, depth: int = 0) -> Optional[dict]:
    docs = {d["doc_id"]: d for d in view["documents"]}
    evs = _events(view, docs, asof)
    patches = {}
    for _k, kind, payload in evs:
        if kind == "op" and payload[1]["op"] == "patch":
            patches.setdefault((payload[1]["target_doc"], payload[1]["target_op"]), payload)   # newest first: keep newest
    pending = []
    for idx, (_k, kind, payload) in enumerate(evs):
        if kind == "missing":
            if payload.get("subject") is None or obl in payload["subject"]:
                return None
            continue
        if kind == "pending":
            continue
        doc, op = payload
        if op["op"] == "patch":
            continue
        if op["obligation_id"] != obl:
            continue
        value = op.get("value")
        pt = patches.get((doc, op["i"]))
        if pt is not None and op["op"] == "set":
            pop = pt[1]
            seen = 0
            while (pt[0], pop["i"]) in patches and seen < 8:      # a patch that is itself patched
                pt = patches[(pt[0], pop["i"])]
                pop = pt[1]
                seen += 1
            if pop.get("value") is None:
                continue                                         # voided: the set never applied
            value = pop["value"]
        if op["op"] == "end":                            # EXT: ended by a restatement that does not state it again
            return None
        if op["op"] == "relative":
            pending.append((doc, op))
            continue
        if op["op"] == "setref":
            if pending or depth >= 4:
                return None
            sub = _scan(view, op["ref"], asof, depth + 1)
            if sub is None:
                return None
            if op.get("mult") and sub["value"]:
                sub["value"] = mult_value(sub["value"], op["mult"])
            sub["via"] = op["ref"]
            return sub
        if op["op"] == "delete":
            if pending:
                return None
            return {"status": "DELETED", "value": None, "controlling": doc}
        if op.get("unresolved_with"):
            for _k2, kind2, payload2 in evs[idx + 1:]:
                if kind2 == "op" and payload2[1].get("obligation_id") == obl and payload2[1]["op"] in STATE_OPS:
                    if payload2[0] in op["unresolved_with"] and docs[payload2[0]]["effective"] == docs[doc]["effective"]:
                        return None
                    break
        ctrl = doc
        for d2, rop in reversed(pending):                        # oldest first
            value = apply_pct(value, rop["pct"], rop["dir"])
            ctrl = d2
        return {"status": "IN_FORCE", "value": value, "controlling": ctrl}
    return None


def solve(view: dict, obligation_id: str, as_of: str) -> Optional[dict]:
    """``{"status": "IN_FORCE" | "DELETED", "value": str | None, "controlling": doc_id}``, or None (ABSTAIN)."""
    return _scan(view, obligation_id, as_of)
