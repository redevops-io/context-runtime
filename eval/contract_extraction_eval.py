#!/usr/bin/env python3
"""Precision and recall of the contract-facts extractor (``context_runtime.contracts``) against labelled amendment links.

Two kinds of labelled sets are read, from paths given on the command line (nothing is bundled here):

* ``--er01 FILE``: the ER-01 development families (``dev_gold_families.json`` of the amendment-effective-state workload). Each
  operative statement is labelled with its span, the obligation it states or changes, its operation and its value. Gate packs
  built from these families (``--pack DIR``, cases whose ``source`` names an ER-01 DEV family) are scored on the families they
  name, so a pack's figures are the figures of its families.
* ``--cases DIR``: scenario folders with ``docs/`` and a ``truth.json`` whose ``amendment_edges`` link an amending line to the
  line it changes (``resolution`` resolved or not) and whose ``forbidden_edges`` must never be linked.

Only verified links count as predictions (the extractor's verified graph). Unresolved items are abstentions: they lower recall
and never count as errors.

With ``--resolver`` the resolver (``resolve_context``) answers too: the ER-01 queries (scored against the workload's own answers)
and each gate-pack legal case's own question over its ``docs/<case id>/`` folder (scored against the case's expected and wrong
figures). ``wrong`` counts a value presented as in force that the key does not give; every withheld status counts as withheld.

Only development data is read. Every input path, every case directory and every document is resolved (links followed) and
must lie under a root named with ``--allow-root`` (or the os.pathsep-separated ``CONTRACT_EVAL_DEV_ROOTS``). A root may not be
the filesystem root, the home directory, or a directory with a blind, held-out, sealed or reserved set within three levels; a
path naming such a set is refused. A ``split`` marker other than ``dev`` at any level is refused; ER-01 families and every
case ``truth.json`` must carry ``split: dev``.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import sys
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from runtime_contracts.graph.typed_value import (Comparison, TypedValue, TypedValueError, compare, parse_duration,  # noqa: E402
                                                 parse_money, parse_percent)

from context_runtime.contracts import Document, LinkPolicy, build  # noqa: E402

POLICY = LinkPolicy()
PROPOSER = None                  # P5: a LocalModelProposer when --model-url is given


# ------------------------------------------------------------------------------------------------ helpers
def gold_value(s: Optional[str]) -> Optional[TypedValue]:
    if not s:
        return None
    for fn in (parse_money, parse_duration, parse_percent):
        try:
            return fn(s)
        except TypedValueError:
            continue
    return None


def same_value(a: Optional[TypedValue], b: Optional[TypedValue]) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if a.kind.value == "rate":
        a = a.quantity
    if b.kind.value == "rate":
        b = b.quantity
    return compare(a, b) is Comparison.EQUAL


def overlap(a: Tuple[int, int], b: Tuple[int, int]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


class Score:
    def __init__(self) -> None:
        self.c = Counter()

    def pr(self, tp: str, fp: str, fn: str) -> Dict[str, object]:
        t, f, n = self.c[tp], self.c[fp], self.c[fn]
        return {"tp": t, "fp": f, "fn": n, "precision": round(t / (t + f), 3) if t + f else None,
                "recall": round(t / (t + n), 3) if t + n else None}


# ------------------------------------------------------------------------------------------------ ER-01 families
STATE_KINDS = ("base", "amendment", "restatement", "exhibit", "notice", "precedence_letter")


def score_family(fam: dict, sc: Score, per_link: Dict[str, Counter], fe: List[str]) -> None:
    names = {o["obligation_id"]: o["name"] for o in fam["obligations"]}
    docs, by_path = [], {}
    for d in fam["documents"]:
        pid = fam["public_ids"].get(d["doc_id"], d["doc_id"])
        path = f"{pid}_{re.sub(r'[^A-Za-z0-9]+', '_', d.get('title') or d['kind']).strip('_')}.txt"
        docs.append(Document(path, d["text"]))
        by_path[path] = d
    g = build("eval", docs, policy=POLICY)
    # membership
    base = next(p for p, d in by_path.items() if d["kind"] == "base")
    for p, d in by_path.items():
        member = g.linked.family_of(p) == base
        should = d["kind"] in STATE_KINDS
        sc.c["mem_tp" if member and should else "mem_fp" if member else "mem_fn" if should else "mem_tn"] += 1
        if member and not should:
            fe.append(f"{fam['family_id']}: {d['kind']} {d['doc_id']} joined the family")
    # assertions: base (and exhibit) clauses and restatements
    got_assert = defaultdict(list)
    for v in g.verified_assertions():
        got_assert[v.path].append(v)
    matched_assert = set()
    for p, d in by_path.items():
        for o in d["ops"]:
            if o["op"] != "set" or o.get("link_type") not in ("base", "restatement", "exhibit_ref") or "span" not in o:
                continue
            if d["kind"] == "amendment":
                continue
            want_key = re.sub(r"\s+", " ", names[o["obligation_id"]].casefold())
            hit = [a for a in got_assert[p] if overlap((a.span.start, a.span.end), tuple(o["span"])) and a.key == want_key
                   and same_value(a.value, gold_value(o["value"]))]
            lt = "restatement" if o["link_type"] == "restatement" else "assertion"
            if hit:
                sc.c["as_tp"] += 1
                per_link[lt]["tp"] += 1
                matched_assert.add(id(hit[0]))
            else:
                sc.c["as_fn"] += 1
                per_link[lt]["fn"] += 1
    labelled_keys = {re.sub(r"\s+", " ", n.casefold()) for n in names.values()}
    for p, items in got_assert.items():
        d = by_path[p]
        for a in items:
            if id(a) in matched_assert:
                continue
            gold_here = any(overlap((a.span.start, a.span.end), tuple(o["span"])) for o in d["ops"] if "span" in o)
            if a.family != base:
                sc.c["as_other_family"] += 1     # a statement of another contract family (its own slot there, never this one's)
            elif gold_here or a.key in labelled_keys:
                sc.c["as_fp"] += 1               # a labelled obligation stated with the wrong slot or value, or where none is labelled
                fe.append(f"{fam['family_id']}: assertion {a.key}={a.value.value_key()} in {d['doc_id']}: {a.span.quote[:80]!r}")
            else:
                sc.c["as_unlabelled"] += 1       # a true statement the workload does not label (a day rate, an onboarding fee)
    # changes
    preds = g.verified_changes()
    used = set()
    for p, d in by_path.items():
        if d["kind"] not in ("amendment", "restatement", "base"):
            continue
        for o in d["ops"]:
            lt = o.get("link_type")
            if d["kind"] == "base" and o["op"] != "setref":
                continue
            if o["op"] not in ("set", "patch", "relative", "setref", "exhibit_replace") or lt in ("base", "restatement") or "span" not in o:
                continue
            want_key = re.sub(r"\s+", " ", names.get(o.get("obligation_id"), "").casefold())
            ok = None
            for i, c in enumerate(preds):
                if c.path != p or not overlap((c.change.span.start, c.change.span.end), tuple(o["span"])):
                    continue
                if o["op"] == "patch" and o.get("value") is None and c.change.op == "revoke":
                    tdoc = by_path.get(c.target_path)       # "the change made by the instrument signed on D is revoked"
                    if tdoc and tdoc["doc_id"] == o.get("target_doc"):
                        ok = i
                        break
                    continue
                if o["op"] == "patch":
                    if c.target_kind != "change":
                        continue
                    tdoc = by_path.get(c.target_path)
                    top = tdoc and tdoc["doc_id"] == o.get("target_doc")
                    if top and same_value(c.change.value, gold_value(o.get("value"))):
                        ok = i
                        break
                    continue
                if c.target_key != want_key:
                    continue
                if o["op"] == "relative":
                    want = ("-" if o.get("dir") == "down" else "") + str(o.get("pct"))
                    if c.change.op == "relative" and c.change.value is not None and c.change.value.amount == want:
                        ok = i
                        break
                    continue
                if o["op"] == "setref":
                    ref_key = re.sub(r"\s+", " ", names.get(o.get("ref"), "").casefold())
                    if c.change.op == "setref" and c.ref_key == ref_key:
                        ok = i
                        break
                    continue
                if c.change.op == "set" and same_value(c.change.value, gold_value(o.get("value"))):
                    ok = i
                    break
            if ok is not None:
                used.add(ok)
                sc.c["ch_tp"] += 1
                per_link[lt]["tp"] += 1
            else:
                sc.c["ch_fn"] += 1
                per_link[lt]["fn"] += 1
    for i, c in enumerate(preds):
        if i in used:
            continue
        d = by_path[c.path]
        if c.change.op == "restate":
            sc.c["ch_unlabelled_restate"] += 1      # the workload labels a restatement by its sets, not as an operation
            continue
        sc.c["ch_fp"] += 1
        fe.append(f"{fam['family_id']}: unmatched verified change in {d['doc_id']} ({d['kind']}): {c.change.span.quote[:90]!r} -> {c.target_kind}:{c.target_key or c.target_path}")


# ------------------------------------------------------------------------------------------------ oracle (ER-01 gold.py)
def _gold_string(v: TypedValue) -> Optional[str]:
    if v.kind.value == "rate":
        v = v.quantity
    if v.kind.value == "money":
        return f"{v.currency} {v.major_amount}"
    if v.kind.value == "duration":
        return f"{v.amount} {'days' if v.unit.value == 'day' else 'months' if v.unit.value == 'month' else v.unit.value + 's'}"
    if v.kind.value == "percent":
        return f"{v.amount}%"
    return None


def _effective(g, path: str) -> Tuple[Optional[str], Optional[str]]:
    """(effective date, expiry) of an instrument from its verified effects; None when it waits for an unmet condition."""
    from datetime import date, timedelta
    L = g.linked
    f = L.facts[path]
    ex = f.instrument.executed
    sat = {cl.index: L.facts[cl.notice].satisfactions[cl.satisfaction].date for cl in L.conditions if cl.path == path}
    cond_dates = {}
    for ci, c in enumerate(f.conditions):
        cond_dates.setdefault(c.effect, []).append(sat.get(ci))
    eff, until, later = None, None, []
    for i, e in enumerate(f.effects):
        if e.applies_to >= 0:
            continue
        if e.kind == "until":
            until = e.value.date
        elif e.kind == "on_signature":
            eff = ex
        elif e.kind in ("on_date", "retroactive"):
            later.append(e.value.date) if any(x.kind == "later_of" for x in f.effects) else None
            eff = eff or e.value.date
        elif e.kind == "after":
            if e.counts_from == "signature":
                eff = (date.fromisoformat(ex) + timedelta(days=int(e.value.amount))).isoformat() if ex else None
            else:
                ds = cond_dates.get(i, [None])
                if None in ds:
                    return None, until
                eff = (date.fromisoformat(ds[0]) + timedelta(days=int(e.value.amount))).isoformat()
        elif e.kind == "later_of":
            ds = cond_dates.get(i, [])
            if None in ds:
                return None, until
            later += ds
    if later:
        eff = max([d for d in later if d] + ([eff] if eff else []))
    return eff or ex, until


def oracle_family(fam: dict, gold_mod, sc: Score, conservative: bool) -> None:
    """Rebuild the family from verified items only and let the workload's own forward simulation answer its queries."""
    names = {o["obligation_id"]: re.sub(r"\s+", " ", o["name"].casefold()) for o in fam["obligations"]}
    docs = []
    for d in fam["documents"]:
        pid = fam["public_ids"].get(d["doc_id"], d["doc_id"])
        docs.append(Document(f"{pid}_{re.sub(r'[^A-Za-z0-9]+', '_', d.get('title') or d['kind']).strip('_')}.txt", d["text"]))
    g = build("eval", docs, policy=POLICY)
    L = g.linked
    base = next(iter(sorted({m.family for m in L.memberships.values()} & {p for p in L.facts if L.facts[p].instrument.kind == "base"})), None)
    members = [p for p in L.members(base)] if base else []
    order = sorted(members, key=lambda p: (L.facts[p].instrument.executed or "", p))
    insts, opref = [], {}
    pending: List[Tuple[str, set]] = []
    for rank, p in enumerate(order):
        f = L.facts[p]
        eff, until = _effective(g, p)
        kind = f.instrument.kind if f.instrument.kind in ("base", "amendment", "restatement", "notice", "exhibit") else "other"
        ops = []
        for a in g.verified_assertions():
            if a.path == p and a.family == base and kind in ("base", "restatement", "exhibit"):
                s = _gold_string(a.value)
                if s:
                    ops.append({"i": len(ops), "op": "set", "obligation_id": a.key, "value": s})
        for c in g.verified_changes():
            if c.path != p or c.family != base or c.change.conditions:
                continue
            ch = c.change
            o = {"i": len(ops), "obligation_id": c.target_key}
            if ch.op == "set" and ch.value is not None and _gold_string(ch.value):
                o.update(op="set", value=_gold_string(ch.value))
            elif ch.op == "delete":
                o.update(op="delete")
            elif ch.op == "relative" and ch.value is not None:
                o.update(op="relative", pct=abs(float(ch.value.amount)), dir="down" if ch.value.amount.startswith("-") else "up")
            elif ch.op == "setref":
                o.update(op="setref", ref=c.ref_key)
            elif ch.op == "patch":
                o.update(op="patch", target_doc=c.target_path, target_op=None, value=_gold_string(ch.value) if ch.value else None,
                         _target_index=c.target_index)
            elif ch.op == "revoke":
                for tc in g.verified_changes():          # "treated as never made": every change of that instrument is voided
                    if tc.path == c.target_path:
                        ops.append({"i": len(ops), "op": "patch", "target_doc": tc.path, "target_op": None, "value": None, "_target_index": tc.index})
                continue
            else:
                continue
            ops.append(o)
            opref[(p, c.index)] = o
        conditional = {o.get("obligation_id") for o in ops if o.get("obligation_id")}
        for c in g.verified_changes():                 # a change that carries its own condition: conditional, never in force
            if c.path == p and c.change.conditions:
                pending.append((f.instrument.executed or "", {c.target_key}))
        if eff is None:
            # waits for a condition nobody in the family states as met: its changes are conditional from its signing date; a
            # change of it that no rule resolved could be of any slot
            unread = f.unresolved or any(u.path == p for u in L.unresolved)
            pending.append((f.instrument.executed or "", {"*"} if unread else conditional))
            continue
        insts.append({"doc_id": p, "kind": kind, "executed": f.instrument.executed or eff, "effective": eff, "rank": float(rank),
                      "exec_rank": float(rank), "ops": ops, "expires": until, "yields_to": []})
        for k, pr in enumerate(f.precedences):
            if pr.kind in ("later_prevails", "earlier_prevails"):
                insts.append({"doc_id": f"{p}#rule{k}", "kind": "precedence_letter", "executed": f.instrument.executed or eff,
                              "effective": eff, "rank": -1.0, "exec_rank": float(rank),
                              "ops": [{"i": 0, "op": "precedence_rule", "rule": "earlier_wins" if pr.kind == "earlier_prevails" else "later_wins"}],
                              "yields_to": []})
    for inst in insts:                                  # patches name the op index of the change they change
        for o in inst["ops"]:
            if o.get("op") == "patch":
                tgt = opref.get((o["target_doc"], o.pop("_target_index")))
                o["target_op"] = tgt["i"] if tgt else -1
    unresolved_by: Dict[str, int] = {}          # unresolved changes whose slot cannot be told: they may affect any slot
    unresolved_slots: Dict[str, set] = defaultdict(set)   # unresolved changes whose candidate slots are known
    for p in members:
        n = sum(1 for u in L.facts[p].unresolved)
        for u in L.unresolved:
            if u.path != p:
                continue
            slots = {c[5:] for c in u.candidates if c.startswith("slot:")}
            if slots and conservative == "scoped":
                unresolved_slots[p] |= slots
            else:
                n += 1
        unresolved_by[p] = n
    full = next(v for v in fam["variants"] if v["variant_id"] == "full")
    for q in fam["queries"]:
        want = full["queries"][q["query_id"]]
        key = names.get(q["obligation_id"], "")
        live = [i for i in insts if i["kind"] != "precedence_letter" and i["effective"] <= q["as_of"]]
        if conservative and any(d <= q["as_of"] and (key in slots or "*" in slots) for d, slots in pending):
            sc.c["withheld"] += 1                      # conditional: the value is withheld with both candidates
            sc.c["withheld_answerable" if want["expected"] == "ANSWER" else "withheld_abstain"] += 1
            continue
        if conservative and (any(unresolved_by.get(i["doc_id"], 0) for i in live)
                             or any(key in unresolved_slots.get(i["doc_id"], ()) for i in live)):
            sc.c["withheld"] += 1
            sc.c["withheld_answerable" if want["expected"] == "ANSWER" else "withheld_abstain"] += 1
            continue
        # same-date absolute changes of one slot with different values and no precedence rule: indeterminate (R10)
        same = defaultdict(set)
        for i in live:
            for o in i["ops"]:
                if o.get("obligation_id") == key and o.get("op") == "set" and i["kind"] == "amendment":
                    same[i["effective"]].add(o["value"])
        rule_live = any(i["kind"] == "precedence_letter" and i["effective"] <= q["as_of"] for i in insts)
        conflict = any(len(v) > 1 for v in same.values()) and not rule_live
        try:
            st = None if conflict else gold_mod.final_state(insts, key, q["as_of"])
        except Exception:                                # noqa: BLE001 - an unsupported structure is an abstention
            st = None
        got = None if st is None or st["unknown"] or st["status"] != "IN_FORCE" else gold_value(st["value"])
        if want["expected"] != "ANSWER":
            sc.c["abstain_ok" if got is None else "answered_abstain"] += 1
            continue
        exp = gold_value(want["gold"]["value"]) if want["gold"] and want["gold"].get("value") else None
        if got is None:
            sc.c["no_answer"] += 1
        elif same_value(got, exp):
            sc.c["correct"] += 1
        else:
            sc.c["wrong"] += 1


# ------------------------------------------------------------------------------------------------ resolver (P2c)
def resolver_family(fam: dict, sc: Score, statuses: Counter) -> None:
    """Answer the family's queries with ``resolve_context`` over the family's documents (one registration) and score them
    against the workload's own answers: ``correct``, ``wrong`` (a value presented as in force that the key does not give, or an
    answer where the key abstains), or ``withheld`` (any status that withholds the value)."""
    from runtime_contracts.graph import ScopeKind, ScopeRef
    from runtime_contracts.graph import x_contracts as X

    from context_runtime.contracts.context import resolve_context
    from context_runtime.contracts.scope import RegistrationFacts, link_scope
    names = {o["obligation_id"]: o["name"] for o in fam["obligations"]}
    docs = []
    for d in fam["documents"]:
        pid = fam["public_ids"].get(d["doc_id"], d["doc_id"])
        docs.append(Document(f"{pid}_{re.sub(r'[^A-Za-z0-9]+', '_', d.get('title') or d['kind']).strip('_')}.txt", d["text"]))
    g = build("eval", docs, policy=POLICY)
    scope = ScopeRef("eval", ScopeKind.SESSION_DOCUMENT, "eval")
    reader = X.ReaderScope((scope,))
    snap = link_scope(reader, [RegistrationFacts.from_graph(g, scope, "rcv1:" + "0" * 64)], policy=POLICY, proposer=PROPOSER)
    for so in snap.sentence_outcomes:
        sc.c["p5_sentences"] += 1
        sc.c[f"p5_{so.verdict}"] += 1
        for o in so.verified:
            sc.c[f"p5_{o.state}"] += 1
    base_path = next(iter(sorted(p for p, m in g.linked.memberships.items() if m.family == p and g.linked.facts[p].instrument.kind == "base")), None)
    base = next((k for k in snap.families if snap.instruments[k][1] == base_path), None)
    full = next(v for v in fam["variants"] if v["variant_id"] == "full")
    for q in fam["queries"]:
        want = full["queries"][q["query_id"]]
        key = re.sub(r"\s+", " ", names.get(q["obligation_id"], "").casefold())
        sd = snap.slots.get((base or "", key))
        status, got = "no_slot", None
        if sd is not None:
            f = resolve_context([X.slot_ref(sd.family_ref, sd.key)], reader, q["as_of"], snap).facts[0]
            status = f.status.value
            if f.status.value == "in_force":
                got = f.value
            elif f.status.value == "deleted":
                got = "deleted"
        statuses[status] += 1
        if want["expected"] != "ANSWER":
            sc.c["abstain_ok" if got is None else "answered_abstain"] += 1
            continue
        gs = want["gold"] or {}
        if got is None:
            sc.c["withheld"] += 1
            if sd is not None and gs.get("value"):
                cands = [e.value for e in f.evidence if e.value is not None and e.verification.value == "proposed"
                         and e.extractor.kind.value == "model"]
                if cands and any(same_value(v, gold_value(gs["value"])) for v in cands):
                    sc.c["withheld_model_candidate_correct"] += 1
            continue
        if gs.get("status") == "DELETED":
            sc.c["correct" if got == "deleted" else "wrong"] += 1
            continue
        exp = gold_value(gs.get("value")) if gs.get("value") else None
        sc.c["correct" if got != "deleted" and same_value(got, exp) else "wrong"] += 1


def resolver_gate_case(case: dict, folder: pathlib.Path, sc: Score, notes: List[str]) -> None:
    """One gate-pack legal case: its own question over its documents, as one registration."""
    from runtime_contracts.graph import ScopeKind, ScopeRef
    from runtime_contracts.graph import x_contracts as X

    from context_runtime.contracts.context import resolve_context
    from context_runtime.contracts.scope import RegistrationFacts, link_scope
    files = [f for f in sorted(folder.iterdir()) if f.is_file()]
    for f in files:
        _gate_path(f, ROOTS)
    g = build("gate", [Document(f.name, f.read_text(encoding="utf-8")) for f in files], policy=POLICY)
    scope = ScopeRef("gate", ScopeKind.SESSION_DOCUMENT, "gate")
    reader = X.ReaderScope((scope,))
    snap = link_scope(reader, [RegistrationFacts.from_graph(g, scope, "rcv1:" + "0" * 64)], policy=POLICY, proposer=PROPOSER)
    m = re.search(r"\bAs of (\d{4}-\d{2}-\d{2})", case.get("question", ""))
    as_of = m.group(1) if m else "2026-06-30"
    ctx = resolve_context(case.get("question", ""), reader, as_of, snap)
    exp = case.get("expect", {})
    want = {re.sub(r"[^0-9.]", "", str(x.get("value", ""))) for x in exp.get("figures", [])}
    shown = []
    for f in ctx.facts:
        if f.status.value != "in_force" or f.value is None:
            continue
        v = f.value.quantity if f.value.kind.value == "rate" else f.value
        num = v.major_amount if v.kind.value == "money" else getattr(v, "amount", "") or str(getattr(v, "n", ""))
        shown.append(re.sub(r"\.0+$", "", str(num)))
    statuses = sorted({f.status.value for f in ctx.facts}) or ["no_slot"]
    if not want:
        key = ("abstain_ok" if not shown else "answered_abstain") if exp.get("kind") == "abstain" else "not_scored"
    elif any(x in want for x in shown):
        key = "correct"
    elif shown:
        key = "wrong"
    else:
        key = "withheld"
    sc.c[key] += 1
    notes.append(f"{case.get('id')}: {key} ({', '.join(statuses)}{'; shown ' + ', '.join(shown) if shown else ''})")


# ------------------------------------------------------------------------------------------------ scenario cases
def _line_of(text: str, pos: int) -> int:
    return text.count("\n", 0, pos) + 1


def score_cases(root: pathlib.Path, sc: Score, notes: List[str]) -> None:
    for case in sorted(p for p in root.iterdir() if (p / "truth.json").exists()):
        _gate_path(case, ROOTS)                        # every case and every document, resolved: no way out through a link
        _gate_path(case / "truth.json", ROOTS)
        truth = json.loads((case / "truth.json").read_text(encoding="utf-8"))
        _gate_split(truth, str(case / "truth.json"), required=True)
        files = [f for f in sorted((case / "docs").rglob("*")) if f.is_file()]
        for f in files:
            _gate_path(f, ROOTS)
        docs = [Document(f.relative_to(case / "docs").as_posix(), f.read_text(encoding="utf-8")) for f in files]
        text = {d.path: d.text for d in docs}
        g = build("eval", docs, policy=POLICY)
        pred: Dict[Tuple[str, int], set] = defaultdict(set)
        for c in g.verified_changes():
            a_line = _line_of(text[c.path], c.change.span.start)
            for tp, tline in g.target_lines(c):
                pred[(c.path, a_line)].add((tp, tline))
        gold_ok = [e for e in truth.get("amendment_edges", []) if e.get("resolution") == "resolved" and e.get("valid", True)
                   and e.get("target")]
        gold_no = [e for e in truth.get("amendment_edges", []) if e not in gold_ok]
        forb = truth.get("forbidden_edges", [])
        good_preds = set()
        for e in gold_ok:
            a = (e["amender"]["file"], e["amender"]["line"])
            t = (e["target"]["file"], e["target"]["line"])
            if t in pred.get(a, set()):
                sc.c["edge_tp"] += 1
                good_preds.add(a)
            else:
                sc.c["edge_fn"] += 1
        for e in gold_no:
            a = (e["amender"]["file"], e["amender"]["line"])
            if pred.get(a):
                sc.c["abstain_violation"] += 1
                notes.append(f"{case.name}: linked an amendment the key leaves unresolved ({a})")
            else:
                sc.c["abstain_ok"] += 1
        for e in forb:
            a = (e["amender"]["file"], e["amender"]["line"]) if e.get("amender") else None
            t = (e["target"]["file"], e["target"]["line"]) if e.get("target") else None
            if a and t and t in pred.get(a, set()):
                sc.c["forbidden_linked"] += 1
                notes.append(f"{case.name}: forbidden edge linked {a} -> {t}")
        gold_amenders = {(e["amender"]["file"], e["amender"]["line"]) for e in truth.get("amendment_edges", [])}
        for a in pred:
            if a in good_preds:
                sc.c["pred_tp"] += 1
            else:
                sc.c["pred_fp"] += 1
                notes.append(f"{case.name}: verified change at {a} is not a resolved key edge"
                             f"{' (key: unresolved)' if a in gold_amenders else ''}")


_SEALED = re.compile(r"blind|held[-_ ]?out|sealed|reserved|holdout", re.I)


ROOTS: List[pathlib.Path] = []


def _gate_root(root: pathlib.Path) -> pathlib.Path:
    """An allowed root: not the filesystem root or the home directory, and no blind, held-out, sealed or reserved directory
    within three levels of it."""
    r = pathlib.Path(os.path.realpath(root))
    if r == pathlib.Path(r.anchor) or r == pathlib.Path(os.path.realpath(pathlib.Path.home())):
        raise SystemExit(f"refusing: {root} is too broad to be a development root")
    if any(_SEALED.search(part) for part in r.parts):
        raise SystemExit(f"refusing: {root} names a blind or held-out set")
    frontier = [(r, 0)]
    while frontier:
        d, depth = frontier.pop()
        try:
            entries = list(os.scandir(d))
        except OSError:
            continue
        for e in entries:
            if e.is_dir(follow_symlinks=False):
                if _SEALED.search(e.name):
                    raise SystemExit(f"refusing: {root} contains {e.name}, a blind or held-out set")
                if depth < 3:
                    frontier.append((pathlib.Path(e.path), depth + 1))
    return r


def _gate_path(path: pathlib.Path, roots: List[pathlib.Path]) -> None:
    rp = pathlib.Path(os.path.realpath(path))
    if any(_SEALED.search(part) for part in rp.parts):
        raise SystemExit(f"refusing: {path} names a blind or held-out set")
    if not roots:
        raise SystemExit("refusing: name the development data roots with --allow-root or CONTRACT_EVAL_DEV_ROOTS")
    if not any(rp == r or r in rp.parents for r in roots):
        raise SystemExit(f"refusing: {path} is not under an allowed development root")


def _gate_split(obj: object, where: str, *, required: bool = False) -> None:
    split = obj.get("split") if isinstance(obj, dict) else None
    if split is None and required:
        raise SystemExit(f"refusing: {where} carries no split marker")
    if split is not None and split != "dev":
        raise SystemExit(f"refusing: {where} has split {split!r}; only the development split may be scored here")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--er01", type=pathlib.Path)
    ap.add_argument("--pack", type=pathlib.Path, action="append", default=[])
    ap.add_argument("--cases", type=pathlib.Path, action="append", default=[])
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--title-only", action="store_true", help="also link instruments that name their base by title alone")
    ap.add_argument("--parties", action="store_true", help="also link by title and parties (unsafe; measurement only)")
    ap.add_argument("--mutual", action="store_true", help="also link by a mutual title reference (unsafe; measurement only)")
    ap.add_argument("--oracle", type=pathlib.Path, help="the workload's gold.py: answer its queries from verified items only")
    ap.add_argument("--resolver", action="store_true",
                    help="answer the ER-01 queries and the gate packs' legal cases with resolve_context and score them")
    ap.add_argument("--allow-root", type=pathlib.Path, action="append", default=[], help="a development data root")
    ap.add_argument("--model-url", help="P5: a local OpenAI-compatible endpoint (…/v1) for model-assisted reading")
    ap.add_argument("--model-name", default="", help="P5: the served model name")
    ap.add_argument("--expect-model-root", default="", help="P5: the only model identity allowed to answer")
    ap.add_argument("--proposal-cache", type=pathlib.Path, help="P5: a directory caching the model's answers")
    a = ap.parse_args(argv)
    global POLICY, PROPOSER
    POLICY = LinkPolicy(parties=a.parties, mutual=a.mutual, title_only=a.title_only)
    if a.model_url:
        from context_runtime.contracts.relations import HttpTransport, LocalModelProposer, ProposalCache
        PROPOSER = LocalModelProposer(HttpTransport(a.model_url), a.model_name, cache=ProposalCache(str(a.proposal_cache) if a.proposal_cache else None),
                                      expected_root=a.expect_model_root)
    roots = [_gate_root(r) for r in [*a.allow_root, *(pathlib.Path(x) for x in
                                                     os.environ.get("CONTRACT_EVAL_DEV_ROOTS", "").split(os.pathsep) if x)]]
    ROOTS[:] = roots
    for path in [x for x in (a.er01, a.oracle) if x] + a.pack + a.cases:
        _gate_path(path, roots)
    out: Dict[str, object] = {}
    fams = {}
    if a.er01:
        data = json.loads(a.er01.read_text(encoding="utf-8"))
        _gate_split(data, str(a.er01))
        for f in data.get("families", []):
            _gate_split(f, f"family {f.get('family_id')}", required=True)
        fams = {f["family_id"]: f for f in data["families"]}
        sc, per, fe = Score(), defaultdict(Counter), []
        for f in fams.values():
            score_family(f, sc, per, fe)
        out["er01_dev"] = _summary(sc, per, fe, a.show)
        if a.resolver:
            rsc, st = Score(), Counter()
            for f in fams.values():
                resolver_family(f, rsc, st)
            out["er01_dev_resolver"] = {**dict(sorted(rsc.c.items())), "statuses": dict(sorted(st.items()))}
        gold_mod = None
        if a.oracle:
            import importlib.util
            spec = importlib.util.spec_from_file_location("er01_gold", a.oracle)
            gold_mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(gold_mod)
            for mode in ("naive", "conservative", "scoped"):
                osc = Score()
                for f in fams.values():
                    oracle_family(f, gold_mod, osc, {"naive": False, "conservative": True, "scoped": "scoped"}[mode])
                out[f"er01_dev_oracle_{mode}"] = dict(sorted(osc.c.items()))
    for pk in a.pack:
        ids = []
        for c in sorted((pk / "cases" / "legal").glob("*.json")):
            _gate_path(c, ROOTS)
            case = json.loads(c.read_text(encoding="utf-8"))
            _gate_split(case, str(c))
            src = case.get("source", "")
            m = re.search(r"DEV family (ER01-DEV-\d+)", src)
            if m:
                ids.append(m.group(1))
        sc, per, fe = Score(), defaultdict(Counter), []
        for fid in ids:
            score_family(fams[fid], sc, per, fe)
        out[f"pack:{pk.name}"] = {"families": ids, **_summary(sc, per, fe, a.show)}
        if fams and a.resolver:
            rsc, st = Score(), Counter()
            for fid in ids:
                resolver_family(fams[fid], rsc, st)
            out[f"pack:{pk.name}"]["resolver"] = {**dict(sorted(rsc.c.items())), "statuses": dict(sorted(st.items()))}
        if a.resolver:
            gsc, gnotes = Score(), []
            for c in sorted((pk / "cases" / "legal").glob("*.json")):
                case = json.loads(c.read_text(encoding="utf-8"))
                folder = pk / "docs" / str(case.get("id", ""))
                if folder.is_dir():
                    resolver_gate_case(case, folder, gsc, gnotes)
            out[f"pack:{pk.name}"]["resolver_gate_cases"] = {**dict(sorted(gsc.c.items())), **({"notes": gnotes} if a.show else {})}
        if fams and a.oracle and gold_mod is not None:
            for mode in ("naive", "scoped"):
                osc = Score()
                for fid in ids:
                    oracle_family(fams[fid], gold_mod, osc, {"naive": False, "scoped": "scoped"}[mode])
                out[f"pack:{pk.name}"][f"oracle_{mode}"] = dict(sorted(osc.c.items()))
    for root in a.cases:
        sc, notes = Score(), []
        score_cases(root, sc, notes)
        out[f"cases:{root.name}"] = {"edges": sc.pr("edge_tp", "pred_fp", "edge_fn"),
                                     "abstain_ok": sc.c["abstain_ok"], "abstain_violations": sc.c["abstain_violation"],
                                     "forbidden_linked": sc.c["forbidden_linked"],
                                     **({"notes": notes} if a.show else {})}
    if PROPOSER is not None:
        calls = [c for c in PROPOSER.calls if not c.cached and not c.error]
        secs = sorted(c.seconds for c in calls)
        out["p5_model"] = {"model": PROPOSER.model_root, "prompt": PROPOSER.extractor.version, "calls": len(calls),
                           "cached": sum(c.cached for c in PROPOSER.calls), "errors": sum(bool(c.error) for c in PROPOSER.calls),
                           "sentences": sum(c.sentences for c in PROPOSER.calls),
                           "seconds_total": round(sum(secs), 2),
                           "seconds_median": round(secs[len(secs) // 2], 3) if secs else None,
                           "seconds_p95": round(secs[int(len(secs) * 0.95)], 3) if secs else None}
    print(json.dumps(out, indent=1))
    return 0


def _summary(sc: Score, per: Dict[str, Counter], fe: List[str], show: bool) -> Dict[str, object]:
    d: Dict[str, object] = {
        "membership": sc.pr("mem_tp", "mem_fp", "mem_fn"),
        "assertions": {**sc.pr("as_tp", "as_fp", "as_fn"), "unlabelled_statements": sc.c["as_unlabelled"],
                       "other_family_statements": sc.c["as_other_family"]},
        "changes": sc.pr("ch_tp", "ch_fp", "ch_fn"),
        "recall_by_link_type": {k: f"{v['tp']}/{v['tp'] + v['fn']}" for k, v in sorted(per.items())},
        "forbidden_or_unmatched": len(fe),
    }
    if show:
        d["details"] = fe
    return d


if __name__ == "__main__":
    sys.exit(main())
