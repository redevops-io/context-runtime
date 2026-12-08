"""The source verifier (``verify_response_against_sources``): what Context Runtime answers is checked against the stored documents
before anyone presents it. Every honest answer passes; a lie written consistently into the evidence (amount, currency, unit,
precision, kind, document hash, offsets, controlling text, a precedence clause said to decide what its words do not) drops the
fact it touches."""
from __future__ import annotations

import copy
import hashlib
import json

import pytest
from graph_require import require

require("runtime_contracts.graph.resolved")

import test_contracts_resolver_invariants as M  # noqa: E402
from runtime_contracts.canonical import content_hash  # noqa: E402
from runtime_contracts.graph.models import quote_hash  # noqa: E402

from context_runtime.contracts import resolution_response, verify_response_against_sources  # noqa: E402
from context_runtime.contracts.context import resolve_context  # noqa: E402
from context_runtime.contracts.source_verify import value_problem  # noqa: E402

SEEDS = range(0, 60)


def _response(seed, as_of="2030-01-01"):
    fam, docs, reader, snap, base = M._family_scope(seed)
    slots = [s for s in snap.slots if s[0] == base]
    from runtime_contracts.graph import x_contracts as X
    refs = [X.slot_ref(snap.slots[s].family_ref, snap.slots[s].key) for s in slots]
    ctx = resolve_context(refs, reader, as_of, snap)
    wire = resolution_response(ctx, snap, documents={})                       # no documents: every fact is dropped
    assert not wire["context"]["facts"]
    documents = {sha: text for (_r, _p), (sha, text) in snap.documents.items()}
    from context_runtime.contracts.context import decisions_of
    from runtime_contracts.graph.validate_resolved import response
    honest = response(ctx, decisions_of(snap, ctx))          # as Context Runtime emits it: every decision names its whole family
    return honest, documents


def test_every_honest_answer_passes_unchanged():
    n = 0
    for seed in SEEDS:
        honest, documents = _response(seed)
        out = verify_response_against_sources(honest, documents)
        assert out is honest, (seed, [f["slot"]["key"] for f in honest["context"]["facts"]
                                      if f not in out["context"]["facts"]] if out else None)
        n += len(honest["context"]["facts"])
    assert n > 100


def _in_force(seed_range=SEEDS):
    for seed in seed_range:
        honest, documents = _response(seed)
        for i, f in enumerate(honest["context"]["facts"]):
            if f["status"] == "in_force" and f["value"]["kind"] in ("money", "duration", "percent"):
                ctrl = next((e for e in f["evidence"] if e["role"] == "controlling" and "value" in e), None)
                if ctrl is not None:
                    yield honest, documents, i, ctrl


def _retext(e, text):
    e["text"]["text"] = text
    e["text"]["end"] = e["text"]["start"] + len(text)
    e["span"]["quote_hash"] = quote_hash(text)


def _lie(kind, honest, i, ctrl_ref):
    w = copy.deepcopy(honest)
    f = w["context"]["facts"][i]
    e = next(x for x in f["evidence"] if x["ref"] == ctrl_ref and x["role"] == "controlling")
    v = e["value"]
    if kind == "amount":
        if v["kind"] == "money":
            v["amount_minor"] += 100
        else:
            v["amount"] = str(int(float(v["amount"])) + 1)
    elif kind == "currency":
        if v["kind"] != "money":
            return None
        v["currency"] = "EUR" if v["currency"] != "EUR" else "GBP"
    elif kind == "unit":
        if v["kind"] != "duration":
            return None
        v["unit"] = "business_day" if v["unit"] != "business_day" else "month"
    elif kind == "precision":
        if v["kind"] != "money":
            return None
        v["amount_minor"] *= 10
        v["minor_exponent"] = v.get("minor_exponent", 2) + 1
    elif kind == "kind":
        if v["kind"] != "money":
            return None
        e["value"] = {"kind": "percent", "amount": "5", "raw": v["raw"]}
    elif kind == "document_hash":
        e["source_version"] = hashlib.sha256(b"another").hexdigest()
    elif kind == "offsets":
        e["text"]["start"] += 1
        e["text"]["end"] += 1
    elif kind == "text":
        _retext(e, e["text"]["text"] + " ")
    f["value"] = e["value"] if kind in ("amount", "currency", "unit", "precision", "kind") else f["value"]
    return w


@pytest.mark.parametrize("kind", ["amount", "currency", "unit", "precision", "kind", "document_hash", "offsets", "text"])
def test_a_consistent_lie_in_the_evidence_drops_the_fact(kind):
    n = 0
    for honest, documents, i, ctrl in _in_force(range(0, 30)):
        w = _lie(kind, honest, i, ctrl["ref"])
        if w is None:
            continue
        ref = honest["decisions"][i]["fact_ref"]
        out = verify_response_against_sources(w, documents)
        assert out is not None and ref not in {d["fact_ref"] for d in out["decisions"]}, (kind, ref)
        assert all(f["slot"] != honest["context"]["facts"][i]["slot"] for f in out["context"]["facts"])
        n += 1
    assert n > 3, kind


@pytest.mark.parametrize("raw,text,ok", [
    ("USD 13,600", "The fee is USD 13,600 per month.", True),
    ("USD 13,600", "The fee is USD 13,600.", True),
    ("36 months", "for 36 months.", True),
    ("reduced by 10%", "The fee is reduced by 10%.", True),
    ("USD -500", "a balance of USD -500.", True),
])
def test_value_reading_of_honest_spans(raw, text, ok):
    from runtime_contracts.graph.typed_value import TypedValue, parse_duration, parse_money
    v = {"USD 13,600": lambda: parse_money("USD 13,600"), "36 months": lambda: parse_duration("36 months"),
         "reduced by 10%": lambda: TypedValue.percent("-10", raw="reduced by 10%"),
         "USD -500": lambda: TypedValue.money("-500", "USD", raw="USD -500")}[raw]()
    assert (value_problem(v, text) == "") is ok


def test_value_reading_refuses_other_kind_unit_currency_or_precision():
    from runtime_contracts.graph.typed_value import TypedValue
    text = "The fee is USD 13,600 and the term 36 months."
    assert value_problem(TypedValue.money("13600", "EUR", raw="USD 13,600"), text)
    assert value_problem(TypedValue.money("13601", "USD", raw="USD 13,600"), text)
    assert value_problem(TypedValue.duration("36", "business_day", raw="36 months"), text)
    assert value_problem(TypedValue.percent("13600", raw="USD 13,600"), text)


def _precedence_case():
    for seed in range(0, 400):
        honest, documents = _response(seed)
        for i, f in enumerate(honest["context"]["facts"]):
            for k, st in enumerate(f.get("chain", [])):
                if f["status"] != "in_force" or not st.get("precedence"):
                    continue
                other = next((e for e in f["evidence"] if e.get("superseded_by") == st["change"] and "value" in e and
                              e.get("effective_from") == st.get("effective_from") and e["kind"] == "change"), None)
                if other is not None:
                    return honest, documents, i, k, other
    pytest.skip("no family with a precedence-ordered same-day change in the first seeds")


def test_a1_rule_a_precedence_moved_onto_the_other_change_drops_the_fact():
    """The source case for a1-rule: rule items, the precedence moved onto the change the clause does not prefer, labels
    rewritten to match. The contract cannot read the clause's words; the source verifier does, and drops the fact."""
    honest, documents, i, k, other = _precedence_case()
    assert verify_response_against_sources(honest, documents) is honest
    w = copy.deepcopy(honest)
    f = w["context"]["facts"][i]
    winner = f["chain"][k]["change"]
    f["chain"][k]["change"] = other["ref"]
    for e in f["evidence"]:
        if e["ref"] == other["ref"]:
            e.update(role="controlling", status="in_force")
            e.pop("superseded_by", None)
        elif e["ref"] == winner:
            e.update(role="superseded", status="superseded", superseded_by=other["ref"])
        elif e.get("superseded_by") == winner:
            e["superseded_by"] = other["ref"]
    f["value"] = other["value"]
    out = verify_response_against_sources(w, documents)
    assert out is not None and honest["decisions"][i]["fact_ref"] not in {d["fact_ref"] for d in out["decisions"]}


def test_an_unreadable_response_is_refused_as_a_whole():
    assert verify_response_against_sources(None, {}) is None
    assert verify_response_against_sources({"context": []}, {}) is None
    assert json.dumps(content_hash({"text": "x"}))


def _with_two_signed_changes():
    for seed in range(0, 200):
        honest, documents = _response(seed)
        for i, f in enumerate(honest["context"]["facts"]):
            signed = [e for e in f["evidence"] if e["kind"] == "change" and e.get("signed")]
            if f["status"] == "in_force" and len({e["signed"] for e in signed}) >= 2:
                return honest, documents, i, signed
    pytest.skip("no fact with two dated changes")


def _dropped(out, honest, i):
    return out is not None and honest["decisions"][i]["fact_ref"] not in {d["fact_ref"] for d in out["decisions"]}


def test_a_signing_date_that_is_not_the_documents_drops_the_fact():
    honest, documents, i, signed = _with_two_signed_changes()
    w = copy.deepcopy(honest)
    a, b = signed[0]["ref"], signed[1]["ref"]
    sa, sb = signed[0]["signed"], signed[1]["signed"]
    for e in w["context"]["facts"][i]["evidence"]:
        if e["ref"] == a:
            e["signed"] = sb
        elif e["ref"] == b:
            e["signed"] = sa
    assert _dropped(verify_response_against_sources(w, documents), honest, i)
    w = copy.deepcopy(honest)
    for e in w["context"]["facts"][i]["evidence"]:
        if e["ref"] == a:
            e.pop("signed")
    assert _dropped(verify_response_against_sources(w, documents), honest, i)


def test_a_family_document_the_analysis_leaves_out_withholds_the_figures():
    honest, documents = _response(3)
    w = copy.deepcopy(honest)
    gone = w["context"]["analysis"][-1]["source_version"]
    w["context"]["analysis"] = [a for a in w["context"]["analysis"] if a["source_version"] != gone]
    for f in w["context"]["facts"]:
        f["analysis"]["documents"] = [a for a in f["analysis"]["documents"] if a["source_version"] != gone]
    for d in w["decisions"]:     # a consistent lie: the document is left out of every fact's own record too (per fact, N2)
        d["inputs"]["documents"] = [x for x in d["inputs"]["documents"] if x != gone]
    out = verify_response_against_sources(w, documents)
    assert out is not None and not any(f["status"] in ("in_force", "deleted") for f in out["context"]["facts"])
