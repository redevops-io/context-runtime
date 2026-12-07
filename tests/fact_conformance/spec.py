"""An independent statement of when a figure may be presented as current, written on the raw JSON without the contract
models, so the property and mutation tests have a second opinion to hold the validator to.

:func:`violations` lists every rule that forbids presenting ``fact_ref`` as current in ``payload``. The property tests assert
that whenever the validator presents a figure, this list is empty. The rules restate the owner directive of 2026-12-06
(authoritative resolution, granularity) and the contract docs; they never relax a validator rule, only add the ones a consumer
relies on.
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from typing import Any, Dict, List, Optional

RESPONSE_SCHEMA = "aos.resolution-response/v1"
DECISION_SCHEMA = "aos.fact-decision/v1"
CONTEXT_SCHEMA = "aos.resolved-context/v2"
FACT_SCHEMA = "aos.resolved-fact/v2"
CONTRACT_VERSIONS = ("aos.resolution-contract/1",)
VALUE_STATUSES = ("in_force", "deleted")
VERIFIED = ("verified_rule", "verified_human")


def _norm_key(key: str) -> str:
    # the slot key normalisation of the contract (NFC, casefold, quotes dropped, single spaces); restated, not imported
    t = unicodedata.normalize("NFC", key).casefold()
    t = re.sub("[\"'\u2018\u2019\u201c\u201d]", "", t)
    return " ".join(t.split())


def slot_ref(slot: Any) -> Optional[str]:
    if not isinstance(slot, dict) or not isinstance(slot.get("family"), str) or not isinstance(slot.get("key"), str):
        return None
    return f"{slot['family']}#slot:{_norm_key(slot['key'])}"


def _reduce(v: Any) -> Any:
    # canonical form: NFC text, sorted keys, an absent and a null member are the same
    if isinstance(v, str):
        return unicodedata.normalize("NFC", v)
    if isinstance(v, dict):
        return {unicodedata.normalize("NFC", k): _reduce(x) for k, x in v.items() if x is not None}
    if isinstance(v, list):
        return [_reduce(x) for x in v]
    return v


def _canon(v: Any) -> str:
    return json.dumps(_reduce(v), sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _value_key(v: Any) -> Any:
    return {k: x for k, x in v.items() if k != "raw"} if isinstance(v, dict) else v


def violations(payload: Any, fact_ref: str) -> List[str]:
    """Every rule that forbids presenting ``fact_ref`` as current. Empty: the figure may be shown."""
    out: List[str] = []
    if not isinstance(payload, dict) or payload.get("schema") != RESPONSE_SCHEMA:
        return ["envelope.schema"]
    if payload.get("contract_version") not in CONTRACT_VERSIONS:
        return ["envelope.contract_version"]
    ctx, decisions = payload.get("context"), payload.get("decisions")
    if not isinstance(ctx, dict) or ctx.get("schema") != CONTEXT_SCHEMA or not isinstance(ctx.get("facts"), list) or \
            not isinstance(decisions, list) or not isinstance(ctx.get("analysis"), list):
        return ["envelope.shape"]
    facts = [f for f in ctx["facts"] if isinstance(f, dict) and slot_ref(f.get("slot")) == fact_ref]
    decs = [d for d in decisions if isinstance(d, dict) and d.get("fact_ref") == fact_ref]
    if len(facts) != 1 or len(decs) != 1:
        return ["slot.unique"]
    f, d = facts[0], decs[0]

    # the fact
    if f.get("schema") != FACT_SCHEMA:
        out.append("fact.schema")
    if f.get("status") not in VALUE_STATUSES or "value" not in f:
        out.append("fact.status")
    for k in ("as_of", "snapshot_id", "reader_scope"):
        if _canon(f.get(k)) != _canon(ctx.get(k)):
            out.append(f"fact.{k}=context")
    a = f.get("analysis")
    docs = a.get("documents") if isinstance(a, dict) else None
    if not isinstance(a, dict) or a.get("complete") is not True or a.get("reasons") != [] or not isinstance(docs, list) or \
            not docs or any(not isinstance(x, dict) or x.get("reasons") != [] or x.get("complete") is not True or
                            x.get("unresolved_candidates", 0) or x.get("pending_confirmations", 0) for x in docs):
        out.append("fact.analysis.complete")
        docs = docs if isinstance(docs, list) else []
    if not isinstance(f.get("completeness"), dict) or f["completeness"].get("complete") is not True:
        out.append("fact.coverage.complete")
    if f.get("uncertainty") != []:
        out.append("fact.uncertainty")
    ev = f.get("evidence") if isinstance(f.get("evidence"), list) else []
    ev = [e for e in ev if isinstance(e, dict)]
    reader = ctx.get("reader_scope", {})
    scopes = reader.get("scopes") if isinstance(reader, dict) else None
    ctx_docs = {(x.get("source_id"), x.get("source_version")): x for x in ctx["analysis"] if isinstance(x, dict)}
    fact_docs = {(x.get("source_id"), x.get("source_version")) for x in docs if isinstance(x, dict)}
    controlling = [e for e in ev if e.get("role") == "controlling"]
    if not controlling or any(e.get("status") != f.get("status") or e.get("verification") not in VERIFIED
                              for e in controlling):
        out.append("fact.controlling")
    for e in ev:
        key = (e.get("source_id"), e.get("source_version"))
        if key not in fact_docs:
            out.append("evidence.analysed")
        x = ctx_docs.get(key)
        if x is None or x.get("reasons") != [] or x.get("complete") is not True:
            out.append("evidence.context_analysis")
        if isinstance(scopes, list) and e.get("scope") not in scopes:
            out.append("evidence.reader_scope")
        if e.get("verification") == "proposed" and e.get("role") in ("controlling", "candidate"):
            out.append("evidence.proposed")
        c = e.get("confirmation")
        if c is not None:
            if not isinstance(c, dict) or not isinstance(a, dict) or c.get("verifier_version") != a.get("verifier_version"):
                out.append("confirmation.verifier")
            elif not set(c.get("documents", [])) <= ({x.get("source_version") for x in docs if isinstance(x, dict)} |
                                                     {y.get("source_version") for y in ev}):
                out.append("confirmation.documents")
            elif str(c.get("at", "")) > str(a.get("analysed_at", "")):
                out.append("confirmation.at")
    chain = f.get("chain") if isinstance(f.get("chain"), list) else []
    for s in chain:
        if not isinstance(s, dict) or s.get("verification") not in VERIFIED or s.get("condition_state") == "unknown":
            out.append("chain.verified")

    # the decision
    if d.get("schema") != DECISION_SCHEMA or d.get("contract_version") not in CONTRACT_VERSIONS:
        out.append("decision.version")
    for k in ("as_of", "snapshot_id"):
        if d.get(k) != f.get(k):
            out.append(f"decision.{k}")
    if d.get("status") != f.get("status") or d.get("analysis_complete") is not True or d.get("presentable_current") is not True:
        out.append("decision.status")
    if _canon(d.get("value")) != _canon(f.get("value")):
        out.append("decision.value_exact")
    inputs = d.get("inputs")
    if isinstance(inputs, dict):
        inputs = {k: sorted(v) if k in ("documents", "confirmations") and isinstance(v, list) and
                  all(isinstance(x, str) for x in v) else v for k, v in inputs.items()}
        body = {"contract_version": d.get("contract_version"), "fact_ref": fact_ref, "as_of": d.get("as_of"),
                "snapshot_id": d.get("snapshot_id"), "inputs": inputs}
        if hashlib.sha256(_canon(body).encode("utf-8")).hexdigest() != d.get("resolution_version"):
            out.append("decision.resolution_version")
    else:
        out.append("decision.inputs")
    status_of = {e.get("ref"): e.get("status") for e in ev}
    for c in d.get("citations", []) if isinstance(d.get("citations"), list) else []:
        if isinstance(c, dict) and c.get("fact_ref") == fact_ref and c.get("resolution_version") == d.get("resolution_version"):
            if c.get("label") != status_of.get(c.get("ref")):
                out.append("decision.citation_label")
    superseded = {e.get("ref"): e.get("value") for e in ev if e.get("status") == "superseded"}
    for h in d.get("history", []) if isinstance(d.get("history"), list) else []:
        if isinstance(h, dict) and h.get("ref") in superseded and _canon(h.get("value")) != _canon(superseded[h["ref"]]):
            out.append("decision.history_value")
    return sorted(set(out))


__all__ = ["violations", "slot_ref"]
