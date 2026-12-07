"""The source verifier: an answer's evidence checked against the stored documents before anyone presents it.

The runtime-contracts validator checks what a response says about itself: labels, chain, values, bindings. It cannot read the
documents, so a lie written consistently into the evidence, the fact and the decision (a wrong amount, currency, unit or
precision; a wrong document hash; a text that is not at its offsets; a precedence clause said to decide what its words do not)
passes it. :func:`verify_response_against_sources` reads the stored text and withholds every fact such a lie touches:

* **document**: the stored text of ``source_version`` exists, its sha256 is ``source_version`` and its content hash is the item's
  ``content_hash``;
* **controlling text**: the stored characters at ``[start, end)`` are exactly the item's text (the contract already ties the
  span's quote hash and the raw form to that text);
* **value**: the whole typed value (kind, amount, currency, unit, precision) is read again from the controlling text by the rule
  extractor's own value reader and must equal the item's value; a sign stated by words ("reduced by 10%") is the reader's
  magnitude, negated;
* **precedence**: a chain step ordered by a precedence clause is checked against the clause's words, read again by the rule
  extractor (later-signed / earlier-signed instrument prevails, or a ranked clause naming the instrument that prevails), and the
  signing dates and titles of the instruments read again from their documents.

A fact that fails is dropped from the response with its decision and its quoted lines (nothing of it is presented); the answer's
other facts stay. A response that cannot be read is refused as a whole (None). Model output is never consulted.
"""
from __future__ import annotations

import copy
import hashlib
from typing import Any, Dict, List, Mapping, Optional, Tuple

from runtime_contracts.canonical import content_hash
from runtime_contracts.graph import x_contracts as X
from runtime_contracts.graph.resolved import SIGN_WORDS, EvidenceItem, sign_word
from runtime_contracts.graph.typed_value import TypedValue

from . import text as T
from .extract import _PREC_ORDER, _PREC_RANKED, extract_document, typed
from .model import Document

__all__ = ["verify_response_against_sources", "fact_problems", "separation_problems", "source_verifier"]


def _plain(s: str) -> str:
    return " ".join(s.replace(" ", " ").replace(" ", " ").split())


def _without_raw(v: TypedValue) -> Dict[str, Any]:
    d = v.to_dict()
    d.pop("raw", None)
    if "quantity" in d and isinstance(d["quantity"], dict):
        d["quantity"].pop("raw", None)
    return d


def _negated(d: Dict[str, Any]) -> Dict[str, Any]:
    d = copy.deepcopy(d)
    tgt = d["quantity"] if "quantity" in d else d
    for k in ("amount_minor", "n"):
        if isinstance(tgt.get(k), int):
            tgt[k] = -tgt[k]
    if isinstance(tgt.get("amount"), str):
        tgt["amount"] = tgt["amount"][1:] if tgt["amount"].startswith("-") else "-" + tgt["amount"]
    return d


def value_problem(value: TypedValue, text: str) -> str:
    """Why ``value`` is not what ``text`` states, read again by the rule extractor ("" when it is)."""
    kind = value.kind.value
    if kind in ("text", "none"):
        return ""                                                   # the contract ties these to the text itself
    raw = _plain(value.raw)
    w = sign_word(raw)
    body, negative = raw, False
    if w:
        body, negative = raw[len(w) + 1:], SIGN_WORDS[w] < 0
    if kind == "date":
        for _s, _e, iso in T.dates_in(text):
            if iso == value.date and _plain(text[_s:_e]) == body:
                return ""
        return "the date is not what the text states"
    want = _without_raw(value)
    minus = "-" in body                                            # "USD -500", "-5%": the sign is a minus
    negative = negative or minus
    import re
    pattern = r"[\s\u00a0\u202f]+".join(re.escape(p) for p in body.split())
    for occ in re.finditer(pattern, text):
        span = text[occ.start():occ.end()]
        if minus:
            span = _plain(span.replace("-", "", 1))
        whole = [m for m in T.value_matches(span) if m.start == 0 and m.end == len(span)]
        got = typed(whole[0]) if len(whole) == 1 else None          # the span, read again on its own, is exactly one value
        if got is None:
            continue
        g = _without_raw(got)
        if (g == want and not negative) or (negative and _negated(g) == want):
            return ""
    return "the value (kind, amount, currency, unit or precision) is not what the text states"


def _doc_problem(e: EvidenceItem, documents: Mapping[str, str]) -> Tuple[str, Optional[str]]:
    doc = documents.get(e.source_version)
    if doc is None:
        return "its document is not available", None
    if hashlib.sha256(doc.encode("utf-8")).hexdigest() != e.source_version:
        return "the stored document's hash is not its source_version", None
    if content_hash({"text": doc}) != e.content_hash:
        return "the stored document's content hash is not the item's", None
    if e.text is None:
        return "it carries no controlling text", doc
    if doc[e.text.start:e.text.end] != e.text.text:
        return "its controlling text is not the stored text at its offsets", doc
    return "", doc


def _instrument(e: EvidenceItem, doc: str):
    try:
        _reg, path, _sha = X.parse_instrument_ref(e.ref.split("#", 1)[0])
    except Exception:                                               # noqa: BLE001 - not a registration ref
        path = e.source_id
    return extract_document(Document(path, doc)).instrument


def _precedence_problem(fact: Dict[str, Any], items: Dict[str, EvidenceItem], documents: Mapping[str, str]) -> str:
    chain = fact.get("chain", [])
    for i, st in enumerate(chain):
        ref = st.get("precedence")
        if not ref:
            continue
        clause = items.get(ref)
        if clause is None or clause.text is None:
            return "the precedence clause is not among the evidence"
        words = clause.text.text
        order, ranked = _PREC_ORDER.search(words), _PREC_RANKED.search(words)
        if order is None and ranked is None:
            return "the precedence clause's words decide no order"
        winner = items.get(st["change"])
        day = st.get("effective_from", "")
        # the changes it prevails over: same-day changes of other documents, in the chain or replaced by it
        others = [items.get(o["change"]) for j, o in enumerate(chain) if j != i and o.get("effective_from", "") == day]
        others += [e for e in items.values() if e.kind.value == "change" and e.effective_from == day and
                   e.superseded_by == st["change"]]
        others = [o for o in others if o is not None and o.source_version != (winner.source_version if winner else "")]
        if winner is None or not others:
            return "the precedence clause orders no same-day change"
        w_inst = _instrument(winner, documents[winner.source_version])
        for o in others:
            o_inst = _instrument(o, documents[o.source_version])
            if order is not None:
                later = (order.group("w1") or order.group("w2") or "").lower() == "later"
                if not w_inst.executed or not o_inst.executed or w_inst.executed == o_inst.executed:
                    return "the precedence clause orders by signing date, and the signing dates do not decide"
                if (w_inst.executed > o_inst.executed) != later:
                    return "the precedence clause makes the other change prevail"
            else:
                higher = ranked.group("o").strip()
                if T.norm_title(higher) != T.norm_title(w_inst.title):
                    return "the ranked precedence clause names another instrument as prevailing"
    return ""


def _prevails_problem(e: EvidenceItem, doc: str, documents: Mapping[str, str]) -> str:
    """The clause's bound ``prevails`` is what its words say (a1), read again by the rule extractor."""
    words = e.text.text if e.text is not None else ""
    order, ranked = _PREC_ORDER.search(words), _PREC_RANKED.search(words)
    if order is not None:
        want = "later_signed" if (order.group("w1") or order.group("w2") or "").lower() == "later" else "earlier_signed"
        return "" if e.prevails == want else "its prevails is not what the clause's words say"
    if ranked is not None:
        if not e.prevails.startswith("reg:"):
            return "a ranked clause names an instrument as prevailing"
        try:
            _reg, path, sha = X.parse_instrument_ref(e.prevails)
        except Exception:                                           # noqa: BLE001
            return "its prevails is not an instrument"
        other = documents.get(sha)
        if other is None:
            return "the instrument it makes prevail is not available"
        higher = ranked.group("o").strip()
        title = extract_document(Document(path, other)).instrument.title
        return "" if T.norm_title(higher) == T.norm_title(title) else "its prevails is not the instrument the clause names"
    return "the clause's words decide no order" if e.prevails else ""


def fact_problems(fact: Dict[str, Any], documents: Mapping[str, str]) -> List[str]:
    """Every way one fact wire departs from the stored documents (empty: it holds)."""
    out: List[str] = []
    items: Dict[str, EvidenceItem] = {}
    for w in fact.get("evidence", []):
        try:
            e = EvidenceItem.from_dict(w)
        except Exception as exc:                                    # noqa: BLE001 - a malformed item: the fact is refused
            return [f"an evidence item cannot be read: {exc}"[:200]]
        items.setdefault(e.ref, e)
        why, doc = _doc_problem(e, documents)
        if why:
            out.append(f"{e.ref}: {why}")
            continue
        if e.value is not None:
            why = value_problem(e.value, e.text.text)
            if why:
                out.append(f"{e.ref}: {why}")
        if e.kind.value in ("change", "clause", "restatement", "definition"):
            executed = _instrument(e, doc).executed or ""
            if executed and e.signed != executed:
                # the bound signing date decides which change prevails (owner decision S1): it is the document's own
                out.append(f"{e.ref}: its signing date is not the one its document states")
            elif not executed and e.signed:
                out.append(f"{e.ref}: its document states no signing date")
        if e.kind.value == "precedence_clause":
            why = _prevails_problem(e, doc, documents)
            if why:
                out.append(f"{e.ref}: {why}")
    if not out:
        why = _precedence_problem(fact, items, documents)
        if why:
            out.append(why)
    return out


def verify_response_against_sources(response: Any, documents: Mapping[str, str]) -> Optional[Dict[str, Any]]:
    """``response`` (an ``aos.resolution-response/v1`` wire) with every fact whose evidence does not hold against the stored
    ``documents`` (content sha256 -> text) dropped, with its decision and quoted lines; None when the response cannot be read.
    Context Runtime runs it on every answer it emits (:func:`.context.resolve_response`); a consumer or a conformance runner
    can run it again."""
    if not isinstance(response, dict) or not isinstance(response.get("context"), dict):
        return None
    ctx = response["context"]
    facts = ctx.get("facts")
    if not isinstance(facts, list) or not isinstance(response.get("decisions"), list):
        return None
    listed = {a.get("source_version") for a in ctx.get("analysis") or [] if isinstance(a, dict)}
    for f in facts:
        if isinstance(f, dict):
            listed |= {a.get("source_version") for a in (f.get("analysis") or {}).get("documents", []) if isinstance(a, dict)}
    unaccounted = sorted(set(documents) - listed)
    keep, dropped = [], set()
    for f in facts:
        try:
            ref = X.slot_ref(f["slot"]["family"], f["slot"]["key"]) if isinstance(f, dict) else None
        except Exception:                                           # noqa: BLE001
            ref = None
        presents = isinstance(f, dict) and f.get("status") in ("in_force", "deleted")
        if ref is None or fact_problems(f, documents) or (unaccounted and presents):
            # a stored document of the answer the analysis does not account for (a revocation left out, say): no figure
            if ref is not None:
                dropped.add(ref)
            continue
        keep.append(f)
    if not dropped and len(keep) == len(facts):
        return response
    out = copy.deepcopy(response)
    out["context"]["facts"] = copy.deepcopy(keep)
    out["context"]["line_annotations"] = [a for a in ctx.get("line_annotations", []) if a.get("slot") not in dropped]
    out["decisions"] = [d for d in response["decisions"] if not (isinstance(d, dict) and d.get("fact_ref") in dropped)]
    return out


def separation_problems(record: Mapping[str, Any], documents: Mapping[str, str], reading: Any = None) -> List[str]:
    """Every way a clearing record (:meth:`.terms.Separation.to_dict`: "sentence S cannot change slot X") departs from the
    stored ``documents`` (path -> text, the registration's documents) when everything is derived again from them: the
    extraction, the linking, the offered candidate sentences, every gate exclusion (a document that addresses a reader or holds
    any text addressed to someone, a sentence that defines a term, the slot the rules tie the sentence to, a slot the sentence
    could not change anyway), the family's terms, the slot's names and the predicate (:func:`.terms.recheck`). Nothing of the
    record is trusted but the sentence and slot it names; a record the texts do not give is refused.

    ``reading`` is the model's :class:`.proposals.Reading` of the sentence when the caller holds it: then it must be ``no_slot``
    with high confidence and no proposal. The model's answer is not in the documents, so without it the second signal is the
    caller's to check (Context Runtime's gate checks it before it writes a record)."""
    from .graph import build
    from .proposals import candidates_of, could_change, slot_kinds
    from .terms import SeparationContext, excluded_candidate, recheck
    try:
        g = build("source-verify", [Document(p, t) for p, t in documents.items()])
        fam, path, slot = str(record["family"]), str(record["path"]), str(record["slot"])
        start, end = int(record["start"]), int(record["end"])
    except Exception as exc:                                        # noqa: BLE001 - nothing can be derived: refused
        return [f"the documents or the record cannot be read: {exc}"[:200]]
    L = g.linked
    if L.family_of(path) != fam or fam not in L.slots or slot not in L.slots[fam]:
        return ["the sentence's document, family or slot is not the one the documents give"]
    c = next((x for x in candidates_of(L, g.documents).get(fam, []) if (x.path, x.start, x.end) == (path, start, end)), None)
    if c is None:
        return ["the sentence is not a value sentence offered for reading"]
    why = excluded_candidate(c, g.documents[path].text)
    if why:
        return [f"the gate never clears this sentence ({why})"]
    if slot == c.rule_slot:
        return ["the rules tie the sentence to this slot"]
    if slot not in could_change(c, slot_kinds(L, fam)):
        return ["the sentence could not change this slot: there is nothing to clear"]
    if reading is not None:
        if getattr(reading, "candidate", None) != c.id or getattr(reading, "verdict", "") != "no_slot" \
                or getattr(reading, "confidence", "") != "high" or getattr(reading, "proposals", ()):
            return ["the model's reading is not a high-confidence 'none' for this sentence"]
    ctx = SeparationContext.of(L, fam, g.documents)
    return recheck(record, ctx.texts, ctx.terms, ctx.names(slot), ctx.earlier(path))


def source_verifier(documents: Mapping[str, str]):
    """``verify(response) -> response | None`` over fixed stored ``documents``."""
    return lambda response: verify_response_against_sources(response, documents)
