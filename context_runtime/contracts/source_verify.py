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
import functools
import hashlib
from typing import Any, Dict, List, Mapping, Optional, Tuple

from runtime_contracts.canonical import content_hash
from runtime_contracts.graph import x_contracts as X
from runtime_contracts.graph.resolved import SIGN_SUFFIXES, SIGN_WORDS, EvidenceItem, sign_word
from runtime_contracts.graph.typed_value import TypedValue

from . import text as T
from .extract import _PREC_ORDER, _PREC_RANKED, extract_document, precedence_ambiguous, typed
from .model import Document

__all__ = ["verify_response_against_sources", "fact_problems", "source_verifier"]


@functools.lru_cache(maxsize=4096)
def _extract(text: str):
    """The rule extractor's reading of one stored text (cached by content: the verifier reads each document many times)."""
    return extract_document(Document("stored.txt", text))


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
    if w in SIGN_SUFFIXES:                                         # "50% adjustment (decreased)"
        body, negative = raw[:-(len(w) + 1)], SIGN_SUFFIXES[w] < 0
    elif w:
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
        # a bare "$" is read as the dollar currency the value names: which dollar the family states is checked by rederive()
        got = typed(whole[0], value.currency if value.kind.value == "money" else None) if len(whole) == 1 else None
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
        if precedence_ambiguous(words):
            return "the precedence clause's words are qualified or name more than one order"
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
    if precedence_ambiguous(words):
        return "the clause's words are qualified or name more than one order"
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
            inst = _instrument(e, doc)
            if inst.signing_ambiguous and e.signed:
                out.append(f"{e.ref}: its document states two signing dates")
            executed = inst.executed or ""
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


def verify_response_against_sources(response: Any, documents: Mapping[str, str],
                                    locations: Optional[Mapping[str, Tuple[str, str]]] = None) -> Optional[Dict[str, Any]]:
    """``response`` (an ``aos.resolution-response/v1`` wire) with every fact whose evidence does not hold against the stored
    ``documents`` (content sha256 -> text) dropped, with its decision and quoted lines; None when the response cannot be read.
    ``locations`` (content sha256 -> (registration, path)), when the caller knows them, places every stored document in its own
    folder, so membership is decided exactly as the producer decided it (the shared rules of :mod:`.unread` and :mod:`.link`).
    Without it a document the answer never names is placed in the base's folder and a folder with no placed document is not
    available (fail closed).
    Context Runtime runs it on every answer it emits (:func:`.context.resolve_response`); a consumer or a conformance runner
    can run it again."""
    if not isinstance(response, dict) or not isinstance(response.get("context"), dict):
        return None
    ctx = response["context"]
    facts = ctx.get("facts")
    if not isinstance(facts, list) or not isinstance(response.get("decisions"), list):
        return None
    inputs: Dict[str, set] = {}
    for d in response["decisions"]:
        if isinstance(d, dict) and isinstance(d.get("inputs"), dict):
            inputs.setdefault(d.get("fact_ref"), set()).update(x for x in d["inputs"].get("documents", []) if isinstance(x, str))
    again = rederive(response, documents, locations) if any(isinstance(f, dict) and f.get("status") in ("in_force", "deleted")
                                                 for f in facts) else {}
    keep, dropped = [], set()
    for f in facts:
        try:
            ref = X.slot_ref(f["slot"]["family"], f["slot"]["key"]) if isinstance(f, dict) else None
        except Exception:                                           # noqa: BLE001
            ref = None
        presents = isinstance(f, dict) and f.get("status") in ("in_force", "deleted")
        if presents and ref is not None:
            person = {w.get("ref") for w in f.get("evidence", []) if isinstance(w, dict) and w.get("verification") == "verified_human"}
            if ref not in again:
                dropped.add(ref)            # LOW-1: a fact the stored documents cannot re-derive is withheld, confirmed or not
                continue
            elif person:
                # LOW-1: only the person-confirmed relationship is exempt from re-derivation; every rule-read change of the
                # chain is one the documents' rules give, and none they give after it is left out
                rules = {st.get("change") for st in f.get("chain", []) if isinstance(st, dict) and st.get("change") not in person}
                if again[ref][0] == "incomplete" or not rules <= again[ref][3]:
                    dropped.add(ref)
                    continue
            elif rederived_problem(f, again[ref]):
                dropped.add(ref)            # the documents' own rules give another figure (or none)
                continue
            cited = {w.get("source_version") for w in f.get("evidence", []) if isinstance(w, dict)}
            analysed = {a.get("source_version") for a in (f.get("analysis") or {}).get("documents", []) if isinstance(a, dict)}
            if not cited <= analysed:
                dropped.add(ref)            # a document the fact cites is not in the fact's own analysis
                continue
            if ref in again and not again[ref][2] <= (inputs.get(ref, set()) | cited):
                dropped.add(ref)            # the fact's own decision does not depend on every document of its family (per fact)
                continue
            if _family_gap(f, inputs.get(ref, set()), documents, locations):
                dropped.add(ref)            # a stored document that could belong to the agreement and that the fact leaves out
                continue
            if lifecycle_problem(f, documents):
                dropped.add(ref)
                continue
        if ref is None or fact_problems(f, documents):
            # (family completeness is decided per fact above: re-derived from every stored document, or the source gap check)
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


def source_verifier(documents: Mapping[str, str]):
    """``verify(response) -> response | None`` over fixed stored ``documents``."""
    return lambda response: verify_response_against_sources(response, documents)


# ---------------------------------------------------------------------------------------------- re-derivation from the source
#: The rederivations of recent document sets (an index of the stored documents is pure in its inputs).
_REDERIVE_CACHE: "Dict[Any, Any]" = {}


def _sources_of(response: Dict[str, Any], documents: Mapping[str, str],
                locations: Optional[Mapping[str, Tuple[str, str]]] = None) -> Optional[Tuple[Any, Dict[str, Dict[str, str]]]]:
    """Where each stored document sits (registration, path), from the answer's own refs and analysis; a stored document the
    answer never names sits in the base's registration under a path of its own. None when the reader scope cannot be read."""
    ctx = response["context"]
    try:
        reader = X.ReaderScope.from_dict(ctx["reader_scope"])
    except Exception:                                               # noqa: BLE001
        return None
    where: Dict[str, Tuple[str, str]] = {}
    for f in ctx.get("facts", []):
        for w in f.get("evidence", []) if isinstance(f, dict) else []:
            try:
                reg, path, sha = X.parse_instrument_ref(str(w.get("ref", "")).split("#", 1)[0])
            except Exception:                                       # noqa: BLE001
                continue
            where.setdefault(sha, (reg, path))
        for a in (f.get("analysis") or {}).get("documents", []) if isinstance(f, dict) else []:
            if isinstance(a, dict) and a.get("source_id"):
                where.setdefault(a.get("source_version"), (a.get("source_id"), ""))
    for a in ctx.get("analysis") or []:
        if isinstance(a, dict) and a.get("source_id"):
            where.setdefault(a.get("source_version"), (a.get("source_id"), ""))   # analysis paths are display text, not paths
    regs = sorted({r for r, _p in where.values()})
    if not regs:
        return None
    home = regs[0]
    out: Dict[str, Dict[str, str]] = {}
    if locations is not None:
        # every stored document in the folder it is registered in; a folder of the reader scope holding none is empty, not unknown
        for s in reader.scopes:
            out.setdefault(s.subject, {})
    for sha, text in documents.items():
        reg, path = (locations or {}).get(sha) or where.get(sha, (home, ""))
        if locations is not None and sha in locations and reg not in out:
            continue                                                # a document of a folder outside the reader scope
        out.setdefault(reg, {})[path or f"unlisted-{sha[:16]}.txt"] = text
    return reader, out


def rederive(response: Dict[str, Any], documents: Mapping[str, str],
             locations: Optional[Mapping[str, Tuple[str, str]]] = None) -> Dict[str, Any]:
    """Each presenting fact of ``response`` resolved again from the stored ``documents`` by the deterministic rules (rule
    extractor, linker, resolver and the runtime-contracts constructors; no model, no confirmation, and analysis completeness
    not consulted: what the documents' rules say the figure is). ``{slot_ref: (status, wire value | None)}``; a slot the
    documents do not yield is absent (the piecewise checks and family completeness then decide)."""
    from runtime_contracts.graph import ScopeRef, compute_snapshot_id
    from .context import _SlotResolver
    from .graph import build
    from .resolve import INCOMPLETE, resolve_events
    from .scope import RegistrationFacts, link_scope
    got = _sources_of(response, documents, locations)
    if got is None:
        return {}
    reader, regs = got
    ctx = response["context"]
    as_of = ctx.get("as_of", "")
    key = (reader.digest, tuple(sorted((r, tuple(sorted((p, hashlib.sha256(t.encode("utf-8")).hexdigest()) for p, t in d.items())))
                                       for r, d in regs.items())))
    snap = _REDERIVE_CACHE.get(key)
    if snap is None:
        facts = []
        for reg, docs in sorted(regs.items()):
            scope = next((s for s in reader.scopes if s.subject == reg), None)
            if scope is None:
                return {}
            g = build(reg, [Document(p, t) for p, t in sorted(docs.items())])
            nodes, edges, cov = g.items(scope, recorded_at="1970-01-01T00:00:00Z")
            facts.append(RegistrationFacts.from_graph(g, scope, compute_snapshot_id(scope, edges, cov, nodes)))
        try:
            snap = link_scope(reader, facts)
        except Exception:                                           # noqa: BLE001 - the documents cannot be linked: no rederivation
            return {}
        if len(_REDERIVE_CACHE) > 32:
            _REDERIVE_CACHE.clear()
        _REDERIVE_CACHE[key] = snap

    class _Rules(_SlotResolver):
        """The resolver over the rules alone, with analysis completeness not consulted."""

        def outcome(self, sid, depth=0):
            if sid in self.outcomes:
                return self.outcomes[sid]
            S = self.S
            sd, F = S.slots[sid], S.families[sid[0]]
            if S.unavailable_registrations or S.unavailable:
                out = resolve_events([], [], self.as_of)
                out.status = INCOMPLETE
            else:
                def ref(k, d):
                    return self.outcome((sid[0], k), d) if (sid[0], k) in S.slots else resolve_events([], [], self.as_of)
                out = resolve_events(sd.events, F.rules, self.as_of, doubts=sd.doubts, resolve_ref=ref, depth=depth)
            self.outcomes[sid] = out
            return out
    out: Dict[str, Any] = {}
    R = _Rules(snap, reader, as_of)
    for f in ctx.get("facts", []):
        if not isinstance(f, dict) or f.get("status") not in ("in_force", "deleted"):
            continue
        try:
            ref = X.slot_ref(f["slot"]["family"], f["slot"]["key"])
        except Exception:                                           # noqa: BLE001
            continue
        sid = snap.slot_by_ref(ref)
        if sid is None:
            continue
        family = frozenset(sha for _r, _p, sha in snap.families[sid[0]].documents)
        from .scope import FAIL_CLOSED_TAG
        if any(x.startswith(FAIL_CLOSED_TAG) for x in snap.slots[sid].partial) or \
                any(x.startswith(FAIL_CLOSED_TAG) for x in snap.families[sid[0]].partial):
            out[ref] = ("incomplete", None, family, frozenset())   # an unread reference or an unknown member: never complete
            continue
        try:
            o = R.outcome(sid)
        except Exception:                                           # noqa: BLE001
            out[ref] = ("refused", None, family, frozenset())
            continue
        seen = frozenset([e.ref for e in o.controlling] + [st.event.ref for st in o.chain] + [e.ref for e in o.superseded])
        out[ref] = (o.status, o.value, family, seen)
    return out


def rederived_problem(fact: Dict[str, Any], again: Any) -> str:
    """Why a presenting fact is not what the documents' rules give (``again``: :func:`rederive`'s entry), "" when it is."""
    from .resolve import DELETED, IN_FORCE
    status, value = again[0], again[1]
    want = {"in_force": IN_FORCE, "deleted": DELETED}.get(fact.get("status"))
    if status != want:
        return f"the stored documents' rules give {status!r}, not {fact.get('status')!r}"
    if want == IN_FORCE:
        try:
            v = TypedValue.from_dict(fact.get("value"))
        except Exception:                                           # noqa: BLE001
            return "its value cannot be read"
        if value is None or v.value_key() != value.value_key():
            return "the stored documents' rules give another value"
    return ""


def _base_titles(fact: Dict[str, Any], documents: Mapping[str, str]) -> set:
    """The titles of the agreement a fact belongs to: every evidence document's own title and the titles it names as its base."""
    out = set()
    for w in fact.get("evidence", []):
        doc = documents.get(w.get("source_version", "")) if isinstance(w, dict) else None
        if doc is None:
            continue
        inst = _extract(doc).instrument
        if not inst.base_refs and inst.title:
            out.add(T.norm_title(inst.title))
        out |= {T.norm_title(b.title) for b in inst.base_refs if b.title}
    return out - {""}


__SOURCE_LIFECYCLE_CACHE: Dict[Any, Any] = {}


def _source_lifecycle(documents: Mapping[str, str]):
    key = tuple(sorted(documents))
    got = __SOURCE_LIFECYCLE_CACHE.get(key)
    if got is None:
        if len(__SOURCE_LIFECYCLE_CACHE) > 64:
            __SOURCE_LIFECYCLE_CACHE.clear()
        got = __SOURCE_LIFECYCLE_CACHE[key] = __source_lifecycle_uncached(documents)
    return got


def __source_lifecycle_uncached(documents: Mapping[str, str]) -> List[Tuple[str, str]]:
    """Every lifecycle sentence the stored documents state, read with the runtime-contracts templates and resolved against the
    stored documents' own headings: ``(revoking document sha, target document sha)`` for each one that acts (a revocation
    revoked by another that acts does not). A voiding cycle makes every one act (the gap check then fails closed)."""
    import re as _re
    from runtime_contracts.graph.resolved import match_lifecycle, resolve_title
    heads = _source_heads(documents)
    found: List[Tuple[str, str]] = []
    for sha, doc in documents.items():
        for sent in _re.split(r"(?<=\.)\s+|\n+", doc):
            got = match_lifecycle(sent.strip())
            if got is None:
                continue
            name, g = got
            target = sha if name == "expiry" else resolve_title(g["t"], g.get("d", ""), heads)
            if target is not None:
                found.append((sha, target))
    kills = {i: [k for k, (src, _t) in enumerate(found) if k != i and found[k][1] == found[i][0] and src != found[i][0]]
             for i in range(len(found))}
    memo: Dict[int, Optional[bool]] = {}

    def acting(i: int, depth: int = 0) -> bool:
        if depth > len(found):
            return True                                             # a cycle: fail closed
        if i not in memo:
            memo[i] = not any(acting(k, depth + 1) for k in kills[i])
        return bool(memo[i])
    return [found[i] for i in range(len(found)) if acting(i)]


def _family_gap(fact: Dict[str, Any], inputs: set, documents: Mapping[str, str],
                locations: Optional[Mapping[str, Tuple[str, str]]] = None) -> bool:
    """Family membership from the SOURCE, for every fact (third #117 review HIGH-2, the A07 rule): a stored document the fact's
    own decision does not depend on withholds the fact when an acting lifecycle sentence of it (read with the templates) targets an
    instrument the fact relies on, or when it could belong to the fact's agreement (:func:`.unread.could_belong`: the same
    parties, the base by title, initials or date, one of the base's numbered clauses, or the slot's term). Only a document provably
    about another agreement is left out."""
    from . import unread as U
    cited = {w.get("source_version") for w in fact.get("evidence", []) if isinstance(w, dict)}
    named = inputs | cited
    rest = [sha for sha in documents if sha not in named]
    if not rest:
        return False
    for src, target in _source_lifecycle(documents):
        if src in rest and target in cited:
            return True
    base, base_sha = None, ""
    for sha in sorted(cited):
        doc = documents.get(sha)
        if doc is None:
            continue
        fx = _extract(doc)
        if not [b for b in fx.instrument.base_refs if b.evidence != "mention"]:
            base, base_sha = fx, sha
            break
    if base is None:
        return True                                                  # the base cannot be told: nothing is proved unrelated
    slot = fact.get("slot") or {}
    key = str(slot.get("key", ""))
    terms = {key: tuple({T.norm(str(slot.get(k, ""))) for k in ("key", "label", "term") if slot.get(k)} - {""})}
    clauses = [p.clause for p in base.provisions]
    for sha in rest:
        doc = documents[sha]
        inst = _extract(doc).instrument
        if U.never_executed(inst):
            continue
        if locations is not None and sha in locations and base_sha in locations and \
                U.foreign_by_folder(locations[sha][0], locations[base_sha][0], inst.parties, base.instrument.parties):
            continue                                                 # the scope builder's own rule (S2 intent)
        own = inst.title_span
        ok, _keys = U.could_belong(doc, inst.parties, base.instrument.title, base.instrument.parties, base.instrument.executed or "",
                                   clauses, terms, (own.start, own.end) if own is not None else None,
                                   U.is_other_base(inst, base.instrument))
        if ok:
            return True
    return False


__SOURCE_HEADS_CACHE: Dict[Any, Any] = {}


def _source_heads(documents: Mapping[str, str]):
    key = tuple(sorted(documents))
    got = __SOURCE_HEADS_CACHE.get(key)
    if got is None:
        if len(__SOURCE_HEADS_CACHE) > 64:
            __SOURCE_HEADS_CACHE.clear()
        got = __SOURCE_HEADS_CACHE[key] = __source_heads_uncached(documents)
    return got


def __source_heads_uncached(documents: Mapping[str, str]) -> Dict[str, Tuple[str, str]]:
    """Every stored document's own title and signing date, read from its text: what a lifecycle sentence may name."""
    from runtime_contracts.graph.resolved import instrument_title
    out = {}
    for sha, doc in documents.items():
        inst = _extract(doc).instrument
        if inst.title_source == "heading" and inst.title:
            out[sha] = (instrument_title(inst.title), inst.executed or "")
    return out


def lifecycle_problem(fact: Dict[str, Any], documents: Mapping[str, str]) -> str:
    """Every revocation, expiry and void step of a presenting fact re-read from the source with the runtime-contracts lifecycle
    templates: the sentence (already the stored text at its offsets) matches a template in full, the instrument it names is
    resolved against the stored documents' own headings (not the answer's), and it is the step's target, on the step's date."""
    from runtime_contracts.graph.resolved import match_lifecycle, resolve_title
    items = {w.get("ref"): w for w in fact.get("evidence", []) if isinstance(w, dict)}
    heads = None
    for st in fact.get("chain", []):
        if not isinstance(st, dict):
            continue
        it = items.get(st.get("change"))
        void = st.get("op") == "patch" and it is not None and it.get("value") is None
        if st.get("op") != "revoke" and not void:
            continue
        got = match_lifecycle(((it or {}).get("text") or {}).get("text", ""))
        if got is None:
            return "a lifecycle step's sentence matches no template"
        name, g = got
        if g.get("e") and g["e"] != st.get("effective_from", ""):
            return "a lifecycle step's date is not the one its sentence states"
        if heads is None:
            heads = _source_heads(documents)
        target = st.get("target", "")
        own = str(st.get("change", "")).split("#", 1)[0]
        if name == "expiry":
            if target != own:
                return "an expiry ends its own instrument"
            continue
        named = resolve_title(g["t"], g.get("d", ""), heads)
        if named is None:
            return "the instrument a lifecycle sentence names is not exactly one stored document"
        if name == "revocation" and not target.endswith("@" + named):
            return "the revocation's target is not the instrument its sentence names"
        if name == "void":
            parts = target.split("#")
            if len(parts) < 3 or not parts[0].endswith("@" + named) or parts[1] != g["n"]:
                return "the void patch's target is not the paragraph its sentence names"
        if name == "void_revocation" and not any(
                isinstance(o, dict) and o.get("change") == target and o.get("op") == "revoke" and
                str(o.get("target", "")).endswith("@" + named) for o in fact.get("chain", [])):
            return "the withdrawn revocation is not the one its sentence names"
    return ""
