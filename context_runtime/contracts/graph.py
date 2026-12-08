"""From verified facts to ``x-contracts`` graph items (runtime-contracts v0.3.19) in one ``session_document`` scope.

:func:`build` runs the whole pure pipeline for one document set: extract each document (cached by content digest), link the set,
verify every item, admit proposals, and return a :class:`ContractGraph`. :meth:`ContractGraph.items` turns it into nodes, edges
and coverage records; every node and edge passes ``x_contracts.check_node`` / ``check_edge`` before it is returned, and every
edge carries graph ``Provenance`` whose evidence span is the verbatim text it was read from.

States on the graph (decided by :mod:`context_runtime.activation`): a ``verified_rule`` item is written ACTIVE with a ``rule``
extractor; a model proposal (``verified_model`` or ``proposed``) is written DISABLED with the proposer's ``model`` extractor, and
ACTIVE only after a named person accepted it under its current binding (D-A7); a refuted item is not written. Ambiguous targets and memberships are written as ``core.unknown``
edges to every candidate, which a closure never follows. Coverage is recorded per document version and relation type:
``partial`` when the document was not read in full.
"""
from __future__ import annotations

import unicodedata

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from runtime_contracts.canonical import content_hash
from runtime_contracts.graph import (CoverageRecord, CoverageStatus, Edge, EvidenceSpan, Extractor, ExtractorKind,
                                     ItemStatus, Node, Provenance, ScopeRef)
from runtime_contracts.graph import x_contracts as X
from runtime_contracts.graph.typed_value import TypedValue

from . import text as T
from .extract import extract_document, one_dollar, reading_dollar
from .link import LinkPolicy, Linked, derived_inputs, family_dollars, link, offer_view, slot_of_assertion
from .model import RULE_EXTRACTOR_ID, RULE_EXTRACTOR_VERSION, Document, DocumentFacts, Span
from ..activation import contract_item_status, is_active_status
from .confirm import ConfirmationStore, accepted_reading, same_reading, shown_for
from .proposals import ProposalOutcome, RelationProposer, SentenceOutcome, admit, candidates_of, classify, slot_options
from .verify import PROPOSED, VERIFIED_MODEL, VERIFIED_RULE, VerifiedAssertion, VerifiedChange, verify_linked

RULE_EXTRACTOR = Extractor(ExtractorKind.RULE, RULE_EXTRACTOR_ID, RULE_EXTRACTOR_VERSION)
#: The statuses of :mod:`context_runtime.activation`: a verified rule item, and an item that is not active.
ACTIVE_RULE = contract_item_status(ExtractorKind.RULE, verified=True)
INACTIVE = contract_item_status(ExtractorKind.RULE, verified=False)
#: Relation types whose coverage a document version records.
COVERED_RELATIONS: Tuple[str, ...] = X.RELATION_TYPES + ("core.defines", "core.condition_of", "core.unknown")


class FactsCache:
    """Per-document extraction results keyed by (path, content digest): re-indexing re-reads only changed documents."""

    def __init__(self, limit: int = 10_000) -> None:
        self._d: Dict[Tuple[str, str], DocumentFacts] = {}
        self.limit = limit
        self.extracted: List[str] = []           # paths extracted (not served from the cache) by the last ``facts`` call

    def facts(self, docs: Sequence[Document], dollars: Optional[Dict[str, str]] = None) -> List[DocumentFacts]:
        """``dollars``: per path, the currency its bare ``$`` stands for (:func:`.link.family_dollars`)."""
        self.extracted = []
        out = []
        live = set()
        for d in docs:
            cur = (dollars or {}).get(d.path)
            k = (d.path, d.sha256) if cur is None else (d.path, d.sha256, cur)
            live.add(k)
            f = self._d.get(k)
            if f is None:
                f = extract_document(d, dollar=cur)
                self.extracted.append(d.path)
                if f.cacheable:                # a result cut by the wall-clock watchdog is never kept
                    self._d[k] = f
            out.append(f)
        for k in [k for k in self._d if k not in live]:      # a removed or replaced version is forgotten
            del self._d[k]
        return out


@dataclass
class ContractGraph:
    registration_id: str
    documents: Dict[str, Document]
    linked: Linked
    assertions: List[VerifiedAssertion]
    changes: List[VerifiedChange]
    proposals: List[ProposalOutcome] = field(default_factory=list)
    skipped_documents: List[Tuple[str, str]] = field(default_factory=list)
    sentence_outcomes: List[SentenceOutcome] = field(default_factory=list)   # P5: what each offered sentence did
    confirmations: Optional[ConfirmationStore] = None

    def confirmation_of(self, o: ProposalOutcome):
        """The accepted confirmation of this model reading, or None."""
        if self.confirmations is None:
            return None
        shown = shown_for(o, self.linked, lambda q: (self.registration_id, q, self.documents[q].sha256),
                          lambda q: content_hash({"text": self.documents[q].text}))
        if shown is None:
            return None
        from .verify import VERIFIER_VERSION
        return accepted_reading(self.confirmations, shown, {p: d.sha256 for p, d in self.documents.items()}, VERIFIER_VERSION)

    def confirmed(self, o: ProposalOutcome) -> bool:
        """A person accepted this model proposal under its current binding (D-A7), as :meth:`confirmation_of` decides."""
        return self.confirmation_of(o) is not None

    # -- views ----------------------------------------------------------------------------------------------------
    def verified_assertions(self) -> List[VerifiedAssertion]:
        return [a for a in self.assertions if a.state == VERIFIED_RULE]

    def verified_changes(self) -> List[VerifiedChange]:
        return [c for c in self.changes if c.state == VERIFIED_RULE]

    def refuted(self) -> List[object]:
        return [x for x in [*self.assertions, *self.changes] if x.state not in (VERIFIED_RULE, PROPOSED)] + \
            [p for p in self.proposals if p.state not in (PROPOSED, VERIFIED_MODEL)]

    def target_lines(self, c: VerifiedChange) -> List[Tuple[str, int]]:
        """(path, 1-based line) of what a verified change changes: every other statement of its slot in the family (assertions and
        earlier verified changes), the changed change, or the first line of the changed instrument."""
        def line(path: str, pos: int) -> int:
            return self.documents[path].text.count("\n", 0, pos) + 1
        out: List[Tuple[str, int]] = []
        if c.target_kind == "slot":
            for a in self.verified_assertions():
                if a.family == c.family and a.key == c.target_key and a.path != c.path:
                    out.append((a.path, line(a.path, a.span.start)))
            for o in self.verified_changes():
                if o.family == c.family and o.target_kind == "slot" and o.target_key == c.target_key and o.path != c.path:
                    out.append((o.path, line(o.path, o.change.span.start)))
        elif c.target_kind == "change":
            t = self.linked.facts[c.target_path].changes[c.target_index]
            out.append((c.target_path, line(c.target_path, t.span.start)))
        elif c.target_kind == "instrument":
            out.append((c.target_path, 1))
        return sorted(set(out))

    # -- graph items -----------------------------------------------------------------------------------------------
    def items(self, scope: ScopeRef, *, recorded_at: Optional[str] = None) -> Tuple[List[Node], List[Edge], List[CoverageRecord]]:
        return _Builder(self, scope, recorded_at or _now()).run()


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def build(registration_id: str, documents: Iterable[Document], *, proposer: Optional[RelationProposer] = None,
          cache: Optional[FactsCache] = None, policy: Optional[LinkPolicy] = None,
          confirmations: Optional[ConfirmationStore] = None) -> ContractGraph:
    """Extract, link and verify one document set (one registration). Pure apart from the optional cache and proposer.

    A sentence proposer (one with ``read``, the P5 model proposer) goes through the same gate as the reader-scope linker
    (:func:`.proposals.classify`): only proposals of sentences it admits cleanly are kept, never those of a document that
    addresses a reader, of a low-confidence or conflicting reading. A proposer with only ``propose`` is verified by
    :func:`.proposals.admit`. Either way a model item is written inactive unless a person accepted it (``confirmations``)."""
    docs: Dict[str, Document] = {}
    skipped: List[Tuple[str, str]] = []
    for d in documents:
        if "@" in d.path or not d.path.strip() or d.path != d.path.strip():
            skipped.append((d.path, "path cannot form an instrument ref"))
            continue
        docs[d.path] = d
    ordered = [docs[p] for p in sorted(docs)]
    cache = cache or FactsCache()
    facts = cache.facts(ordered)
    L = link(facts, policy)
    dollars = family_dollars(L)
    if dollars:
        # a bare "$" is read as the one dollar currency its family states; the family is linked again with those values
        facts = cache.facts(ordered, dollars)
        L = link(facts, policy)
    with reading_dollar(one_dollar(L.facts.values())):
        a, c = verify_linked(docs, L)
    outcomes: List[ProposalOutcome] = []
    sentence_outcomes: List[SentenceOutcome] = []
    V = offer_view(L)                    # what the proposer and its verifier read (:func:`.link.offer_view`)
    if proposer is not None and callable(getattr(proposer, "read", None)):
        cands = candidates_of(V, docs)
        flat = [x for fam in sorted(cands) for x in cands[fam]]
        slots = {fam: slot_options(V, fam) for fam in cands}
        titles = {p: (L.facts[p].instrument.title, L.facts[p].instrument.kind) for p in L.facts}
        readings = list(proposer.read(docs, flat, slots, titles)) if flat else []
        sentence_outcomes = classify(flat, readings, docs, V)
        outcomes = [o for so in sentence_outcomes if so.verdict == "mapped" for o in so.verified]
    elif proposer is not None:
        outcomes = admit(proposer.propose(ordered, V), docs, V)
    return ContractGraph(registration_id, docs, L, a, c, outcomes, skipped, sentence_outcomes, confirmations)


# ------------------------------------------------------------------------------------------------ builder
class _Builder:
    def __init__(self, g: ContractGraph, scope: ScopeRef, recorded_at: str) -> None:
        self.g, self.scope, self.at = g, scope, recorded_at
        self.nodes: Dict[str, Node] = {}
        self.edges: Dict[str, Edge] = {}
        self.inst: Dict[str, str] = {}
        self.fam: Dict[str, str] = {}
        self.doc_hash = {p: content_hash({"text": d.text}) for p, d in g.documents.items()}

    # nodes and edges ----------------------------------------------------------------------------------------------
    def node(self, ref: str, node_type: str, label: str, value: Optional[TypedValue] = None,
             status: ItemStatus = ACTIVE_RULE) -> str:
        if ref not in self.nodes:
            # a node's label is display text: a document's tabs and newlines become single spaces (never a refusal)
            label = " ".join("".join(" " if (ch.isspace() or unicodedata.category(ch) in ("Cc", "Cf")) else ch
                                     for ch in label).split())
            n = Node(ref, node_type, self.scope, self.at, label[:500], status, value)
            X.check_node(n)
            self.nodes[ref] = n
        elif is_active_status(status) and not is_active_status(self.nodes[ref].status):
            old = self.nodes[ref]
            self.nodes[ref] = Node(old.ref, old.node_type, old.scope, old.recorded_at, old.label, status, old.value)
        return ref

    def edge(self, rel: str, src: str, dst: str, span: Span, extractor: Extractor = RULE_EXTRACTOR,
             status: ItemStatus = ACTIVE_RULE, confidence: str = "1") -> None:
        prov = Provenance(self.g.registration_id, span.sha256, self.doc_hash[span.path],
                          EvidenceSpan.of_quote(span.locator, span.quote), extractor, confidence, self.at, self.scope)
        e = Edge(rel, src, dst, prov, status)
        X.check_edge(e, self.nodes[src], self.nodes[dst])
        self.edges.setdefault(e.id, e)

    # refs -----------------------------------------------------------------------------------------------------------
    def instrument(self, path: str) -> str:
        if path not in self.inst:
            f = self.g.linked.facts[path]
            ref = X.instrument_ref(self.g.registration_id, path, f.sha256)
            self.inst[path] = self.node(ref, f"x-contracts.instrument.{f.instrument.kind}", f.instrument.title)
        return self.inst[path]

    def family(self, base_path: str) -> str:
        if base_path not in self.fam:
            i = self.g.linked.facts[base_path].instrument
            ref = X.family_ref(self.instrument(base_path), [T.norm(p) for p in i.parties], i.executed)
            self.fam[base_path] = self.node(ref, "x-contracts.family", i.title)
        return self.fam[base_path]

    def provision(self, path: str, clause: str, span: Span, caption: str = "", status: ItemStatus = ACTIVE_RULE) -> str:
        ref = X.provision_ref(self.instrument(path), clause)
        new = ref not in self.nodes
        self.node(ref, "x-contracts.provision", f"{clause} {caption}".strip(), status=status)
        if new:
            self.edge(X.PART_OF, ref, self.instrument(path), span, status=status)
        return ref

    def provision_of(self, path: str, clause: str, status: ItemStatus = ACTIVE_RULE) -> str:
        f = self.g.linked.facts[path]
        pr = next(p for p in f.provisions if p.clause == clause)
        return self.provision(path, clause, pr.span, pr.caption, status)

    def slot(self, family_base: str, key: str, label: str, status: ItemStatus = ACTIVE_RULE) -> str:
        return self.node(X.slot_ref(self.family(family_base), key), "x-contracts.slot", label, status=status)

    def change_ref(self, path: str, index: int) -> str:
        c = self.g.linked.facts[path].changes[index]
        return f"{X.provision_ref(self.instrument(path), c.clause)}#c{index}"

    # run ------------------------------------------------------------------------------------------------------------
    def run(self) -> Tuple[List[Node], List[Edge], List[CoverageRecord]]:
        L = self.g.linked
        for path, m in sorted(L.memberships.items()):
            f = L.facts[path]
            inst, fam = self.instrument(path), self.family(m.family)
            span = m.span if m.span is not None and m.span.path == path else (f.instrument.title_span or f.instrument.executed_span)
            if span is not None:
                self.edge(X.INSTRUMENT_OF, inst, fam, span)
            if path == m.family and f.instrument.parties_span is not None:
                for p in f.instrument.parties:
                    pref = self.node(X.party_ref(T.norm(p)), "x-contracts.party", p)
                    self.edge(X.PARTY_TO, pref, fam, f.instrument.parties_span)
            for t in f.terms:
                prov = self.provision_of(path, t.clause)
                tref = self.node(X.term_ref(fam, T.slot_key_of(t.term)), "x-contracts.term", t.term)
                self.edge("core.defines", prov, tref, t.span)
        for u in L.unknown_memberships:
            if u.candidates and L.facts[u.path].instrument.is_executed:
                inst = self.instrument(u.path)
                sp = L.facts[u.path].instrument.title_span
                for b in u.candidates:
                    if sp is not None:
                        self.edge("core.unknown", inst, self.family(b), sp)
        self._assertions()
        self._changes()
        self._effects_conditions()
        self._precedence_registers()
        coverage = self._coverage()
        return (sorted(self.nodes.values(), key=lambda n: n.ref), sorted(self.edges.values(), key=lambda e: e.id), coverage)

    def _assertions(self) -> None:
        items = [(a, RULE_EXTRACTOR, ACTIVE_RULE, "1") for a in self.g.verified_assertions()]
        items += [(o.assertion, o.proposal.proposer, contract_item_status(ExtractorKind.MODEL, verified=True, confirmed=False),
                   o.proposal.confidence)
                  for o in self.g.proposals if o.state in (PROPOSED, VERIFIED_MODEL) and o.assertion is not None]
        counts: Dict[str, int] = {}
        for a, ex, st, conf in items:
            asr = a.assertion
            prov = self.provision_of(a.path, asr.clause, st)
            k = counts[prov] = counts.get(prov, 0) + 1
            ref = self.node(f"{prov}#a{k}" if ex.kind is ExtractorKind.RULE else f"{prov}#pa{asr.span.start}", "x-contracts.assertion",
                            asr.span.quote[:200], asr.value, st)
            slot = self.slot(a.family, a.key, asr.label, st)
            self.edge(X.ASSERTS, ref, slot, asr.span, ex, st, conf)
            self.edge(X.MADE_BY, ref, prov, asr.span, ex, st, conf)
        # a derived figure depends on the slots its statement names (closure follows core.derived_from, forward)
        for fam, key, inp, asr in derived_inputs(self.g.linked):
            info = self.g.linked.slots.get(fam, {})
            if key in info and inp in info:
                self.edge("core.derived_from", self.slot(fam, key, key), self.slot(fam, inp, inp), asr.span)

    def _changes(self) -> None:
        L = self.g.linked
        done: Set[Tuple[str, int]] = set()
        for v in self.g.verified_changes():
            self._change(v, RULE_EXTRACTOR, ACTIVE_RULE, "1")
            done.add((v.path, v.index))
        for o in self.g.proposals:
            if o.state in (PROPOSED, VERIFIED_MODEL) and o.change is not None:
                c = self.g.confirmation_of(o)
                if c is not None:
                    # D-A7 (runtime-contracts traversable): a confirmed relationship is the confirming person's edge, its
                    # provenance naming the record (binding and signature); the model's own edge stays disabled
                    person = Extractor(ExtractorKind.HUMAN, f"confirmation:{c.binding}", c.signature_ref or "unsigned")
                    self._change(o.change, person, ACTIVE_RULE, "1")
                st = contract_item_status(o.proposal.proposer.kind, verified=True, confirmed=False)
                self._change(o.change, o.proposal.proposer, st, o.proposal.confidence)
        for u in L.unresolved:    # a target that is ambiguous, or that failed a check: core.unknown to every candidate that exists
            if not u.candidates:
                continue
            fam = L.family_of(u.path)
            if fam is None:
                continue
            c = L.facts[u.path].changes[u.index]
            cands = []
            for cand in u.candidates:
                if cand.startswith("slot:"):
                    cands.append(self.slot(fam, cand[5:], cand[5:]))
                elif cand.startswith("change:"):
                    p, i = cand[7:].rsplit("#", 1)
                    if (p, int(i)) in done:
                        cands.append(self.change_ref(p, int(i)))
                elif "#" in cand:
                    p, clause = cand.rsplit("#", 1)
                    if p in self.inst or L.family_of(p) == fam:
                        key = next((slot_of_assertion(L, p, a.key, a.clause) for a in L.facts[p].assertions if a.clause == clause), None)
                        if key is not None:
                            cands.append(self.slot(fam, key, key))
            if not cands:
                continue
            ref = self._change_node(u.path, u.index, c, INACTIVE)
            for cand in cands:
                if cand in self.nodes:
                    self.edge("core.unknown", ref, cand, c.span, RULE_EXTRACTOR, ACTIVE_RULE)

    def _change_node(self, path: str, index: int, c, status: ItemStatus) -> str:
        prov = self.provision_of(path, c.clause, status)
        ref = f"{prov}#c{index}" if index >= 0 else f"{prov}#pc{-1 - index}"
        value = c.value if c.op in ("set", "relative", "patch") else None
        return self.node(ref, f"x-contracts.change.{c.op}", c.span.quote[:200], value, status)

    def _change(self, v: VerifiedChange, ex: Extractor, st: ItemStatus, conf: str) -> None:
        c = v.change
        ref = self._change_node(v.path, v.index, c, st)
        prov = self.provision_of(v.path, c.clause, st)
        if v.target_kind == "slot":
            dst = self.slot(v.family, v.target_key, c.target.label or v.target_key, st)
        elif v.target_kind == "change":
            t = self.g.linked.facts[v.target_path].changes[v.target_index]
            dst = self._change_node(v.target_path, v.target_index, t, ACTIVE_RULE)
        else:
            dst = self.instrument(v.target_path)
        self.edge(X.CHANGES, ref, dst, c.span, ex, st, conf)
        self.edge(X.MADE_BY, ref, prov, c.span, ex, st, conf)
        if v.ref_key and c.ref is not None:
            self.edge(X.REFERS_TO, ref, self.slot(v.family, v.ref_key, c.ref.label or v.ref_key, st), c.span, ex, st, conf)
        for k, cond in enumerate(c.conditions):          # what the change waits for: a condition no document states as met
            cref = self.node(f"{ref}#k{k}", "x-contracts.condition", cond.quote[:200], status=st)
            self.edge("core.condition_of", cref, ref, cond, ex, st, conf)

    def _effects_conditions(self) -> None:
        L = self.g.linked
        verified = {(v.path, v.index) for v in self.g.verified_changes()}
        satisfied = {(cl.path, cl.index): cl for cl in L.conditions}
        for path in sorted(L.memberships):
            f = L.facts[path]
            inst = self.instrument(path)
            eff_refs: Dict[int, str] = {}
            for i, e in enumerate(f.effects):
                if e.applies_to >= 0:
                    if (path, e.applies_to) not in verified:
                        continue
                    owner = self.change_ref(path, e.applies_to)
                else:
                    owner = inst
                ref = self.node(f"{owner}#e{i}", f"x-contracts.effect.{e.kind}", e.span.quote[:200], e.value)
                eff_refs[i] = ref
                self.edge(X.EFFECTIVE, ref, owner, e.span)
                if e.kind == "after" and e.counts_from == "signature":
                    self.edge(X.COUNTS_FROM, ref, inst, e.span)
            for ci, cond in enumerate(f.conditions):
                if cond.effect not in eff_refs:
                    continue
                link_ = satisfied.get((path, ci))
                value = None
                if link_ is not None:
                    s = L.facts[link_.notice].satisfactions[link_.satisfaction]
                    value = TypedValue.of_date(s.date, raw=s.date_span.quote)
                cref = self.node(f"{inst}#k{ci}", "x-contracts.condition", cond.title, value)
                self.edge("core.condition_of", cref, eff_refs[cond.effect], cond.span)
                e = f.effects[cond.effect]
                if e.kind == "after" and T.norm_title(e.counts_from) == T.norm_title(cond.title):
                    self.edge(X.COUNTS_FROM, eff_refs[cond.effect], cref, cond.span)
                if link_ is not None:
                    s = L.facts[link_.notice].satisfactions[link_.satisfaction]
                    self.edge(X.SATISFIES, self.provision_of(link_.notice, s.clause), cref, s.span)

    def _precedence_registers(self) -> None:
        L = self.g.linked
        for pl in L.precedences:
            f = L.facts[pl.path]
            pr = f.precedences[pl.index]
            fam = self.family(L.memberships[pl.path].family)
            ref = self.node(f"{self.instrument(pl.path)}#p{pl.index}", f"x-contracts.precedence.{pr.kind}", pr.span.quote[:200])
            self.edge(X.GOVERNS, ref, fam, pr.span)
            if pr.kind == "ranked" and pl.higher and pl.lower:
                self.edge(X.RANKS_HIGHER, ref, self.instrument(pl.higher), pr.span)
                self.edge(X.RANKS_LOWER, ref, self.instrument(pl.lower), pr.span)
        for r in L.registers:
            if L.family_of(r.instrument) is None:
                continue
            e = L.facts[r.path].register_entries[r.index]
            self.edge(X.LISTED_IN_REGISTER, self.provision_of(r.path, e.clause), self.instrument(r.instrument), e.span)

    def _coverage(self) -> List[CoverageRecord]:
        out = []
        for path in sorted(self.g.documents):
            f = self.g.linked.facts.get(path)
            if f is None:
                continue
            unread = any(u[0] == path for u in self.g.linked.unread_statements)
            status = CoverageStatus.PARTIAL if (f.partial_reasons or unread) else CoverageStatus.COMPLETE
            for rel in COVERED_RELATIONS:
                out.append(CoverageRecord(self.g.registration_id, f.sha256, rel, status))
        return out


def now_iso(clock: Optional[Callable[[], datetime]] = None) -> str:
    return (clock or (lambda: datetime.now(timezone.utc)))().astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
