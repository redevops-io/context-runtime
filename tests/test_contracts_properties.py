"""Property tests of the contract-facts extractor over seeded synthetic families (``contracts_synth``).

Invariants at the extractor level (the audit's numbering):

* precision: every verified change and assertion of a family is one the generator wrote, with its slot, operation and value;
  recall: every change the generator wrote in a supported form is verified (it never guesses one that is ambiguous);
* I3 / I14: documents of no family or of another family (same captions, same values, other parties; an unexecuted draft; a note
  that says "from now on the fee is ...") never join the family and never change its items: adding them leaves them identical;
* I4: a by-name change whose caption two clauses share is unresolved, with ``core.unknown`` edges to every candidate;
* I7: the items do not depend on the order the documents are given in;
* I8: paraphrases of one change give the same slot, operation and value, or are unresolved;
* I15: every edge's evidence span re-grounds verbatim in its document version;
* I18: a model-proposed item is never written active.

``CONTRACT_PROPERTY_FAMILIES`` sets the number of families (default 2000; a nightly run can set 20000).
"""
from __future__ import annotations

import os
import random
import re

import pytest
from graph_require import require

require("runtime_contracts.graph.x_contracts")

from contracts_synth import make_family  # noqa: E402
from runtime_contracts.graph import Extractor, ItemStatus, ScopeKind, ScopeRef  # noqa: E402
from runtime_contracts.graph.typed_value import Comparison, compare, parse_duration, parse_money  # noqa: E402

from context_runtime.contracts import Document, ProposedRelation, build  # noqa: E402

N = int(os.environ.get("CONTRACT_PROPERTY_FAMILIES", "2000"))
SCOPE = ScopeRef("t1", ScopeKind.SESSION_DOCUMENT, "reg-1")
AT = "2026-12-06T00:00:00Z"


def _tv(s):
    for fn in (parse_money, parse_duration):
        try:
            return fn(s)
        except Exception:                                       # noqa: BLE001
            continue
    return None


def _build(fam, extra=()):
    return build("reg-1", [Document(p, t) for p, t in [*fam.docs.items(), *extra]])


def _family_items(g, base):
    a = sorted((x.path, x.key, x.value.value_key()) for x in g.verified_assertions() if x.family == base)
    c = sorted((x.path, x.change.op, x.target_key, x.target_path, x.change.value.value_key() if x.change.value else None)
               for x in g.verified_changes() if x.family == base)
    return a, c


@pytest.mark.parametrize("chunk", range(4))
def test_precision_and_recall_on_generated_families(chunk):
    for seed in range(chunk, N, 4):
        fam = make_family(seed, ambiguous=seed % 5 == 0)
        g = _build(fam)
        L = g.linked
        assert all(L.family_of(p) == fam.base for p in fam.members), seed
        assert all(L.family_of(p) != fam.base for p in fam.noise), seed            # I3 / I14
        expected = {(e.path, e.op) for e in fam.changes}
        for c in g.verified_changes():
            if c.family != fam.base:
                assert c.path not in fam.members, seed
                continue
            assert (c.path, c.change.op) in expected or (c.change.form == "caption_ref"), (seed, c.change.span.quote)
        for e in fam.changes:
            hit = [c for c in g.verified_changes() if c.path == e.path and c.change.op == e.op and
                   (c.target_path == e.target_path if e.op == "patch" else c.target_key == e.key)]
            assert len(hit) == 1, (seed, e)
            v = hit[0].change.value
            if e.op == "relative":
                assert v.amount == e.value
            elif e.value is not None:
                assert compare(v, _tv(e.value)) is Comparison.EQUAL, (seed, e, v)
        for path, _frag in fam.unresolved:                                             # I4
            assert not [c for c in g.verified_changes() if c.path == path], seed
        for a in g.verified_assertions():
            if a.family == fam.base and a.path == fam.base and a.key in fam.values:
                assert compare(a.value, _tv(fam.values[a.key])) is Comparison.EQUAL, seed


def test_adding_unrelated_documents_changes_nothing_in_the_family():
    for seed in range(0, N, 3):
        fam = make_family(seed, noise=False)
        clean = _family_items(_build(fam), fam.base)
        noisy = make_family(seed, noise=True)
        assert _family_items(_build(noisy), noisy.base) == clean, seed


def test_document_order_does_not_matter():
    for seed in range(0, min(N, 120), 2):
        fam = make_family(seed, ambiguous=seed % 4 == 0)
        docs = [Document(p, t) for p, t in fam.docs.items()]
        n1, e1, c1 = build("reg-1", docs).items(SCOPE, recorded_at=AT)
        random.Random(seed).shuffle(docs)
        n2, e2, c2 = build("reg-1", docs).items(SCOPE, recorded_at=AT)
        assert [n.id for n in n1] == [n.id for n in n2] and [e.id for e in e1] == [e.id for e in e2] and c1 == c2


PARAPHRASES = [   # (sentence, read by a rule)
    ("The Monthly Fee is varied from USD 13,600 to USD 9,000.", True),
    ("The Monthly Fee is amended to read USD 9,000 in the Agreement.", True),
    ("Notwithstanding anything to the contrary in the Agreement, the Monthly Fee shall be USD 9,000.", True),
    ("Section 2.1 is revised so that the operative figure is USD 9,000.", True),
    ("In Section 2.1, the figure USD 13,600 is replaced by USD 9,000.", True),
    ("The amount stated in Section 2.1 is changed to USD 9,000.", True),
    ("Section 2.1 (Monthly Fee) is amended by deleting \"USD 13,600\" and replacing it with \"USD 9,000\".", True),
    ("The monthly service charge is amended to read USD 9,000.", False),                 # synonym: unresolved
    ("The Monthly Fee will be USD 9,000 from next year, we expect.", False),              # no rule reads it
    ("Section 2.1 is revised so that the operative figure is USD 9,000 or USD 8,000.", False),   # two figures: no value
    ("The Monthly Fee is varied from USD 12,000 to USD 9,000.", False),                  # the old value is not the clause's
]
BASE = ("SUPPLY AGREEMENT between Alder Systems Ltd and Brook Logistics Inc, made on 3 March 2023.\n\n"
        "2.1 MONTHLY FEE: Customer shall pay Supplier a Monthly Fee of USD 13,600 each month.\n")


@pytest.mark.parametrize("sentence,read", PARAPHRASES)
def test_paraphrases_give_the_same_change_or_none(sentence, read):
    amend = ("AMENDMENT NO. 1 between Alder Systems Ltd and Brook Logistics Inc, dated 2023-06-01.\n\n"
             "WHEREAS the parties are bound by the Supply Agreement made on 3 March 2023 and now agree as follows.\n\n1. " + sentence)
    g = build("reg-1", [Document("base.txt", BASE), Document("a.txt", amend)])
    got = [(c.change.op, c.target_key, c.change.value.amount_minor) for c in g.verified_changes() if c.path == "a.txt"]
    assert got == ([("set", "monthly fee", 900000)] if read else []), got              # I8: never a different value


def test_every_edge_regrounds_in_its_document():
    for seed in range(0, min(N, 60)):
        fam = make_family(seed, ambiguous=seed % 3 == 0)
        g = _build(fam)
        nodes, edges, _ = g.items(SCOPE, recorded_at=AT)
        for e in edges:                                                                    # I15
            path, start, end = re.fullmatch(r"(.+)#c(\d+)-(\d+)", e.provenance.evidence_span.locator).groups()
            doc = g.documents[path]
            assert e.provenance.source_version == doc.sha256 and e.provenance.source_id == "reg-1"
            assert e.provenance.evidence_span.matches(doc.text[int(start):int(end)]), (seed, e.relation_type)
        unknown = [e for e in edges if e.relation_type == "core.unknown"]
        if fam.unresolved:
            assert unknown, seed                                                           # I4: candidates are recorded


class _Proposer:
    """A fake model: proposes the base's fee clause as an assertion, a correct change, a wrong-span change and a value that is
    not in its span."""

    def __init__(self, fam):
        self.fam = fam

    def propose(self, documents, linked):
        ex = Extractor("model", "fake-model", "0")
        out = []
        for d in documents:
            m = re.search(r"is varied from (USD [\d,]+|\d+ \w+) to (USD [\d,]+|\d+ \w+)\.", d.text)
            if m:
                s = d.text.rfind("\n", 0, m.start()) + 1
                cap = re.search(r"The (.+?) is varied", d.text[s:m.end()]).group(1)
                out.append(ProposedRelation(d.path, "change", s, m.end(), d.text[s:m.end()], cap, ex, "set", m.start(2), m.end(2)))
                out.append(ProposedRelation(d.path, "change", s, m.end(), "not the text", cap, ex, "set", m.start(2), m.end(2)))
                out.append(ProposedRelation(d.path, "change", s, m.end(), d.text[s:m.end()], cap, ex, "set", s, s + 3))
        return out


def test_proposals_are_verified_and_only_the_verifier_activates_them():
    for seed in range(0, min(N, 80)):
        fam = make_family(seed, forms=["varied"])
        g = build("reg-1", [Document(p, t) for p, t in fam.docs.items()], proposer=_Proposer(fam))
        states = {o.state for o in g.proposals}
        assert "refuted" in states and states & {"proposed", "verified_model"}, (seed, [(o.state, o.reasons) for o in g.proposals])
        nodes, edges, _ = g.items(SCOPE, recorded_at=AT)
        model_edges = [e for e in edges if e.provenance.extractor.kind.value == "model"]
        verified = {o.proposal.quote for o in g.proposals if o.state == "verified_model"}
        proposed = {o.proposal.quote for o in g.proposals if o.state == "proposed"}
        # I18 (P5): a model edge is ACTIVE only when the verifier passed it with target evidence; otherwise DISABLED
        for e in model_edges:
            assert any(e.provenance.evidence_span.matches(q) for q in (verified if e.status is ItemStatus.ACTIVE else proposed)), seed
        for o in g.proposals:
            if o.proposal.quote == "not the text":
                assert o.state == "refuted" and "span_does_not_reground" in o.reasons
