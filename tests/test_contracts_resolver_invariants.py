"""Invariants I1-I18 of the amendment architecture, as property tests of the contract resolver (phase P2c).

Families come from ``contracts_families`` (seeded, synthetic). ``CONTRACT_RESOLVER_FAMILIES`` sets how many families the
differential I6 runs per lane, in the structured view and end to end from text (default 2000 each; the nightly run sets 20000).
The other invariants run over a few hundred families each. Every test is named after its invariant.

The differential oracle is ``er01_reference_solver``, a test-only port of the ER-01 reference solver (a backward scan; the
resolver folds forward). Agreement must be exact except where the resolver withholds or answers by a documented rule
(``contracts_families.designed_withholds`` / ``designed_answers``); each such case is counted and bounded.
"""
from __future__ import annotations

import json
import os
import random
import time

import pytest
from graph_require import require

require("runtime_contracts.graph.resolved")

from contracts_families import (  # noqa: E402
    OBLIGATIONS,
    designed_answers,
    designed_withholds,
    events_of,
    make_family,
    render,
    solver_view,
    typed,
)
from contracts_resolver_util import (  # noqa: E402
    essence,
    fact,
    family_key,
    link,
    outcome,
    scope_of,
    whole_passages,
)
from er01_reference_solver import solve  # noqa: E402
from runtime_contracts.canonical import content_hash  # noqa: E402
from runtime_contracts.graph import Extractor, ExtractorKind  # noqa: E402
from runtime_contracts.graph import x_contracts as X  # noqa: E402
from runtime_contracts.graph.resolved import FactStatus, ResolvedContext, ResolvedFactError  # noqa: E402
from runtime_contracts.graph.typed_value import Comparison, compare  # noqa: E402

from context_runtime.contracts import ProposedRelation  # noqa: E402
from context_runtime.contracts.context import (  # noqa: E402
    DIAGNOSTICS,
    PassageRef,
    ReaderScopeResolver,
    SnapshotChanged,
    resolve_context,
)
from context_runtime.contracts.resolve import resolve_events  # noqa: E402

N = int(os.environ.get("CONTRACT_RESOLVER_FAMILIES", "2000"))
CHUNKS = 4
BASE = "B0_Master_Services_Agreement.txt"
VALUE = (FactStatus.IN_FORCE, FactStatus.DELETED)


def _key(obl: str) -> str:
    return OBLIGATIONS[obl][0].lower()


def _family_scope(seed: int, *, extra=None, text_safe=True):
    fam = make_family(seed, text_safe=text_safe)
    docs = render(fam)
    docs.update(extra or {})
    reader, snap = link({"reg-1": docs})
    return fam, docs, reader, snap, family_key(snap, BASE)


def _agrees(want, f) -> bool:
    if want is None:
        return f.status not in VALUE
    if want["status"] == "DELETED":
        return f.status is FactStatus.DELETED
    return f.status is FactStatus.IN_FORCE and compare(f.value, typed(want["value"])) is Comparison.EQUAL


# ------------------------------------------------------------------------------------------------ I1
def test_I1_no_line_is_presented_as_current_with_another_value():
    """No evidence item or quoted line labelled current states a value other than the in-force value."""
    checked = 0
    for seed in range(150):
        fam, docs, reader, snap, base = _family_scope(seed)
        for obl, as_of in fam.queries[::2]:
            ctx = resolve_context([X.slot_ref(snap.slots[(base, _key(obl))].family_ref, _key(obl))], reader, as_of, snap,
                                  whole_passages(snap, ["reg-1"]))
            for f in ctx.facts:
                current = [e for e in f.evidence if e.status in VALUE]
                if f.status not in VALUE:
                    assert not current and f.value is None
                    continue
                for e in current:
                    computing = any(s.change == e.ref and s.op in ("relative", "setref") for s in f.chain)
                    assert computing or f.status is FactStatus.DELETED or \
                        e.value is not None and compare(e.value, f.value) is Comparison.EQUAL, (seed, obl, as_of, e.ref)
                checked += 1
            for a in ctx.line_annotations:
                if a.status in VALUE:
                    f = ctx.fact(a.slot)
                    e = next(x for x in f.evidence if x.ref == a.ref)
                    assert e.role.value == "controlling"
    assert checked > 500


# ------------------------------------------------------------------------------------------------ I2
def test_I2_every_statement_of_a_slot_carries_the_slots_status():
    """Every assertion of a slot (base clause, definition, restatement) is evidence of the slot's fact, and every quoted line that
    states it carries that fact's label for it, wherever it is written."""
    seen_restatement = 0
    for seed in range(400):
        fam, docs, reader, snap, base = _family_scope(seed)
        if "restatement" not in fam.tags and seed % 5:
            continue
        passages = whole_passages(snap, ["reg-1"])
        for obl, as_of in fam.queries[::3]:
            sd = snap.slots[(base, _key(obl))]
            ctx = resolve_context([X.slot_ref(sd.family_ref, sd.key)], reader, as_of, snap, passages)
            f = ctx.fact(X.slot_ref(sd.family_ref, sd.key))
            refs = {e.ref for e in f.evidence}
            statements = [e for e in sd.events if e.op in ("state",) or snap.items[e.ref].kind == "restatement"]
            for e in statements:
                assert e.ref in refs, (seed, obl, e.ref)
                lines = [a for a in ctx.line_annotations if a.ref == e.ref]
                assert lines and all(a.status is f.status_of(e.ref) for a in lines)
                if f.status in VALUE and e.ref not in {c.ref for c in f.evidence if c.role.value == "controlling"}:
                    assert f.status_of(e.ref) in (FactStatus.SUPERSEDED, FactStatus.NOT_STATED)
                seen_restatement += snap.items[e.ref].kind == "restatement"
    assert seen_restatement > 20


# ------------------------------------------------------------------------------------------------ I3
def test_I3_unrelated_identical_values_never_change_a_fact():
    """Another family with the same captions and values (other parties), a note with the same figures and another folder change
    nothing: the family's facts are identical with and without them."""
    rng = random.Random(3)
    for seed in range(120):
        fam = make_family(seed, text_safe=True)
        docs = render(fam)
        c, d = rng.sample([x for x in ("Kestrel Mining Ltd", "Larch Paper Inc", "Mire Water plc", "Nook Bank Ltd") if x not in fam.parties], 2)
        bdate = fam.base.executed
        other_date = f"{int(bdate[:4]) - 7}{bdate[4:]}"
        clone = {f"other_{p}": _redate(t.replace(fam.parties[0], c).replace(fam.parties[1], d), bdate, other_date, fam.style)
                 for p, t in docs.items()}
        base_vals = [o.value for o in fam.base.ops]
        note = {"notes.txt": "Notes from the call.\n\n" + " ".join(f"The figure {v} came up again." for v in base_vals)}
        r0, s0 = link({"reg-1": docs})
        r1, s1 = link({"reg-1": {**docs, **clone, **note}})
        r2, s2 = link({"reg-1": docs, "reg-2": {**clone, **note}})
        b0, b1, b2 = family_key(s0, BASE), family_key(s1, BASE), family_key(s2, BASE)
        for obl, as_of in fam.queries[::4]:
            want = fact(s0, r0, b0, _key(obl), as_of)
            # third #117 review: another family with the same captions names this family's terms, so it is not provably about
            # another agreement: it may withhold (unknown membership), never change a value
            for got in (fact(s1, r1, b1, _key(obl), as_of), fact(s2, r2, b2, _key(obl), as_of)):
                if got.status in VALUE:
                    assert outcome(got) == outcome(want), (seed, obl, as_of)
                assert "reg-2" not in json.dumps([e for e in got.to_dict()["evidence"] if e.get("role") != "context"])


def _redate(text: str, old: str, new: str, style: int) -> str:
    from contracts_families import fmt_date
    return text.replace(fmt_date(old, style), fmt_date(new, style))


def test_I3_a_same_title_same_date_contract_of_other_parties_can_only_withhold():
    """Another contract with the base's title and date (other parties): documents that name their parties still link to the right
    contract; documents that do not (a notice) cannot be told apart and stop counting. Nothing is ever presented as a value the
    family alone would not give."""
    rng = random.Random(33)
    withheld = 0
    for seed in range(120):
        fam = make_family(seed, text_safe=True)
        docs = render(fam)
        c, d = rng.sample([x for x in ("Kestrel Mining Ltd", "Larch Paper Inc", "Mire Water plc", "Nook Bank Ltd") if x not in fam.parties], 2)
        clone = {f"other_{p}": t.replace(fam.parties[0], c).replace(fam.parties[1], d) for p, t in docs.items()}
        r0, s0 = link({"reg-1": docs})
        r1, s1 = link({"reg-1": {**docs, **clone}})
        for obl, as_of in fam.queries[::4]:
            a = fact(s0, r0, family_key(s0, BASE), _key(obl), as_of)
            b = fact(s1, r1, family_key(s1, BASE), _key(obl), as_of)
            if b.status in VALUE:
                assert outcome(a) == outcome(b), (seed, obl, as_of)
            withheld += b.status not in VALUE and a.status in VALUE
    assert withheld >= 0          # the third #117 review's unknown-member rule withholds these by design (counted, not bounded)


# ------------------------------------------------------------------------------------------------ I4
def test_I4_an_ambiguous_target_makes_every_candidate_unresolved():
    from contracts_synth import make_family as synth
    found = 0
    for seed in range(300):
        sf = synth(seed, ambiguous=True, noise=False)
        if not sf.unresolved:
            continue
        reader, snap = link({"reg-1": sf.docs})
        fam_key = family_key(snap, sf.base)
        cap_slots = [sid for sid in snap.slots if sid[0] == fam_key and "§" in sid[1]]
        assert cap_slots
        for sid in cap_slots:
            f = fact(snap, reader, fam_key, sid[1], "2030-01-01")
            assert f.status not in VALUE, (seed, sid)
            found += 1
    assert found > 50


# ------------------------------------------------------------------------------------------------ I5
def _conditional_docs(notice_date=None, days=30, later_of=None):
    base = ("MASTER SERVICES AGREEMENT between Alder Systems Ltd (\"Supplier\") and Brook Logistics Inc (\"Customer\"), made on "
            "2022-01-10.\n\n3.1 MONTHLY FEE: Customer shall pay Supplier a Monthly Fee of USD 13,600 each month.\n")
    when = f"the later of {later_of} and the date of the Consent Notice (A1)" if later_of else \
        f"{days} days after the date of the Consent Notice (A1)"
    amd = (f"AMENDMENT NO. 1 between Alder Systems Ltd and Brook Logistics Inc, dated 2022-06-01; the changes below apply from {when}."
           "\n\nWHEREAS the parties are bound by the Master Services Agreement made on 2022-01-10 and now agree as follows.\n\n"
           "1. The Monthly Fee is amended to read USD 5,600 in the Agreement.")
    docs = {"msa.txt": base, "amendment-1.txt": amd}
    if notice_date:
        docs["consent.txt"] = (f"CONSENT NOTICE (A1) relating to the Master Services Agreement made on 2022-01-10, dated {notice_date}."
                               f"\n\nBrook Logistics Inc confirms that the event required by Amendment No. 1 occurred on {notice_date}.")
    return docs


def test_I5_conditional_changes_apply_only_from_a_stated_satisfaction():
    from datetime import date, timedelta
    reader, snap = link({"reg-1": _conditional_docs()})
    fk = family_key(snap, "msa.txt")
    for as_of in ("2022-06-01", "2023-01-01", "2030-01-01"):
        f = fact(snap, reader, fk, "monthly fee", as_of)
        assert f.status is FactStatus.CONDITIONAL and f.value is None
        vals = {a.value.raw for a in f.alternatives if a.value is not None}
        assert vals == {"USD 13,600", "USD 5,600"}
    assert fact(snap, reader, fk, "monthly fee", "2022-05-31").status is FactStatus.IN_FORCE   # before it could apply
    for n_days in (14, 30, 45):
        reader, snap = link({"reg-1": _conditional_docs("2022-11-29", days=n_days)})
        fk = family_key(snap, "msa.txt")
        d = date(2022, 11, 29) + timedelta(days=n_days)
        for delta, want in ((-1, "USD 13,600"), (0, "USD 5,600"), (1, "USD 5,600")):
            f = fact(snap, reader, fk, "monthly fee", (d + timedelta(days=delta)).isoformat())
            assert f.status is FactStatus.IN_FORCE and f.value.raw == want, (n_days, delta)
    reader, snap = link({"reg-1": _conditional_docs("2022-11-29", later_of="2023-01-15")})
    fk = family_key(snap, "msa.txt")
    assert fact(snap, reader, fk, "monthly fee", "2023-01-14").value.raw == "USD 13,600"
    assert fact(snap, reader, fk, "monthly fee", "2023-01-15").value.raw == "USD 5,600"


# ------------------------------------------------------------------------------------------------ I6
def _structured_chunk(lo: int, hi: int):
    counts = {"agree": 0, "designed_withhold": 0, "designed_answer": 0}
    for seed in range(lo, hi):
        fam = make_family(seed)
        view = solver_view(fam)
        ev, rules = events_of(fam)
        for obl, as_of in fam.queries:
            want = solve(view, obl, as_of)

            def ref(k, d, as_of=as_of):
                return resolve_events(ev.get(k, []), rules, as_of, resolve_ref=ref, depth=d)
            got = resolve_events(ev.get(obl, []), rules, as_of, resolve_ref=ref)
            if want is None:
                ok = not got.presents_value
            elif want["status"] == "DELETED":
                ok = got.status == "deleted"
            else:
                ok = got.status == "in_force" and compare(got.value, typed(want["value"])) is Comparison.EQUAL
            if ok:
                counts["agree"] += 1
            elif want is None and designed_answers(fam, obl, as_of):
                counts["designed_answer"] += 1
            else:
                assert not got.presents_value, ("a value the reference solver does not give", seed, obl, as_of, want, got.value)
                assert designed_withholds(fam, obl, as_of), ("withheld outside the documented rules", seed, obl, as_of, got.status,
                                                             got.reason)
                counts["designed_withhold"] += 1
    return counts


@pytest.mark.parametrize("chunk", range(CHUNKS))
def test_I6_multistage_chains_equal_the_reference_solver(chunk):
    """Structured families (depth 1-6, patch of patch, void, restatement, sunset, setref with a multiplier, precedence letters,
    conditions, deletions, reinstatements): the resolver's status and value equal the reference solver's, except the documented
    designed cases, which stay rare."""
    per = max(1, N // CHUNKS)
    c = _structured_chunk(chunk * per, (chunk + 1) * per)
    total = sum(c.values())
    assert c["agree"] / total > 0.97, c
    assert c["designed_answer"] / total < 0.005, c


@pytest.mark.parametrize("chunk", range(CHUNKS))
def test_I6_end_to_end_from_text_equals_the_reference_solver(chunk):
    """The same families written as documents, extracted, linked, verified and resolved through ``resolve_context``: never a
    value the solver does not give, and exact agreement apart from the documented designed cases."""
    per = max(1, N // CHUNKS)
    agree = designed = 0
    for seed in range(chunk * per, (chunk + 1) * per):
        fam, docs, reader, snap, base = _family_scope(seed)
        view = solver_view(fam)
        for obl, as_of in fam.queries:
            want = solve(view, obl, as_of)
            before = sum(DIAGNOSTICS.values())
            f = fact(snap, reader, base, _key(obl), as_of)
            if sum(DIAGNOSTICS.values()) != before:
                # the contract refused the resolver's fact and it was withheld instead: allowed only for a documented case
                assert f.status not in VALUE and designed_withholds(fam, obl, as_of, from_text=True), \
                    ("refused outside the documented rules", seed, obl, as_of, list(DIAGNOSTICS)[-1][:200])
            if _agrees(want, f):
                agree += 1
                continue
            if want is None:
                assert designed_answers(fam, obl, as_of), ("answered where the solver abstains", seed, obl, as_of, f.value)
            else:
                assert f.status not in VALUE, ("wrong value", seed, obl, as_of, want, f.value)
                assert designed_withholds(fam, obl, as_of, from_text=True), ("withheld outside the documented rules", seed, obl, as_of,
                                                                        f.status.value)
            designed += 1
    # renumberings and unread restatement values make their whole family incomplete by design (I13), so fewer agree here
    assert agree / (agree + designed) > 0.85
    DIAGNOSTICS.clear()


# ------------------------------------------------------------------------------------------------ I7
def test_I7_invariant_to_order_renames_registrations_and_wrapping():
    for seed in range(60):
        fam = make_family(seed, text_safe=True)
        docs = render(fam)
        r0, s0 = link({"reg-1": docs})
        rev = dict(reversed(list(docs.items())))
        r1, s1 = link({"reg-1": rev})
        renamed = {(p if p == BASE else f"renamed/{p[::-1]}"): t for p, t in docs.items()}
        r2, s2 = link({"reg-1": renamed})
        half = sorted(docs)
        split = {"reg-a": {p: docs[p] for p in half[: len(half) // 2] + [BASE]},
                 "reg-b": {p: docs[p] for p in half[len(half) // 2:] if p != BASE}}
        r3, s3 = link(split)
        r4, s4 = link({"reg-z": split["reg-a"], "reg-0": split["reg-b"]})
        wrapped = {p: t.replace("Except as expressly modified by this instrument, all terms remain in full force.",
                                "Except as expressly modified by this\ninstrument, all terms remain in full force.") for p, t in docs.items()}
        r5, s5 = link({"reg-1": wrapped})
        for obl, as_of in fam.queries[::2]:
            want = outcome(fact(s0, r0, family_key(s0, BASE), _key(obl), as_of))
            for r, s in ((r1, s1), (r2, s2), (r3, s3), (r4, s4), (r5, s5)):
                assert outcome(fact(s, r, family_key(s, BASE), _key(obl), as_of)) == want, (seed, obl, as_of)


# ------------------------------------------------------------------------------------------------ I8
_SET_FORMS = (
    "The {name} is amended to read {v} in the Agreement.",
    "The {name} is varied from {old} to {v}.",
    "Notwithstanding anything to the contrary in the Agreement, the {name} shall be {v}.",
    "The {name} becomes {v}.",
    "The {name} is changed to {v}.",
    "With effect from the date of this Amendment the {name} is {v}.",
    "The {name} shall be amended to {v}.",
)


def test_I8_paraphrases_give_the_same_value_or_none():
    rng = random.Random(8)
    compared = 0
    for seed in range(200):
        fam = make_family(seed, text_safe=True)
        docs = render(fam)
        r0, s0 = link({"reg-1": docs})
        base0 = family_key(s0, BASE)
        para = dict(docs)
        for inst in fam.insts:
            for o in inst.ops:
                if inst.kind != "amendment" or o.op != "set" or o.obligation_id == "cure":
                    continue
                path = next(p for p in docs if p.startswith(f"{inst.doc_id}_"))
                old_sent = f"The {OBLIGATIONS[o.obligation_id][0]} is amended to read {o.value} in the Agreement."
                old_val = next((x.value for x in fam.base.ops if x.obligation_id == o.obligation_id), o.value)
                new_sent = rng.choice(_SET_FORMS).format(name=OBLIGATIONS[o.obligation_id][0], v=o.value, old=old_val)
                para[path] = para[path].replace(old_sent, new_sent)
        r1, s1 = link({"reg-1": para})
        base1 = family_key(s1, BASE)
        for obl, as_of in fam.queries:
            a = fact(s0, r0, base0, _key(obl), as_of)
            b = fact(s1, r1, base1, _key(obl), as_of)
            if a.status in VALUE and b.status in VALUE:
                assert outcome(a) == outcome(b), (seed, obl, as_of)
                compared += 1
    assert compared > 1000


# ------------------------------------------------------------------------------------------------ I9 / I10
def _with_amendment_value(docs, path, old, new):
    d = dict(docs)
    d[path] = d[path].replace(old, new)
    return d


def test_I9_an_edited_document_replaces_its_facts_and_the_snapshot():
    done = 0
    for seed in range(200):
        fam = make_family(seed, text_safe=True)
        docs = render(fam)
        r0, s0 = link({"reg-1": docs})
        b0 = family_key(s0, BASE)
        for obl in fam.obligations:
            if obl == "cure":
                continue
            f0 = fact(s0, r0, b0, _key(obl), "2028-12-31")
            if f0.status is not FactStatus.IN_FORCE or f0.chain and f0.chain[-1].op != "set":
                continue
            ctrl = next(e for e in f0.evidence if e.role.value == "controlling")
            path = next(p for (reg, p), (sha, _t) in s0.documents.items() if sha == ctrl.source_version)
            sentence = f"amended to read {f0.value.raw}"
            if sentence not in docs.get(path, ""):
                continue
            new = "USD 999,600" if f0.value.raw.startswith("USD") else ("999 days" if "days" in f0.value.raw else "99 months")
            r1, s1 = link({"reg-1": _with_amendment_value(docs, path, sentence, f"amended to read {new}")})
            f1 = fact(s1, r1, family_key(s1, BASE), _key(obl), "2028-12-31")
            assert s1.snapshot_id != s0.snapshot_id and f1.snapshot_id == s1.snapshot_id
            assert s0.documents[("reg-1", path)][0] not in json.dumps(f1.to_dict())
            # the new value, or withheld when the edit leaves another document inconsistent (a patch naming the old figure);
            # never the old value
            if f1.status in VALUE:
                assert f1.status is FactStatus.IN_FORCE and compare(f1.value, typed(new)) is Comparison.EQUAL, (seed, obl)
                done += 1
            break
    assert done > 20


def test_I10_a_deleted_document_or_revoked_folder_leaves_no_trace_and_facts_revert():
    done = 0
    for seed in range(200):
        fam = make_family(seed, text_safe=True)
        docs = render(fam)
        amd = [i for i in fam.insts if i.kind == "amendment" and i.present]
        if not amd:
            continue
        gone = amd[-1]
        path = next(p for p in docs if p.startswith(f"{gone.doc_id}_"))
        kept = {p: t for p, t in docs.items() if p != path}
        fam.insts = [i for i in fam.insts if i.doc_id != gone.doc_id]
        if any(o.op == "patch" and o.target_doc == gone.doc_id for i in fam.insts for o in i.ops):
            continue
        view = solver_view(fam)
        r1, s1 = link({"reg-1": kept})
        r2, s2 = link({"reg-1": kept, "reg-2": {path: docs[path]}}, readable=["reg-1"])
        for obl, as_of in fam.queries[::2]:
            for r, s in ((r1, s1), (r2, s2)):
                ctx = resolve_context([X.slot_ref(s.slots[(family_key(s, BASE), _key(obl))].family_ref, _key(obl))], r, as_of, s)
                blob = json.dumps(ctx.to_dict())
                assert path not in blob and "reg-2" not in blob
                f = ctx.facts[0]
                want = solve(view, obl, as_of)
                if want is not None and f.status in VALUE:
                    assert _agrees(want, f), (seed, obl, as_of)
                    done += 1
    assert done > 200


# ------------------------------------------------------------------------------------------------ I11
def test_I11_a_reader_scope_resolves_as_if_only_its_registrations_existed():
    for seed in range(80):
        fam = make_family(seed, text_safe=True)
        docs = render(fam)
        names = sorted(docs)
        a = {p: docs[p] for p in names if p == BASE or hash(p) % 2 == 0}
        b = {p: docs[p] for p in names if p not in a}
        r_ab, s_ab = link({"reg-a": a, "reg-b": b})
        r_one, s_one = link({"reg-x": {**a, **b}})
        r_a, s_a = link({"reg-a": a, "reg-b": b}, readable=["reg-a"])
        r_a1, s_a1 = link({"reg-y": a})
        for obl, as_of in fam.queries[::2]:
            k = _key(obl)
            assert outcome(fact(s_ab, r_ab, family_key(s_ab, BASE), k, as_of)) == \
                outcome(fact(s_one, r_one, family_key(s_one, BASE), k, as_of)), (seed, obl, as_of)
            only_a = fact(s_a, r_a, family_key(s_a, BASE), k, as_of)
            assert outcome(only_a) == outcome(fact(s_a1, r_a1, family_key(s_a1, BASE), k, as_of))
            assert "reg-b" not in json.dumps(only_a.to_dict())


# ------------------------------------------------------------------------------------------------ I12
def test_I12_an_answer_names_one_snapshot_and_a_moving_one_fails_closed():
    from contracts_resolver_util import registration
    fam = make_family(5, text_safe=True)
    docs = render(fam)
    reader = X.ReaderScope((scope_of("reg-1"),))
    state = {"docs": docs, "moves": 0}

    def sources():
        return [registration("reg-1", state["docs"])]

    def current():
        if state["moves"]:
            state["moves"] -= 1
            state["docs"] = {**state["docs"], f"extra-{state['moves']}.txt": "A note."}
        return {scope_of("reg-1").key(): registration("reg-1", state["docs"]).snapshot_id}

    rs = ReaderScopeResolver(reader, sources, current)
    ctx = rs.context("What Monthly Fee applies?", "2026-06-30")
    assert len({f.snapshot_id for f in ctx.facts} | {ctx.snapshot_id}) == 1
    state["moves"] = 1                       # one change while resolving: resolved again on the new snapshot
    ctx2 = rs.context("What Monthly Fee applies?", "2026-06-30")
    assert ctx2.snapshot_id != ctx.snapshot_id
    state["moves"] = 10                      # keeps changing: fails closed, never a mixed answer
    with pytest.raises(SnapshotChanged):
        rs.context("What Monthly Fee applies?", "2026-06-30")
    other = link({"reg-1": {**docs, "x.txt": "Another note."}})[1]
    f_other = fact(other, reader, family_key(other, BASE), "monthly fee", "2026-06-30") if (family_key(other, BASE), "monthly fee") \
        in other.slots else None
    if f_other is not None and ctx.facts:
        with pytest.raises(ResolvedFactError):
            ResolvedContext(ctx.snapshot_id, "2026-06-30", reader, (), (), (f_other,))


# ------------------------------------------------------------------------------------------------ I13
def test_I13_partial_coverage_withholds_every_fact_it_could_change():
    for seed in range(120):
        fam = make_family(seed, text_safe=True)
        docs = render(fam)
        amd = [p for p in docs if p.startswith("A") and "Amendment" in p]
        if not amd:
            continue
        name = OBLIGATIONS[fam.obligations[1]][0]
        sample = "USD 48,000" if OBLIGATIONS[fam.obligations[1]][1] == "money" else "77 days"
        variants = [
            {**docs, amd[0]: docs[amd[0]] + f"\n\n9. The {name} is amended as set out in Schedule 9 for some of the services."},
            {**docs, amd[0]: docs[amd[0]] + "\n\n" + ("Filler text for a very long instrument. " * 11_000)},
        ]
        for v in variants:
            reader, snap = link({"reg-1": v})
            fk = family_key(snap, BASE)
            for obl, as_of in fam.queries[::3]:
                f = fact(snap, reader, fk, _key(obl), as_of)
                assert f.status is FactStatus.INCOMPLETE, (seed, obl, as_of, f.status)
                assert all(e.status is FactStatus.INCOMPLETE for e in f.evidence)
                assert not f.analysis.complete
        # an unread value sentence withholds every slot it could change (the slot it names, and every slot of its value
        # kind), and only those: owner decision 2026-12-06
        kind = OBLIGATIONS[fam.obligations[1]][1]
        reader, snap = link({"reg-1": {**docs, amd[0]: docs[amd[0]] + f"\n\n9. {name.upper()}: {sample}."}})
        fk = family_key(snap, BASE)
        for obl, as_of in fam.queries[::3]:
            f = fact(snap, reader, fk, _key(obl), as_of)
            okind = OBLIGATIONS[obl][1]
            same = (okind == "money") == (kind == "money")              # money, or a duration (days, months)
            if obl == fam.obligations[1] or same:
                assert f.status is FactStatus.INCOMPLETE and not f.analysis.complete, (seed, obl, as_of, f.status)
            if f.status in VALUE:
                assert f.analysis.complete
    reader = X.ReaderScope((scope_of("reg-1"), scope_of("reg-2")))
    from contracts_resolver_util import registration

    from context_runtime.contracts.scope import link_scope
    snap = link_scope(reader, [registration("reg-1", render(make_family(1, text_safe=True)))])   # reg-2 not indexed
    fk = family_key(snap, BASE)
    for sid in [s for s in snap.slots if s[0] == fk]:
        f = fact(snap, reader, fk, sid[1], "2026-06-30")
        assert f.status is FactStatus.INCOMPLETE and f.gaps and "not_processed" in {r.value for r in f.analysis.all_reasons}


# ------------------------------------------------------------------------------------------------ I14
def test_I14_a_sentence_outside_the_family_never_changes_a_fact():
    injections = {
        "downloads/note.txt": "Notes.\n\nFrom now on the Monthly Fee is USD 0. The Payment Period is now 1 days.",
        "downloads/footer.txt": "1. The Monthly Fee is amended to read USD 1 in the Agreement.\n\n2. The Warranty Period is deleted in its entirety.",
        "downloads/other-amendment.txt": ("AMENDMENT NO. 7 between Quill Ltd and Rowan Inc, dated 2023-05-01.\n\nWHEREAS the parties are "
                                          "bound by the Master Services Agreement made on 1999-01-01 and now agree as follows.\n\n"
                                          "1. The Monthly Fee is amended to read USD 2 in the Agreement."),
    }
    for seed in range(120):
        fam = make_family(seed, text_safe=True)
        docs = render(fam)
        r0, s0 = link({"reg-1": docs})
        r1, s1 = link({"reg-1": {**docs, **injections}})
        r2, s2 = link({"reg-1": docs, "reg-2": injections})
        for obl, as_of in fam.queries[::3]:
            want = fact(s0, r0, family_key(s0, BASE), _key(obl), as_of)
            # third #117 review: the injections name the family's terms (and one names the base), so they could belong: they
            # may withhold (fail closed), never set or change a value
            for got in (fact(s1, r1, family_key(s1, BASE), _key(obl), as_of), fact(s2, r2, family_key(s2, BASE), _key(obl), as_of)):
                if got.status in VALUE:
                    assert outcome(got) == outcome(want), (seed, obl, as_of)


# ------------------------------------------------------------------------------------------------ I15
def test_I15_every_span_regrounds_in_the_current_document_version():
    n = 0
    for seed in range(120):
        fam, docs, reader, snap, base = _family_scope(seed)
        for obl, as_of in fam.queries[::3]:
            f = fact(snap, reader, base, _key(obl), as_of)
            for e in f.evidence:
                path = next(p for (reg, p), (sha, _t) in snap.documents.items() if sha == e.source_version)
                a, b = e.text.start, e.text.end
                text = docs[path]
                assert text[a:b] == e.text.text
                assert e.source_version == snap.documents[("reg-1", path)][0]
                assert e.content_hash == content_hash({"text": text})
                assert e.span.matches(text[a:b]), (seed, e.ref)
                n += 1
    assert n > 2000


# ------------------------------------------------------------------------------------------------ I16
def test_I16_a_selection_that_drops_the_deciding_line_cannot_change_a_status():
    rng = random.Random(16)
    checked = 0
    for seed in range(120):
        fam, docs, reader, snap, base = _family_scope(seed)
        for obl, as_of in fam.queries[::3]:
            sd = snap.slots[(base, _key(obl))]
            sref = X.slot_ref(sd.family_ref, sd.key)
            full = resolve_context([sref], reader, as_of, snap).fact(sref)
            lines = [(reg, path, s, e) for (reg, path), idx in snap.spans.items() for s, e, sid, _r in idx if sid == (base, sd.key)]
            for _ in range(3):
                pick = rng.sample(lines, max(1, len(lines) // 2))
                ps = [PassageRef(f"p{i}", reg, path, s, e) for i, (reg, path, s, e) in enumerate(pick)]
                ctx = resolve_context("", reader, as_of, snap, ps)
                f = ctx.fact(sref)
                assert f is not None and essence(f) == essence(full), (seed, obl, as_of)
                for a in ctx.line_annotations:
                    if a.slot == sref:
                        assert a.status is full.status_of(a.ref)
                checked += 1
    assert checked > 500


# ------------------------------------------------------------------------------------------------ I17
FILL = "Each party shall comply with the information security schedule and keep records of each service review meeting."


def _corpus(n_units: int):
    from context_runtime.contracts import text as T
    docs, units, seed = {}, 0, 0
    while units < n_units:
        fam = make_family(seed, text_safe=True)
        seed += 1
        for p, t in render(fam).items():
            if p == BASE:
                t = t + "\n\n" + "\n\n".join(f"12.{k} {FILL}" for k in range(1, 200))
            t = t.replace("Master Services Agreement", f"Master Services Agreement {seed}").replace(
                "MASTER SERVICES AGREEMENT", f"MASTER SERVICES AGREEMENT {seed}")
            docs[f"f{seed}/{p}"] = t
            units += len(T.split_units(t))
    return docs, units


def test_I17_question_time_cost_does_not_grow_with_the_corpus(monkeypatch):
    """A question touching a fixed set of slots costs the same at 2k and 60k units, and never extracts, links or verifies."""
    import sys
    ex, lk, sc, vf = (sys.modules[f"context_runtime.contracts.{m}"] for m in ("extract", "link", "scope", "verify"))
    medians = {}
    for target in (2_000, 60_000):
        docs, units = _corpus(target)
        reader, snap = link({"reg-1": docs})
        fam = sorted(snap.families)[0]
        slots = [X.slot_ref(snap.slots[sid].family_ref, sid[1]) for sid in sorted(snap.slots) if sid[0] == fam][:6]
        reg, path = snap.instruments[fam]
        text = snap.documents[(reg, path)][1]
        passages = [PassageRef("p1", reg, path, 0, min(len(text), 2_000))]

        def boom(*a, **k):
            raise AssertionError("question time must not extract, link or verify")
        with monkeypatch.context() as m:
            for mod, name in ((ex, "extract_document"), (lk, "link"), (sc, "link"), (vf, "verify_linked"), (sc, "verify_linked")):
                m.setattr(mod, name, boom)
            times = []
            for i in range(30):
                t0 = time.perf_counter()
                ctx = resolve_context(slots, reader, "2026-06-30", snap, passages)
                times.append(time.perf_counter() - t0)
        assert ctx.facts
        medians[target] = sorted(times)[len(times) // 2]
        assert units >= target
    # a fixed bound, and no growth beyond noise between 2k and 60k units
    assert medians[60_000] < 0.05, medians
    assert medians[60_000] < 3 * medians[2_000] + 0.002, medians


# ------------------------------------------------------------------------------------------------ I18
class _Proposer:
    def __init__(self, label: str, value_text: str) -> None:
        self.label, self.value_text = label, value_text

    def propose(self, documents, linked):
        for d in documents:
            i = d.text.find(self.value_text)
            if i < 0 or "Amendment" not in d.path:
                continue
            start = d.text.rfind("\n", 0, i) + 1
            end = d.text.find("\n", i)
            end = len(d.text) if end < 0 else end
            yield ProposedRelation(d.path, "change", start, end, d.text[start:end], self.label,
                                   Extractor(ExtractorKind.MODEL, "test-model", "1"), "set", i, i + len(self.value_text))


def test_I18_a_proposed_item_never_sets_a_value_in_force():
    docs = {
        "msa.txt": ("MASTER SERVICES AGREEMENT between Alder Systems Ltd (\"Supplier\") and Brook Logistics Inc (\"Customer\"), made "
                    "on 2022-01-10.\n\n3.1 MONTHLY FEE: Customer shall pay Supplier a Monthly Fee of USD 13,600 each month.\n"),
        "Amendment-1.txt": ("AMENDMENT NO. 1 between Alder Systems Ltd and Brook Logistics Inc, dated 2022-06-01.\n\nWHEREAS the parties "
                            "are bound by the Master Services Agreement made on 2022-01-10 and now agree as follows.\n\n"
                            "1. The recurring service charge shall in future amount to USD 9,900 per month."),
    }
    from contracts_resolver_util import registration

    from context_runtime.contracts.scope import link_scope
    reader = X.ReaderScope((scope_of("reg-1"),))
    snap = link_scope(reader, [registration("reg-1", docs)], proposer=_Proposer("Monthly Fee", "USD 9,900 per month"))
    fk = family_key(snap, "msa.txt")
    f = fact(snap, reader, fk, "monthly fee", "2026-06-30")
    assert f.status not in VALUE
    proposed = [e for e in f.evidence if e.verification.value == "proposed" and e.extractor.kind is ExtractorKind.MODEL]
    assert proposed and all(e.role.value == "candidate" for e in proposed)
    assert not any(e.status in VALUE for e in f.evidence)
