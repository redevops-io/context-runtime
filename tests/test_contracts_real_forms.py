"""Real-language basics (P5c): amendment-to-base linking in its drafting forms, members by role, sibling agreements, bare-dollar
and date values, closure safety for derived figures, and the source verifier applying the same rules. Every rule is a general
drafting form; where a reference cannot be resolved to exactly one base, the figures it could change are withheld."""
from __future__ import annotations

from graph_require import require

require("runtime_contracts.graph.resolved")

from runtime_contracts.graph import ScopeKind, ScopeRef  # noqa: E402
from runtime_contracts.graph import x_contracts as X  # noqa: E402

from context_runtime.contracts import Document, resolution_response, verify_response_against_sources  # noqa: E402
from context_runtime.contracts.context import decisions_of, resolve_context  # noqa: E402
from context_runtime.contracts.graph import build  # noqa: E402
from context_runtime.contracts.scope import RegistrationFacts, link_scope  # noqa: E402

PARTIES = "between Alder Cloud LLC and Pine Logistics Co."
MSA = ("MASTER SERVICES AGREEMENT\n\nThis Master Services Agreement is made on January 15, 2022 " + PARTIES + "\n\n"
       "1.1 DAY RATE: The Day Rate is USD 2,500.\n\n1.2 MONTHLY FEE: The Monthly Fee is USD 20,000, being 8 times the Day Rate.\n\n"
       "1.3 NOTICE PERIOD: Either party may terminate on 60 days notice.\n")


def snap_of(docs, regs=None):
    regs = regs or {"r": docs}
    facts, scopes = [], []
    for rid, ds in sorted(regs.items()):
        sc = ScopeRef("t", ScopeKind.SESSION_DOCUMENT, rid)
        scopes.append(sc)
        g = build(rid, [Document(p, t) for p, t in sorted(ds.items())])
        facts.append(RegistrationFacts.from_graph(g, sc, "rcv1:" + "0" * 64))
    rs = X.ReaderScope(tuple(scopes))
    return link_scope(rs, facts), rs


def fact(docs, key, as_of, regs=None):
    snap, rs = snap_of(docs, regs)
    sid = next(s for s in snap.slots if s[1] == key)
    f = resolve_context([X.slot_ref(snap.slots[sid].family_ref, key)], rs, as_of, snap).facts[0]
    return f.status.value, (f.value.raw if f.value is not None else None)


def member(docs, path):
    snap, _rs = snap_of(docs)
    g = build("r", [Document(p, t) for p, t in sorted(docs.items())])
    return g.linked.memberships.get(path)


# ------------------------------------------------------------------------------------------------ task 1: linking forms
def test_a_heading_to_the_agreement_links_when_one_base_answers_and_its_parties_agree():
    a1 = ("AMENDMENT No. 1 TO MASTER SERVICES AGREEMENT\n\nMade on March 1, 2023 " + PARTIES + "\n\n"
          "1. The Notice Period is amended to 90 days.\n")
    m = member({"msa.txt": MSA, "a1.txt": a1}, "a1.txt")
    assert (m.family, m.evidence, m.role) == ("msa.txt", "titled", "amending")
    assert fact({"msa.txt": MSA, "a1.txt": a1}, "notice period", "2023-06-01") == ("in_force", "90 days")


def test_a_heading_reference_without_parties_or_with_other_parties_does_not_link():
    bare = "AMENDMENT No. 1 TO MASTER SERVICES AGREEMENT\n\nMade on March 1, 2023.\n\n1. The Notice Period is amended to 9 days.\n"
    other = bare.replace("Made on March 1, 2023.", "Made on March 1, 2023 between Birch Data Ltd and Pine Logistics Co.")
    for a1 in (bare, other):
        assert member({"msa.txt": MSA, "a1.txt": a1}, "a1.txt") is None
        assert fact({"msa.txt": MSA, "a1.txt": a1}, "notice period", "2023-06-01")[1] is None     # withheld, never 9 days


def test_two_bases_answering_one_reference_make_it_an_unknown_member():
    other = MSA.replace("January 15, 2022", "February 1, 2022").replace("USD 2,500", "USD 3,000")
    a1 = ("AMENDMENT No. 1 TO MASTER SERVICES AGREEMENT\n\nMade on March 1, 2023 " + PARTIES + "\n\n"
          "1. The Notice Period is amended to 90 days.\n")
    docs = {"msa.txt": MSA, "msa2.txt": other, "a1.txt": a1}
    assert member(docs, "a1.txt") is None
    snap, rs = snap_of(docs)
    for sid, sd in snap.slots.items():
        if sd.key == "notice period":
            f = resolve_context([X.slot_ref(sd.family_ref, sd.key)], rs, "2023-06-01", snap).facts[0]
            assert f.value is None                                                         # ambiguous: withheld in both


def test_a_reference_described_in_words_links_by_its_date():
    a1 = ("VARIATION AGREEMENT No. 1\n\nDate: 1 March 2023\nBetween Alder Cloud LLC and Pine Logistics Co.\n\n"
          "(A) The parties entered into a services agreement dated 15 January 2022 (the \"Agreement\").\n\n"
          "1. The Notice Period is amended to 90 days.\n")
    m = member({"msa.txt": MSA, "a1.txt": a1}, "a1.txt")
    assert (m.family, m.evidence) == ("msa.txt", "dated")
    wrong_date = a1.replace("dated 15 January 2022", "dated 16 January 2022")
    assert member({"msa.txt": MSA, "a1.txt": wrong_date}, "a1.txt") is None


def test_initials_name_the_base():
    sow = ("STATEMENT OF WORK No. 1 under the MSA\n\nThe project fee is USD 3,400.\n")
    m = member({"msa.txt": MSA, "sow.txt": sow}, "sow.txt")
    assert (m.family, m.evidence, m.role) == ("msa.txt", "titled", "subsidiary")


def test_a_reader_scope_links_the_same_whatever_folder_holds_each_document():
    # resolution is invariant to how the reader scope's documents are split into folders (I7, I11); a dateless reference with no
    # parties of its own never links in any folder (decision S2: an injected page naming the title is not an amendment)
    a1 = ("AMENDMENT No. 1 TO MASTER SERVICES AGREEMENT\n\nMade on March 1, 2023 " + PARTIES + "\n\n"
          "1. The Notice Period is amended to 90 days.\n")
    one = fact({"msa.txt": MSA, "a1.txt": a1}, "notice period", "2023-06-01")
    assert one == fact(None, "notice period", "2023-06-01", regs={"a": {"msa.txt": MSA}, "b": {"a1.txt": a1}}) == ("in_force", "90 days")
    bare = a1.replace(" " + PARTIES, ".")
    assert fact(None, "notice period", "2023-06-01", regs={"a": {"msa.txt": MSA}, "b": {"a1.txt": bare}})[1] is None


def test_an_amendment_of_a_restatement_by_the_restated_title_counts_only_when_signed_after_it():
    ar = MSA.replace("MASTER SERVICES AGREEMENT\n\nThis Master Services Agreement",
                     "AMENDED AND RESTATED MASTER SERVICES AGREEMENT\n\nThis Agreement")
    after = ("AMENDMENT No. 1 TO MASTER SERVICES AGREEMENT\n\nMade on March 1, 2023 " + PARTIES + "\n\n1. The Notice Period is "
             "amended to 90 days.\n")
    before = after.replace("March 1, 2023", "January 1, 2022")
    assert member({"ar.txt": ar, "a1.txt": after}, "a1.txt").family == "ar.txt"
    assert member({"ar.txt": ar, "a1.txt": before}, "a1.txt") is None


def test_a_dateless_document_of_another_folder_with_other_parties_never_links_and_is_read_as_in_the_base_folder():
    # S2 intent preserved by parties + reader scope (folder restriction removed to keep I7/I11): a title-only page in another
    # folder that states other parties never links. It names this base's title, so it is not set aside as another contract's:
    # it is read exactly as in the base's own folder (the slot it names withheld, the others presented)
    other = ("AMENDMENT No. 1 TO MASTER SERVICES AGREEMENT\n\nMade on March 1, 2023 between Birch Data Ltd and Oak Freight Inc.\n\n"
             "1. The Notice Period is amended to 9 days.\n")
    for regs in ({"a": {"msa.txt": MSA}, "b": {"x.txt": other}}, {"a": {"msa.txt": MSA, "x.txt": other}}):
        assert fact(None, "notice period", "2023-06-01", regs=regs)[1] is None
        assert fact(None, "day rate", "2023-06-01", regs=regs) == ("in_force", "USD 2,500")
    bare = other.replace(" between Birch Data Ltd and Oak Freight Inc.", ".")
    assert fact(None, "notice period", "2023-06-01", regs={"a": {"msa.txt": MSA}, "b": {"x.txt": bare}})[1] is None


# ------------------------------------------------------------------------------------------------ task 2: members by role
def test_a_statement_of_work_changes_only_the_slots_it_names():
    sow = ("STATEMENT OF WORK No. 1 under the Master Services Agreement\n\nThe project fee for the onboarding project is USD 3,400.\n\n"
           "The Notice Period for this project is 10 days.\n")
    docs = {"msa.txt": MSA, "sow.txt": sow}
    assert member(docs, "sow.txt").role == "subsidiary"
    assert fact(docs, "day rate", "2023-06-01") == ("in_force", "USD 2,500")            # not named: presentable
    assert fact(docs, "notice period", "2023-06-01")[1] is None                         # named: withheld


def test_an_exhibit_to_the_agreement_is_a_part_and_never_sets_a_figure_by_itself():
    ex = "EXHIBIT A (RATE SCHEDULE) to the Master Services Agreement.\n\nEffective 2022-06-06 the Day Rate is USD 9,999.\n"
    docs = {"msa.txt": MSA, "ex.txt": ex}
    assert member(docs, "ex.txt").role == "part"
    assert fact(docs, "day rate", "2023-06-01")[1] is None
    assert fact(docs, "notice period", "2023-06-01") == ("in_force", "60 days")


# ------------------------------------------------------------------------------------------------ task 3: sibling agreements
SLA = ("SOFTWARE LICENCE AGREEMENT\n\nThis Software Licence Agreement is made on May 1, 2022 " + PARTIES + "\n\n"
       "1. LICENCE FEE: The Licence Fee is USD 1,000.\n")


def test_a_sibling_agreement_with_no_reference_to_this_base_is_left_out():
    assert fact({"msa.txt": MSA, "sla.txt": SLA}, "notice period", "2023-06-01") == ("in_force", "60 days")


def test_a_sibling_agreement_that_names_this_base_or_its_terms_is_an_unknown_member():
    names = SLA + "\n2. This licence is separate from the Master Services Agreement.\n"
    terms = SLA + "\n2. The Notice Period under this licence is 30 days.\n"
    assert fact({"msa.txt": MSA, "sla.txt": names}, "day rate", "2023-06-01")[1] is None
    assert fact({"msa.txt": MSA, "sla.txt": terms}, "notice period", "2023-06-01")[1] is None
    assert fact({"msa.txt": MSA, "sla.txt": terms}, "day rate", "2023-06-01") == ("in_force", "USD 2,500")


def test_a_draft_by_its_own_heading_is_never_an_unknown_member():
    draft = ("DRAFT AMENDMENT No. 2 (NOT EXECUTED)\n\nBetween Alder Cloud LLC and Pine Logistics Co.\n\n"
             "1. The Notice Period is amended to 5 days.\n")
    assert fact({"msa.txt": MSA, "d.txt": draft}, "notice period", "2023-06-01") == ("in_force", "60 days")


# ------------------------------------------------------------------------------------------------ task 4: values
USD_BASE = ("JANITORIAL SERVICES AGREEMENT\n\nSigned January 1, 2024 by Acme Care, LLC and Park Owner, LP.\n\n"
            "5. Monthly Fee. All amounts are in United States dollars. The monthly fee is $22,000.\n")
BARE_BASE = USD_BASE.replace(" All amounts are in United States dollars.", "")


def test_a_bare_dollar_is_the_family_stated_dollar_or_withheld():
    assert fact({"b.txt": USD_BASE}, "monthly fee", "2024-06-01") == ("in_force", "$22,000")
    assert fact({"b.txt": BARE_BASE}, "monthly fee", "2024-06-01")[1] is None          # no stated currency: no value
    cad = USD_BASE.replace("United States dollars", "Canadian dollars") + "\n6. Deposit: USD 500.\n"
    assert fact({"b.txt": cad}, "monthly fee", "2024-06-01")[1] is None                # two currencies named: withheld


def test_an_effect_phrase_never_reads_the_rest_of_its_sentence():
    a = ("AMENDMENT \"A\" TO JANITORIAL SERVICES AGREEMENT\n\nSigned March 3, 2025 by Acme Care, LLC and Park Owner, LP.\n\n"
         "Effective July 1, 2025, the monthly fee in Section 5 shall be $24,100.\n")
    assert fact({"b.txt": USD_BASE, "a.txt": a}, "monthly fee", "2025-08-01")[1] is None   # never the stale $22,000


def test_a_date_slot_takes_a_date_value():
    base = MSA + "\n1.4 EXPIRY DATE: The Expiry Date is 31 December 2027.\n"
    assert fact({"msa.txt": base}, "expiry date", "2023-06-01") == ("in_force", "31 December 2027")


# ------------------------------------------------------------------------------------------------ task 5: derived figures
def test_a_change_to_an_input_withholds_the_derived_figure():
    a1 = ("AMENDMENT No. 1 TO MASTER SERVICES AGREEMENT\n\nMade on March 1, 2023 " + PARTIES + "\n\n"
          "1. The Day Rate is amended to USD 2,600.\n")
    docs = {"msa.txt": MSA, "a1.txt": a1}
    assert fact(docs, "monthly fee", "2022-06-01") == ("in_force", "USD 20,000")         # before the change
    assert fact(docs, "day rate", "2023-06-01") == ("in_force", "USD 2,600")
    assert fact(docs, "monthly fee", "2023-06-01") == ("unresolved", None)                # never the stale USD 20,000
    g = build("r", [Document(p, t) for p, t in sorted(docs.items())])
    sc = ScopeRef("r", ScopeKind.SESSION_DOCUMENT, "r")
    _n, edges, _c = g.items(sc, recorded_at="1970-01-01T00:00:00Z")
    assert [(e.src.rsplit("#", 1)[1], e.dst.rsplit("#", 1)[1]) for e in edges if e.relation_type == "core.derived_from"] == \
        [("slot:monthly fee", "slot:day rate")]


# ------------------------------------------------------------------------------------------------ task 6: the verifier agrees
def test_the_source_verifier_keeps_honest_answers_and_rederives_the_new_rules():
    sow = "STATEMENT OF WORK No. 1 under the Master Services Agreement\n\nThe Notice Period for this project is 10 days.\n"
    a1 = ("AMENDMENT No. 1 TO MASTER SERVICES AGREEMENT\n\nMade on March 1, 2023 " + PARTIES + "\n\n"
          "1. The Day Rate is amended to USD 2,600.\n")
    for docs in ({"msa.txt": MSA, "sow.txt": sow, "a1.txt": a1, "sla.txt": SLA}, {"b.txt": USD_BASE}):
        snap, rs = snap_of(docs)
        refs = [X.slot_ref(sd.family_ref, sd.key) for sd in snap.slots.values() if "§" not in sd.key]
        ctx = resolve_context(refs, rs, "2023-06-01" if "msa.txt" in docs else "2024-06-01", snap)
        from runtime_contracts.graph.validate_resolved import response
        honest = response(ctx, decisions_of(snap, ctx))
        documents = {sha: text for (_r, _p), (sha, text) in snap.documents.items()}
        out = verify_response_against_sources(honest, documents)
        shown = {f["slot"]["key"]: f.get("value", {}).get("raw") for f in out["context"]["facts"]
                 if f["status"] in ("in_force", "deleted")}
        mine = {f.slot.key: f.value.raw for f in ctx.facts if f.status.value in ("in_force", "deleted")}
        assert shown == mine and mine                                                      # every honest figure passes
        assert "notice period" not in mine and "monthly fee" not in mine or "b.txt" in docs
    assert resolution_response is not None


def test_a_mention_below_the_heading_never_demotes_a_base():
    # "Subject to the Data Processing Schedule, …" deep in the base's opening is a mention, not the agreement it belongs to
    base = MSA.replace("1.1 DAY RATE:", "Subject to the Data Processing Schedule, Supplier stores data in the chosen region.\n\n"
                                        "Customer data stays in the region.\n\n1.1 DAY RATE:")
    assert member({"msa.txt": base}, "msa.txt").role == "base"


# ------------------------------------------------------------------------------------------------ release blocker: other folders
A1_DAY = ("AMENDMENT No. 1 TO MASTER SERVICES AGREEMENT\n\nMade on March 1, 2023 " + PARTIES + "\n\n"
          "1. The Day Rate is amended to USD 2,600.\n")
OTHER_FOLDERS = {
    "letter": {"letter.txt": "Dear team, the office will be closed on Friday.\n"},
    "other_amendment": {"x.txt": "AMENDMENT No. 1 TO SUPPLY AGREEMENT\n\nMade on March 1, 2023 between Birch Data Ltd and Oak "
                                 "Freight Inc.\n\n1. The Price is amended to USD 9.\n"},
    "note": {"note.txt": "Remember to file the invoices before the end of the month.\n"},
}


def _answered(regs, as_of="2023-06-01"):
    """(what the producer resolves as presentable, what survives the source verifier) over a reader scope of folders."""
    from runtime_contracts.graph.validate_resolved import response
    snap, rs = snap_of(None, regs)
    refs = [X.slot_ref(sd.family_ref, sd.key) for sd in snap.slots.values() if "§" not in sd.key]
    ctx = resolve_context(refs, rs, as_of, snap)
    mine = {(f.slot.key, f.value.raw if f.value is not None else None) for f in ctx.facts if f.status.value in ("in_force", "deleted")}
    out = resolution_response(ctx, snap)
    kept = {(f["slot"]["key"], (f.get("value") or {}).get("raw")) for f in out["context"]["facts"]
            if f["status"] in ("in_force", "deleted")}
    return mine, kept, snap


def test_an_unrelated_folder_never_changes_or_withholds_a_figure():
    alone_mine, alone_kept, _ = _answered({"a": {"msa.txt": MSA, "a1.txt": A1_DAY}})
    assert alone_mine == alone_kept and ("day rate", "USD 2,600") in alone_kept
    for name, folder in OTHER_FOLDERS.items():
        mine, kept, _ = _answered({"a": {"msa.txt": MSA, "a1.txt": A1_DAY}, "b": folder})
        assert mine == kept == alone_kept, name


def test_a_genuine_unlinked_family_document_still_withholds_in_both_paths():
    # an addendum between the same parties that names no agreement (the A07 form): it could belong, so the slot it names is
    # withheld by the producer, and the verifier never presents it either
    addendum = ("PRICING ADDENDUM No. 1\n\nDated 30 January 2025 " + PARTIES + "\n\n"
                "1. The Day Rate is USD 2,900 for orders above 100 days.\n")
    for regs in ({"a": {"msa.txt": MSA, "add.txt": addendum}}, {"a": {"msa.txt": MSA}, "b": {"add.txt": addendum}}):
        mine, kept, _ = _answered(regs)
        assert not any(k == "day rate" for k, _v in mine | kept)
        assert kept <= mine


def test_producer_and_verifier_decide_family_membership_identically_over_mixed_reader_scopes():
    from context_runtime.contracts.source_verify import rederive
    from runtime_contracts.graph.validate_resolved import response
    sow = "STATEMENT OF WORK No. 1 under the Master Services Agreement\n\nThe Notice Period for this project is 10 days.\n"
    scopes = [{"a": {"msa.txt": MSA, "a1.txt": A1_DAY, "sow.txt": sow}, **{k: v for k, v in OTHER_FOLDERS.items()}},
              {"a": {"msa.txt": MSA, "sla.txt": SLA}, "b": {"a1.txt": A1_DAY}},
              {"a": {"msa.txt": MSA}, "b": {"a1.txt": A1_DAY, "sow.txt": sow}, "c": OTHER_FOLDERS["other_amendment"]}]
    for regs in scopes:
        snap, rs = snap_of(None, regs)
        refs = [X.slot_ref(sd.family_ref, sd.key) for sd in snap.slots.values() if "§" not in sd.key]
        ctx = resolve_context(refs, rs, "2023-06-01", snap)
        wire = response(ctx, decisions_of(snap, ctx))
        documents = {sha: text for (_r, _p), (sha, text) in snap.documents.items()}
        locations = {sha: (r, p) for (r, p), (sha, _t) in snap.documents.items()}
        again = rederive(wire, documents, locations)
        for sid, sd in snap.slots.items():
            ref = X.slot_ref(sd.family_ref, sd.key)
            if ref in again:
                assert again[ref][2] == frozenset(sha for _r, _p, sha in snap.families[sid[0]].documents), (regs.keys(), sd.key)
        mine = {f.slot.key for f in ctx.facts if f.status.value in ("in_force", "deleted")}
        kept = {f["slot"]["key"] for f in resolution_response(ctx, snap)["context"]["facts"] if f["status"] in ("in_force", "deleted")}
        assert mine == kept and mine


# ------------------------------------------------------------------------------------------------ B2: party spelling across folders
GENUINE_SPELLINGS = {
    "numbered parties block": "AMENDMENT No. 1\nTO MASTER SERVICES AGREEMENT\n\nDate: 1 March 2023\n\nBETWEEN:\n(1) Alder Cloud LLC; and\n"
                              "(2) Pine Logistics Co.\n\n1. The Notice Period is amended to 90 days.\n",
    "dotted company forms": "AMENDMENT No. 1 TO MASTER SERVICES AGREEMENT\n\nMade on March 1, 2023 between Alder Cloud, L.L.C. and "
                            "Pine Logistics Company\n\n1. The Notice Period is amended to 90 days.\n",
    "parties with roles": "AMENDMENT No. 1 TO MASTER SERVICES AGREEMENT\n\nMade on March 1, 2023 between Alder Cloud LLC (the "
                          "\"Supplier\") and Pine Logistics Co. (the \"Customer\")\n\n1. The Notice Period is amended to 90 days.\n",
    "dated recital": "FIRST AMENDMENT\n\nThis First Amendment is made on March 1, 2023 between Alder Cloud L.L.C. and Pine Logistics "
                     "Corporation to the Master Services Agreement dated January 15, 2022.\n\n1. The Notice Period is amended to 90 days.\n",
}


def test_clean_party_names_compare_through_list_numbers_roles_joiners_recitals_and_dotted_forms():
    from context_runtime.contracts.link import clean_parties, clean_party_key, party_key
    alder, pine = party_key("Alder Cloud LLC"), party_key("Pine Logistics Co.")
    for written in ("(1) Alder Cloud LLC; and", "Alder Cloud, L.L.C.", "Alder Cloud LLC (the \"Supplier\")", "1. Alder Cloud LLC,"):
        assert clean_party_key(written) == alder, written
    for written in ("(2) Pine Logistics Co.", "Pine Logistics Company", "Pine Logistics Corporation to the Master Services Agreement"):
        assert clean_party_key(written) == pine, written
    # a parse that ran past the name is not a clean name: nothing is decided on it
    for written in ("the Supplier under clause 3", "Pine Logistics Co. dated 1 March 2023", "Alder Cloud LLC and Pine: the parties"):
        assert clean_party_key(written) is None, written
    assert clean_parties(["Alder Cloud LLC", "the Supplier under clause 3"]) is None and clean_parties([]) is None


def test_a_genuine_amendment_is_read_alike_in_any_folder_whatever_its_party_spelling():
    # a genuine amendment written with another spelling of the same parties is never set aside as another contract's: in the
    # base's folder or in another one, the producer and the verifier withhold or apply it alike, and the stale 60 days is never shown
    for name, a1 in GENUINE_SPELLINGS.items():
        same = _answered({"a": {"msa.txt": MSA, "a1.txt": a1}})
        other = _answered({"a": {"msa.txt": MSA}, "b": {"a1.txt": a1}})
        assert same[0] == other[0] and same[1] == other[1], name
        for mine, kept, _snap in (same, other):
            assert kept <= mine and ("notice period", "60 days") not in mine | kept, name


def test_an_unrelated_document_in_another_folder_still_never_drops_a_figure_after_the_spelling_fix():
    nda = ("MUTUAL NON-DISCLOSURE AGREEMENT\n\nThis Agreement is made on May 1, 2021 between Birch Data Ltd and Oak Freight Inc."
           "\n\n1. TERM: The Term is 3 years.\n")
    alone = _answered({"a": {"msa.txt": MSA}})
    for folder in ({"nda.txt": nda}, {"notes.txt": "Meeting notes. Nothing here.\n"}, *OTHER_FOLDERS.values()):
        mine, kept, _ = _answered({"a": {"msa.txt": MSA}, "b": folder})
        assert {x for x in mine if x[0] != "term"} == alone[0] and {x for x in kept if x[0] != "term"} == alone[1]


# ------------------------------------------------------------------------------------------------ B3: derivations in other sentences
DAY_UP = ("AMENDMENT No. 1 TO MASTER SERVICES AGREEMENT\n\nMade on March 1, 2023 " + PARTIES + "\n\n"
          "1. The Day Rate is amended to USD 3,000.\n")
FEE_BASE = ("MASTER SERVICES AGREEMENT\n\nThis Master Services Agreement is made on January 15, 2022 " + PARTIES + "\n\n"
            "1.1 DAY RATE: The Day Rate is USD 2,500.\n\n")


def test_a_derivation_in_the_next_sentence_or_another_clause_withholds_the_derived_figure():
    for fee in ("1.2 MONTHLY FEE: The Monthly Fee is USD 20,000. This amount is calculated as eight times the Day Rate.\n",
                "1.2 MONTHLY FEE: The Monthly Fee is USD 20,000.\n\n1.3 FEE CALCULATION: The Monthly Fee is calculated as 8 "
                "times the Day Rate.\n",
                "1.2 MONTHLY FEE: The Monthly Fee is USD 20,000.\n\n1.3 CALCULATION: Such fee equals 8 x the Day Rate.\n"):
        docs = {"msa.txt": FEE_BASE + fee, "a1.txt": DAY_UP}
        assert fact(docs, "monthly fee", "2022-06-01") == ("in_force", "USD 20,000"), fee      # before the change
        assert fact(docs, "day rate", "2023-06-01") == ("in_force", "USD 3,000"), fee
        assert fact(docs, "monthly fee", "2023-06-01")[1] is None, fee                     # never the stale USD 20,000
        mine, kept, _ = _answered({"a": docs})
        assert not any(k == "monthly fee" for k, _v in mine | kept), fee


def test_an_unrelated_sentence_with_derivation_wording_makes_no_dependency():
    from context_runtime.contracts.link import derived_inputs
    base = FEE_BASE + ("1.2 MONTHLY FEE: The Monthly Fee is USD 20,000.\n\n1.3 INVOICES: Invoices are calculated monthly in "
                       "arrears.\n")
    g = build("r", [Document("msa.txt", base)])
    assert [(k, i) for _f, k, i, _s in derived_inputs(g.linked)] == []
    docs = {"msa.txt": base, "a1.txt": DAY_UP}
    assert fact(docs, "monthly fee", "2023-06-01") == ("in_force", "USD 20,000")


def test_derivations_and_the_folder_rule_stay_fast_over_large_scopes():
    import time
    from context_runtime.contracts.link import derived_inputs
    clauses = "".join(f"2.{n} ITEM {n} FEE: The Item {n} Fee is USD {1000 + n}. This amount is calculated as {n} times the "
                      f"Day Rate plus the Item {n + 1} Fee.\n\n" for n in range(1, 301))
    big = FEE_BASE + clauses
    t0 = time.perf_counter()
    g = build("r", [Document("msa.txt", big)])
    pairs = derived_inputs(g.linked)
    assert len(pairs) >= 300 and time.perf_counter() - t0 < 60
    regs = {"a": {"msa.txt": MSA, "a1.txt": A1_DAY}}
    for n in range(40):
        regs[f"f{n:02d}"] = {f"nda{n}.txt": f"MUTUAL NON-DISCLOSURE AGREEMENT\n\nThis Agreement is made on May 1, 2021 between "
                                            f"Birch Data {n} Ltd and Oak Freight Inc.\n\n1. TERM: The Term is {n + 1} years.\n"}
    t0 = time.perf_counter()
    mine, kept, _ = _answered(regs)
    assert ("day rate", "USD 2,600") in kept and time.perf_counter() - t0 < 60
