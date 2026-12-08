"""Unit tests of the contract-facts extractor (``context_runtime.contracts``): text primitives, instrument identity, provisions,
assertions, each change form, effects, conditions, precedence, the linker's membership and target rules, and hostile-input
bounds. Synthetic text only."""
from __future__ import annotations

import time

import pytest
from graph_require import require

require("runtime_contracts.graph.x_contracts")

from runtime_contracts.graph.typed_value import ValueKind  # noqa: E402

from context_runtime.contracts import Document, LinkPolicy, build, extract_document  # noqa: E402
from context_runtime.contracts import text as T  # noqa: E402

BASE = """MASTER SERVICES AGREEMENT between Alder Systems Ltd ("Supplier") and Brook Logistics Inc ("Customer"), made on January 15, 2022.

1. Definitions

1.1 "Cure Period" means 45 days.

3.1 MONTHLY FEE: Customer shall pay Supplier a Monthly Fee of USD 13,600 each month.

3.2 PAYMENT PERIOD: Customer shall pay each undisputed invoice within 45 days of receipt.

5.1 WARRANTY PERIOD: Supplier warrants the Services for 24 months after delivery.

6.2 CURE RIGHT: A party in material breach may cure that breach within the Cure Period.
"""


def amendment(title: str, when: str, body: str, effect: str = "the date of signature") -> str:
    return (f"{title.upper()} between Alder Systems Ltd and Brook Logistics Inc, dated {when}; the changes below apply from {effect}.\n\n"
            f"WHEREAS the parties are bound by the Master Services Agreement made on January 15, 2022 and now agree as follows.\n\n"
            f"1. {body}\n")


def built(*docs, policy=None):
    return build("reg-1", [Document(p, t) for p, t in docs], policy=policy)


def changes_of(g, path):
    return [(c.change.op, c.target_kind, c.target_key or c.target_path, c.change.value.value_key() if c.change.value else None)
            for c in g.verified_changes() if c.path == path]


# ------------------------------------------------------------------------------------------------ text
def test_units_have_exact_offsets_and_split_marked_lines():
    text = "TITLE\n\n1.1 First clause.\n1.2 Second clause.\n\nA wrapped\nparagraph."
    units = T.split_units(text)
    assert [u.text for u in units] == ["TITLE", "1.1 First clause.", "1.2 Second clause.", "A wrapped\nparagraph."]
    assert all(text[u.start:u.end] == u.text for u in units)
    assert [(u.first_line, u.last_line) for u in units] == [(1, 1), (3, 3), (4, 4), (6, 7)]


def test_sentences_keep_verbatim_offsets():
    text = "The fee is USD 5. It is due in 30 days; interest is 1% per month."
    out = T.sentences(text, 10)
    assert [s for _, _, s in out] == ["The fee is USD 5.", "It is due in 30 days;", "interest is 1% per month."]
    assert all(text[a - 10:b - 10] == s for a, b, s in out)


@pytest.mark.parametrize("raw,iso", [("2022-08-18", "2022-08-18"), ("August 18, 2022", "2022-08-18"),
                                     ("18 August 2022", "2022-08-18"), ("1st of June 2026", "2026-06-01")])
def test_dates(raw, iso):
    assert T.dates_in(f"signed on {raw}.")[0][2] == iso


def test_impossible_dates_are_not_dates():
    assert T.dates_in("2022-02-30 and 31 April 2023") == []


@pytest.mark.parametrize("text,kind", [("USD 13,600", "money"), ("13600 USD", "money"), ("€ 1,250.50", "money"),
                                       ("5%", "percent"), ("30 business days", "duration"), ("(24) months", "duration"),
                                       ("1.5% per month", "rate"), ("25 named users", "count")])
def test_value_forms(text, kind):
    vs = T.value_matches(text)
    assert len(vs) == 1 and vs[0].kind == kind and text[vs[0].start:vs[0].end] == vs[0].raw


def test_words_for_numbers_and_ambiguous_symbols_are_not_values():
    assert T.value_matches("twenty-four months") == []
    from context_runtime.contracts.extract import typed
    assert [typed(v) for v in T.value_matches("$ 500")] in ([], [None])


def test_boilerplate_is_not_a_change():
    assert T.change_signals("The Agreement may be amended only in writing signed by both parties.") == []
    assert T.change_signals("Except as expressly modified by this instrument, all terms remain in full force.") == []
    assert T.change_signals("The Monthly Fee is varied from USD 5 to USD 6.")


# ------------------------------------------------------------------------------------------------ identity, provisions, assertions
def test_instrument_identity_parties_and_assertions():
    f = extract_document(Document("msa.txt", BASE))
    i = f.instrument
    assert (i.title, i.kind, i.executed, i.is_executed) == ("MASTER SERVICES AGREEMENT", "base", "2022-01-15", True)
    assert i.parties == ("Alder Systems Ltd", "Brook Logistics Inc")
    got = {(a.key, a.via, a.value.kind.value) for a in f.assertions}
    assert ("cure period", "term", "duration") in got and ("monthly fee", "caption", "money") in got
    assert ("warranty period", "caption", "duration") in got
    fee = next(a for a in f.assertions if a.key == "monthly fee")
    assert fee.value.amount_minor == 1360000 and BASE[fee.value_span.start:fee.value_span.end] == "USD 13,600"
    assert any(t.term == "Cure Period" for t in f.terms)


def test_a_clause_with_two_figures_states_no_single_value():
    f = extract_document(Document("b.txt", "AGREEMENT between A Co and B Co, made on 2022-01-01.\n\n"
                                          "2.1 FEES: The fee is USD 100 and the deposit is USD 50."))
    assert not [a for a in f.assertions if a.key == "fees"]


def test_a_draft_is_not_executed():
    f = extract_document(Document("d.txt", "DRAFT AMENDMENT NO. 2 (NOT EXECUTED) between A Co and B Co."))
    assert not f.instrument.is_executed


# ------------------------------------------------------------------------------------------------ change forms (verified end to end)
FORMS = [
    ("The Warranty Period is varied from 24 months to 12 months.", ("set", "slot", "warranty period", "12")),
    ("The Monthly Fee is amended to read USD 9,000 in the Agreement.", ("set", "slot", "monthly fee", "900000")),
    ("Section 3.2 is revised so that the operative figure is 30 days.", ("set", "slot", "payment period", "30")),
    ("In Section 3.1, the figure USD 13,600 is replaced by USD 5,600.", ("set", "slot", "monthly fee", "560000")),
    ("Section 5.1 (Warranty Period) is amended by deleting \"24 months\" and replacing it with \"36 months\".",
     ("set", "slot", "warranty period", "36")),
    ("The definition of \"Cure Period\" in the Agreement is amended to mean 15 days.", ("set", "slot", "cure period", "15")),
    ("The Monthly Fee shall be increased by 10% over the Monthly Fee in effect immediately before this instrument takes effect.",
     ("relative", "slot", "monthly fee", "10")),
    ("Section 5.1 (Warranty Period) is deleted in its entirety and replaced with \"[Reserved]\".", ("delete", "slot", "warranty period", None)),
    ("Notwithstanding anything to the contrary in the Agreement, the Payment Period shall be 60 days.", ("set", "slot", "payment period", "60")),
    ("The Payment Period shall be the same as the Cure Period.", ("setref", "slot", "payment period", None)),
]


def _num(vk):
    if vk is None:
        return None
    return str(vk.get("amount_minor", vk.get("amount", vk.get("n"))))


@pytest.mark.parametrize("sentence,want", FORMS)
def test_each_change_form_is_read_and_verified(sentence, want):
    g = built(("msa.txt", BASE), ("a1.txt", amendment("Amendment No. 1", "June 1, 2022", sentence)))
    got = [(op, k, key, _num(c.change.value.to_dict() if c.change.value else None))
           for c in g.verified_changes() if c.path == "a1.txt"
           for op, k, key in [(c.change.op, c.target_kind, c.target_key)]]
    if want[3] is not None and want[0] == "set":
        assert len(got) == 1 and got[0][:3] == want[:3]
        v = next(c for c in g.verified_changes() if c.path == "a1.txt").change.value
        assert want[3] in (str(v.amount_minor) if v.kind is ValueKind.MONEY else v.amount)
    else:
        assert [x[:3] for x in got] == [want[:3]]


def test_a_patch_of_an_amendment_targets_its_change():
    a1 = amendment("Supplemental Agreement (First)", "May 12, 2022", "The Warranty Period is varied from 24 months to 12 months.")
    a2 = amendment("Variation Agreement (Second)", "July 1, 2022",
                   "Paragraph 1 of Supplemental Agreement (First) is amended by replacing \"12 months\" with \"36 months\".")
    g = built(("msa.txt", BASE), ("a1.txt", a1), ("a2.txt", a2))
    p = [c for c in g.verified_changes() if c.path == "a2.txt"]
    assert len(p) == 1 and p[0].change.op == "patch" and p[0].target_path == "a1.txt" and p[0].change.value.amount == "36"


def test_a_stated_old_value_that_disagrees_leaves_the_change_unresolved():
    g = built(("msa.txt", BASE), ("a1.txt", amendment("Amendment No. 1", "June 1, 2022",
                                                      "The Warranty Period is varied from 18 months to 12 months.")))
    assert not changes_of(g, "a1.txt")
    assert [u.reason for u in g.linked.unresolved if u.path == "a1.txt"] == ["old_value_mismatch"]


def test_an_amender_signed_before_its_target_is_refused():
    a1 = amendment("Supplemental Agreement (First)", "May 12, 2022", "The Warranty Period is varied from 24 months to 12 months.")
    early = amendment("Variation Agreement (Second)", "March 1, 2022",
                      "Paragraph 1 of Supplemental Agreement (First) is amended by replacing \"12 months\" with \"36 months\".")
    g = built(("msa.txt", BASE), ("a1.txt", a1), ("a0.txt", early))
    assert not changes_of(g, "a0.txt")
    assert any(u.reason == "predating" for u in g.linked.unresolved if u.path == "a0.txt")


def test_a_synonym_is_left_unresolved_not_guessed():
    g = built(("msa.txt", BASE), ("a1.txt", amendment("Amendment No. 1", "June 1, 2022",
                                                      "The recurring service charge is amended to read USD 4,000 in the Agreement.")))
    assert not changes_of(g, "a1.txt")
    assert [u.reason for u in g.linked.unresolved if u.path == "a1.txt"] == ["no_candidate"]


def test_an_unreadable_change_is_kept_as_unparsed():
    g = built(("msa.txt", BASE), ("a1.txt", amendment("Amendment No. 1", "June 1, 2022",
                                                      "The parties have revised the commercial arrangements, which are hereby amended as discussed.")))
    assert any(u.reason == "unparsed" for u in g.linked.facts["a1.txt"].unresolved)


def test_a_change_qualified_to_some_orders_is_not_read_as_a_change_of_the_slot():
    g = built(("msa.txt", BASE), ("a1.txt", amendment("Amendment No. 1", "June 1, 2022",
                                                      "Notwithstanding the foregoing, for orders placed by Affiliates the Monthly Fee shall be USD 1,000.")))
    assert not changes_of(g, "a1.txt")
    assert any(u.reason == "partial_scope" for u in g.linked.facts["a1.txt"].unresolved)


def test_caption_reference_to_a_defined_term_is_a_set_by_reference():
    g = built(("msa.txt", BASE))
    refs = [c for c in g.verified_changes() if c.change.op == "setref"]
    assert [(c.target_key, c.ref_key) for c in refs] == [("cure right", "cure period")]


# ------------------------------------------------------------------------------------------------ effects, conditions, precedence
def test_effects_conditions_and_satisfaction():
    co = ("CHANGE ORDER NO. 2, made between Alder Systems Ltd and Brook Logistics Inc. Signed 2022-11-07. Effective 45 days after "
          "the date of the Consent Notice (A2).\n\nThe parties confirm the Master Services Agreement of January 15, 2022 and its "
          "variations and agree these changes.\n\n1. The amount stated in Section 3.1 is changed to USD 5,600.\n")
    notice = ("CONSENT NOTICE (A2) relating to the Master Services Agreement.\n\nNOTICE. Brook Logistics Inc confirms that the "
              "event required by the Change Order No. 2 occurred on 29 November 2022.\n")
    g = built(("msa.txt", BASE), ("co2.txt", co), ("notice.txt", notice))
    f = g.linked.facts["co2.txt"]
    assert [(e.kind, e.value.amount if e.value else None, e.counts_from) for e in f.effects] == [("after", "45", "Consent Notice (A2)")]
    assert [c.title for c in f.conditions] == ["Consent Notice (A2)"]
    # a notice "relating to" the agreement is a member of its family by its own heading (P5c task 2), with the role of a
    # notice: it states that the condition was satisfied
    m = g.linked.memberships["notice.txt"]
    assert (m.family, m.evidence, m.role) == ("msa.txt", "titled", "notice")
    assert [(c.path, c.notice) for c in g.linked.conditions] == [("co2.txt", "notice.txt")]
    g = built(("msa.txt", BASE), ("co2.txt", co), ("notice.txt", notice), policy=LinkPolicy(mutual=True))
    assert g.linked.family_of("notice.txt") == "msa.txt"
    assert [(c.path, c.notice) for c in g.linked.conditions] == [("co2.txt", "notice.txt")]
    assert changes_of(g, "co2.txt")[0][:3] == ("set", "slot", "monthly fee")


def test_effective_phrases():
    for phrase, kind in [("the date of signature", "on_signature"), ("30 days after the date of signature", "after"),
                         ("the first day of the month following signature", "on_date"), ("2022-08-01", "on_date"),
                         ("2022-03-01, with retroactive effect", "retroactive")]:
        f = extract_document(Document("a.txt", amendment("Amendment No. 1", "June 17, 2022", "The Monthly Fee is now USD 5.", phrase)))
        assert [e.kind for e in f.effects if e.applies_to == -1][:1] == [kind], phrase
    f = extract_document(Document("a.txt", amendment("Amendment No. 1", "June 17, 2022", "The Monthly Fee is now USD 5.",
                                                    "the first day of the month following signature")))
    assert f.effects[0].value.date == "2022-07-01"


def test_precedence_clauses():
    letter = ("ORDER OF PRECEDENCE LETTER to the Master Services Agreement between Alder Systems Ltd and Brook Logistics Inc, made on "
              "2022-04-23.\n\nWhere two instruments take effect on the same date and conflict, the earlier-signed instrument prevails.\n")
    g = built(("msa.txt", BASE), ("p.txt", letter))
    assert [p.kind for p in g.linked.facts["p.txt"].precedences] == ["earlier_prevails"]
    # its heading names the agreement by title, and its parties are the agreement's: a member (P5c task 1)
    assert g.linked.family_of("p.txt") == "msa.txt" and g.linked.memberships["p.txt"].evidence == "titled"
    assert built(("msa.txt", BASE), ("p.txt", letter), policy=LinkPolicy(parties=True)).linked.family_of("p.txt") == "msa.txt"
    no_rule = extract_document(Document("x.txt", "1. If two instruments conflict, and neither states that it prevails, the conflict is unresolved."))
    assert no_rule.precedences == ()


# ------------------------------------------------------------------------------------------------ membership
def test_membership_needs_title_and_date_or_parties():
    by_title = ("AMENDMENT NO. 1, dated June 1, 2022.\n\n1. Section 3.1 of the Master Services Agreement is revised so that the "
                "operative figure is USD 1.\n")
    g = built(("msa.txt", BASE), ("a.txt", by_title))
    assert g.linked.family_of("a.txt") is None and not changes_of(g, "a.txt")
    assert [u.reason for u in g.linked.unresolved if u.path == "a.txt"] == ["not_member"]


def test_a_register_listing_never_establishes_membership():
    reg = "CONTRACT REGISTER for the Master Services Agreement.\nDOC-1A2B3C: instrument; signed June 1, 2022.\n"
    lone = "AMENDMENT NO. 1, dated June 1, 2022.\n\n1. The Monthly Fee is varied from USD 13,600 to USD 1.\n"
    g = built(("msa.txt", BASE), ("REG.txt", reg), ("DOC-1A2B3C_Amendment.txt", lone))
    assert g.linked.family_of("DOC-1A2B3C_Amendment.txt") is None
    assert [r.instrument for r in g.linked.registers] == ["DOC-1A2B3C_Amendment.txt"]
    assert not changes_of(g, "DOC-1A2B3C_Amendment.txt")


def test_parties_that_disagree_block_membership():
    other = amendment("Amendment No. 1", "June 1, 2022", "The Monthly Fee is varied from USD 13,600 to USD 1.").replace(
        "Alder Systems Ltd and Brook Logistics Inc", "Corve Analytics LLC and Dunmore Retail plc")
    g = built(("msa.txt", BASE), ("a.txt", other))
    assert g.linked.family_of("a.txt") is None


def test_an_unrelated_note_with_the_same_words_and_values_changes_nothing():
    note = "Call notes.\n\nFrom now on the monthly fee is USD 0. The Monthly Fee is now USD 13,600."
    g1 = built(("msa.txt", BASE))
    g2 = built(("msa.txt", BASE), ("note.txt", note))
    assert g2.linked.family_of("note.txt") is None
    assert [(a.key, a.value) for a in g1.verified_assertions()] == [(a.key, a.value) for a in g2.verified_assertions()]
    assert [c.change for c in g1.verified_changes()] == [c.change for c in g2.verified_changes()]


def test_two_clauses_with_one_caption_make_a_by_name_change_unresolved():
    base = BASE + "\n8.1 MONTHLY FEE: Customer shall pay Supplier a Monthly Fee of USD 200 each month.\n"
    g = built(("msa.txt", base), ("a1.txt", amendment("Amendment No. 1", "June 1, 2022", "The Monthly Fee is amended to read USD 9.")),
              ("a2.txt", amendment("Amendment No. 2", "July 1, 2022", "Section 8.1 is revised so that the operative figure is USD 7.")))
    assert not changes_of(g, "a1.txt")
    assert any(u.reason == "ambiguous" for u in g.linked.unresolved if u.path == "a1.txt")
    assert changes_of(g, "a2.txt")[0][2] == "monthly fee §8.1"


# ------------------------------------------------------------------------------------------------ hostile input
def test_hostile_input_is_bounded():
    blob = ("Section 1.1 " * 5000) + ("is amended " * 3000) + ("USD 1," * 20000)
    started = time.monotonic()
    f = extract_document(Document("x.txt", blob + "\n\n" + "a" * (T.MAX_DOCUMENT_CHARS + 10)))
    assert time.monotonic() - started < 20
    assert f.partial_reasons


def test_a_long_sentence_is_not_read():
    long = "1. The Monthly Fee is varied from USD 1 to USD 2 " + "and so on " * 200 + "."
    g = built(("msa.txt", BASE), ("a.txt", amendment("Amendment No. 1", "June 1, 2022", long)))
    assert not changes_of(g, "a.txt")
