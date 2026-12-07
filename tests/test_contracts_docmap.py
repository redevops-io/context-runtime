"""Doc-level map prototype (``context_runtime.contracts.docmap``): a scripted model, no network.

The point under test is the owner's propagation example. The base states "the Monthly Fee is USD 20,000, being 8 times the
Day Rate", and an amendment changes the Day Rate:
* the C gate (attribution checks only, no graph) clears the Day Rate sentence for the Monthly Fee and leaves the old Monthly
  Fee in force. That is a wrong figure, so C fails the gate.
* the D gate (closure over the family's x-contracts graph) keeps the Monthly Fee withheld.
"""
from __future__ import annotations

import json
import re

import pytest
from graph_require import require

require("runtime_contracts.graph.resolved")

from contracts_p5_util import PA, PB, RECITAL, facts, state  # noqa: E402

from context_runtime.contracts import docmap as DM  # noqa: E402
from context_runtime.contracts import proposals as PR  # noqa: E402
from context_runtime.contracts.relations import ProposalCache  # noqa: E402

BASE = (f"MASTER SERVICES AGREEMENT between {PA} (\"Supplier\") and {PB} (\"Customer\"), made on 2022-01-10.\n\n"
        "1.1 \"Cure Period\" means 30 days.\n\n"
        "2.1 The professional services Day Rate is USD 2,500.\n\n"
        "3.1 MONTHLY FEE: Customer shall pay Supplier a Monthly Fee of USD 20,000 each month, being 8 times the Day Rate.\n\n"
        "3.2 PAYMENT PERIOD: Customer shall pay each undisputed invoice within 45 days of receipt.\n\n"
        "4.1 LIABILITY CAP: Each party's cumulative exposure is capped at USD 250,000.\n")
BASE_PLAIN = BASE.replace(", being 8 times the Day Rate", "")
AMEND = (f"AMENDMENT NO. 1 between {PA} and {PB}, dated 2022-06-01; the changes below apply from the date of signature.\n\n"
         f"{RECITAL}\n\n1. The professional services Day Rate is USD 3,000.\n")
KNOWN = ("Day Rate", "Monthly Fee", "Liability Cap", "Payment Period", "Cure Period")


def scripted(payload):
    """Every value sentence is 'about' the first known name it writes (Day Rate before Monthly Fee); 'none' otherwise."""
    data = json.loads(re.search(r"<data>\n(.*)\n</data>", payload["messages"][1]["content"], re.S).group(1))
    sents = {s["id"]: s["text"] for s in data["SENTENCES"]}
    out = []
    for sid in data["VALUE_SENTENCES"]:
        t = sents[sid]
        about = next((k for k in KNOWN if k.lower() in t.lower()), "none")
        val = re.search(r"USD [\d,]+|\d+ days", t)
        deps = ["Day Rate"] if about == "Monthly Fee" and "Day Rate" in t else []
        op = "states" if data["DOCUMENT"]["kind"] in ("base", "") else ("set" if about != "Day Rate" else "states")
        out.append({"id": sid, "about": about, "operation": op, "value": val.group(0) if val else "", "depends_on": deps,
                    "amends": ""})
    content = json.dumps({"terms": [], "sentences": out, "derived": []})
    return {"choices": [{"message": {"content": content}, "finish_reason": "stop"}], "system_fingerprint": "rev-1",
            "usage": {"prompt_tokens": 1, "completion_tokens": 1}}


def _run(base, mode):
    mapper = DM.DocMapper(scripted, "m", "root/m", "rev-1", "digest", cache=ProposalCache())
    reader = DM.DocMapReader(mapper)
    gate = DM.make_gate(reader, mode)
    PR.POST_CLASSIFY[:] = [gate]
    try:
        got, _snap = facts({"msa.txt": base, "a1.txt": AMEND}, reader, keys=("monthly fee", "liability cap"))
    finally:
        PR.POST_CLASSIFY[:] = []
    return {k: state(f) for k, f in got.items()}, gate


def test_without_a_dependency_both_gates_clear_the_day_rate_sentence():
    for mode in ("C", "D"):
        got, gate = _run(BASE_PLAIN, mode)
        assert got["monthly fee"] == ("in_force", "USD 20,000"), (mode, got, gate.why)


def test_c_presents_a_stale_derived_figure_and_d_withholds_it():
    got_c, _ = _run(BASE, "C")
    assert got_c["monthly fee"] == ("in_force", "USD 20,000")     # the stale figure: C is unsafe for derived values
    got_d, gate = _run(BASE, "D")
    assert got_d["monthly fee"][0] != "in_force", got_d
    assert gate.why.get("term_in_slot_closure", 0) >= 1


@pytest.mark.parametrize("mode", ["C", "D", "DS"])
def test_a_slot_the_sentence_names_is_never_cleared(mode):
    amend = AMEND.replace("Day Rate is USD 3,000.", "Day Rate is USD 3,000 instead of the Monthly Fee.")
    mapper = DM.DocMapper(scripted, "m", "root/m", "rev-1", "digest", cache=ProposalCache())
    reader = DM.DocMapReader(mapper)
    PR.POST_CLASSIFY[:] = [DM.make_gate(reader, mode)]
    try:
        got, _ = facts({"msa.txt": BASE_PLAIN, "a1.txt": amend}, reader, keys=("monthly fee",))
    finally:
        PR.POST_CLASSIFY[:] = []
    assert state(got["monthly fee"])[0] != "in_force"


def test_map_items_are_verified_against_the_text():
    from context_runtime.contracts.model import Document
    d = Document("a.txt", "The Day Rate is USD 3,000.\n")
    sents = DM.doc_sentences(d.text)
    m = DM.verify_map(d, sents, {"terms": [{"name": "Night Rate", "aliases": [], "defined_in": "s1", "kind": "quantity"}],
                                 "sentences": [{"id": "s1", "about": "Monthly Fee", "operation": "set", "value": "USD 9,999",
                                                "depends_on": ["Day Rate"], "amends": ""}], "derived": []}, "k")
    assert not m.terms[0].verified                       # the name is not written in its defining sentence
    e = m.entries[0]
    assert not e.about_written and not e.value_grounded and e.deps_written == ("Day Rate",)
