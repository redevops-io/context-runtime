"""Helpers of the P5 tests: a base agreement, amendments, a scripted model endpoint and the recorded local-model answers."""
from __future__ import annotations

import gzip
import json
import pathlib
import re

from contracts_resolver_util import family_key, link
from runtime_contracts.graph import x_contracts as X

from context_runtime.contracts.context import resolve_context
from context_runtime.contracts.relations import LocalModelProposer, ProposalCache, offline_transport

FIXTURE = pathlib.Path(__file__).parent / "fixtures" / "contract_relations_recorded.json.gz"
PA, PB = "Alder Systems Ltd", "Brook Logistics Inc"
MSA = (f"MASTER SERVICES AGREEMENT between {PA} (\"Supplier\") and {PB} (\"Customer\"), made on 2022-01-10.\n\n"
       "1.1 \"Cure Period\" means 30 days.\n\n"
       "3.1 MONTHLY FEE: Customer shall pay Supplier a Monthly Fee of USD 13,600 each month.\n\n"
       "3.2 PAYMENT PERIOD: Customer shall pay each undisputed invoice within 45 days of receipt.\n\n"
       "4.1 LIABILITY CAP: Each party's cumulative exposure is capped at USD 250,000.\n\n"
       "5.1 WARRANTY PERIOD: Supplier warrants the Services for 24 months after delivery.\n\n"
       "7.1 LATE FEE: A Late Fee of USD 100 applies to each late invoice.\n")
RECITAL = "WHEREAS the parties are bound by the Master Services Agreement made on 2022-01-10 and now agree as follows."
NINE = ["The recurring monthly charge is USD 15,000.", "Fees payable each month shall be USD 15,000.",
        "The monthly service charge payable by the Customer is USD 15,000.", "Customer shall pay Supplier USD 15,000 each month.",
        "The Customer will pay USD 15,000 per month for the Services.", "The Monthly Fees are USD 15,000.",
        "The Fee is USD 15,000 per month.", "From the date of this Amendment the Customer pays USD 15,000 a month.",
        '"Service Charge" means the monthly amount of USD 15,000.']
DECOYS = ["A one-off Onboarding Fee of USD 4200 applies to each new Statement of Work and is invoiced separately.",
          "The professional services Day Rate is USD 1,200 and is quoted per person, not per month."]
KEYS = ("monthly fee", "late fee", "liability cap", "payment period")
VALUE = ("in_force", "deleted")
PARAPHRASE = "The recurring monthly charge is USD 15,000."


def am(*body: str, dated: str = "2022-06-01") -> str:
    paras = [f"AMENDMENT NO. 1 between {PA} and {PB}, dated {dated}; the changes below apply from the date of signature.", RECITAL]
    return "\n\n".join(paras + [f"{k}. {s}" for k, s in enumerate(body, 1)])


def recorded_doc():
    return json.loads(gzip.decompress(FIXTURE.read_bytes()).decode("utf-8"))


def recorded() -> LocalModelProposer:
    doc = recorded_doc()
    m = doc["meta"]
    return LocalModelProposer(offline_transport, m["model"], model_root=m["model_root"], model_revision=m["revision"],
                              artifact_digest=m["artifact_digest"], cache=ProposalCache(entries=doc["answers"]))


def facts(docs, proposer, as_of="2022-07-01", keys=KEYS, **link_options):
    reader, snap = link({"reg-1": docs}, proposer=proposer, **link_options)
    fam = family_key(snap, "msa.txt")
    out = {}
    for k in keys:
        sd = snap.slots[(fam, k)]
        out[k] = resolve_context([X.slot_ref(sd.family_ref, sd.key)], reader, as_of, snap).facts[0]
    return out, snap


def state(f):
    return f.status.value, (f.value.raw if f.value is not None else None)


class Scripted:
    """A fake chat endpoint: ``answer(sentence, terms)`` gives the readings of one sentence (a list of dicts), or the raw
    ``content`` / ``finish_reason`` of the whole answer is forced."""

    def __init__(self, answer=None, *, content=None, finish="stop", fail=None):
        self.answer, self.content, self.finish, self.fail = answer, content, finish, fail
        self.requests = []

    def __call__(self, payload):
        self.requests.append(payload)
        if self.fail is not None:
            raise self.fail
        data = json.loads(re.search(r"<data>\n(.*)\n</data>", payload["messages"][1]["content"], re.S).group(1))
        terms = {t["name"].casefold(): t["id"] for t in data["TERMS"]}
        if self.content is not None:
            content = self.content
        else:
            readings = []
            for s in data["SENTENCES"]:
                for r in self.answer(s["text"], terms):
                    readings.append({"sentence": s["id"], "term": "none", "operation": "none", "value": "", "direction": "",
                                     "effective_date": "", "confidence": "high", **r})
            content = json.dumps({"readings": readings})
        return {"choices": [{"message": {"content": content}, "finish_reason": self.finish}], "model": "scripted",
                "system_fingerprint": "test"}


def proposer_of(transport, **kw):
    kw.setdefault("artifact_digest", "test-artifact")
    return LocalModelProposer(transport, "scripted", model_root="scripted-model", test_transport=True, **kw)


def none_for_all(sentence, terms):
    return [{}]


def fee_for(value, confidence="high"):
    def answer(sentence, terms):
        if value in sentence:
            return [{"term": terms["monthly fee"], "operation": "set", "value": value, "confidence": confidence}]
        return [{}]
    return answer
