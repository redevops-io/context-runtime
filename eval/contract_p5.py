"""Shared P5 options and measures of the contract evaluations (``contract_extraction_eval.py``, ``contract_relations_eval.py``).

Modes (``--p5``):

* ``off``: the rules only (no proposer);
* ``model``: the live local model, through an approved endpoint (``--approved-endpoints FILE`` naming ``--model-url``);
* ``recorded``: recorded answers only (``--recorded FILE``, JSON or gzipped JSON); a request with no recorded answer is
  unavailable, so an offline run never calls a model;
* ``unavailable``: a proposer that never answers (the model is down).

Measures, kept apart: correctness (correct / wrong / withheld), coverage (share of answers whose analysis is complete),
abstention (withheld share of answerable queries), the human-confirmation burden (candidates a person would have to confirm,
per family and per document) and indexing performance (linking time, model calls and their latency).
"""
from __future__ import annotations

import gzip
import json
import pathlib
import statistics
import time
from collections import Counter
from typing import Any, Dict, List, Optional

RECORDED_SCHEMA = "context-runtime.p5-recorded/v1"


def add_arguments(ap) -> None:
    ap.add_argument("--p5", choices=("off", "model", "recorded", "unavailable"), default="off")
    ap.add_argument("--model-url", help="the approved endpoint's base URL (…/v1)")
    ap.add_argument("--approved-endpoints", type=pathlib.Path, help="the deployment's approved-endpoint file")
    ap.add_argument("--recorded", type=pathlib.Path, help="recorded answers (JSON or .json.gz)")
    ap.add_argument("--proposal-cache", type=pathlib.Path, help="a directory caching live answers")
    ap.add_argument("--record", type=pathlib.Path, help="write every answer used to this file (.json or .json.gz)")


def load_recorded(path: pathlib.Path) -> Dict[str, Any]:
    raw = gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes()
    doc = json.loads(raw.decode("utf-8"))
    if doc.get("schema") != RECORDED_SCHEMA:
        raise SystemExit(f"{path}: not a {RECORDED_SCHEMA} file")
    return doc


def make_proposer(a):
    if a.p5 == "off":
        return None
    from context_runtime.contracts.relations import (HttpTransport, LocalModelProposer, ProposalCache, ProposerUnavailable,
                                                     approved_endpoint, load_approved_endpoints, offline_transport)
    if a.p5 == "model":
        if not (a.model_url and a.approved_endpoints):
            raise SystemExit("--p5 model needs --model-url and --approved-endpoints")
        ep = approved_endpoint(a.model_url, load_approved_endpoints(str(a.approved_endpoints)))
        return LocalModelProposer(HttpTransport(ep), ep.model,
                                  cache=ProposalCache(str(a.proposal_cache) if a.proposal_cache else None),
                                  expected_root=ep.model_root)
    if a.p5 == "recorded":
        doc = load_recorded(a.recorded)
        m = doc["meta"]
        return LocalModelProposer(offline_transport, m["model"], model_root=m["model_root"], model_revision=m["revision"],
                                  artifact_digest=m["artifact_digest"], cache=ProposalCache(entries=doc["answers"]))

    def down(payload):
        raise ProposerUnavailable("the model endpoint is down")
    return LocalModelProposer(down, "unavailable", model_root="unavailable", artifact_digest="unavailable")


def write_recorded(proposer, path: pathlib.Path, extra: Optional[Dict[str, Any]] = None) -> int:
    """The answers this run used (or ``extra``'s too), sanitised: the answer text and the model revision only."""
    used = {c.cache_key for c in proposer.calls if not c.error}
    answers = dict((extra or {}).get("answers", {}))
    for k, v in proposer.cache.entries().items():
        if k in used:
            answers[k] = {"content": v.get("content", ""), "fingerprint": v.get("fingerprint", "")}
    doc = {"schema": RECORDED_SCHEMA,
           "meta": {"model": proposer.model, "model_root": proposer.model_root, "revision": proposer.model_revision,
                    "artifact_digest": proposer.artifact_digest, "prompt": proposer.extractor.version},
           "answers": dict(sorted(answers.items()))}
    raw = json.dumps(doc, sort_keys=True, separators=(",", ":")).encode("utf-8")
    path.write_bytes(gzip.compress(raw, mtime=0) if path.suffix == ".gz" else raw)
    return len(answers)


class Measures:
    """Correctness, coverage, abstention, confirmation burden and indexing performance over one set."""

    def __init__(self) -> None:
        self.c: Counter = Counter()
        self.link_seconds: List[float] = []
        self.pending_by_family: List[int] = []
        self.pending_by_document: Counter = Counter()
        self.documents = 0

    def snapshot(self, snap, seconds: float) -> None:
        self.link_seconds.append(seconds)
        fams: Counter = Counter()
        for shown, applied in getattr(snap, "confirmable", ()):
            if not applied:
                fams[shown.family_documents] += 1
                self.pending_by_document[(shown.registration_id, shown.path, shown.sha256)] += 1
        self.pending_by_family.extend(fams.values() or [0])
        self.documents += len(getattr(snap, "documents", {}))
        for so in getattr(snap, "sentence_outcomes", ()):
            self.c["sentences"] += 1
            self.c[f"sentence_{so.verdict}"] += 1

    def fact(self, f, answerable: bool, verdict: str) -> None:
        """``verdict``: correct | wrong | withheld | abstain_ok | answered_abstain."""
        self.c[verdict] += 1
        self.c["queries"] += 1
        self.c["answerable"] += answerable
        a = getattr(f, "analysis", None) if f is not None else None
        self.c["analysis_complete" if a is not None and a.complete else "analysis_partial"] += 1

    def summary(self, proposer=None) -> Dict[str, Any]:
        c = self.c
        out: Dict[str, Any] = {
            "correctness": {k: c[k] for k in ("correct", "wrong", "withheld", "abstain_ok", "answered_abstain")},
            "coverage": {"analysis_complete": c["analysis_complete"], "analysis_partial": c["analysis_partial"],
                         "complete_share": round(c["analysis_complete"] / c["queries"], 4) if c["queries"] else None},
            "abstention": {"withheld_share_of_answerable": round(c["withheld"] / c["answerable"], 4) if c["answerable"] else None},
            "confirmation_burden": {
                "pending_total": sum(self.pending_by_document.values()),
                "families": len(self.pending_by_family),
                "per_family_mean": round(statistics.mean(self.pending_by_family), 3) if self.pending_by_family else 0,
                "per_family_max": max(self.pending_by_family or [0]),
                "documents_with_pending": len(self.pending_by_document),
                "per_document_max": max(self.pending_by_document.values() or [0]),
                "per_document_mean_over_all_documents": round(sum(self.pending_by_document.values()) / self.documents, 4)
                if self.documents else 0},
            "sentences": {k: v for k, v in sorted(c.items()) if k.startswith("sentence")},
            "indexing": {"link_seconds_total": round(sum(self.link_seconds), 2),
                         "link_seconds_median": round(statistics.median(self.link_seconds), 4) if self.link_seconds else None},
        }
        if proposer is not None:
            calls = [x for x in proposer.calls if not x.cached and not x.error]
            secs = sorted(x.seconds for x in calls)
            out["indexing"].update({
                "model": proposer.model_root, "prompt": proposer.extractor.version,
                "model_calls": len(calls), "cached_calls": sum(x.cached for x in proposer.calls),
                "unavailable_calls": sum(bool(x.error) for x in proposer.calls),
                "sentences_offered": sum(x.sentences for x in proposer.calls),
                "model_seconds_total": round(sum(secs), 1),
                "model_seconds_median": round(secs[len(secs) // 2], 3) if secs else None,
                "model_seconds_p95": round(secs[int(len(secs) * 0.95)], 3) if secs else None})
        return out


def timed(fn, *args, **kw):
    t0 = time.perf_counter()
    out = fn(*args, **kw)
    return out, time.perf_counter() - t0
