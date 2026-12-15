"""DIVER (CR_DIVER=1): a missing arm stops start-up instead of passing silently, and when the arm is there, a temporal
query really runs more than one retrieval round (the question, then the sub-queries) before the listwise rerank.

The functional test needs redevops-rag and DuckDB, and skips without them. It uses no network and no model: a small
bag-of-words embedder stands in for bge, and a scripted reasoning model stands in for the upstream."""
from __future__ import annotations

import hashlib
import math
import re
import sys

import pytest

import context_runtime.control_plane.app as cp
from context_runtime.adapters.store_router import HopRouterRetriever

# The answer needs two hops: the question names the project, the project names the person, the person's note names
# the city. The note shares no word with the question, so the question alone cannot retrieve it.
DOCS = {
    "falcon.txt": "Project Falcon is a satellite imaging programme. Its principal investigator is Dr. Mara Quill.",
    "quill.txt": "Mara Quill works from the Aurora research station in Tromso, beside the fjord.",
    "heron.txt": "Project Heron is a river survey. Its principal investigator is Dr. Ivo Brandt.",
    "brandt.txt": "Ivo Brandt keeps a field office in Ghent near the old harbour.",
    "budget.txt": "The programme budget for satellite imaging grew by twelve percent this year.",
}
QUESTION = "Which city hosts the base of the Project Falcon principal investigator?"
SUBQUERIES = ["Project Falcon principal investigator", "Mara Quill research station"]


class _BagOfWords:
    """A deterministic stand-in for bge: hashed word counts, unit length. Words of four letters or more only."""
    dim = 4096
    sim_floor = 0.3
    backend = "test"

    def encode(self, texts):
        return [self._vector(t) for t in texts]

    def _vector(self, text):
        v = [0.0] * self.dim
        for w in re.findall(r"[a-z]+", text.lower()):
            if len(w) >= 4:
                v[int(hashlib.sha256(w.encode()).hexdigest(), 16) % self.dim] += 1.0
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]


class _ScriptedReasoner:
    """The reasoning upstream: decomposes the question into SUBQUERIES, then ranks the person's note first."""

    def __init__(self):
        self.calls = []

    def __call__(self, system: str, user: str) -> str:
        if system.startswith("Decompose"):
            self.calls.append("expand")
            return "\n".join(SUBQUERIES)
        self.calls.append("rerank")
        numbered = dict(re.findall(r"\[(\d+)\] (.*)", user))
        first = [i for i, text in numbered.items() if "Mara Quill works" in text]
        return ", ".join(first + [i for i in numbered if i not in first])


class _NoSingleHop:
    def index(self, path):
        return {}

    def search(self, query, k, method="hybrid"):
        raise AssertionError("the temporal route fell back to single-hop")


def test_cr_diver_without_the_rag_extra_stops_start_up(monkeypatch):
    monkeypatch.setenv("CR_DIVER", "1")
    monkeypatch.setitem(sys.modules, "redevops_rag", None)          # the extra is not installed
    monkeypatch.setitem(sys.modules, "redevops_rag.embed", None)
    with pytest.raises(cp.DiverUnavailableError, match="CR_DIVER=1 but the DIVER temporal arm cannot be built"):
        cp._maybe_diver_temporal("t")


def test_without_cr_diver_there_is_no_temporal_arm_and_no_error(monkeypatch):
    monkeypatch.delenv("CR_DIVER", raising=False)
    monkeypatch.setitem(sys.modules, "redevops_rag", None)
    assert cp._maybe_diver_temporal("t") is None


def test_a_temporal_query_runs_more_than_one_retrieval_round(monkeypatch, tmp_path):
    pytest.importorskip("duckdb")
    rag = pytest.importorskip("redevops_rag.retrieve")
    import redevops_rag.embed

    corpus = tmp_path / "corpus"
    corpus.mkdir()
    for name, text in DOCS.items():
        (corpus / name).write_text(text, encoding="utf-8")
    note = str(corpus / "quill.txt")

    rounds = []                                                       # (query, documents it retrieved)
    real = rag.hybrid_search

    def recorded(store, query, *a, **kw):
        hits = real(store, query, *a, **kw)
        rounds.append((query, {h.get("document_id") for h in hits}))
        return hits

    reasoner = _ScriptedReasoner()
    monkeypatch.setattr(rag, "hybrid_search", recorded)
    monkeypatch.setattr(redevops_rag.embed, "make_embedder", lambda *a, **kw: _BagOfWords())
    monkeypatch.setattr(cp, "_make_reason_llm", lambda: reasoner)
    monkeypatch.setenv("CR_DIVER", "1")
    monkeypatch.delenv("CR_DIVER_DB_DIR", raising=False)

    diver = cp._maybe_diver_temporal("t")                             # the control plane's own factory
    router = HopRouterRetriever(single_hop=_NoSingleHop(), graph=None, temporal=diver)
    diver.index(str(corpus))
    assert diver._store.count() == len(DOCS)                          # one chunk per document

    hits = router.search(QUESTION, 2, "temporal")

    assert [q for q, _ in rounds] == [QUESTION, *SUBQUERIES]           # round 1, then one round per sub-query
    assert note not in rounds[0][1]                                    # the question alone does not reach the note
    assert note in rounds[2][1]                                        # the second hop does
    assert reasoner.calls == ["expand", "rerank"]
    assert all(h.meta["source"] == "diver" for h in hits)
    assert "Tromso" in hits[0].text                                    # the two-hop answer is served first

    # the trace /librechat/explain shows: three rounds, two upstream calls (one expansion, one rerank)
    trace = hits[0].meta["diver"]
    assert {k: v for k, v in trace.items() if k != "elapsed_ms"} == {
        "reasoning": True, "rounds": 3, "subqueries": 2, "expand_calls": 1, "rerank_calls": 1, "upstream_calls": 2}
    assert trace["elapsed_ms"] >= 0
    assert all(h.meta["diver"] == trace for h in hits)


def test_the_trace_counts_rounds_as_the_expansion_is_parsed():
    from context_runtime.adapters.store_diver import DiverTemporalRetriever

    arm = object.__new__(DiverTemporalRetriever)                      # no store or model needed for the counting
    arm._reasoning, arm._n_subqueries = True, 3
    calls = [("Decompose the query into 3 focused sub-queries ...", "- first\n\n* second\nthird\nfourth"),
             ("Rank the passages by usefulness ...", "2, 0, 1")]
    trace = arm._trace(calls, 0.0123)
    assert trace == {"reasoning": True, "rounds": 4, "subqueries": 3, "expand_calls": 1, "rerank_calls": 1,
                     "upstream_calls": 2, "elapsed_ms": 12.3}
    assert arm._trace([], 0.0)["rounds"] == 1                         # no reasoning call: the question only


def test_explain_rows_carry_the_diver_trace_and_fallback_rows_do_not():
    from types import SimpleNamespace

    from context_runtime.integrations.librechat import LibreChatTenant
    from context_runtime.types import Hit

    trace = {"reasoning": True, "rounds": 3, "subqueries": 2, "expand_calls": 1, "rerank_calls": 1,
             "upstream_calls": 2, "elapsed_ms": 4.0}
    tenant = SimpleNamespace(calibration=None)
    diver_row = LibreChatTenant._compare_hit(tenant, "temporal", Hit(
        chunk_id="c1", filename="quill.txt", text="Mara Quill works from Tromso", score=0.9,
        meta={"source": "diver", "diver": trace}))
    fallback_row = LibreChatTenant._compare_hit(tenant, "temporal", Hit(
        chunk_id="c2", filename="falcon.txt", text="Project Falcon", score=0.5, meta={}))
    assert diver_row["diver"] == trace and diver_row["diver"] is not trace
    assert "diver" not in fallback_row


def test_a_sharded_tenant_says_at_start_up_that_diver_does_not_answer_it(monkeypatch, tmp_path, caplog):
    import context_runtime.adapters.store_semantic as semantic

    class _Single:
        def index(self, path):
            return {}

        def search(self, query, k, method="hybrid"):
            return []

    shard = tmp_path / "notes"
    shard.mkdir()
    (shard / "a.txt").write_text("Mara Quill works from Tromso.", encoding="utf-8")
    monkeypatch.setenv("CR_EMBEDDINGS", "1")
    monkeypatch.setattr(semantic, "embeddings_available", lambda: True)
    monkeypatch.setattr(semantic, "HybridRetriever", _Single)
    monkeypatch.setattr(cp, "_maybe_diver_temporal", lambda tenant_id="": object())   # an arm was built

    with caplog.at_level("WARNING", logger="context_runtime.diver"):
        cp._build_lc_retriever(f"notes:{shard}", tenant_id="mixed")
    assert "tenant mixed: CR_DIVER=1 but the tenant is sharded" in caplog.text

    caplog.clear()
    monkeypatch.setattr(cp, "_maybe_diver_temporal", lambda tenant_id="": None)        # no CR_DIVER: no warning
    with caplog.at_level("WARNING", logger="context_runtime.diver"):
        cp._build_lc_retriever(f"notes:{shard}", tenant_id="mixed")
    assert "sharded" not in caplog.text
