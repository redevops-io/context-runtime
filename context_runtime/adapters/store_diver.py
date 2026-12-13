"""DIVER temporal-reasoning retriever — redevops-rag's ``diver_search`` exposed as a Context
Runtime temporal-slot RetrieverPlugin (``method="temporal"``).

Faithful to the merged redevops-rag DIVER (the ablation default: DIVER over a cheap **bge**
encoder, 0.448 NDCG@10 vs 0.337 for the DIVER+ReasonIR combo). The pipeline is
expand → hybrid-retrieve each sub-query → dedup union → (optional cross-encoder) → LLM
listwise rerank, driven by a ``reason_llm(system, user) -> str`` (the deployment's reasoning
upstream, e.g. KIMI). With ``reason_llm`` None it degrades to plain hybrid, so it is a safe
cold-start arm.

Opt-in only (``CR_DIVER=1``): it pulls redevops-rag's ``sentence-transformers`` + a bge model
and keeps its OWN bge index of the corpus, so it is heavier than the fastembed-native arms and
is wired only behind the flag. Same ``RetrieverPlugin`` seam (index / search / info) as
``TemporalDocumentRetriever``, so ``HopRouterRetriever`` can't tell them apart.
"""
from __future__ import annotations

import contextvars
import time
from typing import Any, Callable

from ..types import Hit, PluginInfo, Retrieval

# redevops-rag ranks with different score keys depending on the stage that produced a hit
# (rerank vs fused vs raw); take the first present so the panel gets an honest number.
_SCORE_KEYS = ("score", "rerank_score", "diver_score", "rrf", "similarity", "bm25")


def _score(d: dict) -> float:
    for k in _SCORE_KEYS:
        v = d.get(k)
        if isinstance(v, (int, float)):
            return float(v)
    return 0.0


def _row_id(d: dict) -> str:
    """The evidence id of a redevops-rag row: the chunk id the served Hit carries."""
    return str(d.get("chunk_id") or d.get("id") or "")


def _ms(since: float) -> float:
    return round((time.perf_counter() - since) * 1000.0, 1)


# The reasoning calls made by the search running in this context: (system prompt, output). Set only while
# DiverTemporalRetriever.search runs, so concurrent searches on other threads keep separate traces.
_CALLS: contextvars.ContextVar[list | None] = contextvars.ContextVar("diver_reason_calls", default=None)
# Token usage the reasoning upstream reported for those calls (a reason_llm that sees the usage calls note_usage).
_USAGE: contextvars.ContextVar[list | None] = contextvars.ContextVar("diver_reason_usage", default=None)


def note_usage(usage: Any) -> None:
    """Record the token usage of one reasoning call for the search running in this context (no-op outside a search)."""
    acc = _USAGE.get()
    if acc is not None and isinstance(usage, dict):
        acc.append({k: int(v) for k, v in usage.items()
                    if k in ("prompt_tokens", "completion_tokens", "total_tokens") and isinstance(v, (int, float))})


class DiverExecutionError(RuntimeError):
    """DIVER was asked to answer a request and could not do what it is for: its index is empty, no reasoning upstream is
    configured, or the query expansion came back empty (the upstream failed). Raised instead of answering with a single
    retrieval round under DIVER's name; the caller chooses the fallback and records it."""


def _recorded(reason_llm: Callable[[str, str], str]) -> Callable[[str, str], str]:
    """``reason_llm`` that also notes each call in the running search's trace. Prompts and outputs are not kept
    beyond the search, and only counts leave it."""
    def call(system: str, user: str) -> str:
        out = reason_llm(system, user)
        calls = _CALLS.get()
        if calls is not None:
            calls.append((system, out))
        return out
    return call


class DiverTemporalRetriever:
    """redevops-rag DIVER as the Context Runtime temporal arm.

    ``reason_llm(system, user) -> str`` drives DIVER's query expansion + listwise rerank; pass
    the deployment's reasoning upstream. Keep the store's embedder **bge** (the default) — do
    NOT use ReasonIREmbedder, which is the losing combined arm (0.337 vs 0.448 in the ablation).
    """

    name = "diver_temporal"

    def __init__(self, reason_llm: Callable[[str, str], str] | None = None, *,
                 embed_model: str | None = None, pool: int = 25, n_subqueries: int = 3,
                 db_path: str = ":memory:") -> None:
        # Lazy imports: redevops-rag (sentence-transformers/torch) is an opt-in [rag] extra,
        # so importing this module must not require it — only constructing the arm does.
        import os

        from redevops_rag.embed import make_embedder
        from redevops_rag.store import Store
        from redevops_rag.temporal import TemporalReasoningRetriever

        # Encoder is backend-selectable (REDEVOPS_RAG_EMBED_BACKEND, or CR_NEMOTRON=1 → nemotron): bge
        # by default, Nemotron-3-Embed-8B when flagged — so DIVER can be benched over either encoder.
        # embed_model only overrides the bge model name (Nemotron is picked by URL/env, not model path).
        _backend = os.environ.get("REDEVOPS_RAG_EMBED_BACKEND", "bge").strip().lower()
        self._embedder = (make_embedder("bge", model_name=embed_model)
                          if _backend == "bge" and embed_model else make_embedder(_backend))
        self._store = Store(self._embedder, db_path)
        self._reasoning = reason_llm is not None
        self._n_subqueries = n_subqueries
        self._plug = TemporalReasoningRetriever(_recorded(reason_llm) if reason_llm is not None else None,
                                                pool=pool, n_subqueries=n_subqueries)
        self._warned_empty = False

    # ── ingest ── (HopRouterRetriever.index() fans the corpus dir into this slot)
    def index(self, path: str) -> dict[str, Any]:
        from redevops_rag.ingest import ingest as _ingest

        # A persisted DuckDB store (db_path is a file) survives restarts: skip the expensive bge
        # embed when it is already populated, and only rebuild the (cheap) in-process FTS index.
        # This is what keeps a warm, pre-built index from re-embedding a large corpus every boot.
        if self._store.count() > 0:
            self._store.reindex_fts()
            return {"reused_chunks": self._store.count()}
        res = _ingest(self._store, self._embedder, path)
        self._store.reindex_fts()
        n = self._store.count()
        return res if isinstance(res, dict) else {"indexed_chunks": n}

    def _hit(self, d: dict, trace: dict) -> Hit:
        return Hit(
            chunk_id=str(d.get("chunk_id") or d.get("id") or ""),
            filename=d.get("filename") or "temporal",
            text=d.get("text") or "",
            score=round(_score(d), 4),
            meta={"source": "diver", "arm": "temporal", **(d.get("metadata") or {}), "diver": dict(trace)},
        )

    def _trace(self, calls: list, elapsed_s: float) -> dict:
        """What one search did, from the reasoning calls it made. ``rounds`` counts the retrieval rounds: the question,
        then one per sub-query the expansion returned (parsed as redevops-rag's ``_expand_query`` does). The listwise
        rerank is skipped when the union has no more candidates than asked for, so ``rerank_calls`` can be 0."""
        expand = [out for system, out in calls if system.startswith("Decompose")]
        rerank = [system for system, _ in calls if system.startswith("Rank the passages")]
        subqueries = sum(len([ln.strip("-•* ").strip() for ln in (out or "").splitlines() if ln.strip()]
                             [:self._n_subqueries]) for out in expand)
        return {"reasoning": self._reasoning, "rounds": 1 + subqueries, "subqueries": subqueries,
                "expand_calls": len(expand), "rerank_calls": len(rerank), "upstream_calls": len(calls),
                "elapsed_ms": round(elapsed_s * 1000.0, 1)}

    def search(self, query: str, k: int = 5, method: Retrieval = "temporal") -> list[Hit]:
        # Empty store ⇒ return nothing so HopRouterRetriever falls back to single-hop. Said once in the log, so an index
        # that was never built is not mistaken for DIVER answering.
        if self._store.count() == 0:
            if not self._warned_empty:
                self._warned_empty = True
                import logging
                logging.getLogger("context_runtime.diver").warning(
                    "the DIVER index is empty: temporal queries fall back to single-hop until the corpus is indexed")
            return []
        # Each hit carries meta["diver"]: the rounds, the reasoning calls (expansion, rerank) and the time this search
        # took, so /librechat/explain shows whether DIVER ran more than one round and what it cost upstream.
        calls: list = []
        token = _CALLS.set(calls)
        started = time.perf_counter()
        try:
            rows = self._plug.search(self._store, query, limit=k)
        finally:
            _CALLS.reset(token)
        trace = self._trace(calls, time.perf_counter() - started)
        return [self._hit(d, trace) for d in rows]

    @property
    def reasoning(self) -> bool:
        """Whether a reasoning upstream drives expansion and rerank (without one this arm is plain hybrid)."""
        return self._reasoning

    def search_traced(self, query: str, k: int = 5, *, scope=None) -> tuple[list[Hit], dict]:
        """DIVER with a per-hop trace and the evidence scope applied on every hop.

        The same pipeline, in the same order and with the same redevops-rag calls, as ``diver_search``: expand the
        question into sub-queries, hybrid-retrieve the question (instruction mode) and each sub-query (plain mode) with the
        pool size, union by document, listwise-rerank the union down to ``k`` (skipped when the union is not larger).
        What it adds: ``scope`` (an EvidenceScope, optional) filters every round's rows before they join the union, so a
        row outside the tenant's scope never reaches the rerank prompt sent upstream nor the result, and the result is
        filtered once more; and the trace records each hop's evidence ids, the rows the scope dropped, the reasoning calls,
        token usage when the upstream reports it, and per-stage time.

        Raises DiverExecutionError when it cannot run as DIVER (empty index, no reasoning upstream, empty expansion),
        rather than returning a single-round result under DIVER's name. A failed rerank call (empty reply) keeps the union
        order and is recorded as ``rerank_failed``: the evidence is still multi-round."""
        from redevops_rag import retrieve as rag

        if self._store.count() == 0:
            raise DiverExecutionError("the DIVER index is empty")
        if not self._reasoning:
            raise DiverExecutionError("no reasoning upstream is configured for DIVER")
        pool, n_sub = self._plug.pool, self._plug.n_subqueries
        reason = self._plug.reason_llm
        calls: list = []
        usage: list = []
        tok_c, tok_u = _CALLS.set(calls), _USAGE.set(usage)
        started = time.perf_counter()
        hops: list[dict] = []
        stage_ms: dict[str, float] = {}
        try:
            t = time.perf_counter()
            subs = rag._expand_query(reason, query, n_sub)
            stage_ms["expand"] = _ms(t)
            hops.append({"hop": 0, "kind": "expand", "upstream_calls": 1, "subqueries": [s[:300] for s in subs],
                         "latency_ms": stage_ms["expand"]})
            if not subs:
                raise DiverExecutionError("the DIVER query expansion returned no sub-queries (the reasoning upstream "
                                          "failed or replied empty)")
            cand: dict[Any, dict] = {}
            rounds = [(query, "instruct", "question")] + [(s, "plain", "subquery") for s in subs]
            t_rounds = time.perf_counter()
            for i, (q, mode, kind) in enumerate(rounds, start=1):
                t = time.perf_counter()
                rows = rag.hybrid_search(self._store, q, limit=pool, pool=pool, document_ids=None,
                                         recency_half_life_days=0.0, query_mode=mode)
                dropped = 0
                if scope is not None:
                    rows, dropped = scope.filter_rows(rows)
                for r in rows:
                    cand.setdefault(rag._ID(r), r)
                hops.append({"hop": i, "kind": "retrieve", "query_kind": kind, "query": q[:300],
                             "evidence": [_row_id(r) for r in rows], "dropped_by_scope": dropped,
                             "latency_ms": _ms(t)})
            stage_ms["retrieve_rounds"] = _ms(t_rounds)
            candidates = list(cand.values())
            hops.append({"hop": len(rounds) + 1, "kind": "union", "evidence": [_row_id(r) for r in candidates]})
            t = time.perf_counter()
            n_before = len(calls)
            ranked = rag._listwise_rerank(reason, query, candidates, k)
            reranked = len(calls) > n_before
            rerank_failed = reranked and not (calls[-1][1] or "").strip()
            stage_ms["rerank"] = _ms(t)
            dropped = 0
            if scope is not None:
                ranked, dropped = scope.filter_rows(ranked)
            hops.append({"hop": len(rounds) + 2, "kind": "rerank", "upstream_calls": 1 if reranked else 0,
                         "skipped": not reranked, "rerank_failed": rerank_failed,
                         "input": [_row_id(r) for r in candidates], "evidence": [_row_id(r) for r in ranked],
                         "dropped_by_scope": dropped, "latency_ms": stage_ms["rerank"]})
        finally:
            _CALLS.reset(tok_c)
            _USAGE.reset(tok_u)
        summary = self._trace(calls, time.perf_counter() - started)
        tokens = None
        if usage:
            tokens = {key: sum(u.get(key, 0) for u in usage) for key in ("prompt_tokens", "completion_tokens", "total_tokens")}
        trace = {**summary, "engine": "diver", "pool": pool, "hops": hops, "stage_ms": stage_ms, "tokens": tokens,
                 "rerank_failed": hops[-1]["rerank_failed"],
                 "dropped_by_scope": sum(h.get("dropped_by_scope", 0) for h in hops),
                 "evidence": hops[-1]["evidence"]}
        return [self._hit(d, summary) for d in ranked], trace

    def info(self) -> PluginInfo:
        return PluginInfo(name="diver_temporal", kind="retriever",
                          capabilities=frozenset({"temporal"}))
