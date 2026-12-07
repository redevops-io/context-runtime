"""Doc-level feasibility runs (methods A, B, C, D, DS) over an ER-01-shaped family file, with live or recorded model maps.

  python eval/doclevel_eval.py --er01 FILE --allow-root DIR --method D --maps DIR [--live --approved-endpoints F --model-url U]

* ``A``: rules only (``--p5 off``). ``B``: the sentence-level P5 proposer replaying ``--recorded``.
* ``C`` / ``D`` / ``DS``: the doc-level map (:mod:`context_runtime.contracts.docmap`) replaces the sentence-level proposer,
  and the gate of that mode runs after classification.
* ``--live`` first collects every map request the run needs (several rounds, because the gate asks for maps of documents the
  reader never offered), answers them concurrently against the approved endpoint, and stores each answer under its
  ``request_key`` in ``--maps``. The scored run is then always an offline replay of ``--maps``.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import contextlib
import io
import json
import os
import pathlib
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
import contract_extraction_eval as E  # noqa: E402
import contract_p5  # noqa: E402

from context_runtime.contracts import docmap as DM  # noqa: E402
from context_runtime.contracts import proposals as PR  # noqa: E402
from context_runtime.contracts import context as CTX  # noqa: E402
from context_runtime.contracts.relations import (HttpTransport, ProposalCache, ProposerUnavailable,  # noqa: E402
                                                 approved_endpoint, load_approved_endpoints)

META = pathlib.Path


def _identity(ep):
    t = HttpTransport(ep, timeout=900)
    served = next((m for m in t.models() if m.get("id") == ep.model), None)
    if served is None or (served.get("root") or served.get("id")) != ep.model_root:
        raise SystemExit(f"the endpoint does not serve {ep.model_root} as {ep.model}")
    r = t({"model": ep.model, "messages": [{"role": "user", "content": "ok"}], "max_tokens": 1, "temperature": 0,
           "chat_template_kwargs": {"enable_thinking": False}})
    rev = str(r.get("system_fingerprint") or "")
    if not rev:
        raise SystemExit("no system_fingerprint: answers cannot be keyed to a revision")
    return t, rev


def run(a, mapper, method):
    """One scored run; returns (summary, per-question seconds)."""
    reader = DM.DocMapReader(mapper) if method in ("C", "D", "DS") else None
    gate = DM.make_gate(reader, method) if reader is not None else None
    PR.POST_CLASSIFY[:] = [gate] if gate is not None else []
    orig_make = contract_p5.make_proposer
    if reader is not None:
        reader.calls, reader.model_root = [], mapper.model_root          # what Measures.summary reads
        contract_p5.make_proposer = lambda _a: reader
    q_secs = []
    orig_rc = CTX.resolve_context

    def timed_rc(*x, **k):
        t0 = time.perf_counter()
        try:
            return orig_rc(*x, **k)
        finally:
            q_secs.append(time.perf_counter() - t0)
    CTX.resolve_context = timed_rc
    argv = ["--er01", str(a.er01), "--resolver"] + sum((["--allow-root", str(r)] for r in a.allow_root), [])
    if method == "B":
        argv += ["--p5", "recorded", "--recorded", str(a.recorded)]
    try:
        with contextlib.redirect_stdout(io.StringIO()) as s:
            E.main(argv)
    finally:
        contract_p5.make_proposer = orig_make
        CTX.resolve_context = orig_rc
        PR.POST_CLASSIFY[:] = []
    out = json.loads(s.getvalue())
    res = {"resolver": out.get("er01_dev_resolver"), "measures": out.get("er01_dev_measures")}
    if reader is not None:
        maps = [m for m in reader.maps.values() if m is not None]
        res["maps"] = {"documents_mapped": len(maps), "documents_unmapped": sum(m is None for m in reader.maps.values()),
                       "review_items_total": sum(m.review_items() for m in maps),
                       "review_items_per_document_mean": round(statistics.mean([m.review_items() for m in maps]), 2) if maps else 0,
                       "entries": sum(len(m.entries) for m in maps),
                       "entries_about_written": sum(e.about_written for m in maps for e in m.entries),
                       "entries_value_grounded": sum(e.value_grounded for m in maps for e in m.entries),
                       "terms_verified": sum(t.verified for m in maps for t in m.terms), "terms": sum(len(m.terms) for m in maps),
                       "derived": sum(len(m.derived) for m in maps), "derived_verified": sum(d.verified for m in maps for d in m.derived),
                       "refused_items": sum(len(m.refused) for m in maps)}
        calls = [c for c in mapper.calls if not c.error]
        uniq = {}
        for c in calls:
            uniq.setdefault(c.cache_key, c)
        u = list(uniq.values())
        res["indexing"] = {"model_calls_per_document": 1, "documents": len(u),
                           "prompt_tokens_mean": round(statistics.mean([c.prompt_tokens for c in u]), 1) if u else 0,
                           "completion_tokens_mean": round(statistics.mean([c.completion_tokens for c in u]), 1) if u else 0,
                           "model_seconds_per_document_median": round(statistics.median([c.seconds for c in u]), 2) if u else 0,
                           "model_seconds_per_document_p95": round(sorted(c.seconds for c in u)[int(len(u) * .95)], 2) if u else 0,
                           "unavailable": sum(1 for c in mapper.calls if c.error)}
        res["gate_refusals"] = dict(sorted(gate.why.items()))
        if getattr(a, "dump_maps", None):
            dump = {m.sha256: {"path": m.path, "entries": [e.__dict__ for e in m.entries],
                               "terms": [t.__dict__ for t in m.terms], "derived": [x.__dict__ for x in m.derived],
                               "review_items": m.review_items()} for m in maps}
            a.dump_maps.write_text(json.dumps(dump, default=list))
            cleared = [{"candidate": cl.candidate, "slot": cl.slot, "term": cl.term} for so in getattr(gate, "log", []) for cl in so]
            res["cleared"] = cleared
        res["gate_cleared_pairs"] = gate.cleared
    res["query_seconds_median"] = round(statistics.median(q_secs), 4) if q_secs else None
    res["query_seconds_p95"] = round(sorted(q_secs)[int(len(q_secs) * .95)], 4) if q_secs else None
    return res


def load_case(path):
    """A corpus case WITHOUT its answer: ``expect`` and ``gold`` are dropped before anything reads it."""
    c = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    return {k: v for k, v in c.items() if k not in ("expect", "gold")}


def run_cases(a, mapper, method):
    """Every case of ``--cases-root`` (families/<F>/cases/legal/*.json): the question over the family's documents, as one
    registration, with ``resolve_context(question)``. Records what is presented; never reads the answer."""
    from runtime_contracts.graph import ScopeKind, ScopeRef
    from runtime_contracts.graph import x_contracts as X
    from context_runtime.contracts import Document, build
    from context_runtime.contracts.scope import RegistrationFacts, link_scope
    reader = None
    if method in ("C", "D", "DS"):
        reader = DM.DocMapReader(mapper)
    gate = DM.make_gate(reader, method) if reader is not None else None
    proposer = reader
    if method == "B" and a.live:
        from context_runtime.contracts.relations import LocalModelProposer
        ep = approved_endpoint(a.model_url, load_approved_endpoints(str(a.approved_endpoints)))
        proposer = LocalModelProposer(HttpTransport(ep, timeout=900), ep.model, cache=ProposalCache(str(a.b_cache)),
                                      expected_root=ep.model_root)
        a.b_meta.write_text(json.dumps({"model": proposer.model, "model_root": proposer.model_root,
                                        "revision": proposer.model_revision, "artifact_digest": proposer.artifact_digest}))
    elif method == "B":
        doc = contract_p5.load_recorded(a.recorded) if a.recorded and not a.b_cache else None
        from context_runtime.contracts.relations import LocalModelProposer, offline_transport
        m = json.loads(a.b_meta.read_text()) if a.b_meta else doc["meta"]
        proposer = LocalModelProposer(offline_transport, m["model"], model_root=m["model_root"], model_revision=m["revision"],
                                      artifact_digest=m["artifact_digest"],
                                      cache=ProposalCache(str(a.b_cache)) if a.b_cache else ProposalCache(entries=doc["answers"]))
    PR.POST_CLASSIFY[:] = [gate] if gate is not None else []
    rows, link_secs, q_secs = [], [], []
    try:
        for fam_dir in sorted((a.cases_root / "families").iterdir()):
            files = sorted((fam_dir / "docs").glob("*.txt"))
            docs = [Document(f.name, f.read_text(encoding="utf-8")) for f in files]
            t0 = time.perf_counter()
            g = build("gate", docs)
            scope = ScopeRef("gate", ScopeKind.SESSION_DOCUMENT, "gate")
            rs = X.ReaderScope((scope,))
            snap = link_scope(rs, [RegistrationFacts.from_graph(g, scope, "rcv1:" + "0" * 64)], proposer=proposer)
            link_secs.append(time.perf_counter() - t0)
            pending = sum(1 for _s, applied in getattr(snap, "confirmable", ()) if not applied)
            for cf_ in sorted((fam_dir / "cases" / "legal").glob("*.json")):
                case = load_case(cf_)
                t1 = time.perf_counter()
                ctx = CTX.resolve_context(case.get("question", ""), rs, case["as_of"], snap)
                q_secs.append(time.perf_counter() - t1)
                facts = []
                for f in ctx.facts:
                    an = getattr(f, "analysis", None)
                    facts.append({"slot": f.slot.key if hasattr(f.slot, "key") else str(f.slot), "status": f.status.value,
                                  "value": (f.value.to_dict() if f.value is not None else None),
                                  "raw": (f.value.raw if f.value is not None else None),
                                  "reasons": sorted(r.value for r in an.all_reasons) if an is not None else []})
                rows.append({"id": case["id"], "family": fam_dir.name, "as_of": case["as_of"], "facts": facts,
                             "family_pending_confirmations": pending})
    finally:
        PR.POST_CLASSIFY[:] = []
    res = {"cases": rows, "link_seconds_median": round(statistics.median(link_secs), 3),
           "query_seconds_median": round(statistics.median(q_secs), 4) if q_secs else None,
           "query_seconds_p95": round(sorted(q_secs)[int(len(q_secs) * .95)], 4) if q_secs else None}
    if gate is not None:
        res["gate_refusals"] = dict(sorted(gate.why.items()))
        res["gate_cleared_pairs"] = gate.cleared
        maps = [m for m in reader.maps.values() if m is not None]
        u = {c.cache_key: c for c in mapper.calls if not c.error}.values()
        res["indexing"] = {"documents": len(u), "unavailable": sum(1 for c in mapper.calls if c.error),
                           "prompt_tokens_mean": round(statistics.mean([c.prompt_tokens for c in u]), 1) if u else 0,
                           "completion_tokens_mean": round(statistics.mean([c.completion_tokens for c in u]), 1) if u else 0,
                           "model_seconds_per_document_median": round(statistics.median([c.seconds for c in u]), 2) if u else 0}
        res["maps"] = {"documents_mapped": len(maps), "review_items_per_document_mean":
                       round(statistics.mean([m.review_items() for m in maps]), 2) if maps else 0}
        if getattr(a, "dump_maps", None):
            a.dump_maps.write_text(json.dumps({m.sha256: {"path": m.path, "entries": [e.__dict__ for e in m.entries],
                                                          "review_items": m.review_items()} for m in maps}, default=list))
    return res


def collect(a, ident, mapper_kw):
    """Rounds of: run offline, collect the payloads it could not answer, answer them live and concurrently."""
    transport, rev = ident
    cache = ProposalCache(str(a.maps))
    for rnd in range(4):
        def never(_p):
            raise ProposerUnavailable("collect")
        m = DM.DocMapper(never, model_revision=rev, cache=cache, collected={}, **mapper_kw)
        (run_cases if a.cases_root else run)(a, m, "D")
        todo = {k: p for k, p in m.collected.items() if cache.get(k) is None}
        print(f"round {rnd}: {len(todo)} documents to map", file=sys.stderr, flush=True)
        if not todo:
            return

        def ask(item):
            k, p = item
            t0 = time.perf_counter()
            try:
                resp = transport(p)
            except Exception as exc:                          # noqa: BLE001
                return k, None, f"{type(exc).__name__}: {exc}"[:200]
            ch = (resp.get("choices") or [{}])[0]
            if ch.get("finish_reason") not in ("stop", None):
                return k, None, f"cut: {ch.get('finish_reason')}"
            u = resp.get("usage") or {}
            ans = {"content": (ch.get("message") or {}).get("content") or "", "fingerprint": str(resp.get("system_fingerprint") or ""),
                   "prompt_tokens": int(u.get("prompt_tokens") or 0), "completion_tokens": int(u.get("completion_tokens") or 0),
                   "seconds": round(time.perf_counter() - t0, 3)}
            try:
                json.loads(ans["content"])
            except ValueError:
                return k, None, "not json"
            if ans["fingerprint"] != rev:
                return k, None, "revision changed"
            return k, ans, ""
        errs = 0
        with cf.ThreadPoolExecutor(a.concurrency) as ex:
            for i, (k, ans, err) in enumerate(ex.map(ask, todo.items())):
                if ans is not None:
                    cache.put(k, ans)
                else:
                    errs += 1
                    print(f"  failed {k[:12]}: {err}", file=sys.stderr, flush=True)
                if i % 10 == 0:
                    print(f"  {i + 1}/{len(todo)}", file=sys.stderr, flush=True)
        if errs == len(todo):
            return


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--er01", type=pathlib.Path)
    ap.add_argument("--cases-root", type=pathlib.Path, help="an independent corpus root (families/<F>/docs, cases/legal)")
    ap.add_argument("--b-cache", type=pathlib.Path, help="B on a corpus: the sentence-level answer cache directory")
    ap.add_argument("--b-meta", type=pathlib.Path)
    ap.add_argument("--allow-root", type=pathlib.Path, action="append", default=[])
    ap.add_argument("--method", action="append", choices=("A", "B", "C", "D", "DS"), required=True)
    ap.add_argument("--recorded", type=pathlib.Path, help="B: the sentence-level recorded answers")
    ap.add_argument("--maps", type=pathlib.Path, help="the doc-map answer cache directory (one JSON per request_key)")
    ap.add_argument("--meta", type=pathlib.Path, help="the doc-map recording's meta file (model, root, revision, digest)")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--approved-endpoints", type=pathlib.Path)
    ap.add_argument("--model-url")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--dump-maps", type=pathlib.Path)
    a = ap.parse_args(argv)
    mapper_kw = None
    if a.maps:
        if a.live:
            ep = approved_endpoint(a.model_url, load_approved_endpoints(str(a.approved_endpoints)))
            ident = _identity(ep)
            meta = {"model": ep.model, "model_root": ep.model_root, "revision": ident[1], "artifact_digest": ep.artifact_digest,
                    "prompt": DM.DOC_PROMPT_VERSION}
            a.meta.write_text(json.dumps(meta, indent=1))
            mapper_kw = {k: meta[k] for k in ("model", "model_root", "artifact_digest")}
            collect(a, ident, mapper_kw)
        meta = json.loads(a.meta.read_text())
        mapper_kw = {k: meta[k] for k in ("model", "model_root", "artifact_digest")}
    out = {}
    for method in a.method:
        mapper = None
        if method in ("C", "D", "DS"):
            def offline(_p):
                raise ProposerUnavailable("offline: no recorded map for this request")
            mapper = DM.DocMapper(offline, model_revision=meta["revision"], cache=ProposalCache(str(a.maps)), **mapper_kw)
        t0 = time.perf_counter()
        out[method] = (run_cases if a.cases_root else run)(a, mapper, method)
        out[method]["wall_seconds"] = round(time.perf_counter() - t0, 1)
        print(f"{method}: {json.dumps(out[method].get('resolver') or len(out[method].get('cases', [])))}", file=sys.stderr, flush=True)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
