"""Map every document of a corpus with the doc-level prompt (no known terms), for the review-ceiling measurement.

  python eval/doclevel_mapall.py --cases-root ROOT --maps DIR --meta F [--live --approved-endpoints F --model-url U] --dump OUT

Live answers are stored under their request_key in DIR; the dump is written offline from DIR.
"""
import argparse
import concurrent.futures as cf
import json
import os
import pathlib
import sys

sys.path.insert(0, os.path.dirname(__file__))
from context_runtime.contracts import docmap as DM  # noqa: E402
from context_runtime.contracts.model import Document  # noqa: E402
from context_runtime.contracts.relations import (HttpTransport, ProposalCache, ProposerUnavailable, approved_endpoint,  # noqa: E402
                                                 load_approved_endpoints)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases-root", type=pathlib.Path, required=True)
    ap.add_argument("--maps", type=pathlib.Path, required=True)
    ap.add_argument("--meta", type=pathlib.Path, required=True)
    ap.add_argument("--dump", type=pathlib.Path, required=True)
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--approved-endpoints", type=pathlib.Path)
    ap.add_argument("--model-url")
    ap.add_argument("--concurrency", type=int, default=4)
    a = ap.parse_args()
    meta = json.loads(a.meta.read_text())
    kw = {k: meta[k] for k in ("model", "model_root", "artifact_digest")}
    docs = []
    for fam in sorted((a.cases_root / "families").iterdir()):
        for f in sorted((fam / "docs").glob("*.txt")):
            docs.append((fam.name, Document(f"{fam.name}/{f.name}", f.read_text(encoding="utf-8"))))
    cache = ProposalCache(str(a.maps))
    if a.live:
        ep = approved_endpoint(a.model_url, load_approved_endpoints(str(a.approved_endpoints)))
        t = HttpTransport(ep, timeout=900)
        m = DM.DocMapper(t, model_revision=meta["revision"], cache=cache, **kw)

        def one(item):
            fam, d = item
            mm = DM.DocMapper(t, model_revision=meta["revision"], cache=cache, **kw)
            r = mm.map(d, d.path.split("/")[-1].rsplit(".", 1)[0].replace("_", " "), "", [])
            return d.path, r is not None, (mm.calls[-1].error if mm.calls else "")
        with cf.ThreadPoolExecutor(a.concurrency) as ex:
            for i, (p, ok, err) in enumerate(ex.map(one, docs)):
                print(f"{i + 1}/{len(docs)} {p} {'ok' if ok else 'FAILED ' + err}", file=sys.stderr, flush=True)

    def never(_p):
        raise ProposerUnavailable("offline")
    out = {}
    calls = []
    for fam, d in docs:
        mm = DM.DocMapper(never, model_revision=meta["revision"], cache=cache, **kw)
        r = mm.map(d, d.path.split("/")[-1].rsplit(".", 1)[0].replace("_", " "), "", [])
        calls += mm.calls
        out[d.path] = None if r is None else {"sha256": d.sha256, "entries": [e.__dict__ for e in r.entries],
                                              "terms": [t.__dict__ for t in r.terms], "derived": [x.__dict__ for x in r.derived],
                                              "review_items": r.review_items(),
                                              "tokens": [mm.calls[-1].prompt_tokens, mm.calls[-1].completion_tokens],
                                              "seconds": mm.calls[-1].seconds}
    a.dump.write_text(json.dumps(out, default=list))
    print(f"mapped {sum(v is not None for v in out.values())}/{len(out)}", file=sys.stderr)


if __name__ == "__main__":
    main()
