"""Deterministic lexical probe through current RAG chunking and DuckDB cosine."""

import collections
import hashlib
import json
import math
import re
import statistics
from pathlib import Path

from evidence import has_reference, observations
from redevops_rag.ingest import ingest
from redevops_rag.store import Store


class Probe(Store):
    def _load_fts(self):
        return False  # no network extension installation


class Lexical:
    dim = 4096

    def encode(self, texts):
        vectors = []
        for text in texts:
            v = [0.0] * self.dim
            for tok in re.findall("[a-z0-9]+", text.lower()):
                v[int(hashlib.sha256(tok.encode()).hexdigest(), 16) % self.dim] = 1.0
            vectors.append(v)
        return vectors


rows = json.loads(Path("corpus/manifest.json").read_text(encoding="utf-8"))
for arm in ("native", "standard", "500m", "2b"):
    obs = observations(arm, rows)
    assert [x["file"] for x in obs] == [x["file"] for x in rows]
    enc = Lexical()
    db = Probe(enc)
    root = Path("results") / arm
    ingest(db, enc, root)
    counts = collections.defaultdict(collections.Counter)
    for x, y in zip(rows, obs):
        file = Path(x["file"]).stem + ".txt"
        hits = db.semantic_search(x["query"], top_k=5, threshold=0.0)
        rank = next((i + 1 for i, h in enumerate(hits) if h["filename"] == file), 0)
        text = (root / file).read_text(encoding="utf-8")
        # A hit is only an extraction diagnostic. No field or source approval.
        exact = bool(re.search(r"(?<![\d.,+-])" + re.escape(x["expected"]) + r"(?![\d.,])", text))
        for key in ("all", x["mode"]):
            counts[key].update(
                n=1,
                nonempty=int(bool(text.strip())),
                value=int(exact),
                reference=int(has_reference(x["ref"], text)),
                top1=int(rank == 1),
                top5=int(rank > 0),
            )
    db.close()
    warm = sorted(o["ms"] for o in obs[1:])
    print(
        json.dumps(
            dict(
                arm=arm,
                counts=counts,
                cold_seconds=round(obs[0]["elapsed"], 3),
                warm_median_ms=statistics.median(warm),
                warm_p95_ms=warm[math.ceil(0.95 * len(warm)) - 1],
                peak_rss_mib=round(obs[-1]["rss"] / 2**20),
                statuses=collections.Counter(o["status"] for o in obs),
            )
        )
    )
