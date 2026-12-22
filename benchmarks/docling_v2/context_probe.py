"""Development corpus replay through Context Runtime's existing extractor seam."""

import hashlib
import json
import tempfile
from pathlib import Path

from context_runtime.ingest.extractors import MultimodalExtractor
from context_runtime.ingest.pipeline import ingest_corpus
from context_runtime.types import RawAsset


class Samples:
    def read(self):
        for row in json.loads(Path("corpus/manifest.json").read_text(encoding="utf-8")):
            p = Path("corpus") / row["file"]
            assert hashlib.sha256(p.read_bytes()).hexdigest() == row["sha256"]
            yield RawAsset(
                id=row["sha256"], uri=str(p.resolve()), mime="application/pdf", label=p.stem
            )


class Replay:
    def __init__(self, arm):
        self.root = Path("results") / arm

    def extract(self, asset):
        return (self.root / (asset.label + ".txt")).read_text(encoding="utf-8"), "pdf"


for arm in ("native", "standard", "500m", "2b"):
    with tempfile.TemporaryDirectory() as tmp:
        stats = ingest_corpus(
            Samples(),
            tmp + "/index",
            extractor=MultimodalExtractor() if arm == "native" else Replay(arm),
        )
        records = [
            json.loads(s)
            for s in Path(tmp, "index.manifest.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        print(arm, stats.written, stats.skipped_empty, len(set(x["source"] for x in records)))
