"""Replay a native-first no-text-layer fallback. Sum observed costs, not wall time."""

import json
import statistics
from pathlib import Path

from evidence import has_reference, observations

rows = json.loads(Path("corpus/manifest.json").read_text(encoding="utf-8"))
for arm in ("standard", "500m", "2b"):
    latencies = []
    refs = 0
    calls = 0
    for native, other, row in zip(
        observations("native", rows), observations(arm, rows), rows, strict=True
    ):
        assert native["file"] == other["file"] == row["file"]
        fallback = native["status"] == "no_text_layer"
        assert native["status"] == "ok" or fallback
        calls += int(fallback)
        text = (
            Path("results") / (arm if fallback else "native") / (row["ref"] + ".txt")
        ).read_text(encoding="utf-8")
        refs += int(has_reference(row["ref"], text))
        latencies.append(native["ms"] + (other["ms"] if fallback else 0))
    print(
        json.dumps(
            dict(
                fallback=arm,
                calls=calls,
                refs=refs,
                estimated_median_ms=statistics.median(latencies),
            )
        )
    )
