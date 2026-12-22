"""Bind smoke-test exports to their original observation before scoring."""

import hashlib
import json
import re
from pathlib import Path


def has_reference(ref, text):
    return re.search(r"(?<![\w-])" + re.escape(ref) + r"(?![\w-])", text) is not None


def verify(arm, row, observed):
    name = row["file"]
    digest = hashlib.sha256((Path("corpus") / name).read_bytes()).hexdigest()
    if (observed["arm"], observed["file"], observed["revision"]) != (
        arm,
        name,
        digest,
    ) or digest != row["sha256"]:
        raise ValueError("Wrong source or revision")
    base = Path("results") / arm / name
    for ext in ["txt"] if arm == "native" else ["txt", "json"]:
        if hashlib.sha256(base.with_suffix("." + ext).read_bytes()).hexdigest() != observed[ext]:
            raise ValueError("Mismatched conversion artifact")
    if observed["status"] not in (("ok", "no_text_layer") if arm == "native" else ("success",)):
        raise ValueError("Incomplete conversion")


def observations(arm, rows):
    data = [
        json.loads(line) for line in Path(arm + ".jsonl").read_text(encoding="utf-8").splitlines()
    ]
    for row, obs in zip(rows, data, strict=True):
        verify(arm, row, obs)
    return data
