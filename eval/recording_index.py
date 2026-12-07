"""Write the index of a recorded model-answer set (``context-runtime.p5-recorded/v1``) for replay harnesses.

The index names the model the answers came from and, per record, the document it answered and the record's digest, so a harness
can recompute ``relations.request_key`` for a document it holds and serve the single matching answer. The document of each record
is found by replaying the evaluation that recorded it (``--replay``, the same arguments as the recording run, ``--p5 recorded``):
every request key the proposer computes is tied to its document's sha256.

    python eval/recording_index.py RECORDED.json.gz --source-run "..." --replay relations --families 400
    python eval/recording_index.py RECORDED.json.gz --source-run "..." --replay extraction --er01 ... --resolver --allow-root ...

Writes ``RECORDED.index.json`` next to the recording: ``{"schema", "model", "model_root", "artifact_digest", "model_revision",
"prompt", "source_run", "records": [{"request_key", "document_sha", "sha256"}], "manifest_sha256"}`` where ``sha256`` is the
sha256 of the record's canonical JSON and ``manifest_sha256`` the sha256 of the canonical JSON of ``records``.
"""
from __future__ import annotations

import contextlib
import gzip
import hashlib
import io
import json
import pathlib
import sys
from typing import Dict, List

HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE))


def _canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _load(path: pathlib.Path) -> dict:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as fh:
        return json.load(fh)


def documents_of(replay: str, args: List[str], recorded: pathlib.Path) -> Dict[str, str]:
    """Replay the evaluation in recorded mode and tie every request key to its document's sha256."""
    from context_runtime.contracts import relations
    seen: Dict[str, str] = {}
    original = relations.LocalModelProposer.request_key

    def request_key(self, document_sha, messages, response_format):
        key = original(self, document_sha, messages, response_format)
        seen[key] = document_sha
        return key
    relations.LocalModelProposer.request_key = request_key
    try:
        mod = __import__("contract_relations_eval" if replay == "relations" else "contract_extraction_eval")
        with contextlib.redirect_stdout(io.StringIO()):
            mod.main([*args, "--p5", "recorded", "--recorded", str(recorded)])
    finally:
        relations.LocalModelProposer.request_key = original
    return seen


def write_index(recorded: pathlib.Path, source_run: str, docs: Dict[str, str]) -> pathlib.Path:
    data = _load(recorded)
    meta = data.get("meta", {})
    records = []
    for key, answer in sorted(data["answers"].items()):
        if key not in docs:
            raise SystemExit(f"record {key} was not requested by the replay: pass the arguments of the recording run")
        records.append({"request_key": key, "document_sha": docs[key], "sha256": hashlib.sha256(_canonical(answer)).hexdigest()})
    index = {"schema": "context-runtime.p5-recorded-index/v1", "model": meta.get("model", ""),
             "model_root": meta.get("model_root", ""), "artifact_digest": meta.get("artifact_digest", ""),
             "model_revision": meta.get("revision", ""), "prompt": meta.get("prompt", ""), "source_run": source_run,
             "recording_sha256": hashlib.sha256(recorded.read_bytes()).hexdigest(), "records": records,
             "manifest_sha256": hashlib.sha256(_canonical(records)).hexdigest()}
    out = recorded.with_name(recorded.name.split(".json")[0] + ".index.json")
    out.write_text(json.dumps(index, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return out


def main(argv: List[str]) -> int:
    recorded = pathlib.Path(argv[0])
    i = argv.index("--source-run")
    source_run = argv[i + 1]
    j = argv.index("--replay")
    replay, rest = argv[j + 1], argv[j + 2:]
    out = write_index(recorded, source_run, documents_of(replay, rest, recorded))
    print(out, json.loads(out.read_text(encoding="utf-8"))["manifest_sha256"])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
