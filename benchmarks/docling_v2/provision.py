import hashlib
import json
import pathlib

from huggingface_hub import snapshot_download

for size, sha in [
    ("500m", "5c755096c2bda47ca448794fb842f758dd959a58"),
    ("2b", "1188de9c73d1944d15bbd03ea8691fffe9d1ac09"),
]:
    d = json.load(open(size + ".json", encoding="utf-8"))
    assert d["sha"] == sha and d["cardData"]["license"] == "apache-2.0"
    files = {
        f["rfilename"]: f
        for f in d["siblings"]
        if f["rfilename"].endswith((".json", ".safetensors", ".jinja", ".md"))
    }
    root = pathlib.Path(
        snapshot_download(
            "ibm-granite/granite-docling-v2-" + size,
            revision=sha,
            allow_patterns=list(files),
            token=False,
            max_workers=2,
        )
    )
    for name, f in files.items():
        path = root / name
        assert path.stat().st_size == f["size"]
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if "lfs" in f:
            assert digest == f["lfs"]["sha256"]
        else:
            assert (
                hashlib.sha1(
                    b"blob " + str(f["size"]).encode() + b"\0" + path.read_bytes()
                ).hexdigest()
                == f["blobId"]
            )
        print(size, name, digest, flush=True)
