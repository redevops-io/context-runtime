"""Use just the tracked Python packages from the recorded revisions."""

import json
import os
import subprocess
import tarfile
from pathlib import Path

versions = [
    ("agentic_os", "e91da4079fa4e8160ffe6e6cf23bf411170cea26"),
    ("src/redevops_rag", "623b54b4939e44546f1f558add2619c972b681fe"),
    ("context_runtime", "e658a115417e164165656c74398c3648bd210d76"),
]
out = Path("source")
out.mkdir()
for (package, sha), root in zip(versions, os.environ["PYTHONPATH"].split(os.pathsep), strict=True):
    repo = Path(root).resolve()
    if package.startswith("src/"):
        repo = repo.parent
    with open("package.tar", "wb") as f:
        subprocess.run(["git", "-C", str(repo), "archive", sha, package], stdout=f, check=True)
    with tarfile.open("package.tar") as tf:
        tf.extractall(out, filter="data")
    Path("package.tar").unlink()
Path("source.json").write_text(json.dumps(dict(versions)), encoding="utf-8")
