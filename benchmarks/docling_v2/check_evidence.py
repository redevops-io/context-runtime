"""Negative checks using disposable files, without model imports."""

import hashlib
import tempfile
import unittest
from contextlib import chdir
from pathlib import Path

from evidence import has_reference, verify


class Tests(unittest.TestCase):
    def test_reference_boundaries(self):
        self.assertTrue(has_reference("QZ1731", "Invoice: QZ1731."))
        for value in ("QZ17310", "XQZ1731", "QZ1731-A"):
            self.assertFalse(has_reference("QZ1731", value))

    def test_swaps_and_failed_conversion(self):
        with tempfile.TemporaryDirectory() as temp, chdir(temp):
            root = Path("results/500m")
            root.mkdir(parents=True)
            Path("corpus").mkdir()
            Path("corpus/example.pdf").write_bytes(b"source")
            digest = hashlib.sha256(b"source").hexdigest()
            row = dict(file="example.pdf", sha256=digest)
            obs = dict(file=row["file"], arm="500m", revision=digest, status="success")
            for ext in ("json", "txt"):
                (root / ("example." + ext)).write_bytes(b"original")
                obs[ext] = hashlib.sha256(b"original").hexdigest()
            verify("500m", row, obs)
            for field in ("arm", "file", "revision", "status", "txt", "json"):
                with self.assertRaises(ValueError):
                    verify("500m", row, {**obs, field: "wrong"})
            for ext in ("txt", "json"):
                (root / ("example." + ext)).write_bytes(b"swapped")
            with self.assertRaises(ValueError):
                verify("500m", row, obs)


if __name__ == "__main__":
    unittest.main()
