import hashlib
import json
import os
import socket
import struct
import threading

import pytest

from context_runtime.ingest.docling import MAX_OUTPUT, AdaptiveExtractor, Conversion, Worker
from context_runtime.types import RawAsset

PDF = b"%PDF-synthetic"


@pytest.mark.parametrize("reason", ["ok", "malformed", "limit_exceeded", "denied", "timeout"])
def test_no_model_on_native_outcome(reason):
    outcome = Conversion(reason)
    provider = AdaptiveExtractor(lambda _: outcome, object())
    assert provider.convert(RawAsset("x", mime="application/pdf", data=PDF)) is outcome


def test_disabled_and_ambiguous_inputs():
    provider = AdaptiveExtractor(lambda _: Conversion("no_text_layer"))
    assert provider.extract(RawAsset("x", mime="application/pdf", data=PDF)) == (
        "",
        "no_text_layer",
    )
    assert (
        provider.convert(RawAsset("x", mime="application/pdf", uri="file", data=PDF)).status
        == "unsupported"
    )


@pytest.mark.skipif(not hasattr(socket, "AF_UNIX") or os.name == "nt", reason="POSIX service")
@pytest.mark.parametrize("fault", ["digest", "model", "length", "valid"])
def test_bound_reply(monkeypatch, tmp_path, fault):
    monkeypatch.chdir(tmp_path)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server:
        server.bind("test.sock")
        server.listen()

        def reply():
            conn, _ = server.accept()
            with conn:
                stream = conn.makefile("rb")
                length, model = struct.unpack("!IB", stream.read(5))
                assert model == 0
                conn.sendall(bytes(4))
                assert stream.read(length) == PDF
                data = dict(
                    status="ok",
                    model="500m",
                    text="sample",
                    parser="test",
                    document={"schema_name": "DoclingDocument", "pages": {"1": {}}},
                    revision=hashlib.sha256(PDF).hexdigest(),
                )
                if fault == "model":
                    data["model"] = "2b"
                if fault == "digest":
                    data["revision"] = "old"
                payload = json.dumps(data).encode()
                conn.sendall(
                    struct.pack("!I", MAX_OUTPUT + 1 if fault == "length" else len(payload))
                    + payload
                )
                stream.close()

        t = threading.Thread(target=reply, daemon=True)
        t.start()
        p = AdaptiveExtractor(lambda _: Conversion("no_text_layer"), Worker("test.sock", timeout=2))
        r = p.convert(RawAsset("x", mime="application/pdf", data=PDF))
        t.join(2)
        assert r.status == ("ok" if fault == "valid" else "invalid_response")
