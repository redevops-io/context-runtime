"""Optional, byte-only PDF fallback. The caller owns source admission and access checks."""

from __future__ import annotations

import hashlib
import json
import math
import socket
import struct
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from ..types import PluginInfo, RawAsset

MAX_INPUT = 16 << 20
MAX_OUTPUT = 32 << 20
MODELS = ("500m", "standard", "2b")


@dataclass(frozen=True)
class Conversion:
    status: str
    text: str = ""
    document: dict | None = None
    revision: str = ""
    parser: str = ""


def _read(sock, length, deadline):
    data = bytearray()
    while len(data) < length:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError
        sock.settimeout(remaining)
        part = sock.recv(min(65536, length - len(data)))
        if not part:
            raise EOFError
        data.extend(part)
    return bytes(data)


class Worker:
    """One private service per trust boundary. Never send filesystem paths or credentials."""

    def __init__(self, path: Path, *, model="500m", timeout=60.0):
        if model not in MODELS or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("invalid worker configuration")
        self.path, self.model, self.timeout = path, model, timeout

    def convert(self, pdf: bytes) -> Conversion:
        if not isinstance(pdf, bytes) or len(pdf) > MAX_INPUT or not pdf.startswith(b"%PDF-"):
            return Conversion("invalid_input")
        digest = hashlib.sha256(pdf).hexdigest()
        deadline = time.monotonic() + self.timeout
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
                sock.settimeout(self.timeout)
                sock.connect(str(self.path))
                sock.sendall(struct.pack("!IB", len(pdf), MODELS.index(self.model)))
                (size,) = struct.unpack("!I", _read(sock, 4, deadline))
                if size == 0:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError
                    sock.settimeout(remaining)
                    sock.sendall(pdf)
                    (size,) = struct.unpack("!I", _read(sock, 4, deadline))
                if not 0 < size <= MAX_OUTPUT:
                    return Conversion("invalid_response")
                data = json.loads(_read(sock, size, deadline))
            if data.get("status") in (
                "busy",
                "unavailable",
                "timeout",
                "limit",
                "failed",
                "model_mismatch",
            ):
                return Conversion(data["status"])
            if (
                data["status"] != "ok"
                or data["revision"] != digest
                or data["model"] != self.model
                or not isinstance(data["parser"], str)
                or not data["parser"]
                or not isinstance(data["text"], str)
                or not data["text"].strip()
                or data["document"]["schema_name"] != "DoclingDocument"
                or not data["document"]["pages"]
            ):
                return Conversion("invalid_response")
            return Conversion("ok", data["text"], data["document"], digest, data["parser"])
        except TimeoutError:
            return Conversion("timeout")
        except (OSError, EOFError):
            return Conversion("unavailable")
        except (KeyError, TypeError, ValueError, AttributeError, RecursionError):
            return Conversion("invalid_response")


class AdaptiveExtractor:
    """Inject the existing guarded native parser and an explicitly selected worker.

    native receives the same immutable RawAsset. It must return a Conversion and
    distinguish no_text_layer from refusal, partial extraction and parser failure.
    """

    def __init__(self, native: Callable[[RawAsset], Conversion], worker: Worker | None = None):
        self.native = native
        self.worker = worker

    def info(self):
        return PluginInfo(name="adaptive_pdf", kind="extractor", capabilities=frozenset({"pdf"}))

    def supports(self, asset):
        return (
            asset.mime == "application/pdf"
            and isinstance(asset.data, bytes)
            and asset.text is None
            and not asset.uri
        )

    def convert(self, asset):
        if not self.supports(asset):
            return Conversion("unsupported")
        pdf = asset.data
        native = self.native(asset)
        if native.status != "no_text_layer" or self.worker is None:
            return native
        return self.worker.convert(pdf)

    def extract(self, asset):
        result = self.convert(asset)
        if result.status != "ok":
            return "", result.status
        return result.text, "docling" if result.document is not None else "pdf"
