"""Single resident converter process. Run only through the supervising service."""

import hashlib
import importlib.metadata
import io
import json
import os
import struct
import sys
from pathlib import Path


def build(root, arm):
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import (
        PdfPipelineOptions,
        RapidOcrOptions,
        VlmConvertOptions,
        VlmPipelineOptions,
    )
    from docling.datamodel.vlm_engine_options import MlxVlmEngineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption
    from docling.pipeline.vlm_pipeline import VlmPipeline

    if arm == "standard":
        fmt = PdfFormatOption(
            pipeline_options=PdfPipelineOptions(
                artifacts_path=root / "standard", ocr_options=RapidOcrOptions()
            )
        )
    else:
        spec = VlmConvertOptions.from_preset("granite_docling_v2_" + arm)
        spec.engine_options = MlxVlmEngineOptions(trust_remote_code=False)
        fmt = PdfFormatOption(
            pipeline_cls=VlmPipeline,
            pipeline_options=VlmPipelineOptions(artifacts_path=root / "vlm", vlm_options=spec),
        )
    return DocumentConverter(
        allowed_formats=[InputFormat.PDF], format_options={InputFormat.PDF: fmt}
    )


def main():
    output = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    root, arm, pages, max_size, identity = sys.argv[1:]
    converter = build(Path(root), arm)
    import pypdfium2 as pdfium
    from docling.datamodel.base_models import DocumentStream

    parser = f"docling-{importlib.metadata.version('docling')}/{arm}/{identity}"
    while header := sys.stdin.buffer.read(4):
        (length,) = struct.unpack("!I", header)
        raw = sys.stdin.buffer.read(length)
        if len(raw) != length:
            return
        try:
            source = pdfium.PdfDocument(raw)
            try:
                count = len(source)
                if not 0 < count <= int(pages) or any(
                    not (0 < w <= 2000 and 0 < h <= 2000)
                    for w, h in (source.get_page_size(i) for i in range(count))
                ):
                    raise ValueError
            finally:
                source.close()
            digest = hashlib.sha256(raw).hexdigest()
            result = converter.convert(
                DocumentStream(name=digest + ".pdf", stream=io.BytesIO(raw)),
                max_num_pages=int(pages),
                max_file_size=len(raw),
            )
            doc = result.document
            if result.status.value != "success" or set(doc.pages) != set(range(1, count + 1)):
                raise ValueError
            text = doc.export_to_markdown()
            if not text.strip() or len(text) > 2_000_000:
                raise ValueError
            payload = json.dumps(
                dict(
                    status="ok",
                    revision=digest,
                    model=arm,
                    parser=parser,
                    document=doc.export_to_dict(),
                    text=text,
                ),
                allow_nan=False,
            ).encode()
            if len(payload) > int(max_size):
                payload = b'{"status":"limit"}'
        except Exception:
            payload = b'{"status":"failed"}'
        output.write(struct.pack("!I", len(payload)) + payload)
        output.flush()


if __name__ == "__main__":
    main()
