"""Offline-only development conversion comparison. No application data."""

import hashlib
import json
import resource
import sys
import time
from pathlib import Path

arm = sys.argv[1]
assert arm in ("native", "standard", "500m", "2b")
corpus = Path("corpus")
manifest = (corpus / "manifest.json").read_bytes()
assert (
    hashlib.sha256(manifest).hexdigest()
    == "0de58b0b87c118371b042038bf055dd5620b1d22c103e8a4d610b25ea72b1a61"
)
start = time.monotonic()
if arm == "native":
    from agentic_os.knowledge.extract import extract_text
else:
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
        opts = PdfPipelineOptions(
            artifacts_path=Path("standard").resolve(), ocr_options=RapidOcrOptions()
        )
        fmt = PdfFormatOption(pipeline_options=opts)
    else:
        spec = VlmConvertOptions.from_preset("granite_docling_v2_" + arm)
        spec.engine_options = MlxVlmEngineOptions(trust_remote_code=False)
        opts = VlmPipelineOptions(artifacts_path=Path("vlm").resolve(), vlm_options=spec)
        fmt = PdfFormatOption(pipeline_cls=VlmPipeline, pipeline_options=opts)
    converter = DocumentConverter(
        allowed_formats=[InputFormat.PDF], format_options={InputFormat.PDF: fmt}
    )
folder = Path("results") / arm
folder.mkdir(parents=True, exist_ok=True)
for row in json.loads(manifest):
    p = corpus / row["file"]
    assert hashlib.sha256(p.read_bytes()).hexdigest() == row["sha256"]
    t = time.monotonic()
    if arm == "native":
        r = extract_text(str(p.resolve()))
        status = r.reason or r.status
        text = r.text
    else:
        r = converter.convert(p, max_num_pages=1, max_file_size=1000000)
        status = r.status.value
        text = r.document.export_to_markdown()
        (folder / (p.stem + ".json")).write_text(
            json.dumps(r.document.export_to_dict()), encoding="utf-8"
        )
    (folder / (p.stem + ".txt")).write_text(text, encoding="utf-8")
    print(
        json.dumps(
            dict(
                file=p.name,
                arm=arm,
                revision=row["sha256"],
                txt=hashlib.sha256(text.encode()).hexdigest(),
                json=hashlib.sha256((folder / (p.stem + ".json")).read_bytes()).hexdigest()
                if arm != "native"
                else None,
                status=status,
                ms=round((time.monotonic() - t) * 1000, 2),
                elapsed=time.monotonic() - start,
                rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            )
        ),
        flush=True,
    )
