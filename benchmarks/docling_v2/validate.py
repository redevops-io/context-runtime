"""Verify structured export round trips and independent synthetic reference presence."""

import hashlib
import json
from pathlib import Path

from docling_core.types.doc import DoclingDocument
from evidence import has_reference, observations


def check(root, row):
    stem = Path(row["file"]).stem
    raw = (root / (stem + ".json")).read_bytes()
    doc = DoclingDocument.model_validate_json(raw)
    rebuilt = DoclingDocument.model_validate_json(doc.model_dump_json())
    assert doc.export_to_dict() == rebuilt.export_to_dict()
    assert doc.export_to_markdown() == (root / (stem + ".txt")).read_text(encoding="utf-8")
    assert set(doc.pages) == {1}
    items = [item for item, _ in doc.iterate_items() if hasattr(item, "prov")]
    missing = sum(not item.prov for item in items)
    for item in items:
        for prov in item.prov:
            size = doc.pages[prov.page_no].size
            box = prov.bbox.to_top_left_origin(size.height)
            assert 0 <= box.l <= box.r <= size.width
            assert 0 <= box.t <= box.b <= size.height
    return {
        "source": row["file"],
        "revision": row["sha256"],
        "structured_sha256": hashlib.sha256(raw).hexdigest(),
        "elements": len(items),
        "missing_provenance": missing,
        "tables": len(doc.tables),
        "ref_in_export": has_reference(row["ref"], doc.export_to_markdown()),
    }


if __name__ == "__main__":
    for arm in ("standard", "500m", "2b"):
        rows = json.loads(Path("corpus/manifest.json").read_text(encoding="utf-8"))
        observations(arm, rows)
        for row in rows:
            print(json.dumps(dict(arm=arm, **check(Path("results") / arm, row))))
