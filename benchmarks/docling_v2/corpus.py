"""Generate only synthetic development PDFs with frozen exact answer keys."""

import hashlib
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen.canvas import Canvas

root = Path("corpus")
root.mkdir()
records = []
for i in range(32):
    kind = ["Invoice", "Purchase order", "Credit note", "Contract amendment"][i % 4]
    mode = ["native", "scan", "low contrast", "appendix"][i // 4 % 4]
    ref = f"QZ{1731 + i * 13}"
    value = f"{103 + i * 23}.{(37 + i * 17) % 100:02d}"
    lines = [
        (40, 55, kind + " " + ref),
        (40, 115, "Account"),
        (310, 115, "Due USD"),
        (40, 155, "Harbor"),
        (310, 155, value),
        (40, 195, "Island"),
        (310, 195, "19.00"),
        (40, 260, "Review only"),
    ]
    if mode == "appendix":
        lines += [(310, 260, "Appendix B")]
    path = root / (ref + ".pdf")
    c = Canvas(str(path), pagesize=(480, 320), invariant=1)
    if mode in ("scan", "low contrast"):
        image = Image.new("RGB", (960, 640), "white")
        draw = ImageDraw.Draw(image)
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 32)
        for x, y, t in lines:
            draw.text((2 * x, 2 * y), t, font=font, fill="black" if mode == "scan" else "#999999")
        c.drawImage(ImageReader(image), 0, 0, 480, 320)
    else:
        c.setFont("Helvetica", 16)
        for x, y, t in lines:
            c.drawString(x, 320 - y, t)
    c.save()
    records.append(
        dict(
            file=path.name,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            kind=kind,
            mode=mode,
            query=f"{ref} Harbor amount due USD",
            expected=value,
            ref=ref,
        )
    )
(root / "manifest.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
