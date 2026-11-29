from __future__ import annotations

import io
from typing import Sequence

from PIL import Image
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas


def build_pdf(pages: Sequence[Image.Image], orientation: str) -> bytes:
    """Create a multi-page PDF whose physical page size is exactly ISO A4."""
    if not pages:
        raise ValueError("At least one page image is required.")
    if orientation not in {"Portrait", "Landscape"}:
        raise ValueError("Orientation must be Portrait or Landscape.")
    page_size = A4 if orientation == "Portrait" else landscape(A4)
    output = io.BytesIO()
    document = canvas.Canvas(output, pagesize=page_size, pageCompression=1)
    document.setTitle("Handwritten pages")
    document.setAuthor("Handwriting Studio")
    width, height = page_size
    for page in pages:
        document.drawImage(
            ImageReader(page.convert("RGB")),
            0,
            0,
            width=width,
            height=height,
            preserveAspectRatio=False,
            mask="auto",
        )
        document.showPage()
    document.save()
    return output.getvalue()
