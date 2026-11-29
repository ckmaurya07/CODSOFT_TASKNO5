from __future__ import annotations

import re
import unittest

from PIL import Image

from handwriting_generator import DPI, render_pages
from pdf_generator import build_pdf
from text_preprocessing import normalize_text


class TextPreprocessingTests(unittest.TestCase):
    def test_normalize_text_keeps_paragraph_breaks_and_expands_tabs(self) -> None:
        self.assertEqual(normalize_text("first\r\n\r\n\tsecond"), "first\n\n    second")


class PageRenderingTests(unittest.TestCase):
    def test_render_preserves_blank_paragraph_lines_and_a4_dimensions(self) -> None:
        pages = render_pages(
            "First paragraph.\n\nSecond paragraph.",
            style="Neat School Handwriting",
            paper="A4 Ruled Paper",
            ink="Blue Ink",
            font_size_pt=16,
            line_spacing=1.5,
        )
        self.assertEqual(len(pages), 1)
        self.assertEqual(pages[0].size, (round(210 / 25.4 * DPI), round(297 / 25.4 * DPI)))

    def test_pdf_has_one_a4_page_per_rendered_image(self) -> None:
        pages = [
            Image.new("RGB", (100, 150), "white"),
            Image.new("RGB", (100, 150), "white"),
        ]
        data = build_pdf(pages, "Portrait")
        self.assertTrue(data.startswith(b"%PDF"))
        self.assertEqual(len(re.findall(rb"/Type\s*/Page\b", data)), 2)
        boxes = re.findall(rb"/MediaBox\s*\[\s*0\s+0\s+([\d.]+)\s+([\d.]+)\s*\]", data)
        self.assertEqual(len(boxes), 2)
        self.assertEqual(tuple(map(float, boxes[0])), (595.2756, 841.8898))

    def test_long_text_is_paginated_automatically(self) -> None:
        pages = render_pages(
            "\n".join(["A line of text"] * 80),
            style="Simple Handwriting",
            paper="A4 Plain White Paper",
            ink="Black Ink",
            font_size_pt=16,
            line_spacing=1.5,
        )
        self.assertGreater(len(pages), 1)

    def test_landscape_pdf_uses_landscape_a4_dimensions(self) -> None:
        data = build_pdf([Image.new("RGB", (150, 100), "white")], "Landscape")
        box = re.search(rb"/MediaBox\s*\[\s*0\s+0\s+([\d.]+)\s+([\d.]+)\s*\]", data)
        self.assertIsNotNone(box)
        self.assertEqual(tuple(map(float, box.groups())), (841.8898, 595.2756))


if __name__ == "__main__":
    unittest.main()
