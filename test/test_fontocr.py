#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "freetype-py",
#     "fonttools",
#     "numba",
#     "numpy",
#     "opencv-python-headless",
#     "pymupdf",
#     "uharfbuzz",
# ]
# ///
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import fontocr  # noqa: E402


class TestFontOCR(unittest.TestCase):
    """N.pdf is a scan of N.txt printed from Geany."""

    @classmethod
    def setUpClass(cls):
        path, index = fontocr.find_font("DejaVu Sans Mono")
        cls.font = fontocr.Font(path, index, fontocr.DEFAULT_CHARS)

    def check(self, name):
        text = fontocr.ocr(self.font, HERE / f"{name}.pdf", geany=True)
        self.assertEqual(text, (HERE / f"{name}.txt").read_text())

    def test_1(self):
        self.check("1")

    def test_2(self):
        self.check("2")

    def test_3(self):
        self.check("3")

    def test_4(self):
        self.check("4")


if __name__ == "__main__":
    unittest.main()
