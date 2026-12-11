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
    def test_1(self):
        """1.pdf is a scan of 1.txt printed from Geany."""
        path, index = fontocr.find_font("DejaVu Sans Mono")
        font = fontocr.Font(path, index, fontocr.DEFAULT_CHARS)
        text = fontocr.ocr(font, HERE / "1.pdf", geany=True)
        self.assertEqual(text, (HERE / "1.txt").read_text())


if __name__ == "__main__":
    unittest.main()
