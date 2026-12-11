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
from functools import cache
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import fontocr  # noqa: E402


@cache
def load_font(name):
    path, index = fontocr.find_font(name)
    return fontocr.Font(path, index, fontocr.DEFAULT_CHARS)


class TestFontOCR(unittest.TestCase):
    """N.pdf is a scan of N.txt printed from Geany."""

    def check(self, name, font="DejaVu Sans Mono"):
        text = fontocr.ocr(load_font(font), HERE / f"{name}.pdf", geany=True)
        self.assertEqual(text, (HERE / f"{name}.txt").read_text())

    def test_1(self):
        self.check("1")

    def test_2(self):
        self.check("2")

    def test_3(self):
        self.check("3")

    def test_4(self):
        self.check("4")

    def test_5(self):
        self.check("5", "Noto Sans Mono Regular")

    def test_6(self):
        self.check("6", "Noto Sans Mono Regular")


if __name__ == "__main__":
    unittest.main()
