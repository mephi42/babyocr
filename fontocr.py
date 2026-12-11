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
"""OCR a scanned PDF that was printed in a known, installed font.

This is template-based Document Image Decoding (Kopec & Chou, "Document
Image Decoding Using Markov Source Models", IEEE PAMI 16(6), 1994): glyph
templates are rendered from the font file, and each text line is decoded by
a Viterbi search for the glyph sequence and positions that best explain the
line's pixels under an asymmetric bit-flip channel.  Kerning and ligatures
come from HarfBuzz, so the advance model matches what a shaping layout
engine would have printed.

    fontocr.py "DejaVu Serif" scan.pdf -o out.txt
"""

import argparse
import math
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import cv2
import freetype
import numba
import numpy as np
import pymupdf
import uharfbuzz as hb
from fontTools.ttLib import TTCollection, TTFont

DEFAULT_CHARS = "".join(chr(c) for c in range(33, 127)) + "‘’“”–—…•§°±×€£©®"
LIGATURES = ("ff", "fi", "fl", "ffi", "ffl", "ft", "st")

# Template ink pixels are classed by depth inside the outline (>= 3, 2, 1);
# each class gets its own P(black), estimated from the scan, which absorbs
# stroke-weight differences between the font and the print.  Template paper
# pixels carry no weight, so that adjacent glyphs never claim the same ink.
NCLASS = 3
# Log-likelihood penalties: per glyph or space, and for case and letter/digit
# changes inside a word.  The pixel channel treats neighbouring pixels as
# independent, which inflates image evidence in proportion to glyph area, so
# the glyph cost scales with em**2 (40 at 11pt, 300dpi).
GLYPH_COST_PER_EM2 = 0.02
TRANSITION_PENALTY = 10.0
# Print models tried: blur in pixels at 300dpi, and coverage threshold.
BLURS = (0, 0.4, 0.7, 1.0, 1.4, 1.9, 2.5)
LEVELS = (0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)
# Glyphs are rendered at these horizontal subpixel offsets: whether a stem
# covers n or n + 1 pixels depends on where it falls on the pixel grid.
PHASES = (0, 1 / 3, 2 / 3)

# Each line being decoded holds a score array of tens of MB.
_pool = ThreadPoolExecutor(min(8, os.cpu_count() or 1))


# ---------------------------------------------------------------- font lookup


def _key(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _font_files():
    seen = set()
    if shutil.which("fc-list"):
        out = subprocess.run(
            ["fc-list", "--format", "%{file}\n"], capture_output=True, text=True
        ).stdout
        for line in out.splitlines():
            seen.add(Path(line))
            yield Path(line)
    home = Path.home()
    dirs = [
        home / ".fonts",
        home / ".local/share/fonts",
        home / "Library/Fonts",
        Path("/usr/share/fonts"),
        Path("/usr/local/share/fonts"),
        Path("/Library/Fonts"),
        Path("/System/Library/Fonts"),
    ]
    for var, sub in (("WINDIR", "Fonts"), ("LOCALAPPDATA", "Microsoft/Windows/Fonts")):
        if os.environ.get(var):
            dirs.append(Path(os.environ[var]) / sub)
    for d in dirs:
        if d.is_dir():
            for f in d.rglob("*"):
                if (
                    f.suffix.lower() in (".ttf", ".otf", ".ttc", ".otc")
                    and f not in seen
                ):
                    seen.add(f)
                    yield f


def find_font(name):
    """Return (path, face index) for a font file path or an installed font's
    full name, PostScript name, or family name (regular style)."""
    p = Path(name).expanduser()
    if p.is_file():
        return str(p), 0
    want = _key(name)
    family_match = None
    for f in _font_files():
        try:
            file = open(f, "rb")
        except OSError:
            continue
        with file:
            try:
                if f.suffix.lower() in (".ttc", ".otc"):
                    fonts = TTCollection(file, lazy=True).fonts
                else:
                    fonts = [TTFont(file, lazy=True)]
            except Exception:
                continue
            for i, tt in enumerate(fonts):
                try:
                    names = tt["name"]
                except Exception:
                    continue

                def get(nid):
                    return names.getDebugName(nid) or ""

                if want in (_key(get(4)), _key(get(6))):
                    return str(f), i
                family = get(16) or get(1)
                style = get(17) or get(2)
                if want == _key(family) and _key(style) in (
                    "regular",
                    "book",
                    "roman",
                    "normal",
                ):
                    family_match = family_match or (str(f), i)
    if family_match:
        return family_match
    sys.exit(f"fontocr: font not found: {name!r}")


# ------------------------------------------------------------ glyph templates


@dataclass
class Unit:
    """A unit of text that prints as a fixed glyph cluster: one character,
    or a ligature."""

    text: str
    glyphs: list  # (glyph id, x, y) in font units, relative to the pen
    advance: int  # font units


class Font:
    def __init__(self, path, index, chars):
        self.path = path
        self.face = freetype.Face(path, index)
        hbface = hb.Face(hb.Blob.from_file_path(path), index)
        self.upem = hbface.upem
        self.hb = hb.Font(hbface)
        with TTFont(path, fontNumber=index, lazy=True) as tt:
            cmap = tt.getBestCmap() or {}
        chars = [c for c in dict.fromkeys(chars) if ord(c) in cmap]
        self.units = [self._unit(c) for c in chars]
        for lig in LIGATURES:
            if all(ord(c) in cmap for c in lig) and len(self._shape(lig)) < len(lig):
                self.units.append(self._unit(lig))
        self.units = [u for u in self.units if u and all(g[0] for g in u.glyphs)]
        self.space = sum(a for _, a, _, _ in self._shape(" "))
        self.kern = self._kerning()
        self.trans = np.array(
            [[_transition(a.text, b.text) for b in self.units] for a in self.units]
        )
        self._cache = {}
        self._coverage = {}

    def _shape(self, text):
        buf = hb.Buffer()
        buf.add_str(text)
        buf.guess_segment_properties()
        hb.shape(self.hb, buf, {"kern": True, "liga": True})
        return [
            (i.codepoint, p.x_advance, p.x_offset, p.y_offset)
            for i, p in zip(buf.glyph_infos, buf.glyph_positions)
        ]

    def _unit(self, text):
        glyphs, pen = [], 0
        for gid, adv, xo, yo in self._shape(text):
            glyphs.append((gid, pen + xo, yo))
            pen += adv
        return Unit(text, glyphs, pen)

    def _kerning(self):
        n = len(self.units)
        kern = np.zeros((n, n), np.int32)
        for i, a in enumerate(self.units):
            na = len(a.glyphs)
            for j, b in enumerate(self.units):
                shaped = self._shape(a.text + b.text)
                if len(shaped) == na + len(b.glyphs):
                    kern[i, j] = sum(s[1] for s in shaped[:na]) - a.advance
        return kern

    def coverage(self, scale, phase):
        """Per unit: anti-aliased coverage (0-255), and the column and row
        of its top left corner relative to the origin (rows up)."""
        key = (scale, phase)
        if key in self._coverage:
            return self._coverage[key]
        face = self.face
        face.set_char_size(0, round(scale * self.upem * 64))
        flags = freetype.FT_LOAD_RENDER | freetype.FT_LOAD_NO_HINTING
        out = []
        for u in self.units:
            parts = []
            for gid, x, y in u.glyphs:
                face.set_transform(
                    freetype.Matrix(0x10000, 0, 0, 0x10000),
                    freetype.Vector(
                        round((x * scale + phase) * 64), round(y * scale * 64)
                    ),
                )
                face.load_glyph(gid, flags)
                bm = face.glyph.bitmap
                a = np.array(bm.buffer, np.uint8)
                a = (
                    a.reshape(bm.rows, bm.pitch)[:, : bm.width]
                    if bm.rows
                    else np.zeros((0, 0), np.uint8)
                )
                parts.append((a, face.glyph.bitmap_left, face.glyph.bitmap_top))
            x0 = min(p[1] for p in parts)
            y0 = max(p[2] for p in parts)
            w = max(p[1] + p[0].shape[1] for p in parts) - x0
            h = max(y0 - p[2] + p[0].shape[0] for p in parts)
            canvas = np.zeros((max(h, 1), max(w, 1)), np.float32)
            for a, l, t in parts:
                r, c = y0 - t, l - x0
                np.maximum(
                    canvas[r : r + a.shape[0], c : c + a.shape[1]],
                    a,
                    out=canvas[r : r + a.shape[0], c : c + a.shape[1]],
                )
            out.append((canvas, x0, y0))
        face.set_transform(
            freetype.Matrix(0x10000, 0, 0, 0x10000), freetype.Vector(0, 0)
        )
        self._coverage[key] = out
        return out

    def templates(self, em, prn, phases=PHASES):
        key = (round(em * 4) / 4, prn, phases)
        if key not in self._cache:
            self._cache[key] = Templates(self, *key)
        return self._cache[key]


@dataclass(frozen=True)
class Print:
    """How the scan distorts glyph shapes: Gaussian blur (pixels) followed by
    a threshold on ink coverage.  A level below 0.5 thickens strokes, above
    thins them."""

    blur: float
    level: float


@dataclass
class Variant:
    """Units rendered at one subpixel phase."""

    classes: list  # per unit: pixel class, -1 off the glyph
    left: np.ndarray
    top: np.ndarray
    counts: np.ndarray  # per unit and class


class Templates:
    """Glyph bitmaps and metrics for one pixel size (em in pixels) and print
    model."""

    def __init__(self, font, em, prn, phases):
        self.em = em
        self.prn = prn
        scale = em / font.upem
        self.variants = [self._render(font, scale, prn, ph) for ph in phases]
        v = self.variants[0]
        self.classes, self.left, self.top = v.classes, v.left, v.top
        self.ink = v.counts.sum(1)
        self.adv = np.maximum(
            1, np.round([u.advance * scale for u in font.units])
        ).astype(np.int32)
        self.kern = np.round(font.kern * scale).astype(np.int32)
        self.space = max(2, round(font.space * scale))
        self.ascent = int(max(v.top.max() for v in self.variants))
        self.descent = int(
            max(c.shape[0] - t for v in self.variants for c, t in zip(v.classes, v.top))
        )
        self.text = [u.text for u in font.units]
        self.glyph_cost = GLYPH_COST_PER_EM2 * em * em
        self.prior = np.array([_prior(t) for t in self.text]) - self.glyph_cost
        self.trans = font.trans
        self.slack = max(1, round(0.04 * em))
        self.jitter = max(1, round(0.02 * em))
        self.search = max(3, round(0.2 * em))
        self.ambiguous = _ambiguous_groups(self)
        self._weighted = {}

    @staticmethod
    def _render(font, scale, prn, phase):
        classes, left, top = [], [], []
        m = math.ceil(3 * prn.blur) + 1
        for raw, x0, y0 in font.coverage(scale, phase):
            canvas = np.pad(raw, m)
            x0, y0 = x0 - m, y0 + m
            blurred = (
                cv2.GaussianBlur(canvas, (0, 0), prn.blur) if prn.blur > 0 else canvas
            )
            # Thin features (underscores, hairlines) may thin out but not
            # vanish.
            b = (
                (blurred >= prn.level * 255)
                | ((canvas >= 128) & (blurred >= prn.level * min(128, blurred.max())))
            ).astype(np.uint8)
            ys, xs = np.nonzero(b)
            if len(ys) == 0:
                b, l, t = np.zeros((1, 1), np.uint8), 0, 0
            else:
                b = b[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
                l, t = x0 + xs.min(), y0 - ys.min()
            classes.append(_pixel_classes(b))
            left.append(l)
            top.append(t)
        counts = np.array([np.bincount(c[c >= 0], minlength=NCLASS) for c in classes])
        return Variant(classes, np.array(left), np.array(top), counts)

    @cached_property
    def overlap(self):
        """overlap[p, g, s]: ink pixels that unit g, placed after p with slack
        s - slack, shares with p.  The decoder subtracts them so that
        overhangs (like f's hook) are not scored twice."""
        S = self.slack
        G = len(self.classes)
        out = np.zeros((G, G, 2 * S + 1), np.int32)
        masks = [c >= 0 for c in self.classes]
        right = self.left + np.array([c.shape[1] for c in self.classes])
        start = self.adv[:, None] + self.kern - S + self.left[None, :]
        for p, g in zip(*np.nonzero(right[:, None] > start)):
            a, b = masks[p], masks[g]
            dy = self.top[p] - self.top[g]
            r0, r1 = max(0, dy), min(a.shape[0], dy + b.shape[0])
            if r1 <= r0:
                continue
            for i in range(2 * S + 1):
                dx = self.adv[p] + self.kern[p, g] + i - S + self.left[g] - self.left[p]
                c0, c1 = max(0, dx), min(a.shape[1], dx + b.shape[1])
                if c1 > c0:
                    out[p, g, i] = np.count_nonzero(
                        a[r0:r1, c0:c1] & b[r0 - dy : r1 - dy, c0 - dx : c1 - dx]
                    )
        return out

    def weighted(self, channel):
        """Per phase, match templates and constant terms for a channel: the
        score of a placement is the template correlated with the binary
        image, plus the constant."""
        if channel not in self._weighted:
            w, l0 = channel.weights()
            w = np.append(w, 0).astype(np.float32)
            self._weighted[channel] = [
                ([np.ascontiguousarray(w[c]) for c in v.classes], v.counts @ l0)
                for v in self.variants
            ]
        return self._weighted[channel]


def _pixel_classes(b):
    depth = cv2.distanceTransform(np.pad(b, 1), cv2.DIST_L2, 3)[1:-1, 1:-1]
    cls = np.full(b.shape, -1, np.int8)
    ink = b == 1
    cls[ink] = np.where(depth[ink] < 1.5, 2, np.where(depth[ink] < 2.5, 1, 0))
    return cls


def _transition(a, b):
    x, y = a[-1], b[0]
    if x.islower() and y.isupper():
        return -TRANSITION_PENALTY
    if (x.isalpha() and y.isdigit()) or (x.isdigit() and y.isalpha()):
        return -TRANSITION_PENALTY
    return 0.0


def _prior(text):
    # Breaks ties between identical glyphs.
    c = text[0]
    if c.islower():
        return 0.0
    if c.isupper() or c.isdigit():
        return -0.01
    return -0.02


def _ambiguous_groups(tpl):
    groups = {}
    for i, c in enumerate(tpl.classes):
        key = (c.tobytes(), c.shape, tpl.left[i], tpl.top[i], tpl.adv[i])
        groups.setdefault(key, []).append(i)
    out = {}
    for members in groups.values():
        if len(members) > 1:
            for i in members:
                out[i] = [tpl.text[j] for j in members]
    return out


# ------------------------------------------------------------- page geometry


def rasterize(page, dpi):
    if dpi is None:
        dpi = 300
        imgs = [i for i in page.get_image_info() if i["width"] > 0]
        if imgs:
            im = max(imgs, key=lambda i: pymupdf.Rect(i["bbox"]).get_area())
            r = pymupdf.Rect(im["bbox"])
            if r.width > 0:
                dpi = min(600, max(150, round(im["width"] / (r.width / 72))))
    pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY, alpha=False)
    a = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.stride)
    return a[:, : pix.w].copy(), dpi


def binarize(gray):
    k = max(15, (min(gray.shape) // 40) | 1)
    bg = cv2.GaussianBlur(cv2.dilate(gray, np.ones((k, k), np.uint8)), (0, 0), k)
    dark = 1 - np.clip(gray.astype(np.float32) / np.maximum(bg, 1), 0, 1)
    ink = _otsu(dark)
    if not ink.any():
        return ink
    # Ink fades unevenly: scale darkness to the page's typical ink, over
    # about an inch.  The scale is smooth, so compute it at 1/8 size.
    small = (gray.shape[1] // 8, gray.shape[0] // 8)
    w = cv2.resize(ink.astype(np.float32), small, interpolation=cv2.INTER_AREA)
    d = cv2.resize(dark * ink, small, interpolation=cv2.INTER_AREA)
    w = cv2.GaussianBlur(w, (0, 0), k / 2)
    d = cv2.GaussianBlur(d, (0, 0), k / 2)
    gain = np.where(w > 0.01, dark[ink > 0].mean() * w / np.maximum(d, 1e-6), 1)
    gain = cv2.resize(np.clip(gain, 1 / 3, 3), gray.shape[::-1])
    return _otsu(dark * gain)


def _otsu(dark):
    norm = (np.clip(dark, 0, 1) * 255).astype(np.uint8)
    _, ink = cv2.threshold(norm, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return ink


def _rotate(img, angle, border):
    h, w = img.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderValue=border)


def skew_angle(ink, max_angle=5.0):
    s = 1200 / ink.shape[1]
    small = cv2.resize(
        ink.astype(np.float32), None, fx=s, fy=s, interpolation=cv2.INTER_AREA
    )

    def sharpness(a):
        return np.square(np.diff(_rotate(small, a, 0).sum(1))).sum()

    best = max(np.arange(-max_angle, max_angle + 1e-9, 0.25), key=sharpness)
    return max(np.arange(best - 0.25, best + 0.25 + 1e-9, 0.02), key=sharpness)


def strip_geany(ink, dpi):
    """Erase the page header, line numbers and page number that Geany prints
    around the text.  The text area is bounded by the rule after the line
    numbers, which starts 1.7pt above it, where it joins the header frame:
    https://github.com/geany/geany/blob/2.0.0/src/printing.c#L467-L481
    Returns False if the page has no such rule."""
    pt = dpi / 72
    m = cv2.dilate(ink, np.ones((1, 3), np.uint8))
    m = cv2.morphologyEx(
        m, cv2.MORPH_CLOSE, np.ones((max(3, round(4 * pt)), 1), np.uint8)
    )
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((dpi, 1), np.uint8))
    # The rule may lean against the deskewed text, bend, jump sideways where
    # the scan is warped, and break up where the ink faded.
    joined = cv2.dilate(m, np.ones((dpi, round(3 * pt)), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
    if len(stats) < 2:
        return False
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_HEIGHT]))
    if stats[i, cv2.CC_STAT_HEIGHT] < ink.shape[0] / 2:
        return False
    ys, xs = np.nonzero((labels == i) & (m > 0))
    edge = np.full(ink.shape[0], -1)
    np.maximum.at(edge, ys, xs)
    rows = np.flatnonzero(edge >= 0)
    right = np.interp(np.arange(ink.shape[0]), rows, edge[rows]) + 1
    top, bottom = ys.min() + round(2 * pt), ys.max() + 1
    span = _line_number_span(ink, right, ys.min(), ys.max(), pt)
    if span:
        top, bottom = min(top, span[0]), max(bottom, span[1])
    ink[np.arange(ink.shape[1])[None, :] <= right[:, None]] = 0
    ink[:top] = 0
    ink[bottom:] = 0
    return True


def _line_number_span(ink, right, top, bottom, pt):
    """Rows from the first to the last line number, for when the rule's ends
    faded: walk from the numbers beside the rule [top, bottom] in whole line
    pitches.  The header's lines sit half a line height off that pitch:
    https://github.com/geany/geany/blob/2.0.0/src/printing.c#L157-L165"""
    _, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    x, y, w, h = stats[1:, :4].T
    gap = right[y + h // 2] - (x + w)
    nums = stats[1:][(gap > 2 * pt) & (gap < 25 * pt) & (h > 2 * pt)]
    nums = nums[np.argsort(nums[:, 1])]
    rows = []
    for y0, h0 in nums[:, [1, 3]]:
        if rows and y0 < rows[-1][1] + 2 * pt:
            rows[-1][1] = max(rows[-1][1], y0 + h0)
        else:
            rows.append([y0, y0 + h0])
    rows = np.array(rows).reshape(-1, 2)
    beside = np.flatnonzero((rows[:, 0] >= top) & (rows[:, 1] <= bottom))
    if len(beside) < 2:
        return None
    pitch = np.median(np.diff(rows[beside, 0]))
    height = np.median(rows[beside, 1] - rows[beside, 0])

    def walk(i, step):
        while 0 <= i + step < len(rows):
            # Faded digits shift a row's top or its bottom, rarely both, and
            # never grow, unlike header text with descenders.
            n = np.abs(rows[i + step] - rows[i]) / pitch
            if not np.any((abs(n - np.round(n)) < 0.15) & (n > 0.5) & (n < 3.5)):
                break
            if rows[i + step, 1] - rows[i + step, 0] > 1.2 * height:
                break
            i += step
        return i

    first, last = walk(beside[0], -1), walk(beside[-1], 1)
    return round(rows[first, 0] - 0.4 * height), round(rows[last, 1] + 0.5 * height)


def components(ink):
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    return labels, stats[1:]


def typical_height(stats):
    h = stats[:, cv2.CC_STAT_HEIGHT]
    h = h[(h >= 3) & (stats[:, cv2.CC_STAT_AREA] >= 6)]
    if len(h) == 0:
        return None
    hist = np.bincount(h).astype(float)
    hist = np.convolve(hist, [0.25, 0.5, 0.25], "same")
    return float(np.argmax(hist))


@dataclass
class Line:
    baseline: int  # at the middle column
    x0: int
    x1: int
    slope: float = 0.0  # rows per column


def find_lines(ink, stats, xh):
    keep = (
        (stats[:, cv2.CC_STAT_HEIGHT] < 8 * xh)
        & (stats[:, cv2.CC_STAT_WIDTH] < 40 * xh)
        & (stats[:, cv2.CC_STAT_AREA] >= 3)
    )
    stats = stats[keep]
    prof = np.zeros(ink.shape[0])
    for x, y, w, h, a in stats:
        prof[y : y + h] += a / h
    win = max(3, int(xh) | 1)
    smooth = np.convolve(prof, np.ones(win) / win, "same")
    floor = 0.1 * np.percentile(smooth[smooth > 0], 90) if smooth.any() else 1
    peaks = []
    for y in np.argsort(-smooth):
        if smooth[y] < floor:
            break
        if all(abs(y - p) > 1.4 * xh for p in peaks):
            peaks.append(int(y))
    cy = stats[:, cv2.CC_STAT_TOP] + stats[:, cv2.CC_STAT_HEIGHT]
    bases, sels = [], []
    for p in sorted(peaks):
        base = int(round(p + xh / 2))
        sel = (cy >= base - 0.5 * xh) & (cy <= base + 0.9 * xh)
        if sel.any():
            bases.append(base)
            sels.append(sel)
    if not bases:
        return []
    # Marks above the baseline, like quotes and carets, extend the line
    # nearest to them.
    mid = stats[:, cv2.CC_STAT_TOP] + stats[:, cv2.CC_STAT_HEIGHT] / 2
    d = np.abs(mid[:, None] - (np.array(bases) - 0.4 * xh))
    near = np.where(d.min(1) <= xh, d.argmin(1), -1)
    lines = []
    for i, (base, sel) in enumerate(zip(bases, sels)):
        s = stats[sel | (near == i)]
        x0, x1 = int(s[:, 0].min()), int((s[:, 0] + s[:, 2]).max())
        base, slope = _fit_baseline(stats[sel], base, xh, (x0 + x1) / 2)
        lines.append(Line(base, x0, x1, slope))
    return lines


def _fit_baseline(stats, base, xh, xc):
    """Baseline row at column xc, and slope, fitted to the bottoms of the
    components that sit on it.  A page may skew unevenly as it feeds through
    a scanner, so lines need not share the page's skew."""
    x = stats[:, cv2.CC_STAT_LEFT] + stats[:, cv2.CC_STAT_WIDTH] / 2 - xc
    y = stats[:, cv2.CC_STAT_TOP] + stats[:, cv2.CC_STAT_HEIGHT]
    coef = np.array([0.0, base])
    for tol in (0.5, 0.25, 0.15):
        keep = np.abs(y - np.polyval(coef, x)) <= tol * xh
        if keep.sum() < 3:
            break
        coef = np.polyfit(x[keep], y[keep], 1)
    return int(round(coef[1])), float(coef[0])


# ------------------------------------------------------------------ decoding


@numba.njit(cache=True, nogil=True)
def _viterbi(
    M,
    adv,
    kern,
    trans,
    prior,
    overlap,
    overlap_pen,
    slack,
    slack_pen,
    sp_min,
    sp_max,
    sp_cost,
):
    G, W = M.shape
    score = np.zeros(W + 1)
    kind = np.zeros(W + 1, np.int8)  # 0 line start, 1 glyph, 2 space
    unit = np.full(W + 1, -1, np.int32)
    prev = np.zeros(W + 1, np.int32)
    orig = np.zeros(W + 1, np.int32)
    for x in range(W + 1):
        for w in range(sp_min, sp_max + 1):
            y = x - w
            if y < 0:
                break
            c = score[y] + sp_cost
            if c > score[x]:
                score[x] = c
                kind[x] = 2
                unit[x] = -1
                prev[x] = y
        p = unit[x] if kind[x] == 1 else -1
        base = score[x]
        for g in range(G):
            k = kern[p, g] if p >= 0 else 0
            t = trans[p, g] + prior[g] if p >= 0 else prior[g]
            for s in range(-slack, slack + 1):
                o = x + k + s
                if o < 0 or o >= W:
                    continue
                nx = o + adv[g]
                if nx <= x or nx > W:
                    continue
                c = base + M[g, o] + t - slack_pen * abs(s)
                if p >= 0:
                    c -= overlap_pen * overlap[p, g, s + slack]
                if c > score[nx]:
                    score[nx] = c
                    kind[nx] = 1
                    unit[nx] = g
                    prev[nx] = x
                    orig[nx] = o
    return score, kind, unit, prev, orig


@dataclass(frozen=True)
class Channel:
    """P(black) for each template pixel class, and for paper away from any
    glyph."""

    alpha: tuple = (0.97, 0.93, 0.8)
    paper: float = 0.03

    def weights(self):
        a = np.array(self.alpha)
        l1 = np.log(a / self.paper)
        l0 = np.log((1 - a) / (1 - self.paper))
        return l1 - l0, l0


@dataclass
class Decoded:
    score: float
    glyphs: list  # (unit, origin x, dy, phase) in strip coordinates
    spaces: list  # (pen x, width)
    strip: np.ndarray
    bl: int  # baseline row in strip
    x_off: int  # page column of strip column 0
    y_off: np.ndarray  # page row of strip row 0, per strip column


def line_strip(ink, line, tpl):
    pad = round(tpl.em)
    r = tpl.search + 1
    x0, x1 = line.x0 - pad, line.x1 + pad
    cols = np.arange(x0, x1)
    tilt = np.round(line.slope * (cols - (line.x0 + line.x1) / 2)).astype(int)
    y_off = line.baseline - tpl.ascent - r + tilt
    rows = y_off + np.arange(tpl.ascent + tpl.descent + 2 * r)[:, None]
    cols = np.broadcast_to(cols, rows.shape)
    ok = (rows >= 0) & (rows < ink.shape[0]) & (cols >= 0) & (cols < ink.shape[1])
    strip = np.zeros(rows.shape, np.float32)
    strip[ok] = ink[rows[ok], cols[ok]]
    return strip, tpl.ascent + r, x0, y_off


def decode_line(ink, line, tpl, channel):
    strip, bl, x_off, y_off = line_strip(ink, line, tpl)
    H, W = strip.shape
    R, J = tpl.search, tpl.jitter
    G = len(tpl.text)
    full = np.full((G, 2 * R + 1, W), -1e9, np.float32)
    phase = np.zeros(full.shape, np.int8)
    for ph, (v, (weights, const)) in enumerate(
        zip(tpl.variants, tpl.weighted(channel))
    ):
        for g, T in enumerate(weights):
            h, w = T.shape
            r0 = bl - v.top[g] - R
            if w > W:
                continue
            res = cv2.matchTemplate(strip[r0 : r0 + h + 2 * R], T, cv2.TM_CCORR)
            res += const[g]
            # Result column c puts the bitmap's left edge at c, i.e. origin
            # c - left.
            lft = v.left[g]
            c0 = max(0, lft)
            o0, o1 = c0 - lft, min(W, res.shape[1] - lft)
            if o1 > o0:
                dst = full[g, :, o0:o1]
                src = res[:, c0 : c0 + o1 - o0]
                better = src > dst
                dst[better] = src[better]
                phase[g, :, o0:o1][better] = ph

    b_x = _baseline(full, tpl)
    cols = np.arange(W)
    cand = np.stack([full[:, b_x + j, cols] for j in range(2 * J + 1)])
    best_j = cand.argmax(0)
    dysel = best_j + b_x - R
    phsel = phase[np.arange(G)[:, None], best_j + b_x, cols]
    M = cand.max(0)

    sp = tpl.space
    score, kind, unit, prev, orig = _viterbi(
        M,
        tpl.adv,
        tpl.kern,
        tpl.trans,
        tpl.prior,
        tpl.overlap,
        float(np.max(np.log(np.array(channel.alpha) / channel.paper))),
        tpl.slack,
        2.0,
        max(2, round(0.5 * sp)),
        max(3, round(4 * sp)),
        -tpl.glyph_cost,
    )
    x = int(score.argmax())
    glyphs, spaces = [], []
    while kind[x] != 0:
        if kind[x] == 1:
            g, o = int(unit[x]), int(orig[x])
            glyphs.append((g, o, int(dysel[g, o]), int(phsel[g, o])))
        else:
            spaces.append((int(prev[x]), x - int(prev[x])))
        x = int(prev[x])
    glyphs.reverse()
    spaces.reverse()
    return Decoded(float(score.max()), glyphs, spaces, strip, bl, x_off, y_off)


def _baseline(full, tpl):
    """Baseline offset (index into full's dy axis, less the jitter) for each
    column: a low-order fit to per-chunk estimates, which follows residual
    skew and page curl."""
    R, J = tpl.search, tpl.jitter
    W = full.shape[2]
    pos = np.maximum(full.max(0), 0)
    nb = 2 * (R - J) + 1
    win = np.stack([pos[b : b + 2 * J + 1].max(0) for b in range(nb)])
    chunk = max(8, round(4 * tpl.em))
    starts = np.arange(0, W, chunk)
    sums = np.add.reduceat(win, starts, axis=1)
    evidence, best = sums.max(0), sums.argmax(0)
    centers = np.minimum(starts + chunk / 2, (starts + W) / 2)
    good = evidence > 0
    if good.sum() < 3:
        return np.full(W, int(sums.sum(1).argmax()), int)
    deg = 1 if good.sum() < 6 else 2
    x, y, w = centers[good], best[good], np.sqrt(evidence[good])
    for _ in range(2):
        fit = np.polyval(np.polyfit(x, y, deg, w=w), x)
        keep = np.abs(fit - y) <= J
        if keep.sum() < deg + 2 or keep.all():
            break
        x, y, w = x[keep], y[keep], w[keep]
    coef = np.polyfit(x, y, deg, w=w)
    return np.clip(np.round(np.polyval(coef, np.arange(W))), 0, nb - 1).astype(int)


def line_text(d, tpl):
    events = [(o, "g", g) for g, o, _, _ in d.glyphs] + [
        (x, "s", w) for x, w in d.spaces
    ]
    events.sort()
    out, gap = [], 0
    for _, k, v in events:
        if k == "s":
            gap += v
            continue
        if gap:
            out.append(" " if gap <= 3 * tpl.space else " " * round(gap / tpl.space))
            gap = 0
        out.append(tpl.text[v] if v not in tpl.ambiguous else (v,))
    for i, t in enumerate(out):
        if isinstance(t, tuple):
            out[i] = _resolve(tpl.ambiguous[t[0]], out, i)
    return "".join(out)


def _resolve(options, out, i):
    def neighbour(step):
        j = i + step
        while 0 <= j < len(out):
            t = out[j]
            if isinstance(t, str):
                return t[-1 if step < 0 else 0]
            j += step
        return " "

    ctx = neighbour(-1) + neighbour(1)
    for test in (str.isdigit, str.isupper, str.islower):
        if any(test(c) for c in ctx if c.isalnum()):
            for o in options:
                if test(o[0]):
                    return o
    if ctx.strip() == "":
        for o in options:
            if o == "I":
                return o
    return options[0]


def class_strip(d, tpl):
    """The decoded line's pixel classes; NCLASS where no glyph is near."""
    out = np.full(d.strip.shape, NCLASS, np.int8)
    for g, o, dy, ph in d.glyphs:
        v = tpl.variants[ph]
        cls = v.classes[g]
        r, c = d.bl - v.top[g] + dy, o + v.left[g]
        h, w = cls.shape
        if c < 0 or c + w > out.shape[1]:
            continue
        view = out[r : r + h, c : c + w]
        np.minimum(view, np.where(cls >= 0, cls, NCLASS), out=view)
    return out


def explained(d, tpl, xh_per_em):
    """Fraction of the ink in the line's x-height band that the decoded
    glyphs cover."""
    rows = slice(d.bl - round(xh_per_em * tpl.em), d.bl)
    ink = d.strip[rows] > 0
    n = np.count_nonzero(ink)
    if n == 0:
        return 1.0
    return np.count_nonzero(ink & (class_strip(d, tpl)[rows] < NCLASS)) / n


def estimate_channel(decoded, tpl):
    black = np.zeros(NCLASS + 1)
    total = np.zeros(NCLASS + 1)
    for d in decoded:
        if not d.glyphs:
            continue
        c0 = d.glyphs[0][1]
        c1 = d.glyphs[-1][1] + tpl.adv[d.glyphs[-1][0]]
        r0, r1 = d.bl - tpl.ascent, d.bl + tpl.descent
        cls = class_strip(d, tpl)[r0:r1, c0:c1].ravel()
        s = d.strip[r0:r1, c0:c1].ravel() > 0
        black += np.bincount(cls[s], minlength=NCLASS + 1)
        total += np.bincount(cls, minlength=NCLASS + 1)
    if not total[:NCLASS].all():
        return Channel()
    p = (black + 1) / (total + 2)
    return Channel(
        tuple(float(x) for x in np.clip(p[:NCLASS], 0.005, 0.995)),
        float(np.clip(p[NCLASS], 0.002, 0.3)),
    )


# ------------------------------------------------------------- size search


def decode_lines(ink, lines, tpls, channel):
    for t in set(tpls):
        t.weighted(channel)
    return list(
        _pool.map(lambda lt: decode_line(ink, lt[0], lt[1], channel), zip(lines, tpls))
    )


def best_templates(ink, lines, tpls, channel):
    """The candidate template set that best explains the lines."""
    jobs = [(ln, t) for t in tpls for ln in lines]
    res = decode_lines(ink, [j[0] for j in jobs], [j[1] for j in jobs], channel)
    scores = np.add.reduceat([d.score for d in res], np.arange(0, len(res), len(lines)))
    return tpls[int(np.argmax(scores))]


def search_size(ink, lines, font, prn, channel, lo, hi, steps):
    best = None
    for step in steps:
        ems = np.arange(lo, hi + 1e-9, step * (lo + hi) / 2)
        phases = PHASES if step < 0.01 else PHASES[:1]
        best = best_templates(
            ink, lines, [font.templates(em, prn, phases) for em in ems], channel
        ).em
        lo, hi = best * (1 - 1.5 * step), best * (1 + 1.5 * step)
    return best


def fit_print(decoded, font, em, dpi):
    """The print model whose rendering of the decoded glyphs differs from
    the scan in the fewest pixels.  Unlike comparing decoding scores, this
    does not depend on a channel fitted to one of the candidates."""
    k = max(1.0, dpi / 300)
    best, best_err = None, None
    for prn in [Print(b * k, level) for b in BLURS for level in LEVELS]:
        tpl = font.templates(em, prn)
        err = 0
        for d in decoded:
            if not d.glyphs:
                continue
            c0 = max(0, d.glyphs[0][1] - round(em / 2))
            c1 = d.glyphs[-1][1] + round(em)
            ideal = class_strip(d, tpl)[:, c0:c1] < NCLASS
            err += np.count_nonzero(ideal != (d.strip[:, c0:c1] > 0))
        if best_err is None or err < best_err:
            best, best_err = prn, err
    return best


def sample_lines(lines, n=6):
    by_width = sorted(lines, key=lambda ln: ln.x1 - ln.x0, reverse=True)
    return by_width[:n]


# --------------------------------------------------------------------- main


class Recognizer:
    def __init__(self, font, size_pt=None, log=None, geany=False):
        self.font = font
        self.size_pt = size_pt
        self.geany = geany
        self.em = None  # page em in pixels at self.dpi
        self.dpi = None
        self.prn = Print(0.7, 0.5)
        self.channel = Channel()
        self.log = log or (lambda *a: None)
        x = font.templates(100.0, Print(0, 0.5))
        i = x.text.index("x") if "x" in x.text else 0
        self.xh_per_em = x.classes[i].shape[0] / 100

    def calibrate(self, ink, lines, xh):
        sample = sample_lines(lines)
        if self.size_pt:
            em0 = self.size_pt * self.dpi / 72
            em = search_size(
                ink,
                sample,
                self.font,
                self.prn,
                self.channel,
                em0 * 0.9,
                em0 * 1.1,
                (0.02,),
            )
        else:
            em0 = xh / self.xh_per_em
            em = search_size(
                ink,
                sample[:3],
                self.font,
                self.prn,
                self.channel,
                em0 * 0.6,
                em0 * 1.6,
                (0.05, 0.01),
            )
        for _ in range(2):
            tpl = self.font.templates(em, self.prn)
            decoded = decode_lines(ink, sample, [tpl] * len(sample), self.channel)
            self.prn = fit_print(decoded, self.font, em, self.dpi)
            tpl = self.font.templates(em, self.prn)
            self.channel = estimate_channel(
                decode_lines(ink, sample, [tpl] * len(sample), self.channel), tpl
            )
            em = search_size(
                ink,
                sample,
                self.font,
                self.prn,
                self.channel,
                em * 0.97,
                em * 1.03,
                (0.01, 0.004),
            )
        self.em = em
        self.log(
            f"fontocr: em {self.em:.2f}px "
            f"({self.em * 72 / self.dpi:.2f}pt at {self.dpi}dpi), "
            f"blur {self.prn.blur}px, level {self.prn.level}, "
            "P(black) by pixel class "
            + " ".join(f"{a:.2f}" for a in self.channel.alpha)
            + f", paper {self.channel.paper:.3f}"
        )

    def page(self, gray, dpi, debug=None):
        if self.dpi is not None and dpi != self.dpi and self.em:
            self.em *= dpi / self.dpi
        self.dpi = dpi
        ink = binarize(gray)
        angle = skew_angle(ink)
        if abs(angle) > 0.01:
            gray = _rotate(gray, angle, 255)
            ink = binarize(gray)
        if self.geany and not strip_geany(ink, dpi):
            self.log("fontocr: no Geany line number rule found")
        labels, stats = components(ink)
        xh = typical_height(stats)
        if xh is None:
            return ""
        lines = find_lines(ink, stats, xh)
        if not lines:
            return ""
        if self.em is None:
            self.calibrate(ink, lines, xh)
        tpl = self.font.templates(self.em, self.prn)
        # Despeckle: drop components much smaller than the smallest glyph.
        small = stats[:, cv2.CC_STAT_AREA] < 0.3 * tpl.ink[tpl.ink > 0].min()
        ink[np.isin(labels, np.flatnonzero(small) + 1)] = 0

        out = []
        decoded = decode_lines(ink, lines, [tpl] * len(lines), self.channel)
        tpls = [tpl] * len(lines)
        for i, ln in enumerate(lines):
            # Headings and the like: lines whose ink the body size fails to
            # explain get a size of their own.
            if explained(decoded[i], tpl, self.xh_per_em) >= 0.75:
                continue
            em = search_size(
                ink,
                [ln],
                self.font,
                self.prn,
                self.channel,
                self.em * 0.6,
                self.em * 2.6,
                (0.05, 0.01),
            )
            t = self.font.templates(em, self.prn)
            d = decode_line(ink, ln, t, self.channel)
            if d.score > decoded[i].score:
                decoded[i], tpls[i] = d, t
        decoded = list(zip(lines, decoded, tpls))
        pitches = np.diff([ln.baseline for ln in lines])
        pitch = float(np.median(pitches)) if len(pitches) else 0
        prev_base = None
        for ln, d, t in decoded:
            text = line_text(d, t)
            if not text.strip():
                continue
            if (
                prev_base is not None
                and pitch
                and ln.baseline - prev_base > 1.6 * pitch
            ):
                out.append("")
            prev_base = ln.baseline
            out.append(text.rstrip())
        if debug:
            write_overlay(debug, ink, decoded)
        return "\n".join(out)


def write_overlay(path, ink, decoded):
    """Black: scan ink the decoded glyphs explain.  Blue: scan ink they do
    not.  Red: glyph ink missing from the scan."""
    img = np.full(ink.shape + (3,), 255, np.uint8)
    img[ink > 0] = (255, 0, 0)
    for _, d, t in decoded:
        ideal = class_strip(d, t) < NCLASS
        ys, xs = np.nonzero(ideal)
        scan = d.strip[ys, xs] > 0
        ys, xs = ys + d.y_off[xs], xs + d.x_off
        ok = (ys >= 0) & (ys < img.shape[0]) & (xs >= 0) & (xs < img.shape[1])
        img[ys[ok & scan], xs[ok & scan]] = (0, 0, 0)
        img[ys[ok & ~scan], xs[ok & ~scan]] = (0, 0, 255)
    cv2.imwrite(str(path), img)


def parse_pages(spec, n):
    if not spec:
        return list(range(n))
    pages = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        lo = int(a) if a else 1
        hi = int(b) if b else (n if _ else lo)
        pages.extend(range(lo - 1, min(hi, n)))
    return pages


def ocr(
    font,
    pdf,
    pages=None,
    dpi=None,
    size_pt=None,
    geany=False,
    debug_dir=None,
    log=None,
):
    """The text of the PDF's pages, separated by form feeds."""
    rec = Recognizer(font, size_pt, log, geany)
    if debug_dir:
        Path(debug_dir).mkdir(parents=True, exist_ok=True)

    doc = pymupdf.open(pdf)
    texts = []
    for pno in parse_pages(pages, doc.page_count):
        gray, page_dpi = rasterize(doc[pno], dpi)
        debug = Path(debug_dir) / f"page-{pno + 1:03d}.png" if debug_dir else None
        texts.append(rec.page(gray, page_dpi, debug))
        rec.log(f"fontocr: page {pno + 1} done")
    return "\f".join(texts) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "font",
        help="installed font name (e.g. 'Times New Roman',"
        " 'DejaVuSerif-Bold') or path to a font file",
    )
    ap.add_argument("pdf", help="scanned PDF")
    ap.add_argument("-o", "--output", help="output text file (default stdout)")
    ap.add_argument("--pages", help="pages to process, e.g. '1-3,7'")
    ap.add_argument(
        "--dpi", type=int, help="rasterization DPI (default: the scan's own)"
    )
    ap.add_argument(
        "--size", type=float, help="font size in points, if known (narrows the search)"
    )
    ap.add_argument(
        "--chars", default="", help="extra characters the document may contain"
    )
    ap.add_argument(
        "--debug-dir", help="write page images with the decoded glyphs overlaid"
    )
    ap.add_argument(
        "--geany",
        action="store_true",
        help="strip the page header, line numbers and page "
        "numbers of a Geany printout (needs line numbers)",
    )
    ap.add_argument("-q", "--quiet", action="store_true")
    args = ap.parse_args()

    log = (lambda *a: None) if args.quiet else (lambda *a: print(*a, file=sys.stderr))
    path, index = find_font(args.font)
    log(f"fontocr: using {path}" + (f" #{index}" if index else ""))
    font = Font(path, index, DEFAULT_CHARS + args.chars)
    text = ocr(
        font,
        args.pdf,
        pages=args.pages,
        dpi=args.dpi,
        size_pt=args.size,
        geany=args.geany,
        debug_dir=args.debug_dir,
        log=log,
    )
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
