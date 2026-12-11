#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "numpy",
#     "opencv-python-headless",
#     "pymupdf",
# ]
# ///
"""Simulate ink that faded with age on a scanned PDF.

    fade.py in.pdf out.pdf [--strength 0.75] [--seed 1]
"""

import argparse

import cv2
import numpy as np
import pymupdf


def smooth_field(shape, sigma, rng):
    f = cv2.GaussianBlur(rng.standard_normal(shape).astype(np.float32), (0, 0), sigma)
    return f / f.std()


def fade(img, strength, rng, dpi):
    """Fading removes a fraction of the colorant, which scales optical density
    (Beer-Lambert), so partly covered pixels at stroke edges fade the most."""
    h, w = img.shape[:2]
    paper = np.percentile(img.reshape(-1, 3), 99, axis=0).astype(np.float32)
    od = -np.log10(np.clip(img.astype(np.float32) / paper, 1e-3, 1))

    # The remaining fraction varies across the page and between paper fibres.
    keep = (1 - strength) * np.exp(0.25 * smooth_field((h, w), dpi, rng))
    grain = np.exp(0.4 * strength * smooth_field((h, w), 1.0, rng))
    od *= np.clip(keep * grain, 0, 1)[..., None]

    # Faded black drifts to brown (BGR); the paper yellows.
    od *= np.array([1.0, 0.85, 0.7], np.float32)
    out = paper * np.array([0.86, 0.95, 1.0], np.float32) * 10**-od
    out += rng.normal(0, 3, out.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("src", help="scanned PDF, one image per page")
    ap.add_argument("dst")
    ap.add_argument("--strength", type=float, default=0.75, help="fraction of ink lost")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    src = pymupdf.open(args.src)
    dst = pymupdf.open()
    for page in src:
        x = src.extract_image(page.get_images()[0][0])
        img = cv2.imdecode(np.frombuffer(x["image"], np.uint8), cv2.IMREAD_COLOR)
        dpi = img.shape[1] / (page.rect.width / 72)
        _, jpg = cv2.imencode(
            ".jpg", fade(img, args.strength, rng, dpi), [cv2.IMWRITE_JPEG_QUALITY, 85]
        )
        p = dst.new_page(width=page.rect.width, height=page.rect.height)
        p.insert_image(p.rect, stream=jpg.tobytes())
    dst.save(args.dst, garbage=4, deflate=True)


if __name__ == "__main__":
    main()
