"""Preserve printed CD artwork when the legacy shadow trim runs too deep."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Resources/Tools'))
from scan_cd_paper_edge import preserve_card_print, recover_print_margin

ppm = 600 / 25.4
bounds = (100, 100, 500, 500)
image = np.full((600, 600, 3), 245, dtype=np.uint8)
image[100:500, 100:500] = (40, 100, 215)

assert recover_print_margin(image, bounds, (12, 12, 12, 12), ppm) is None
trimmed, offsets = recover_print_margin(image, bounds, (12, 12, 37, 12), ppm)
assert all(abs(value - 12) <= 1 for value in trimmed), (trimmed, offsets)

# Same deep trim with lid-coloured pixels: no evidence of lost artwork.
image[100:500, 100:500] = 220
assert recover_print_margin(image, bounds, (12, 12, 37, 12), ppm) is None

# A small stroke that crosses the old cut and reaches the measured card
# edge is enough, even when it covers very little of the edge as a whole.
bounds = (100, 100, 1500, 1500)
image = np.full((1600, 1600, 3), 245, dtype=np.uint8)
paper = (162, 185, 203)
image[100:1500, 100:1500] = paper
trimmed = (12, 12, 30, 12)
assert preserve_card_print(image, bounds, trimmed, ppm) == trimmed
image[1430:1500, 550:576] = (40, 208, 240)
assert preserve_card_print(image, bounds, trimmed, ppm) == (12, 12, 3, 12)
image[1475:1500, 550:576] = paper
assert preserve_card_print(image, bounds, trimmed, ppm) == trimmed

# Preserve the deeper trim when the extra area reintroduces a cast shadow.
image[1484:1500, 100:1500] = (np.linspace(1, .7, 16)[:, None] * paper)[:, None]
image[1430:1500, 550:576] = (40, 208, 240)
assert preserve_card_print(image, bounds, trimmed, ppm) == trimmed
print('CD paper edges: strong print survives a deep trim, normal crops stay unchanged.')

from scan_cd_notches import measured_notches

ppm = 12.
pad = 60
h = 119 * 12
for width_mm, shoulder_mm, front in ((156, 37, True), (122, 6, False)):
    w = width_mm * 12
    bounds = (pad, pad, pad + w, h + pad)
    x = np.arange(w) / ppm
    if not front:
        x = x[::-1]
    profile = (2.35 * ppm * np.clip((shoulder_mm - x) / 2.8, 0, 1)).round().astype(int)
    rows = np.arange(h)[:, None]
    true_notch = (rows < profile) | (rows >= h - profile)
    y, x = np.indices((h, w))
    raster = 176 + 35 * ((x + y) % 4 < 2)
    artwork = np.where(true_notch, 246, raster).astype(np.uint8)
    image = np.full((h + 2 * pad, w + 2 * pad, 3), 246, dtype=np.uint8)
    image[pad:-pad, pad:-pad] = artwork[:, :, None]
    old = true_notch.copy() if front else np.zeros_like(true_notch)
    if front:
        old[:54, 118:352:2] = True
    outline = measured_notches(image, bounds, old, ppm, front=front)
    assert outline is not None, (width_mm, front)
    assert not np.any(outline[45:-45]), (width_mm, front)
    assert np.count_nonzero(outline != true_notch) / w < 1.5, (width_mm, front)
    # A single shoulder could be damage or a different type of packaging.
    image[h // 2 + pad:-pad, pad:-pad] = raster[h // 2:].astype(np.uint8)[:, :, None]
    assert measured_notches(image, bounds, old, ppm, front=front) is None

print('Maxi notches: paired outlines from clean raster evidence, continuity retained and one shoulder refused.')
