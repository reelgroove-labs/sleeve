"""Verify that a narrow booklet mask can only reopen registered, matching print."""
from pathlib import Path
import sys
from unittest.mock import patch

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Resources' / 'Tools'))
from scan_booklet_mask import recover_mask
from scan_paper_border import SIDES
from scan_vinyl_overlap import edge_mappings

cv.setNumThreads(1)
ppm, length, border = 20, 760, 82
backing = (205, 160, 185)
raw = np.full((length + 2 * border, length + 2 * border, 3), backing, np.uint8)
texture = np.random.default_rng(42).integers(30, 145, (length + 8, length), dtype=np.uint8)
raw[border - 8:border + length, border:border + length] = texture[:, :, None]
source = raw[border:-border, border:-border]
page = cv.cvtColor(source, cv.COLOR_BGR2BGRA)
depth = np.linspace(3.8, .4, length)
page[:4, :, 3] = np.rint(255 * np.clip(np.arange(4)[:, None] + 1. - depth, 0., 1.)).astype(np.uint8)
page[:, :, :3][page[:, :, 3] == 0] = 0
left, right = 'first/scan.tif', 'second/scan.tif'
start = length // 3
tiles = {left: raw[:, :2 * start + border], right: raw[:, start + border:]}
frames = {left: np.float64([[1, 0, -border], [0, 1, -border], [0, 0, 1]]),
          right: np.float64([[1, 0, start], [0, 1, -border], [0, 0, 1]])}


def try_mask(view=page, turn=0, images=tiles, placements=frames):
    axis = edge_mappings(length, length)[turn]
    original = np.ascontiguousarray(np.rot90(view, -turn))
    before = original.copy()
    with patch.object(cv, 'imread', side_effect=lambda name, *args: images[name]):
        fixed = recover_mask(original, list(images), {k: axis @ v for k, v in placements.items()},
                             SIDES[turn], ppm)
    assert np.array_equal(before, original)
    return None if fixed is None else np.rot90(fixed, turn)


for turn in range(4):
    fixed = try_mask(turn=turn)
    assert fixed is not None and fixed.shape == page.shape
    assert np.array_equal(fixed[:, :ppm], page[:, :ppm])
    assert np.array_equal(fixed[:, -ppm:], page[:, -ppm:])
    assert np.all(fixed[:, :, 3] >= page[:, :, 3])
    assert np.all(fixed[:, 2 * ppm:-2 * ppm, 3] == 255)
    opaque = fixed[:, :, 3] > 0
    assert np.array_equal(fixed[:, :, :3][opaque], source[opaque])
    assert np.array_equal(fixed[4:], page[4:])
    assert try_mask(fixed, turn) is None

# No shape inference for holes, an irregular cut, a deep inset or an opaque page.
for mutation in ('hole', 'irregular', 'deep', 'opaque', 'wrong colour'):
    invalid = page.copy()
    if mutation == 'hole':
        invalid[8, 205, 3] = 0
    elif mutation == 'irregular':
        invalid[:4, 195:270, 3] = 255
    elif mutation == 'deep':
        invalid[:7, :, 3] = 0
    elif mutation == 'opaque':
        invalid[:, :, 3] = 255
    else:
        partial = (invalid[:, :, 3] > 0) & (invalid[:, :, 3] < 255)
        invalid[:, :, :3][partial] = 255
    assert try_mask(invalid) is None

# A missing donor, failed registration or unobserved join cannot be interpolated.
assert try_mask(placements={left: frames[left]}) is None
assert try_mask(placements={left: frames[left], right: np.zeros((3, 3))}) is None
assert try_mask(images={left: raw[:, :border + start - 1], right: tiles[right]}) is None
assert try_mask(images={left: tiles[left], right: tiles[right][::-1]}) is None

# Even when the retained artwork agrees, a different hidden strip or a
# connected tongue of backing in one of the TIFFs vetoes the repair.
for colour in ((255, 255, 255), backing):
    other = tiles[right].copy()
    other[border - 12:border + 1, 45:96] = colour
    assert try_mask(images={left: tiles[left], right: other}) is None

print('PASS: narrow booklet mask, original corners, measured TIFF overlap and rejection of conflicting donors')
