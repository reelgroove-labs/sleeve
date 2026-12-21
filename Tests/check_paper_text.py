"""Verify that scanner backing cannot be mistaken for ink that needs recovery."""
from pathlib import Path
import sys

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Resources/Tools'))
from scan_paper_border_review import extend_outline, stable_gap
from scan_paper_text import clearance_at_ink, combine_marks, glyph_pixels


pixels_per_mm = 20
gray = np.full((28, 100), 235, np.uint8)
gray[:4] = 15
for left in (15, 25, 35, 45, 55, 65, 75):
    gray[7:24, left:left + 4] = 15
y, x, _ = glyph_pixels(gray, np.ones_like(gray, bool), (0, 0, 100, 28), pixels_per_mm)
assert int(y.min()) == 7 and int(x.min()) == 15

mark = dict(side='top', span_px=[65, 89], point_px=[71, 3], gap_mm=.15, text='Print 24')
raw = dict(side='top', span_px=[73, 97], point_px=[79, 10], gap_mm=-.10, text='Print 24')
backing = dict(side='right', span_px=[80, 105], point_px=[89, 90], gap_mm=-.30, text='Different sheet')
matches = combine_marks([mark.copy()], [raw.copy(), backing], pixels_per_mm, 8)
assert len(matches) == 1 and matches[0]['kind'] == 'possible_clipped_print', matches
assert matches[0]['source_point_px'] == [71, 2]

image = np.full((110, 150, 4), 255, np.uint8)
image[2:18, 68:74, :3] = 6
pad = 10
scan = cv.copyMakeBorder(image[:, :, :3], pad, pad, pad, pad, cv.BORDER_CONSTANT, value=(220, 205, 200))
coverage = np.ones(scan.shape[:2], dtype=bool)
line = np.full(image.shape[1], -4.)
fixed, origin = extend_outline(image, (scan, coverage, pad), line, 0)
assert origin == (0, 4) and fixed.shape == (114, 150, 4)
assert np.array_equal(fixed[4:], image)
assert np.array_equal(fixed[:4, :, :3], scan[pad - 4:pad, pad:-pad])
assert clearance_at_ink(fixed[:, :, 3] >= 128, matches, 'top', origin, pixels_per_mm) == .3
coverage[pad - 1, pad + 73] = False
assert extend_outline(image, (scan, coverage, pad), line, 0) is None

cut = np.zeros(1500)
all_columns = np.arange(len(cut))
assert stable_gap(all_columns, cut - 8, len(cut), cut, pixels_per_mm) is not None
patch = all_columns[400:530]
assert stable_gap(patch, cut[patch] - 8, len(cut), cut, pixels_per_mm) is None

print('Checked close glyphs, rejected backing and partial edge evidence, and preserved existing print during recovery.')
