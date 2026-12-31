"""Verify that scanner backing cannot be mistaken for ink that needs recovery."""
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Resources/Tools'))
from scan_paper_border_review import extend_outline, stable_gap
from scan_card_shadow_edge import ink_at_cut, shadow_transition
from scan_paper_face_confirmation import confirmed_short_shadow_raster
from scan_paper_text import clearance_at_ink, combine_marks, glyph_pixels, verified_tight_margin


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
assert not verified_tight_margin(matches[0], 600), 'Clipped ink must remain a warning'

full_line = combine_marks([mark.copy()], [dict(raw, gap_mm=.19)], pixels_per_mm, 8)[0]
assert verified_tight_margin(full_line, 600), full_line
different_line = combine_marks([mark.copy()], [dict(raw, gap_mm=.19, text='Print 24a')], pixels_per_mm, 8)[0]
assert not verified_tight_margin(different_line, 600), different_line
assert verified_tight_margin(dict(different_line, source_glyphs_verified=True), 600)
assert not verified_tight_margin(dict(matches[0], source_glyphs_verified=True), 600)
assert not verified_tight_margin(dict(full_line, source_glyph_gap_mm=.03), 600)
assert not verified_tight_margin(dict(full_line, source_glyph_gap_mm=.31), 600)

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
transparent_border = image.copy()
transparent_border[:, -1, 3] = 0
framed, framed_origin = extend_outline(transparent_border, (scan, coverage, pad), line, 0, preserve_frame=True)
assert framed_origin == (0, 4) and framed.shape == (114, 150, 4)
assert np.array_equal(framed[4:], transparent_border)
coverage[pad - 1, pad + 73] = False
assert extend_outline(image, (scan, coverage, pad), line, 0) is None

cut = np.zeros(1500)
all_columns = np.arange(len(cut))
assert stable_gap(all_columns, cut - 8, len(cut), cut, pixels_per_mm) is not None
local_columns = all_columns[400:530]
assert stable_gap(local_columns, cut[local_columns] - 8, len(cut), cut, pixels_per_mm) is None

# Independent luminance and texture evidence must agree. A stroke running
# in from the measured edge is protected even when the shadow is uniform.
band = np.full((75, 1900, 3), 190, np.uint8)
band[14:43] = 24
band[38:43] = np.array([35, 80, 150, 192, 218], np.uint8)[:, None, None]
band[43:] = np.tile(np.array([202, 220, 236, 222], np.uint8), 475)[None, :, None]
boundary = shadow_transition(band, pixels_per_mm)
assert boundary is not None and np.max(np.abs(boundary - 40)) <= 1
assert shadow_transition(np.full_like(band, 210), pixels_per_mm) is None
trim = np.ones(1900, bool)
assert not ink_at_cut(band, boundary, trim, pixels_per_mm)
band[40:57, 502:508] = 22
assert ink_at_cut(band, boundary, trim, pixels_per_mm)

# A narrow section with weak sparse samples still needs evidence inside the
# reported span. Matching flanks cannot excuse a genuine local cut into paper.
band = np.full((104, 1200, 3), 169, np.uint8)
pattern = np.tile([105, 139, 113, 144], 300).astype(np.uint8)
band[39:49] = 24
band[49:] = pattern[None, :, None]
edge = SimpleNamespace(depth=np.zeros(band.shape[1]))
stations = np.arange(60, 1140, 12)
shadow = stations, (stations < 579) | (stations > 609), np.full(len(stations), -4.)
with patch('scan_paper_face_confirmation.aligned_edge', return_value=(band, 53, edge.depth)):
    assert confirmed_short_shadow_raster(None, edge, 1, shadow, 579, 609, pixels_per_mm) is not None
    band[29:49, 575:613] = pattern[None, 575:613, None]
    assert confirmed_short_shadow_raster(None, edge, 1, shadow, 579, 609, pixels_per_mm) is None

print('Checked close glyphs, rejected backing and partial edge evidence, and preserved existing print during recovery.')
