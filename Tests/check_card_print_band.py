"""The scanner shadow is not part of a printed card."""
from pathlib import Path
from types import SimpleNamespace
import sys

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'Resources/Tools'))
from scan_card_print_band import print_band, extension, confirmed_band, check_remaining
from scan_paper_text import plain_print_raster

ppm, width, pad = 24, 2920, 64
depth = np.zeros(width, int)
raw = np.full((2*pad+1, width+2*pad, 3), (190, 152, 165), np.uint8)
covered = np.ones(raw.shape[:2], bool)
source = raw, covered, pad
paper = np.where(np.arange(raw.shape[1])%2, 70, 125)[None,:,None]
assert print_band(source, depth, 0, ppm) is None
raw[pad-22:pad-14] = 18
raw[pad-14:] = paper
band = print_band(source, depth, 0, ppm)
assert not confirmed_band(band, ppm)
move = extension(band, ppm)
assert 0 < min(move) <= max(move) < 14 and np.ptp(np.diff(move)) < 1e-5
raw[pad-14:pad-4] = 18
band = print_band(source, depth, 0, ppm)
assert confirmed_band(band, ppm) and extension(band, ppm) is None
raw[pad-4:pad+12] = (190, 152, 165)
assert not confirmed_band(print_band(source, depth, 0, ppm), ppm)
raw[pad-4:] = paper
covered[pad, pad+100] = False
assert print_band(source, depth, 0, ppm) is None
covered[:] = True
depth[80:140] = 6
assert print_band(source, depth, 0, ppm) is None
depth[:] = 0
for state in ('verified', 'skipped'):
    report = dict(status=state)
    assert check_remaining(None, [], 600, report, (), can_extend=True) is report

# The small-region filter for other packaging stays unchanged.
edges = [SimpleNamespace(depth=depth)]
mark = dict(side='top', kind='tight_margin', span_px=[100, 206])
assert not plain_print_raster(mark, edges, source, ppm)
assert plain_print_raster(mark, edges, source, ppm, maxi=True)
assert not plain_print_raster(dict(mark, source_glyph_gap_mm=.01), edges, source, ppm, maxi=True)
cv.putText(raw, 'Ink', (pad+120,pad+20), cv.FONT_HERSHEY_SIMPLEX, .7, (0,0,0), 2)
assert not plain_print_raster(mark, edges, source, ppm, maxi=True)
print('Checked straight print, shadow, backing, gaps, steps, OCR raster and real ink.')

from scan_paper_text import combine_marks
near = dict(side='right', span_px=[100, 122], point_px=[990, 117], gap_mm=.04, text='Fine print')
far = dict(near, point_px=[552, 120], gap_mm=-.42)
warning, = combine_marks([near.copy()], [far], ppm, 0, local_edge=True)
assert warning['kind'] == 'tight_margin' and 'source_glyph_gap_mm' not in warning
close = dict(near, point_px=[1000, 120], gap_mm=-.42)
warning, = combine_marks([near.copy()], [close], ppm, 0, local_edge=True)
assert warning['kind'] == 'possible_clipped_print'
