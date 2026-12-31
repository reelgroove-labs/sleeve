"""Only a connected, source-confirmed stroke may override the maxi safety inset."""
from pathlib import Path
from types import SimpleNamespace
import sys

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'Resources/Tools'))
from scan_maxi_print import preserve_print, reveal_strokes

cv.setNumThreads(1)


def specimen(ppm, width_mm=88):
    pad = round(ppm*2.6)
    width = round(width_mm*ppm)
    row, col = np.indices((2*pad, width+2*pad))
    y = (row-pad)/ppm
    x = (col-pad-.43*width)/ppm
    raw = np.full((*x.shape, 3), (150, 223, 236), np.uint8)
    raw[y > -.56] = (85, 124, 129)  # scanner shadow on the backing
    raw[y >= -.32] = 24
    arc = -.135+.037*x*x
    ink = (y >= -.32) & (y <= arc) & (y > arc-.36)
    raw[ink] = (96+119*((col[ink]+row[ink]) % 2))[:, None]
    return raw, ink, np.zeros(width, float), pad


for ppm in (20, 24, 32):
    raw, ink, line, pad = specimen(ppm)
    centre = round(.43*len(line))
    cover = np.ones(raw.shape[:2], dtype=bool)
    for turn in (0, 2):
        restored, notes = preserve_print(np.rot90(raw, turn), np.rot90(cover, turn),
                                        turn, line, pad, ppm)
        assert len(notes) == 1 and notes[0]['turn'] == turn, notes
        assert notes[0]['span_px'][0] < centre < notes[0]['span_px'][1]
        assert np.ptp(restored[10*ppm:-10*ppm]) < 1e-5
        assert np.max(abs(np.diff(restored))) < .10
        assert restored[0] == restored[-1] == 0
        # The formerly disconnected ends now touch via original ink. The
        # cut still leaves the entire backing and shadow outside the mask.
        exposed = np.arange(-pad, pad)[:, None] >= restored
        assert not exposed[:pad-round(.32*ppm)].any()
        assert (exposed[:, centre] & ink[:, pad+centre]).any()
        assert cv.connectedComponents(np.uint8(ink[:, pad:-pad] & exposed))[0] == 2
        again, more = preserve_print(raw, cover, 0, restored, pad, ppm)
        assert not more and np.array_equal(again, restored)

    def untouched(source, valid=cover, profile=line):
        cut, notes = preserve_print(source, valid, 0, profile, pad, ppm)
        assert not notes and np.array_equal(cut, profile), notes

    # A smooth reflection, an interrupted motif or a one-sided transition
    # supplies too little evidence. Refuse an unreadable or notched span too.
    blank = raw.copy()
    blank[ink] = 180
    untouched(blank)
    broken = raw.copy()
    broken[pad-round(.32*ppm):pad, pad+centre-ppm:pad+centre+ppm] = 24
    untouched(broken)
    weak = raw.copy()
    weak[:, pad+centre+4*ppm:] = 32
    untouched(weak)
    missing = cover.copy()
    missing[pad-2, pad+centre] = False
    untouched(raw, missing)
    notch = line.copy()
    notch[centre+4*ppm:] = 2*ppm
    untouched(raw, profile=notch)
    too_close = np.full_like(line, -round(.18*ppm))
    untouched(raw, profile=too_close)

# A one-row change in part of a witness strip produces a fractional
# 92nd percentile. Sample the inner integer row, never the outer one.
raw, ink, line, pad = specimen(24)
raw[:pad-6] = (150, 223, 236)
raw[:pad-5, pad+700:pad+706] = (150, 223, 236)
cover = np.ones(raw.shape[:2], dtype=bool)
for turn in (0, 2):
    restored, notes = preserve_print(np.rot90(raw, turn), np.rot90(cover, turn),
                                    turn, line, pad, 24)
    assert len(notes) == 1 and restored.min() == -4, notes

# An already verified PNG can have a partial last row and a transparent
# margin. Adding the missing stroke must not clip old pixels against the
# next side, even when the new ink extends beyond that margin.
pad, w, h = 9, 42, 16
raw = np.full((h+2*pad, w+2*pad, 3), (33, 66, 99), np.uint8)
cover = np.ones(raw.shape[:2], bool)
for turn in (0, 2):
    image = np.full((h, w, 4), 255, np.uint8)
    image[:2] = 0
    image[1, 15, 3] = 52
    image[2, 14, 3] = 207
    original = np.rot90(image, turn)
    edges = [SimpleNamespace(depth=np.zeros(w, dtype=np.uint16)) for i in range(4)]
    edges[turn].depth[:] = 2
    lines = [edge.depth.astype(float) for edge in edges]
    lines[turn][10:30] -= 5

    def reveal(valid=cover, source=original):
        return reveal_strokes(source, raw, valid, pad, edges, lines)

    result = np.rot90(reveal(), turn)
    assert result.shape == (h+4, w, 4)
    assert np.array_equal(result[4:, :, :3][image[:, :, 3] > 0],
                          image[:, :, :3][image[:, :, 3] > 0])
    assert (result[4:, :, 3] >= image[:, :, 3]).all()
    assert np.array_equal(result[4:, :10], image[:, :10])
    assert np.array_equal(result[4:, 30:], image[:, 30:])
    assert tuple(result[1, 14]) == (33, 66, 99, 207)
    assert tuple(result[0, 15]) == (33, 66, 99, 52)
    missing = cover.copy()
    np.rot90(missing, turn)[pad-3, pad+14] = False
    assert reveal(missing) is None
    assert reveal(cover[:-1]) is None
    lines[turn][:] = 2
    assert reveal(source=np.zeros_like(original)) is None
    lines[turn][10] = -pad
    assert reveal() is None
    lines[turn][10] = np.nan
    assert reveal() is None

print('Checked maxi print continuity, backing, shadow, notches and unchanged repeat checks.')
