"""CD card on coloured paper that is smaller than the glass, with white lid around it (R U Kiddin' Me, 5 Dec 2026).
The card is measured, not the paper; the white lid outside the paper and a small flaw in the paper do not count. A
maxi-single front card with its flap beyond the sleeve photo is a front. Synthetic, at the thumbnail scale of
sorting (5.4 px/mm)."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import cv2, numpy as np
from PIL import Image
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'Resources/Tools')); sys.path.insert(0, str(ROOT / 'Resources'))
import scan_cd as C

ppm = 5.4
px = lambda mm: int(round(mm * ppm))
W, H = px(216), px(297)
rng = np.random.default_rng(5)


def glass(paper, card, flaw=False):
    """BGR scan of the whole glass: white lid, purple paper (x, y, w, h mm), a card (x, y, w, h mm)."""
    a = np.full((H, W, 3), 245, np.uint8)
    x, y, w, h = map(px, paper); a[y:y + h, x:x + w] = (216, 189, 192)           # BGR of the purple paper
    x, y, w, h = map(px, card)
    a[y:y + h, x:x + w] = 240                                                  # white card ...
    a[y + px(20):y + h - px(20), x + px(15):x + w - px(15)] = (130, 110, 90)  # ... with a photo on it
    if flaw:
        fx, fy = px(paper[0] + 2), px(paper[1] + 100); a[fy:fy + px(6), fx:fx + px(4)] = 235    # dent at the paper edge
    a = np.clip(a.astype(np.int16) + rng.integers(-2, 3, a.shape), 0, 255).astype(np.uint8)
    return a


# purple paper 205 x 214 mm on the glass (white lid around it), a 157 x 120 mm maxi front card on it
r = C.card_box_on_glass(glass((5, 40, 205, 214), (45, 80, 120, 157)), ppm)
assert r and abs(r[0] - 157) < 1.5 and abs(r[1] - 120) < 1.5, r[:2]
# the same with a small flaw at the edge of the paper: still only the card
r = C.card_box_on_glass(glass((5, 40, 205, 214), (45, 80, 125, 125), flaw=True), ppm)
assert r and abs(r[0] - 125) < 1.5 and abs(r[1] - 125) < 1.5, r[:2]

# A narrow margin leaves the raw scan larger than a CD card. Use the paper size for sorting.
sample = glass((5, 40, 205, 214), (45, 80, 125, 125))[px(73):px(212), px(38):px(177)]
with TemporaryDirectory() as work, patch.object(C, 'ocr_text', return_value=''), patch.object(C, 'cd_barcodes', return_value=set()):
    raw = str(Path(work) / 'cardsleeve.tif')
    Image.fromarray(cv2.cvtColor(sample, cv2.COLOR_BGR2RGB)).save(raw, dpi=(137, 137))
    card = C.measure(raw, work, {'packaging': 'cardsleeve'})
    assert card.shape == 'square' and card.on_glass and abs(card.long - 125) < 1.5, card

# a maxi front with a flap: the sleeve photo covers 135 of 159 mm and the full width; that is the front
s = C.Scan('f', 159.1, 121.0, cover=506, cover_mm=(134.9, 118.7), on_glass=True)
assert C.cover_fits(s)
# not on the glass (no measured card) or a photo much smaller than the card: no front
assert not C.cover_fits(C.Scan('f', 159.1, 121.0, cover=506, cover_mm=(134.9, 118.7)))
assert not C.cover_fits(C.Scan('f', 159.1, 121.0, cover=506, cover_mm=(99.0, 99.0), on_glass=True))
print('CD card on coloured paper: the card is measured, not the paper; a maxi front with flap is a front.')

# The proposed cut crosses printed ink. Keep it when no earlier edge is
# measurable, and recover the real edge when the white paper extends beyond it.
from scan_cd_sheet import printed_flap_edge

flap = np.full((156, 1000, 3), 250, np.uint8)
flap[104:124, 180:470] = 45
assert printed_flap_edge(flap, 12, (0, 110)) == (0, 110)
flap[44:104] = 243
flap[104:, :180] = 243
flap[104:, 470:] = 243
flap[124:, 180:470] = 243
angle, offset = printed_flap_edge(flap, 12, (0, 110))
assert abs(offset - 44) < 3 and abs(angle) < .01

# Short recesses can be measured on an insert if both corners support them.
from scan_cd_sheet import notch_depths

depth = np.r_[np.full(60, 16.), np.linspace(16., 1., 12), np.zeros(928)]
measured = notch_depths(depth, 12, min_length=5)
assert measured[72] > 0 and not measured[80:].any()
assert np.max(np.abs(np.diff(measured[60:80]))) <= 2
square_depth = np.r_[np.full(72, 16.), np.zeros(928)]
assert np.count_nonzero(notch_depths(square_depth, 12, min_length=5)) == 72

# Quantized detector plateaus should be replaced only if the underlying
# scan shows a coherent diagonal within those same measurements.
x = np.arange(1000)
physical = np.clip(24-.6*(x-76), 0, 24)
sampled = np.clip(26-.6*(7*(x//7)-76), 0, 26)
band = np.where(np.arange(64)[:, None] >= 12+physical, 225, 245).astype(np.uint8)
band = cv2.cvtColor(band, cv2.COLOR_GRAY2BGR)
rough = notch_depths(sampled, 12, min_length=5)
refined = notch_depths(sampled, 12, min_length=5, band=band)
assert not np.array_equal(refined, rough)
assert np.all(abs(refined[88:107]-np.rint(physical[88:107]+6)) <= 1)
assert np.array_equal(notch_depths(sampled, 12, min_length=5,
                                  band=np.full_like(band, 244)), rough)

# Dark printing on the adjacent leaf can pull the crease measurement
# outward. Only a separate, continuous transition confirms the insert face.
from scan_cd_sheet import fit_insert_fold
from unittest.mock import patch
band = np.full((90, 1000, 3), 235, np.uint8)
for x in range(band.shape[1]):
    band[22:round(31 + .003*x), x] = 38
seed = (np.array((0., 22.)), np.empty((0, 2)))
with patch('scan_cd_sheet.quiet_paper_edge', return_value=seed):
    line, samples = fit_insert_fold(band, 12)
    assert len(samples) >= 70 and abs(np.polyval(line, 500) - 32.5) <= 2
    gutter = np.full((90, 1000, 3), 235, np.uint8)
    gutter[:22] = 55
    gutter[22:26] = 220
    gutter[26:34] = 33
    assert np.array_equal(fit_insert_fold(gutter, 12)[0], seed[0])
    band[:, :700] = 235
    assert np.array_equal(fit_insert_fold(band, 12)[0], seed[0])

# A scan can make a circular sticker slightly oval. Recover the native
# edge from a rough circle, on both black and white paper. A missing
# quarter of the edge must not become a clean crop.
from scan_cd_sheet import refine_sticker_edge

for paper in ((240, 240, 240), (16, 16, 16)):
    sample = np.full((1000, 1000, 3), (145, 189, 225), np.uint8)
    backing = sample.copy()
    cv2.ellipse(sample, (490, 505), (342, 354), 12, 0, 360, paper, -1, cv2.LINE_AA)
    cv2.putText(sample, 'Typeface', (322, 501), cv2.FONT_HERSHEY_SIMPLEX, 2, (120, 120, 120), 4)
    result = refine_sticker_edge(sample, 497, 510, 355, 23.62)
    assert result is not None
    sticker, supported, radius_mm = result
    assert supported > .90 and abs(radius_mm - 14.73) < .20
    opaque = sticker[:, :, 3] == 255
    assert not np.any(np.all(sticker[opaque, :3] == (145, 189, 225), axis=1))
    sample[:505, :490] = backing[:505, :490]
    assert refine_sticker_edge(sample, 497, 510, 355, 23.62) is None

# The paper ridge can tilt relative to the print outline. A stroke cut by
# the nominal front crop, or print crossing an insert crease, supplies
# independent evidence before the corresponding left edge can move.
from scan_cd_maxi_edge import recover_open_leaf
ppm = 10
height, width = 1100, 1700
ys, xs = np.ogrid[:height, :width]
cut_x = 130
source_to_crop = np.float64([[1, 0, -cut_x], [0, 1, 0], [0, 0, 1]])
size = (1500, height)

for front in (True, False):
    ridge = (cut_x-38 if front else cut_x+17) + .008*ys
    distance = xs-ridge
    outside = np.asarray((246, 246, 246) if front else (170, 192, 220))
    inside = np.asarray((246, 247, 248))
    sample = np.where((distance < 0)[:, :, None], outside, inside).astype(np.uint8)
    sample[np.abs(distance) < 2] = 254
    if front:
        keep, same = recover_open_leaf(sample, source_to_crop, size, ppm, front)
        assert np.array_equal(keep, source_to_crop) and same == size
        sample[(distance > 4) & (distance < 9) & (ys > 130) & (ys < 430)] = 40
    cut, new_size = recover_open_leaf(sample, source_to_crop, size, ppm, front)
    assert new_size != size
    measured = cv2.perspectiveTransform(np.float32([[[0, 200], [0, 800]]]), np.linalg.inv(cut))[0,:,0]
    offset = measured - ridge[[200, 800], 0]
    if front:
        assert np.all((offset >= 0) & (offset < 4)), offset
    else:
        assert np.max(abs(offset - .5*ppm)) <= 2, offset
    # A short local reflection elsewhere in the artwork cannot establish an edge.
    sample[:450] = 245
    sample[650:] = 245
    keep, same = recover_open_leaf(sample, source_to_crop, size, ppm, front)
    assert np.array_equal(keep, source_to_crop) and same == size

from scan_cd_maxi_edge import paper_ridge, worn_fold_width
# Two equally supported raised lines leave the paper boundary ambiguous.
two_ridges = np.full((1100, 161, 3), 245, np.uint8)
two_ridges[:, 34:39] = 254
two_ridges[:, 55:60] = 254
assert paper_ridge(two_ridges, 10, True) is None

ppm = 24
height, center = 1800, 72
rows, cols = np.ogrid[:height, :2*center+1]
paper = np.where(cols >= center+12, 244, 23).astype(np.uint8)
paper = np.repeat(paper, height, axis=0)
for irregular in (False, True):
    start = center-7 + (4*np.sin(rows/110) if irregular else 0)
    # A bright strip on the dark leaf, with unbroken dark print after it.
    stripe = ((cols >= start) & (cols <= center+4))
    sample = cv2.cvtColor(np.where(stripe, 110, paper).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    removed = worn_fold_width(sample, ppm)
    if irregular:
        assert 6 <= removed <= 14, removed
        sample[:, center+12:] = 23
        assert worn_fold_width(sample, ppm) == 0
    else:
        assert removed == 0

from maxi_single_insert import trim_fold_fringe
# A broad, soft paper shadow can follow a distinct narrow native fringe.
sample = np.full((800, 100, 4), 245, np.uint8)
sample[:, :, 3] = 255
sample[:, :2, :3] = 195
sample[:, 2:30, :3] = 238
assert sample.shape[1] - trim_fold_fringe(sample, 600, include_broad_shadow=False).shape[1] in (2, 3)

# Unfolded paper corners have flat runs and a diagonal shoulder. An isolated
# dusty patch on the glass must not become an opaque protrusion.
from scan_cd_sheet import reverse_spread_recess

band = np.full((120, 420, 3), 246, np.uint8)
edge = np.clip(np.round(59 - .65 * (np.arange(420) - 180)), 36, 59).astype(int)
for col, row in enumerate(edge):
    band[row:, col] = (148, 166, 188)
reference = reverse_spread_recess(band, 40, 10)
band[31:36, 75:84] = (100, 130, 170)
dusty = reverse_spread_recess(band, 40, 10)
assert np.allclose(reference, dusty, atol=.5)
assert np.max(abs(reference[25:400] - np.maximum(0, edge[25:400] - 35))) < 3.5
missing_edge = band.copy()
missing_edge[:, 100:132] = 246
for unsupported in (np.full_like(band, 246), missing_edge):
    try:
        reverse_spread_recess(unsupported, 40, 10)
    except ValueError:
        pass
    else:
        raise AssertionError('The background alone is not evidence of a paper recess')

# The diagnostic follows the final alpha edge and never changes pixels.
from scan_cd_maxi_edge import audit_open_leaf

alpha = np.full((800, 900), 255, np.uint8)
source = np.zeros((900, 1100, 3), np.uint8)
with patch('scan_cd_maxi_edge.paper_ridge', return_value=np.array([0., 72.])), \
     patch('scan_cd_maxi_edge.replacement_cut', return_value=np.array([-15., -12.])) as measure:
    audit = audit_open_leaf(source, np.eye(3), alpha, 10, True)
    assert audit['reason'] == 'flap_print_outside_cut'
    assert audit['proposed_offset_mm'] == [-1.5, -1.2]
    assert np.all(alpha == 255)
    alpha[400, 0] = 0
    assert audit_open_leaf(source, np.eye(3), alpha, 10, True)['status'] == 'unmeasured'
    measure.assert_called_once()

alpha[400, 0] = 255
for offset, expected in (
    (None, 'confirmed'),
    (np.array([.5, 1.5]), 'confirmed'),
    (np.array([-10., 10.]), 'unmeasured'),
):
    with patch('scan_cd_maxi_edge.paper_ridge', return_value=np.array([0., 75.])), \
         patch('scan_cd_maxi_edge.replacement_cut', return_value=offset):
        report = audit_open_leaf(source, np.eye(3), alpha, 10, True)
        assert report['status'] == expected, report
        assert report['side'] == 'left', report
        if offset is None:
            assert report['measured_margin_mm'] == [.5, .5], report
        else:
            assert report['proposed_offset_mm'] == (offset / 10).tolist(), report

with patch('scan_cd_maxi_edge.paper_ridge', return_value=None):
    assert audit_open_leaf(source, np.eye(3), alpha, 10, True)['status'] == 'unmeasured'

# Pale coloured printing continues across the cut on a well-supported flap.
from scan_cd_maxi_edge import clipped_colour_field

band = np.full((800, 161, 3), 246, np.uint8)
edge = np.full(len(band), 65.)
band[200:650, 73:105] = (170, 212, 239)
assert clipped_colour_field(band, edge, 10)
# Printing ending at the cut, a scanner speck, or a cut at the usual margin
# cannot establish that a broad coloured area was lost.
assert not clipped_colour_field(band, edge + 10, 10)
band[:, :80] = 246
assert not clipped_colour_field(band, edge, 10)
band[440:450, 73:80] = (170, 212, 239)
assert not clipped_colour_field(band, edge, 10)

# A long-side profile can join a pale stretch only when the measured edge
# on both sides agrees. Dark print deeper in the sheet must not set the cut.
long_edge = np.full((120, 1800, 3), 246, np.uint8)
long_edge[45:, :] = (150, 100, 180)
long_edge[45:85, 465:615] = 246
profile = reverse_spread_recess(long_edge, 40, 10, corner_width=160)
assert np.ptp(profile[485:595]) < 1
assert abs(profile[540] - profile[400]) < 3
# Both anchors can have a small slope, but a second, incompatible edge
# is not evidence that the paper continues at the first edge.
long_edge[:, 615:] = 246
long_edge[59:, 615:] = (150, 100, 180)
with np.testing.assert_raises(ValueError):
    reverse_spread_recess(long_edge, 40, 10, corner_width=160)

# A faint raised lip continues through white-on-white paper. The first
# printed pixels beyond it slope into the sheet, independently of the lip.
for slope in (0., .01):
    xx = np.arange(1800)
    lip = np.rint(35 + slope * (np.clip(xx, 500, 1000) - 850)).astype(int)
    start_of_ink = lip + 3
    start_of_ink[650:830] += 45
    start_of_ink[830:890] += np.rint(np.linspace(9, 0, 60)).astype(int)
    rows = np.arange(120)[:, None]
    band = np.full((120, len(xx), 3), 243, np.uint8)
    band[(rows >= lip - 2) & (rows <= lip + 1)] = 251
    band[rows >= start_of_ink] = (80, 100, 150)
    expected = np.maximum(0, lip + 3 - 40 + 5)
    for direction in (1, -1):
        cut = reverse_spread_recess(band[:, ::direction], 40, 10, corner_width=200)[::direction]
        assert np.max(abs(cut[630:910] - expected[630:910])) < 1.6

# Exercise the join at the end of the corner probe, in both scan orientations.
# Hold the independently registered rectangle fixed and measure a real
# high-contrast paper edge that continues past that join.
from scan_cd_sheet import crop_reverse_spread

ppm = 6.
width, height, margin = 1680, 720, 40
top = np.rint(np.interp(np.arange(width), [0, 140, 200, 400, 700, width],
                        [17, 17, 3, 3, -4, -4])).astype(int)
frame = np.full((height + 2 * margin, width + 2 * margin, 4), 246, np.uint8)
frame[:, :, 3] = 255
y = np.arange(frame.shape[0])[:, None] - margin
frame[:, margin:margin + width, :3][(y >= top) & (y < height + 3)] = (85, 80, 150)
matrix = np.float64([[1, 0, -margin], [0, 1, -margin], [0, 0, 1]])
with TemporaryDirectory() as work:
    scan = str(Path(work) / 'spread.png')
    for portrait in (False, True):
        assert cv2.imwrite(scan, cv2.transpose(frame) if portrait else frame)
        shape = (height, width) if portrait else (width, height)
        model = (280., 120., (margin, margin, margin + shape[0], margin + shape[1]), None, 0)
        with patch('scan_cd.card_box_on_glass', return_value=model), \
             patch('jewelcase_uitsnijden.paper_geometry', return_value=(matrix, shape, None)):
            crop = crop_reverse_spread(scan, 25.4 * ppm)
        alpha = crop[:, :, 3].T if portrait else crop[:, :, 3]
        seam = round(42 * ppm)
        near_join = slice(seam - 12, seam + 12)
        depth = (alpha > 0).argmax(0)
        assert np.max(abs(depth[near_join] - top[near_join] - .5 * ppm)) <= 1
