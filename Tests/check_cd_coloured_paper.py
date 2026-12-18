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
from scan_cd_opencv import straight_compact_shoulder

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
# The crop of a compact insert is back-card sized until its two cutouts
# and physical paper outline are measured. A rectangular tray card stays a back.
from scan_cd_sheet import compact_maxi_outline
from scan_cd_opencv import crop_compact_coloured_maxi

def compact_leaf(long_mm, *, notched=True):
    points = [(1.8, 0), (118.2, 0), (118.2, 18), (120, 21),
              (120, long_mm), (0, long_mm), (0, 21), (1.8, 18)]
    if not notched:
        points = [(0, 0), (120, 0), (120, long_mm), (0, long_mm)]
    image = np.full((px(long_mm + 6), px(126), 3), (216, 189, 192), np.uint8)
    contour = np.rint((np.array(points) + 3) * ppm).astype(np.int32)
    cv2.fillPoly(image, [contour], (245, 245, 245))
    return image

front_image = compact_leaf(157)
insert_image = compact_leaf(136)
tray_image = compact_leaf(141, notched=False)
assert compact_maxi_outline(front_image, ppm)[0] == 'front'
assert compact_maxi_outline(insert_image, ppm)[0] == 'insert'
assert compact_maxi_outline(tray_image, ppm) is None
profile = np.zeros((2, 128))
profile[:, :18] = 2.0
profile[0, 100] = .72
with patch('scan_cd_sheet.dark_maxi_profile', return_value=profile):
    assert compact_maxi_outline(front_image, ppm)[0] == 'front'
    profile[:, 95:116] = .72
    assert compact_maxi_outline(front_image, ppm) is None
assert crop_compact_coloured_maxi(insert_image, 'front', 137) is None
cut = crop_compact_coloured_maxi(insert_image, 'insert', 137)
assert cut is not None and cut[0, -20, 3] < 128 and cut[-1, -20, 3] < 128
assert np.all(cut[cut.shape[0]//3:2*cut.shape[0]//3, :, 3] == 255)

# A source-backed compact maxi must recover lost print, while the pixels
# already inside its cut remain exactly where they were.
from scan_cd_opencv import recover_compact_maxi_edge

raw = np.full((630, 640, 3), (216, 189, 192), np.uint8)
raw[60:570, 60:534] = (32, 54, 158)
too_tight = cv2.cvtColor(raw[60:570, 60:497], cv2.COLOR_BGR2BGRA)
to_source = np.float64([[1, 0, 60], [0, 1, 60], [0, 0, 1]])
corrected = recover_compact_maxi_edge(raw, too_tight, to_source, 'front', 600/25.4)
assert 25 <= corrected.shape[1]-too_tight.shape[1] <= 37
assert np.array_equal(corrected[:, :too_tight.shape[1]], too_tight)
assert np.all(corrected[100:-100, too_tight.shape[1]:-2, :3] == (32, 54, 158))

# Preserve the confirmed white stock beside flap print without filling its
# two notches or changing the old pixels at the join.
raw[:] = (216, 189, 192)
raw[60:570, 60:534] = (244, 244, 244)
raw[60:70, 60:140] = raw[560:570, 60:140] = (216, 189, 192)
raw[180:400, 95:108] = (20, 20, 20)
too_tight = cv2.cvtColor(raw[60:570, 92:534], cv2.COLOR_BGR2BGRA)
too_tight[:10, :48, 3] = too_tight[-10:, :48, 3] = 0
to_source[0, 2] = 92
corrected = recover_compact_maxi_edge(raw, too_tight, to_source, 'front', 600/25.4, notched=True)
extra = corrected.shape[1]-too_tight.shape[1]
assert 23 <= extra <= 32
assert np.array_equal(corrected[:, extra:], too_tight)
assert corrected[:10, :extra, 3].max() == corrected[-10:, :extra, 3].max() == 0

# A cast shadow on purple backing is not the start of the printed face.
lab = np.full((630, 640, 3), (190, 137, 113), np.uint8)
lab[60:570, 60:534] = (235, 128, 128)
lab[60:570, 534:549, 0] = 125
raw = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
with_shadow = cv2.cvtColor(raw[60:570, 60:542], cv2.COLOR_BGR2BGRA)
to_source[0, 2] = 60
clean = recover_compact_maxi_edge(raw, with_shadow, to_source, 'front', 600/25.4, use_chroma=True)
assert 7 <= with_shadow.shape[1]-clean.shape[1] <= 16
assert np.array_equal(clean[:,:-2], with_shadow[:,:clean.shape[1]-2])
with TemporaryDirectory() as work, patch.object(C, 'ocr_text', return_value='track from the release'), patch.object(C, 'cd_barcodes', return_value=set()):
    release = {'packaging': 'maxi', 'cover': None, 'tracks': ['track from the release']}
    for picture, expected in ((insert_image, 'insert'), (tray_image, 'back')):
        path = str(Path(work) / f'{expected}.tif')
        Image.fromarray(cv2.cvtColor(picture, cv2.COLOR_BGR2RGB)).save(path, dpi=(137, 137))
        scan = C.measure(path, work, release)
        disc = C.Scan('disc', 120, 120, disc=120)
        slots = {file: part for part, files, _ in C.classify([s, scan, disc], release) for file in files}
        assert slots[path] == expected, slots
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
from scan_cd_sheet import join_flap_shelf, join_flat_flap_plateau, notch_depths, refit_flap_shoulder

# The scanner shadow continues through the print change. Keep an actual
# paper ledge, a diagonal shoulder, and an edge without source evidence.
flap = np.r_[np.full(90, 60), np.full(120, 63), np.maximum(0, 62 - np.arange(90))]
flap_band = np.full((120, len(flap), 3), 250, np.uint8)
flap_band[68:75] = np.array([237, 224, 204, 182, 198, 226, 242])[:, None, None]
flap_band[78:, :90] = 245
flap_band[78:, 90:] = (142, 169, 208)
joined = join_flap_shelf(flap, flap_band, 600 / 25.4)
assert abs(np.diff(joined)[65:118]).max() == 1
assert np.array_equal(joined[:60], flap[:60]) and np.array_equal(joined[120:], flap[120:])
real_ledge = flap_band.copy()
real_ledge[:, 90:] = np.roll(real_ledge[:, 90:], 3, axis=0)
assert np.array_equal(join_flap_shelf(flap, real_ledge, 600 / 25.4), flap)
assert np.array_equal(join_flap_shelf(flap, np.full_like(flap_band, 245), 600 / 25.4), flap)

# The physical flap edge is continuous across two detector jumps. Only the
# bounded shelf may change, and a real edge of the same size must be kept.
ppm = 600 / 25.4
profile = np.r_[np.full(85, 41), np.full(62, 46), np.full(90, 43)]
flat_band = np.full((112, len(profile), 3), (205, 179, 192), np.uint8)
flat_band[59:] = (22, 21, 20)
corrected = join_flat_flap_plateau(profile, flat_band, ppm)
assert corrected.max() == 43 and np.max(np.abs(np.diff(corrected))) == 1
assert np.array_equal(corrected[:65], profile[:65])
assert np.array_equal(corrected[168:], profile[168:])
real_plateau = flat_band.copy()
real_plateau[59:64, 85:147] = flat_band[0, 0]
assert np.array_equal(join_flat_flap_plateau(profile, real_plateau, ppm), profile)
assert np.array_equal(join_flat_flap_plateau(profile, np.full_like(flat_band, 244), ppm), profile)

# A continuous coloured-backed flap can be aligned across changes in print.
from scan_cd_sheet import refit_coloured_flap_run

ppm = 600 / 25.4
x=np.arange(1280)
paper=62-.006*x
paper=np.minimum(paper,57-.90*(x-850))
paper=np.maximum(paper,12)
depth=np.rint(np.maximum(0,paper+ .5*ppm-round(ppm))).astype(int)
bad=depth.copy()
bad[202:415] += 5
bad[573:670] -= 3
band=np.empty((113,len(x),3),np.uint8)
band[:]=[211,176,194]
sheet=np.column_stack([np.choose(x//300%2,[240,22]),
                       np.choose(x//300%2,[246,21]),
                       np.choose(x//300%2,[248,19])]).astype(np.uint8)
inside=np.arange(len(band))[:,None]>=paper[None,:]
band[inside]=np.broadcast_to(sheet,band.shape)[inside]
new=refit_coloured_flap_run(bad,band,ppm)
# Real removed edge in the middle: insufficient agreement in any local
# window, even if the remaining flap is strongly linear.
real_paper=paper.copy()
real_paper[548:610] += 5
old_given=bad.copy()
old_given[548:610]=np.rint(real_paper[548:610]+.5*ppm-round(ppm))
real=band.copy()
real[:]=[211,176,194]
still_inside=np.arange(len(real))[:,None]>=real_paper[None,:]
real[still_inside]=np.broadcast_to(sheet,real.shape)[still_inside]
assert not np.array_equal(new,bad)
assert np.max(abs(new[120:760]-depth[120:760]))<=1
assert np.max(np.abs(np.diff(new[120:760]))) < .02
assert np.array_equal(new[898:],bad[898:])
assert np.array_equal(refit_coloured_flap_run(old_given,real,ppm),old_given)
assert np.array_equal(refit_coloured_flap_run(bad,np.full_like(band,245),ppm),bad)

# Recover a diagonal only when scanner pixels support its full extent.
columns = np.arange(360)
paper = np.rint(np.clip(72 - .75 * (columns - 140), 12, 72)).astype(int)
shoulder_band = np.full((118, len(columns), 3), 250, np.uint8)
for col, row in enumerate(paper):
    shoulder_band[row:, col] = (165, 181, 212)
expected = paper - 12
stepped = expected.copy()
stepped[176:194] = 36
refit = refit_flap_shoulder(stepped, shoulder_band, 600 / 25.4)
assert np.max(np.abs(refit - expected)) <= 1
blank = np.full_like(shoulder_band, 250)
real_shelf = shoulder_band.copy()
real_shelf[:, 176:194] = 250
real_shelf[48:, 176:194] = (165, 181, 212)
for unsupported in (blank, real_shelf):
    assert np.array_equal(refit_flap_shoulder(stepped, unsupported, 600 / 25.4), stepped)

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

from scan_cd_maxi_edge import confirms_worn_fold_trim, paper_ridge, worn_fold_width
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
        padded = cv2.copyMakeBorder(sample, 0, 0, 35, 35, cv2.BORDER_REPLICATE)
        assert confirms_worn_fold_trim(padded, center+35-removed, ppm, removed)
        assert not confirms_worn_fold_trim(padded, center+35-removed+12, ppm, removed)
        assert not confirms_worn_fold_trim(padded, center+35-removed, ppm, 0)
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

# A rounded die-cut on coloured backing passes through a sloping transition.
# The measured contour should remove a spurious ledge and retain the rounded shape.
from scan_cd_sheet import measure_flap_transition

ppm = 600 / 25.4
x = np.arange(1200)
progress = np.clip((x - 831) / 72, 0, 1)
paper = 61 - 49 * progress**2 * (3 - 2 * progress)
coverage = np.clip(np.arange(120)[:, None] - paper + .5, 0, 1)
band = np.rint(np.array([211, 176, 194]) + coverage[..., None] *
               np.array([-180, -145, -163])).astype(np.uint8)
depth = np.rint(np.maximum(0, paper + .5 * ppm - round(ppm))).astype(int)
stepped = depth.copy()
stepped[861:880] += 3
stepped[865:873] = stepped[865]
repaired = measure_flap_transition(stepped, band, ppm)
assert np.max(np.abs(repaired[855:881] - depth[855:881])) < 1
assert np.any(repaired != np.rint(repaired))
assert np.array_equal(repaired[:805], depth[:805])
assert np.array_equal(repaired[940:], depth[940:])
assert np.array_equal(measure_flap_transition(depth, band, ppm), depth)
assert np.array_equal(measure_flap_transition(stepped, np.full_like(band, 245), ppm), stepped)

# A straight diagonal in the source should replace a wavy cut between flat ledges.
columns = np.arange(201)
source_edge = np.clip(96 - columns, -12, 42)
straight_edge = np.clip(108 - columns, 0, 54)
wavy_edge = straight_edge.astype(float)
wavy_edge[64:96] += 3*np.sin(np.linspace(0, 2*np.pi, 32))
result = straight_compact_shoulder(columns, wavy_edge, source_edge, 54, 108, (12, 12), 24)
assert np.allclose(result, straight_edge)

curved_source = source_edge.astype(float)
curved_source[64:98] += 4*np.sin(np.linspace(0, 2*np.pi, 34))
assert straight_compact_shoulder(columns, wavy_edge, curved_source, 54, 108, (12, 12), 24) is None
