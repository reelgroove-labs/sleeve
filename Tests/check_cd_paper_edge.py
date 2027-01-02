"""Preserve printed CD artwork when the legacy shadow trim runs too deep."""
import sys
from pathlib import Path
from unittest.mock import patch

import cv2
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

# A shadow on the outside of a dark flap can agree with the silhouette yet
# leave a light rim through the plateau and diagonal. Resolve its paper edge.
from scan_cd_notches import inset_resolved_front

ppm = 24.
length, ramp = 37., 2.4
x = np.arange(round(70*ppm)) / ppm
slope = 2.4 / ramp
paper = -.8 + 2.4*np.clip((length-x)/ramp, 0, 1)
outside = round(4.5*ppm)
rows = (np.arange(round(11.2*ppm))[:, None] - outside)/ppm
light = np.clip((paper-rows)*ppm/2 + .5, 0, 1)
band = np.repeat((28+218*light).astype('uint8')[:, :, None], 3, axis=2)
biased = paper - .22*np.clip((length-x)/ramp, 0, 1)
corrected = inset_resolved_front(band, outside, ppm, biased, length, ramp)
assert corrected is not None
flat = (x > 12) & (x < length-ramp-1)
diag = (x > length-.75*ramp) & (x < length-.25*ramp)
for span, factor in ((flat, 1.), (diag, np.hypot(1., slope))):
    distance = (corrected[span]/ppm - paper[span])/factor
    assert np.max(abs(distance-.5)) <= .07, (span.sum(), distance.min(), distance.max())
assert np.all(corrected[x > length+1] == 0)
assert inset_resolved_front(band, outside, ppm, paper, length, ramp) is None
assert inset_resolved_front(np.full_like(band, 244), outside, ppm, biased, length, ramp) is None
print('Dark maxi flap: confirmed paper line, normal clearance and a clean join; good and low-contrast profiles retained.')

# A round die cut must rejoin both tangent lines without a shelf, including
# when the existing straight body frame already has more than 0.5 mm inset.
from scan_cd_notches import rounded_front_join

flap = np.array([0., 1.7])
slope = -1.15
start, end = 34.0, 36.3
diagonal = np.array([slope, flap[1]-slope*start])
main = np.array([0., np.polyval(diagonal,end)])
native = np.maximum(np.polyval(main,x),np.minimum(np.polyval(flap,x),np.polyval(diagonal,x)))
delta = .5
sharp = np.maximum(np.polyval(main,x)+delta, np.minimum(np.polyval(flap,x)+delta,
                   np.polyval(diagonal,x)+delta*np.hypot(1.,slope)))
width = .35
# A circular cutter leaves a finite turning radius. This independent smooth
# fixture supplies intermediate source samples rather than a candidate mask.
import cv2 as cv
curved = cv.GaussianBlur(native[None],(0,0),width*ppm)[0]
col = np.arange(0,len(x),2)
seen = np.ones(len(col),bool)
blank = np.maximum(0.,sharp)
def check(raw):
    return rounded_front_join(sharp,x[col],raw[col],seen,ppm,flap,diagonal,main,start,end)
assert np.allclose(check(native),blank)
curve = check(curved)
assert np.max(abs(curve-blank))*ppm > 1
depth = np.rint(curve*ppm).astype(int)
near = (x > start-.4)&(x < end+1.5)
assert not np.any(np.diff(depth[near])>0)
last = np.flatnonzero((x>end-.4)&(depth>0))[-1]
assert np.all(depth[last+1:last+round(4*ppm)]==0)
assert not any(depth[i]>=2 and np.ptp(depth[i:i+7])==0 and depth[i]-depth[i+10]>=2
               for i in np.flatnonzero((x>=end-.4)&(x<=end+1.5)))
print('Source-confirmed curved shoulders reach the straight frame without another step.')

# The enclosed bite is missing from the old mask, but the original margin
# has the same strong edge before, across, and after the affected rows.
from scan_cd_flap_edge import join_confirmed_flap_steps, restore_paper_bites, retain_fractional_flap_edge

bounds = (90, 90, 450, 450)
source = np.full((530, 530, 3), 247, np.uint8)
source[75:465, 72:470] = (28, 35, 40)
missing = np.zeros((360, 360), bool)
missing[65:72, :35] = True
assert not restore_paper_bites(missing, source, bounds, ppm).any()

real_bite = source.copy()
real_bite[155:162, :125] = 247
assert np.array_equal(restore_paper_bites(missing, real_bite, bounds, ppm), missing)
# A stronger scanner transition outside the paper remains level even
# across the physical bite. Check the two lips before accepting it.
shadowed_bite = np.full_like(source, 247)
shadowed_bite[75:465, 63:] = 105
shadowed_bite[75:465, 72:470] = 40
shadowed_bite[155:162, 72:107] = 105
warnings = []
assert np.array_equal(restore_paper_bites(missing, shadowed_bite, bounds, ppm,
                                          uncertain=warnings), missing)
assert not warnings
assert np.array_equal(restore_paper_bites(missing, np.full_like(source, 247), bounds, ppm),
                      missing)
# A true corner has no matching return on the other side of a short gap.
corner = missing.copy()
corner[:72, :35] = True
assert np.array_equal(restore_paper_bites(corner, source, bounds, ppm), corner)

# A scan can switch from pale to dark ink without moving the paper edge.
# The step in the crop is eliminated even though that change remains.
depths = np.r_[np.full(200, 36), np.full(220, 40)]
band = np.full((112, len(depths), 3), 246, np.uint8)
band[47:, :200] = 251
band[47:, 200:] = (42, 49, 53)
joined = join_confirmed_flap_steps(depths, band, ppm)
assert np.max(abs(np.diff(joined))) < .2
assert np.array_equal(joined[:120], depths[:120])
assert np.array_equal(joined[280:], depths[280:])

stepped_paper = np.full_like(band, 246)
stepped_paper[44:, :200] = 38
stepped_paper[48:, 200:] = 38
assert np.array_equal(join_confirmed_flap_steps(depths, stepped_paper, ppm), depths)
assert np.array_equal(join_confirmed_flap_steps(depths, np.full_like(band, 246), ppm), depths)
print('Maxi paper: restores a source-confirmed bite and joins ink-induced steps; genuine cuts and ambiguous edges remain.')

# A physical notch has two jumps and matching shoulders, exactly like a
# false bite. The narrow samples inside it decide which outline to keep.
for width in (16, 25):
    stepped = np.full(420, 36)
    stepped[200:200+width] = 40
    edge = np.full((112, len(stepped), 3), 246, np.uint8)
    outside = np.arange(len(edge))[:, None] < stepped[None, :] + 12
    edge[~outside] = 40
    warnings = []
    assert np.array_equal(join_confirmed_flap_steps(stepped, edge, ppm, uncertain=warnings), stepped)
    assert not warnings

# A continuous but unrelated pale line can sit just beyond a real paper
# step. The actual, lower-contrast transition has to veto the repair.
for contrast in (5, 10):
    weak = np.full((112, len(depths), 3), 246, np.uint8)
    weak[42:] = 249
    weak[48:, :200] = 249-contrast
    weak[52:, 200:] = 249-contrast
    assert np.array_equal(join_confirmed_flap_steps(depths, weak, ppm), depths)

warnings = []
assert np.array_equal(join_confirmed_flap_steps(depths, np.full_like(band, 246), ppm,
                                               uncertain=warnings), depths)
assert warnings == [200]
print('Maxi source veto: both lips and centre preserve a true small notch, including with a second pale line.')

pixel_levels = np.r_[np.full(180, 41), np.full(180, 40)]
continuous = np.full((110, len(pixel_levels), 3), 245, np.uint8)
continuous[52:] = 200
fractional = retain_fractional_flap_edge(pixel_levels, continuous, ppm)
assert abs(fractional[180] - fractional[179]) < .06
anchor = round(ppm)
assert np.array_equal(fractional[:180-anchor], pixel_levels[:180-anchor])
assert np.array_equal(fractional[180+anchor:], pixel_levels[180+anchor:])
assert np.max(abs(fractional - pixel_levels)) < .5

# Preserve a physical one-pixel step even with a stronger parallel line
# outside the cardboard. An empty scanner bed supplies no paper evidence.
physical = np.full_like(continuous, 245)
physical[42:] = 165
physical[53:, :180] = 160
physical[52:, 180:] = 160
assert np.array_equal(retain_fractional_flap_edge(pixel_levels, physical, ppm), pixel_levels)
assert np.array_equal(retain_fractional_flap_edge(pixel_levels, np.full_like(continuous, 245), ppm),
                      pixel_levels)
notch = pixel_levels.copy()
notch[180:196] = 41
notch[196:] = 40
notch[140:180] = 40
real_notch = np.full_like(continuous, 245)
for column, row in enumerate(notch + 12):
    real_notch[row:, column] = 175
assert np.array_equal(retain_fractional_flap_edge(notch, real_notch, ppm), notch)
print('Maxi pixel transitions: continuous paper retains fractional coverage; physical steps and missing evidence keep their outline.')

from scan_cd_flap_edge import fractional_notch_matte, remove_confirmed_pixel_shelves

shelf = np.full(360, 40)
shelf[172:190] = 41
assert np.array_equal(remove_confirmed_pixel_shelves(shelf, continuous, ppm), np.full(360, 40))
preserve_shelf = np.full_like(continuous, 245)
preserve_shelf[42:] = 220
for x, row in enumerate(shelf+12):
    preserve_shelf[row:, x] = 160
assert np.array_equal(remove_confirmed_pixel_shelves(shelf, preserve_shelf, ppm), shelf)

# The fallback also receives rectified source pixels outside its crop.
# Preserve RGB access at the old binary edge and apply the same proof at
# each orientation of the paper.
raw_with_margin = np.full((540, 540, 3), 245, np.uint8)
raw_with_margin[117:455, 85:455] = 175
binary = np.arange(360)[:, None] < pixel_levels
for turn in range(4):
    matte = fractional_notch_matte(np.rot90(binary, turn), np.rot90(raw_with_margin, turn), bounds, ppm)
    assert matte is not None
    expected = np.rot90(matte, -turn)
    coverage = (1-expected[:80, 175:185]/255).sum(axis=0)
    assert np.max(abs(np.diff(coverage))) < .07
    assert np.array_equal(expected[100:], np.full((260, 360), 255))
assert np.array_equal(fractional_notch_matte(binary, raw_with_margin.astype(np.uint16) * 257, bounds, ppm),
                      fractional_notch_matte(binary, raw_with_margin, bounds, ppm))
print('Maxi measured shelves and binary fallback keep source-supported fractional edges in every orientation.')

# A shoulder is two ledges and one diagonal, sharing the measured intersections.
from scan_maxi_geometry import candidate_shoulder, connected_profile, fit_edge_geometry
from scan_loose_maxi_geometry import fit_edge

# A near-square insert can have a notch very close to the paper corner.
# Its outer ledge is too short for the usual wide-flap measurement.
corner_ppm = 600 / 25.4
corner_width = round(121 * corner_ppm)
corner_x = np.arange(round(.60 * corner_ppm), corner_width - round(.60 * corner_ppm), 4)
corner_y = 2 * corner_ppm * np.clip((3.3 * corner_ppm - (corner_width - 1 - corner_x)) / (2 * corner_ppm), 0, 1)
_, corner_details = fit_edge(corner_x, corner_y, corner_width, corner_ppm, allow_notches=True, near_corner=True)
assert set(corner_details['ends']) == {'end'}
assert abs(corner_details['ends']['end']['shoulder'][0] / corner_ppm - 2) < .05
_, straight_details = fit_edge(corner_x, np.zeros_like(corner_y), corner_width, corner_ppm,
                               allow_notches=True, near_corner=True)
assert not straight_details['ends']

x = np.arange(600)
physical = np.maximum(6., np.minimum(60., 60. - .67 * (x-200)))
rough = np.rint(physical)
rough[189:200] += 2
interval = candidate_shoulder(rough, ppm)
assert interval is not None
left, _, _, right = interval
stations = x[left:right+1:2]
learned = connected_profile(stations, physical[stations], interval, ppm)
assert learned is not None
assert np.max(abs(learned[0]-physical[left:right+1])) < .1
assert np.max(abs(np.diff(learned[0]))) < .70
# The source has a rectangular notch with a sudden jump. Do not generate a
# sloping piece from the provisional mask alone.
physical_step = np.where(stations < 235, 60., 6.)
assert connected_profile(stations, physical_step, interval, ppm) is None
black = np.zeros((120, 600, 4), dtype=np.uint8)
black[:,:,3] = 255
assert fit_edge_geometry(black, ['missing-source.tif'], 600)[0] is black
print('Maxi source geometry: intersecting ledges, real step veto and unchanged straight paper.')

# Joining a long ledge into a real shoulder must remove a quantized shelf
# before the bend and stop the sloping line exactly at the level main edge.
from scan_maxi_geometry import extend_past_shelf, joined_cut, write_shoulder_alpha

observed = physical.copy()
observed[:180] += 11
observed[180:] += 11
provisional = physical.copy()
provisional[75:200] -= 1
short = (125, 204, 274, 349)
wide = extend_past_shelf(provisional, short, ppm)
assert wide[0] < 75
columns = np.arange(wide[0], wide[-1]+1)
before = columns < 175
after = columns > 299
cut = joined_cut(columns, provisional[columns], observed[columns], (200, 281), before, after, ppm)
assert cut is not None
assert np.max(abs(np.diff(cut[columns < 175]))) < .04
assert np.max(abs(np.diff(cut[columns > 292]))) < .04
assert np.max(abs(np.diff(cut))) < .74
print('Maxi expanded shoulder: adjoining straight ledges carry through the joined source diagonal.')


# Moving an edge outward replaces its old antialias fringe, including
# coverage on the inner side of the previous half-coverage location.
alpha = np.full((30, 2), 255, np.uint8)
alpha[:10] = 0
alpha[10] = 160
alpha[11] = 220
alpha[21] = 30
write_shoulder_alpha(alpha, np.arange(2), np.array([10.37, 10.37]), np.array([5.5, 10.37]), 255)
assert alpha[:13, 0].tolist() == [0]*5 + [128] + [255]*7
assert alpha[10:12, 1].tolist() == [160, 220]
assert alpha[21].tolist() == [30, 30]


# A broad white scanner strip only proves a missed edge if the two
# perpendicular sides start there as well as the long face transition.
from kartonnen_single import white_backing_line
ppm = 20.
pad, span = 42, 680
band = np.full((174, span+2*pad, 3), 243, dtype=np.uint8)
left, right = 111, 77
for x, y in enumerate(np.rint(np.linspace(left, right, span)).astype(int), start=pad):
    band[y:, x] = (213, 192, 154)
edges = white_backing_line(band, span, pad, ppm)
assert edges and max(abs(np.asarray(edges)-[left, right])) < .35*ppm, edges
framed = band.copy()
for x, y in enumerate(np.rint(np.linspace(left, right, span)).astype(int), start=pad):
    framed[:y, x] = (223, 223, 223)
assert white_backing_line(framed, span, pad, ppm) is None
ambiguous = band.copy()
ambiguous[:, pad+span-21:] = 243
assert white_backing_line(ambiguous, span, pad, ppm) is None


# A fit may regularize a ledge alongside a real notch when the original
# confirms the edge along its length. A blank third cannot supply a fit.
from scan_maxi_geometry import connected_end_segments, supported_segment
ppm = 24.
original = np.r_[np.full(90, 43.), np.linspace(43, 0, 51), np.zeros(80)]
original[30:57] += 3
segments = connected_end_segments(original, (40, 90, 140, 220), ppm)
first, second = segments[:2]
assert first[1] == second[0] and first[3] == second[2], segments
cols = np.arange(first[0], first[1]+1)
cut = np.linspace(first[2], first[3], len(cols))
stations = np.arange(cols[0]+2, cols[-1], 3)
source = np.column_stack((stations, np.interp(stations, cols, cut)-12))
assert supported_segment(cols, cut, source, ppm)
assert not supported_segment(cols, cut, source[stations < 2*cols[-1]/3], ppm)


# A moved cut can also leave the old faint fringe outside the new
# outline. A scanned pixel beyond the fringe is still kept untouched.
alpha = np.full((28, 1), 255, np.uint8)
alpha[:10] = 0
alpha[8:12, 0] = [8, 24, 160, 220]
write_shoulder_alpha(alpha, np.array([0]), np.array([10.37]), np.array([12.5]), 255)
assert alpha[:15, 0].tolist() == [0]*12 + [128, 255, 255]


# A physical edge can be slightly diagonal along a straight spread. The
# restored strip is masked on that line, while all original RGB is retained.
from scan_cd_paper_edge import mask_spread_edges

spread = np.full((12, 14, 3), (145, 90, 73), np.uint8)
trimmed = (2, 1, 1, 3)
line = np.linspace(2., 6., 18)
restored = mask_spread_edges(spread, trimmed, {0: line})
assert np.array_equal(restored[:, :, :3], spread)
assert restored[0, 0, 3] == 0 and 0 < restored[1, 0, 3] < 255
assert restored[2, 0, 3] == 255 and restored[2, -1, 3] == 0
assert 0 < restored[4, -1, 3] < 255
assert np.all(restored[5:, :, 3] == 255)

# Coherent printing across the old cut justifies restoring a spread's edge;
# an equally clear paper/shadow boundary on blank stock does not.
from scan_cd_paper_edge import recover_spread_print

scanned_spread = np.full((640, 1900, 3), 245, np.uint8)
blank_spread = scanned_spread.copy()
bounds = (80, 80, 1820, 540)
left, top, right, bottom = bounds
shadow = np.linspace(244, 49, 20, dtype=np.uint8)[:, None]
for x in range(left, right):
    paper = top + 10 + round(4 * (x - left) / (right - left))
    scanned_spread[paper-20:paper, x] = blank_spread[paper-20:paper, x] = shadow
    blank_spread[paper:bottom, x] = (194, 213, 225)
    scanned_spread[paper:bottom, x] = (109, 128, 140) if (x - left) % 103 <= 22 else (194, 213, 225)
old_trim = (24, 0, 0, 0)
new_trim, lines = recover_spread_print(scanned_spread, bounds, old_trim, 600 / 25.4)
assert new_trim == (11, 0, 0, 0) and set(lines) == {0}, (new_trim, lines.keys())
assert 10 < lines[0].min() < lines[0].max() < 16
assert recover_spread_print(blank_spread, bounds, old_trim, 600 / 25.4) == (old_trim, {})

# An almost white area that reaches the scan background must not become
# a hole in the paper, and the manufactured notches must stay transparent.
from scan_loose_maxi import scanned_panel


def pale_maxi_scan(role):
    rng = np.random.default_rng(42)
    front = role == 'front'
    width, height = (1810 if front else 1495), 1416
    left, top = 37, 28
    right, bottom = left+width-1, top+height-1
    inset, shoulder = 16, 20
    fold = left+(355 if front else 1255)
    if front:
        corners = [(left, top+inset), (fold, top+inset), (fold+shoulder, top), (right, top),
                   (right, bottom), (fold+shoulder, bottom), (fold, bottom-inset), (left, bottom-inset)]
    else:
        corners = [(left, top), (fold, top), (fold+shoulder, top+inset), (right, top+inset),
                   (right, bottom-inset), (fold+shoulder, bottom-inset), (fold, bottom), (left, bottom)]
    scan = np.full((bottom+top+3, right+left+1, 3), 247, np.uint8)
    paper = np.zeros(scan.shape[:2], np.uint8)
    cv2.fillPoly(paper, [np.int32(corners)], 1)
    y, x = np.indices(paper.shape)
    grey = np.uint8(np.clip(100+20*np.sin(x/87)+13*np.cos(y/57)+rng.normal(0,7,paper.shape),0,255))
    ink = cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR)
    ink[top+260:top+530, :left+70] = 246
    ink[:top+70, left+557:left+774] = ink[bottom-69:, left+557:left+774] = 246
    ink[:, left] = 180
    ink[top, :] = 190
    for _ in range(160):
        x = int(rng.integers(left+170, right-170))
        y = int(rng.integers(top+140, bottom-140))
        cv2.circle(ink, (x, y), int(rng.integers(3,27)), (int(rng.integers(80,230)),)*3, -1)
    scan[paper != 0] = ink[paper != 0]
    return scan


for role in ('front', 'insert'):
    scan = pale_maxi_scan(role)
    height, width = scan.shape[:2]
    pose = cv2.getRotationMatrix2D((width/2, height/2), -.70, 1)
    tilted = cv2.warpAffine(scan, pose, (width,height), flags=cv2.INTER_CUBIC, borderValue=(247,247,247))
    for source in (scan, tilted):
        with patch('scan_loose_maxi.upright_score', side_effect=[2000,0]):
            found = scanned_panel(source, 300)
        assert found is not None, role
        part, cut, evidence = found
        side, opposite = ('start','end') if role == 'front' else ('end','start')
        assert part == role and evidence['white_backing'] is True
        assert set(evidence['edges']['top']['ends']) == {side}
        assert set(evidence['edges']['bottom']['ends']) == {opposite}
        assert cut[4, 90 if role == 'front' else -90, 3] == 0
        assert cut[8, cut.shape[1]//2, 3] == 255
        assert cut[350, 8, 3] == 255
        if role == 'insert':
            # A confident but upside-down text reading must not discard
            # the measured pair of notches or switch crop algorithms.
            with patch('scan_loose_maxi.upright_score', side_effect=[0, 2000]):
                corrected = scanned_panel(source, 300)
            assert corrected is not None and corrected[0] == 'insert'
            assert corrected[2]['upright'] == 'paired insert notches'
            assert np.array_equal(corrected[1], cut)
        else:
            # A front needs a decoded barcode to overrule the text.
            with patch('scan_loose_maxi.upright_score', side_effect=[0, 2000]):
                assert scanned_panel(source, 300) is None
    assert scanned_panel(scan[:,39:],300) is None

print('White maxi scans retain pale print and both notches, while frame-clipped paper is refused.')

# A missing or ambiguous notch cannot trigger a second fit. A retry must
# confirm the original role, the correct end and both long edges.
def panel_fit(upper, lower, width=1495):
    return (np.empty((1416, width, 4), np.uint8),
            {'edges': {'top': {'ends': upper}, 'bottom': {'ends': lower}}})


insert_scan = pale_maxi_scan('insert')
reverse_fit = panel_fit({'start'}, {'end'})
for attempts in (
    [panel_fit({'start'}, set())],
    [panel_fit({'start'}, {'start'})],
    [panel_fit({'start', 'end'}, {'end', 'start'})],
    [reverse_fit, reverse_fit],
    [reverse_fit, panel_fit({'end'}, set())],
    [reverse_fit, panel_fit({'start'}, {'end'}, width=1810)],
):
    with patch('scan_loose_maxi.upright_score', side_effect=[0, 2000]), \
            patch('scan_loose_maxi_geometry.crop_to_measured_edges', side_effect=attempts) as measure:
        assert scanned_panel(insert_scan, 300) is None
        assert measure.call_count == len(attempts)

print('Paired insert notches correct reversed text only after a second source fit.')
