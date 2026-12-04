"""CD shapes and names in the separate CD files. The vinyl files are not touched."""
import json, os, subprocess, sys, tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'Resources/Tools')); sys.path.insert(0, str(ROOT / 'Resources'))
import scan_cd as C, scan_cd_feiten as F, scan_cd_route as R

# test_digisleeve_key: Discogs "Digisleeve" is its own packaging, not a digipak
assert C.cd_packaging(['cd'], ['Digisleeve']) == 'digisleeve'
assert C.cd_packaging(['cd'], ['Digipak']) == 'digipak'
assert C.cd_packaging(['cd'], ['Super Jewel Box']) == 'superjewel'
# test_packaging_issued_in: when the notes name two kinds of packaging, the one after "issued in" counts (Trails of
# Fails 23252102)
assert C.cd_packaging(['cd'], ['Mini-Album', 'Reissue', 'Corrected version following the misprinted Digipak release. Issued in a regular jewel case.']) == 'jewel'
# for CDs the bridge uses this packaging (not the one from scan_release)
import studio_bridge as B0
assert B0.release_format({'format': 'cd', 'packaging': 'auto', 'discogs': ''}, ['front']) == 'cd'
assert 'cd-digisleeve' in F.SHAPES and 'tray' not in F.SHAPES['cd-digisleeve']

# super jewel: cross-shaped back card about 153 x 132 (GF CDX NL), booklet and extra in every CD packaging
lo_w, lo_h = F.SHAPES['cd-superjewel']['back'][1], F.SHAPES['cd-superjewel']['back'][2]
assert lo_w[0] <= 153 <= lo_w[1] and lo_h[0] <= 132 <= lo_h[1], (lo_w, lo_h)
for fmt in ('cd', 'cd-superjewel', 'cd-slimjewel', 'cd-digipak', 'cd-digisleeve', 'cd-cardsleeve'):
    assert {'booklet', 'extra'} <= set(F.SHAPES[fmt]), fmt

# test_cd_part_names: numbered CD names fall back on their shape
assert R.shape_part('booklet_03') == 'booklet' and R.shape_part('extra_01') == 'extra' and R.shape_part('inlay') == 'inlay'

# the bridge knows the CD names (vinyl does not use them)
import studio_bridge as B
assert {'booklet_01', 'booklet_12', 'extra_01', 'tray', 'outside', 'slipcasefront', 'obi'} <= B.PARTS

# psd (not allowed as input by the app) becomes a PNG copy for CDs
work = tempfile.mkdtemp()
psd = ROOT.parents[1] / 'onderzoek/tof-cd-20261129/bron/2022_trails_of_fails_jewelcase_cd.psd'
if psd.exists():
    use = B.cd_readable([str(psd)])
    assert use[str(psd)].endswith('.png'), use

# test_superjewel_cross: a real cross-shaped back card (Scan 3, inlay) is cut correctly at about 153 x 132
scan3 = ROOT.parents[1] / 'onderzoek/cd-feiten/gf-superjewel-nl/Scan 3.png'
if scan3.exists():
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    d = tempfile.mkdtemp(); raw = os.path.join(d, 'raw.png')
    with Image.open(scan3) as im:
        w, h = im.size; dpi = im.info['dpi'][0]; im.convert('RGBA').save(raw)
    json.dump({'scale': 1, 'dpi': dpi, 'scans': [{'scan': 'scan', 'corners': [[0, 0], [w, 0], [w, h], [0, h]]}]}, open(raw + '.scans.json', 'w'))
    r = subprocess.run([sys.executable, str(ROOT / 'Resources/Tools/scan_cd_feiten.py'), raw, 'inlay', '--format', 'cd-superjewel',
                        '--out', os.path.join(d, 'crop.png')], capture_output=True, text=True)
    res = json.loads(r.stdout[r.stdout.index('{'):r.stdout.rindex('}') + 1])
    box = res.get('precise_mm') or res.get('box_mm')
    assert res.get('verdict') == 'GOED' and abs(max(box[2:]) - 153) <= 3 and abs(min(box[2:]) - 132) <= 3, (res.get('verdict'), box, res.get('why'))

# test_cross_notch_not_missing: a cross shape has nothing in its four corners; a gap there is not a missing piece
import numpy as np
cov = np.ones((132 * 2, 153 * 2), bool); cov[:6, -10:] = False        # 15 mm2 open in the top right corner
r = {}; F.NOTCH_MM = (15.0, 8.0); F.missing_part(r, cov, 2.0); F.NOTCH_MM = None
assert 'verdict' not in r, r
r = {}; F.missing_part(r, cov, 2.0)
assert r.get('verdict') == 'FOUT', r                                    # without a cross shape it IS missing

# test_auto_format_is_cd: the app often sends format 'auto'; then a CD slot or a Discogs CD makes it a CD
assert B.is_cd({'format': 'cd'}) and B.is_cd({'format': 'cd-superjewel'}) and not B.is_cd({'format': 'vinyl'})
assert B.is_cd({'format': 'auto', 'inputs': [{'part': 'front'}, {'part': 'cd'}]})
assert not B.is_cd({'format': 'auto', 'inputs': [{'part': 'sidea'}]})
B.release_is_cd = lambda url: url.endswith('/23252102')               # no network: Discogs format simulated
assert B.is_cd({'format': 'auto', 'discogs': 'https://www.discogs.com/release/23252102', 'inputs': [{'part': 'unknown'}]})
assert not B.is_cd({'format': 'auto', 'discogs': 'https://www.discogs.com/release/8664326', 'inputs': [{'part': 'unknown'}]})

# test_maxisingle_insert_size: the inside of a maxi-single is about 128 x 121 (square + strip), so it has its own size
# 'cd-maxi'; the normal insert stays a 120 square
k, (wl, wh), (hl, hh) = F.SHAPES['cd-maxi']['insert'][:3]
assert wl <= 128 <= wh and hl <= 121 <= hh, F.SHAPES['cd-maxi']['insert']
assert F.SHAPES['cd']['insert'][3] is True and F.SHAPES['cd']['insert'][1] == (117, 123)
assert R.maxi_inside((127.8, 120.6)) and not R.maxi_inside((119.5, 119.0)) and not R.maxi_inside((150.0, 118.0))

# test_hole_centres_disc: when the clearly measured hole lies more than 0.5 mm off the centre of the outer edge, the
# hole counts (the outer edge was measured badly) and the disc is cut around it
ta = Path('/Users/media/Desktop/dominique 11.png')
if ta.exists():
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    d = tempfile.mkdtemp(); raw = os.path.join(d, 'raw.png')
    with Image.open(ta) as im:
        w, h = im.size; dpi = im.info['dpi'][0]; im.convert('RGBA').save(raw)
    json.dump({'scale': 1, 'dpi': dpi, 'scans': [{'scan': 'scan', 'corners': [[0, 0], [w, 0], [w, h], [0, h]]}]}, open(raw + '.scans.json', 'w'))
    r = subprocess.run([sys.executable, str(ROOT / 'Resources/Tools/scan_cd_feiten.py'), raw, 'cd', '--format', 'cd',
                        '--out', os.path.join(d, 'crop.png')], capture_output=True, text=True)
    res = json.load(open(os.path.join(d, 'crop.png') + '.feiten.json'))
    # test_stack_ring_kept: by default only the 15 mm spindle hole is transparent; the stacking ring stays
    assert abs(res.get('hole_diameter_mm', 0) - 15.2) < .6, res.get('hole_diameter_mm')
    assert (res.get('recentred_on_hole_mm') or 0) > .5, {k: res.get(k) for k in ('hole_offset_mm', 'recentred_on_hole_mm', 'why')}
    assert not any('directions more than' in w_ for w_ in res.get('why') or []), res.get('why')

# test_cross_back_whole: the cross-shaped back card (GF CDX back, Scan 4) is cut out whole, flaps included
s4 = ROOT.parents[1] / 'onderzoek/cd-feiten/gf-superjewel-nl/Scan 4.png'
if s4.exists():
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    d = tempfile.mkdtemp(); raw = os.path.join(d, 'raw.png')
    with Image.open(s4) as im:
        w, h = im.size; dpi = im.info['dpi'][0]; im.convert('RGBA').save(raw)
    json.dump({'scale': 1, 'dpi': dpi, 'scans': [{'scan': 'scan', 'corners': [[0, 0], [w, 0], [w, h], [0, h]]}]}, open(raw + '.scans.json', 'w'))
    subprocess.run([sys.executable, str(ROOT / 'Resources/Tools/scan_cd_feiten.py'), raw, 'back', '--format', 'cd-superjewel',
                    '--out', os.path.join(d, 'c.png')], capture_output=True, text=True)
    with Image.open(os.path.join(d, 'c.png')) as c:
        mm = sorted(v / dpi * 25.4 for v in c.size)
    assert mm[1] >= 151.5 and mm[0] >= 130.0, mm

# test_corner_notches: scanner lid in a corner of a CD card (notch of a flap, or a cross shape) becomes transparent; a
# white card on a white lid stays whole
import numpy as np
card = np.full((600, 600, 3), 20, np.uint8)                              # dark card, 10 px/mm
card[:40, :30] = (235, 235, 235); card[-40:, :30] = (235, 235, 235)       # lid in two corners (3 x 4 mm)
lid = np.array([235, 128, 128], np.float32)                               # Lab (OpenCV scale)
m = F.corner_notches(card, lid, 10.0)
assert m[:40, :30].all() and m[-40:, :30].all() and not m[100:500, 100:500].any(), m.sum()
white = np.full((600, 600, 3), 235, np.uint8)
assert not F.corner_notches(white, lid, 10.0).any()                      # whole card has the colour of the lid: remove nothing

# test_rim_trimmed: a dark or light sliver on one side of the cut (cut not quite concentric with the disc) is removed
# with a slightly smaller circle; without a sliver nothing changes
n = 1200; px = 10.0
img = np.zeros((n, n, 4), np.uint8); img[:, :, :3] = 225
yy, xx = np.mgrid[:n, :n]; r = np.hypot(yy - n / 2, xx - n / 2)
img[:, :, 3] = np.where(r <= n / 2 - 1, 255, 0)
ang = np.arctan2(yy - n / 2, xx - n / 2)
img[(r > n / 2 - 1 - 5) & (np.abs(ang) < 1.0) & (r <= n / 2 - 1), :3] = 120      # 0.5 mm dark on the right
shrink = F.rim_shrink(img, px)
assert .45 <= shrink <= .7, shrink
light = img.copy(); light[:, :, :3] = 340 - light[:, :, :3].astype(int)
assert .45 <= F.rim_shrink(light, px) <= .7
clean = img.copy(); clean[:, :, :3] = 225
assert F.rim_shrink(clean, px) == 0.0

# test_spindle_wall: the scanner lamp leaves a soft shadow at the bottom of the spindle hole; the centre comes from
# the sharp wall, not from that shadow (16 CDs were 0.7 mm too high)
import cv2
px = 24.0; n = 1000; yy, xx = np.mgrid[:n, :n]
r = np.hypot(yy - n / 2, xx - n / 2); r2 = np.hypot(yy - n / 2 + 17, xx - n / 2)      # shadow edge 0.7 mm higher
img = np.full((n, n), 215, np.float32); img[(r < 180) & (r2 >= 180)] = 120
img = cv2.GaussianBlur(img, (0, 0), 14); img[np.abs(r - 180) < 1.5] = 60
x, y, seen = F.spindle_wall(np.dstack([img.astype(np.uint8)] * 3), n / 2, n / 2 - 17, 180, px)
assert abs(x - n / 2) < 4 and abs(y - n / 2) < 4 and seen > .8, (x, y, seen)

print('CD shapes: super jewel cross shape, digisleeve, booklet/extra, CD names in the bridge, psd as a copy.')

# an unscanned piece in a corner notch (lid) is not missing card; elsewhere the 1 mm2 limit applies
import numpy as _np
_n = _np.zeros((200, 400), bool); _n[:40, :100] = True                 # recess at the top left, px_mm = 10
_g = _np.zeros((100, 200), bool); _g[:15, :45] = True                  # gap at half resolution, entirely inside the notch
assert F.gap_in_notch(_g, _n, 10.0)
_g2 = _g.copy(); _g2[:3, 50:200] = True                               # plus 6 x 300 px = 18 mm2 of card along the edge
assert not F.gap_in_notch(_g2, _n, 10.0)
print('Unscanned piece in a recess by facts.')

# a light frame along the edge of a normal card is print, not a notch: without a flap the corner is at most 3 mm
_img = _np.full((600, 600, 3), 40, _np.uint8); _img[:, :] = (40, 30, 120); _img[:100, :120] = 238   # light area in the corner, larger than a rounded corner
_lid = _np.array([238, 128, 128], _np.float32)
_big = F.corner_notches(_img, _lid, 10.0); _small = F.corner_notches(_img, _lid, 10.0, max_mm=3.0)
assert _small.sum() < _big.sum() and not _small[100:, :].any(), (_big.sum(), _small.sum())
print('A light frame stays without a flap.')

_n = 800; _px = 24.0; _yy, _xx = _np.mgrid[:_n, :_n]

# the hole as on the scan (4 Dec): the cut follows the measured wall, also 0.15 mm off centre; without a wall there is
# no circle
_rng = _np.random.default_rng(1); _w = _np.full((_n, _n), 225, _np.float32)
_rw = _np.hypot(_yy - 400, _xx - 400 - .15 * _px); _w[(_rw < 7.6 * _px) & (_yy > 480)] = 130
_w = cv2.GaussianBlur(_w, (0, 0), 12) + _rng.normal(0, 1.5, _w.shape)
assert F.wall_circle(_np.dstack([_w.clip(0, 255).astype(_np.uint8)] * 3), 400, 400, 180, _px) is None
_w[_np.abs(_rw - 7.6 * _px) < 1.5] = 70
_x, _y, _r = F.wall_circle(_np.dstack([_w.clip(0, 255).astype(_np.uint8)] * 3), 400, 400, 180, _px)
assert abs(_x - 400 - .15 * _px) < 1 and abs(_y - 400) < 1 and abs(_r - 7.6 * _px) < 1.5, (_x, _y, _r)
print('Spindle hole on the measured hole wall.')
