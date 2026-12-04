"""Cd-vormen en -namen in de eigen cd-bestanden (plan 2026-11-29, taak 4). Vinylbestanden blijven ongemoeid."""
import json, os, subprocess, sys, tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'Resources/Tools')); sys.path.insert(0, str(ROOT / 'Resources'))
import scan_cd as C, scan_cd_feiten as F, scan_cd_route as R

# test_digisleeve_key: Discogs "Digisleeve" is een eigen verpakking, geen digipak
assert C.cd_packaging(['cd'], ['Digisleeve']) == 'digisleeve'
assert C.cd_packaging(['cd'], ['Digipak']) == 'digipak'
assert C.cd_packaging(['cd'], ['Super Jewel Box']) == 'superjewel'
# test_packaging_issued_in: noemen de notities twee verpakkingen, dan telt die na "issued in" (Trails of Fails 23252102)
assert C.cd_packaging(['cd'], ['Mini-Album', 'Reissue', 'Corrected version following the misprinted Digipak release. Issued in a regular jewel case.']) == 'jewel'
# de brug gebruikt voor cd deze verpakking (niet die van scan_release)
import studio_bridge as B0
assert B0.release_format({'format': 'cd', 'packaging': 'auto', 'discogs': ''}, ['front']) == 'cd'
assert 'cd-digisleeve' in F.SHAPES and 'tray' not in F.SHAPES['cd-digisleeve']

# super jewel: kruisvormige achterkaart ±153 x 132 (GF CDX NL), boekje en extra in elke cd-verpakking
lo_w, lo_h = F.SHAPES['cd-superjewel']['back'][1], F.SHAPES['cd-superjewel']['back'][2]
assert lo_w[0] <= 153 <= lo_w[1] and lo_h[0] <= 132 <= lo_h[1], (lo_w, lo_h)
for fmt in ('cd', 'cd-superjewel', 'cd-slimjewel', 'cd-digipak', 'cd-digisleeve', 'cd-cardsleeve'):
    assert {'booklet', 'extra'} <= set(F.SHAPES[fmt]), fmt

# test_cd_part_names: genummerde cd-namen vallen terug op hun vorm
assert R.shape_part('booklet_03') == 'booklet' and R.shape_part('extra_01') == 'extra' and R.shape_part('inlay') == 'inlay'

# de brug kent de cd-namen (vinyl gebruikt ze niet)
import studio_bridge as B
assert {'booklet_01', 'booklet_12', 'extra_01', 'tray', 'outside', 'slipcasefront', 'obi'} <= B.PARTS

# psd (geen toegestane invoer van de app) wordt bij cd een PNG-kopie
work = tempfile.mkdtemp()
psd = ROOT.parents[1] / 'onderzoek/tof-cd-20261129/bron/2022_trails_of_fails_jewelcase_cd.psd'
if psd.exists():
    use = B.cd_readable([str(psd)])
    assert use[str(psd)].endswith('.png'), use

# test_superjewel_cross: echte kruisvormige achterkaart (Scan 3, inlay) wordt GOED uitgesneden op ±153 x 132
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

# test_cross_notch_not_missing: bij de kruisvorm hoort niets in de vier hoeken; een gat daar is geen ontbrekend stuk
import numpy as np
cov = np.ones((132 * 2, 153 * 2), bool); cov[:6, -10:] = False        # 15 mm2 open in de hoek rechtsboven
r = {}; F.NOTCH_MM = (15.0, 8.0); F.missing_part(r, cov, 2.0); F.NOTCH_MM = None
assert 'verdict' not in r, r
r = {}; F.missing_part(r, cov, 2.0)
assert r.get('verdict') == 'FOUT', r                                    # zonder kruisvorm: wél ontbrekend

# test_auto_format_is_cd: de app stuurt vaak format 'auto'; dan is het cd bij een cd-vak of een Discogs-cd
assert B.is_cd({'format': 'cd'}) and B.is_cd({'format': 'cd-superjewel'}) and not B.is_cd({'format': 'vinyl'})
assert B.is_cd({'format': 'auto', 'inputs': [{'part': 'front'}, {'part': 'cd'}]})
assert not B.is_cd({'format': 'auto', 'inputs': [{'part': 'sidea'}]})
B.release_is_cd = lambda url: url.endswith('/23252102')               # zonder netwerk: Discogs-formaat nagebootst
assert B.is_cd({'format': 'auto', 'discogs': 'https://www.discogs.com/release/23252102', 'inputs': [{'part': 'unknown'}]})
assert not B.is_cd({'format': 'auto', 'discogs': 'https://www.discogs.com/release/8664326', 'inputs': [{'part': 'unknown'}]})

# test_maxisingle_insert_size: de binnenkant van een maxi-single is ±128 x 121 (vierkant + strook): eigen maat
# 'cd-maxi'; de gewone insert blijft een vierkant van 120 (Wigger: anders 119,5 x 115,3 gevonden)
k, (wl, wh), (hl, hh) = F.SHAPES['cd-maxi']['insert'][:3]
assert wl <= 128 <= wh and hl <= 121 <= hh, F.SHAPES['cd-maxi']['insert']
assert F.SHAPES['cd']['insert'][3] is True and F.SHAPES['cd']['insert'][1] == (117, 123)
assert R.maxi_inside((127.8, 120.6)) and not R.maxi_inside((119.5, 119.0)) and not R.maxi_inside((150.0, 118.0))

# test_hole_centres_disc: ligt de duidelijk gemeten gatrand meer dan 0,5 mm naast het midden van de buitenrand, dan
# geldt het gat (de buitenrand was slecht gemeten): de schijf wordt rond het gat uitgesneden (Together Alone IT)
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
    # test_stack_ring_kept: standaard alleen het spilgat van 15 mm doorzichtig; de stapelring blijft (André 29 nov)
    assert abs(res.get('hole_diameter_mm', 0) - 15.2) < .6, res.get('hole_diameter_mm')
    r2 = subprocess.run([sys.executable, str(ROOT / 'Resources/Tools/scan_cd_feiten.py'), raw, 'cd', '--format', 'cd',
                         '--out', os.path.join(d, 'crop2.png')], capture_output=True, text=True,
                        env=dict(os.environ, SLEEVE_CD_STACK_RING='remove'))
    res2 = json.load(open(os.path.join(d, 'crop2.png') + '.feiten.json'))
    assert res2.get('hole_diameter_mm', 0) > 19, res2.get('hole_diameter_mm')      # keuze: hele doorzichtige midden weg
    assert (res.get('recentred_on_hole_mm') or 0) > .5, {k: res.get(k) for k in ('hole_offset_mm', 'recentred_on_hole_mm', 'why')}
    assert not any('directions more than' in w_ for w_ in res.get('why') or []), res.get('why')

# test_cross_back_whole: de kruisvormige achterkaart (GF CDX back, Scan 4) wordt helemaal uitgesneden, flappen erbij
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

# test_corner_notches: scannerdeksel in een hoek van een cd-kaart (uitsparing van het flapje, Together Alone IT front;
# kruisvorm GF) wordt doorzichtig; een witte kaart op een witte deksel blijft heel
import numpy as np
card = np.full((600, 600, 3), 20, np.uint8)                              # donkere kaart, 10 px/mm
card[:40, :30] = (235, 235, 235); card[-40:, :30] = (235, 235, 235)       # deksel in twee hoeken (3 x 4 mm)
lid = np.array([235, 128, 128], np.float32)                               # Lab (OpenCV-schaal)
m = F.corner_notches(card, lid, 10.0)
assert m[:40, :30].all() and m[-40:, :30].all() and not m[100:500, 100:500].any(), m.sum()
white = np.full((600, 600, 3), 235, np.uint8)
assert not F.corner_notches(white, lid, 10.0).any()                      # hele kaart dekselkleur: niets weghalen

# test_rim_trimmed: een donker of licht randje aan één kant van de snede (snede net niet concentrisch met de schijfrand) wordt
# weggesneden met een iets kleinere cirkel; zonder randje verandert er niets (Places To Go, Hold Me, Together Alone IT)
n = 1200; px = 10.0
img = np.zeros((n, n, 4), np.uint8); img[:, :, :3] = 225
yy, xx = np.mgrid[:n, :n]; r = np.hypot(yy - n / 2, xx - n / 2)
img[:, :, 3] = np.where(r <= n / 2 - 1, 255, 0)
ang = np.arctan2(yy - n / 2, xx - n / 2)
img[(r > n / 2 - 1 - 5) & (np.abs(ang) < 1.0) & (r <= n / 2 - 1), :3] = 120      # 0,5 mm donker aan de rechterkant
shrink = F.rim_shrink(img, px)
assert .45 <= shrink <= .7, shrink
light = img.copy(); light[:, :, :3] = 340 - light[:, :, :3].astype(int)
assert .45 <= F.rim_shrink(light, px) <= .7
clean = img.copy(); clean[:, :, :3] = 225
assert F.rim_shrink(clean, px) == 0.0

# test_spindle_wall: de lamp van de scanner legt onderin het spilgat een zachte schaduw; het midden komt van de scherpe
# gatwand, niet van die schaduw (3 dec: 16 cd's, anders 0,7 mm te hoog)
import cv2
px = 24.0; n = 1000; yy, xx = np.mgrid[:n, :n]
r = np.hypot(yy - n / 2, xx - n / 2); r2 = np.hypot(yy - n / 2 + 17, xx - n / 2)      # schaduwrand 0,7 mm hoger
img = np.full((n, n), 215, np.float32); img[(r < 180) & (r2 >= 180)] = 120
img = cv2.GaussianBlur(img, (0, 0), 14); img[np.abs(r - 180) < 1.5] = 60
x, y, seen = F.spindle_wall(np.dstack([img.astype(np.uint8)] * 3), n / 2, n / 2 - 17, 180, px)
assert abs(x - n / 2) < 4 and abs(y - n / 2) < 4 and seen > .8, (x, y, seen)

print('Cd-vormen: kruisvorm super jewel, digisleeve, booklet/extra, cd-namen in de brug, psd als kopie.')

# ongescand stuk in een hoekuitsparing (deksel) is geen ontbrekend karton; daarbuiten telt de 1 mm2-drempel (TA IT, 2 dec)
import numpy as _np
_n = _np.zeros((200, 400), bool); _n[:40, :100] = True                 # uitsparing linksboven, px_mm = 10
_g = _np.zeros((100, 200), bool); _g[:15, :45] = True                  # gat op halve resolutie, geheel in de uitsparing
assert F.gap_in_notch(_g, _n, 10.0)
_g2 = _g.copy(); _g2[:3, 50:200] = True                               # plus 6 x 300 px = 18 mm2 karton langs de rand
assert not F.gap_in_notch(_g2, _n, 10.0)
print('Ongescand stuk in een uitsparing op feiten.')

# een licht kader langs de rand van een gewoon kaartje is drukwerk, geen uitsparing: zonder flapje hooguit 3 mm hoek (Feet UK, 2 dec)
_img = _np.full((600, 600, 3), 40, _np.uint8); _img[:, :] = (40, 30, 120); _img[:100, :120] = 238   # licht vlak in de hoek, groter dan een afgeronde hoek
_lid = _np.array([238, 128, 128], _np.float32)
_big = F.corner_notches(_img, _lid, 10.0); _small = F.corner_notches(_img, _lid, 10.0, max_mm=3.0)
assert _small.sum() < _big.sum() and not _small[100:, :].any(), (_big.sum(), _small.sum())
print('Licht kader blijft staan zonder flapje.')

# het spilgat wordt buiten de geronde wand uitgesneden, en verder als daar bramen buiten steken (André 2 dec: stapelrand te donker)
_n = 800; _px = 24.0; _yy, _xx = _np.mgrid[:_n, :_n]; _rr = _np.hypot(_yy - 400, _xx - 400)
_c = _np.full((_n, _n, 3), 225, _np.uint8)
assert abs(F.hole_cut_radius(_c, 400, 400, 180, _px) - 180 - .5 * _px) < 1
_c[_np.abs(_rr - 180 - .7 * _px) < 1.5] = 60                             # braam op 0,7 mm buiten de norm
assert .7 * _px < F.hole_cut_radius(_c, 400, 400, 180, _px) - 180 <= .9 * _px + .01
print('Spilgat buiten de wand en de bramen uitgesneden.')

# het gat zoals op de scan (4 dec): de snede ligt op de gemeten gatwand, ook 0,15 mm naast het midden; zonder wand geen cirkel
_rng = _np.random.default_rng(1); _w = _np.full((_n, _n), 225, _np.float32)
_rw = _np.hypot(_yy - 400, _xx - 400 - .15 * _px); _w[(_rw < 7.6 * _px) & (_yy > 480)] = 130
_w = cv2.GaussianBlur(_w, (0, 0), 12) + _rng.normal(0, 1.5, _w.shape)
assert F.wall_circle(_np.dstack([_w.clip(0, 255).astype(_np.uint8)] * 3), 400, 400, 180, _px) is None
_w[_np.abs(_rw - 7.6 * _px) < 1.5] = 70
_x, _y, _r = F.wall_circle(_np.dstack([_w.clip(0, 255).astype(_np.uint8)] * 3), 400, 400, 180, _px)
assert abs(_x - 400 - .15 * _px) < 1 and abs(_y - 400) < 1 and abs(_r - 7.6 * _px) < 1.5, (_x, _y, _r)
print('Spilgat op de gemeten gatwand.')
