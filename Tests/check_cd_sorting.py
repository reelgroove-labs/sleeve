"""Sorting CD scans on facts (scan_cd.classify), with synthetic scans."""
import sys
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Resources/Tools'))
import scan_cd as C
import scan_release
from scan_digipak import (
    _cast_shadow_contact, _interior_flap, _narrow_backing_contact, _perimeter_contact,
    _straight_pale_contact, panel_corners,
)
from scan_cd_sheet import refine_sticker_edge
from scan_round_print import round_print_opening, round_print_outline

REL = {'packaging': 'unknown', 'barcodes': []}

# The app and scan arrangement agree that a J-card is the folded insert
# of a CD case. A different package explicitly listed as issued still wins.
for description, expected in (
    ('J-card sleeve.', 'maxi'),
    ('Supplied in a J‑card sleeve.', 'maxi'),
    ('Card sleeve.', 'cardsleeve'),
    ('Different from the J-card. Issued in a cardboard sleeve.', 'cardsleeve'),
):
    assert scan_release.packaging_of({'cd'}, [description]) == expected
    assert C.cd_packaging({'cd'}, [description]) == expected
assert scan_release.slots_for('cd', 1, 'maxi', []) == ['front', 'insert', 'cd']


def S(path, w, h, disc=None, codes=(), cover=0, tracks=0, sticker=False):
    return C.Scan(path, w, h, disc, set(codes), cover, tracks, sticker)


def parts(scans, rel=REL):
    return {f: p for p, fs, _ in C.classify(scans, rel) for f in fs}


# Archive scans can leave only a few millimetres of coloured backing.
# There must still be a physical outline on all four sides.
compact_pak = np.full((828, 960, 3), (170, 123, 184), dtype=np.uint8)
compact_pak[42:786, 30:930] = 217
assert panel_corners(compact_pak, 6) is not None
assert panel_corners(compact_pak[:, 32:], 6) is None

# The soft shadow from a lifted fold ends where the printed grain starts.
# Without that observed grain, there is no evidence for moving the cut.
shadow = np.full((90, 480, 3), 128, np.float32)
shadow[:38, :, 0] = 155
shadow[38:64, :, 0] = 29
shadow[64:, :, 0] = 145 + 12*(-1)**(np.arange(480)//2)
assert 15 <= _cast_shadow_contact(shadow, 48, 12) <= 19
shadow[64:, :, 0] = 145
assert _cast_shadow_contact(shadow, 48, 12) == 0

# A narrow warm strip extends into the crop from the same matte backing.
# When the neutral print starts at the old cut there is nothing to trim.
warm_rim = np.full((97, 960, 3), (16, 128, 128), np.float32)
warm_rim[:48] = (215, 124, 162)
warm_rim[48:56] = (74, 129, 151)
inset = _perimeter_contact(warm_rim, 48, 24)
assert inset is not None and 8 <= inset.min() <= inset.max() < 11
warm_rim[48:56] = (16, 128, 128)
assert _perimeter_contact(warm_rim, 48, 24) is None

# A narrow scanner-coloured fringe can meet paper or dark artwork on the
# same edge. An interrupted measurement still gives one straight contact.
backing = np.full((97, 960, 3), (120, 132, 115), np.float32)
backing[53:, :480] = (230, 129, 131)
backing[53:, 480:] = (42, 127, 131)
backing[53:61, 425:480] = (48, 130, 116)
line = _narrow_backing_contact(backing, 48, 24)
assert np.allclose(line, 5, atol=.25)
backing[48:] = (58, 130, 115)
assert _narrow_backing_contact(backing, 48, 24) is None

# A narrow dip in blank paper can be cleared with one straight edge. The
# same clearance cannot be chosen across a stroke of print near that edge.
corner = np.full((97, 1200, 3), (140, 134, 116), np.float32)
corner[48:, :1152] = (230, 129, 131)
corner[54:, 1152:] = (230, 129, 131)
refined = _straight_pale_contact(corner, 48, 24)
assert np.allclose(refined, 6.5, atol=.2)
corner[49:53, 500:518] = (26, 129, 131)
assert _straight_pale_contact(corner, 48, 24) is None

# The join is measurable across the inside pane. A short patch of pale
# printing on one corner is not a flap.
inside = np.full((840, 790, 3), 34, np.uint8)
inside[:47] = 231
side, depth = _interior_flap(inside, 6)
assert side == 0 and abs(depth-47) <= 2
inside[:47, inside.shape[1]//3:] = 34
assert _interior_flap(inside, 6) is None


# test_promo_insert: front matches the cover photo, disc, square with codes (back of the front card) -> insert
assert parts([S('f', 121, 121, cover=900), S('c', 121, 121, disc=120, codes={'NLXA91500003'}),
              S('b', 122, 121, codes={'NLXA91500003'})]) == {'f': 'front', 'c': 'cd', 'b': 'insert'}

# test_front_without_photo_by_codes: no cover photo; the side WITH a code is not the front
assert parts([S('a', 130, 126), S('b', 133, 130, codes={'NLXA91400001'}), S('c', 122, 124, disc=120)]) == \
    {'a': 'front', 'b': 'insert', 'c': 'cd'}

# test_maxisingle_inside_is_insert: a maxi-single is one card: outside the front with a flap (about 166 mm on the
# scan), inside the credits with a narrow strip (about 132 mm). No separate back card.
assert parts([S('f', 166, 128, cover=646), S('b', 132, 126), S('c', 120, 120, disc=120)]) == \
    {'f': 'front', 'b': 'insert', 'c': 'cd'}

# Two measured widths, a front photo and a unique narrow tracklist identify
# the outer artwork and both reverse panels of a four-panel maxi.
folded_maxi = [
    C.Scan('narrow reverse', 136, 120, compact_maxi='insert'),
    C.Scan('wide reverse', 157, 120, compact_maxi='front'),
    C.Scan('tracklist', 136.5, 120, tracks=2, compact_maxi='insert'),
    C.Scan('cover', 157.2, 120, cover=500, compact_maxi='front'),
    C.Scan('disc', 120, 120, disc=120),
]
assert parts(folded_maxi, {'packaging': 'maxi'}) == {
    'cover': 'front', 'tracklist': 'insert', 'wide reverse': 'inside_01',
    'narrow reverse': 'inside_02', 'disc': 'cd',
}

# The scanned shape identifies the flap even when the metadata only says
# jewel case. A separate smaller paper object gets its own processing slot.
disc = S('disc', 138, 138, disc=120)
flap = C.Scan('flap', 156, 134, cover=210, cover_mm=(132, 112), on_glass=True,
              compact_maxi='front', maxi_mm=(156, 120))
credit_leaf = C.Scan('credits', 136, 121, compact_maxi='insert', maxi_mm=(136, 120), print_credits=4)
small_print = C.Scan('small print', 126, 77, on_glass=True)
assert parts([small_print, flap, credit_leaf, disc], {'packaging': 'jewel'}) == {
    'small print': 'extra', 'flap': 'front', 'credits': 'insert', 'disc': 'cd',
}

# A round print has different centre colour from its outside backing.
# Colour alone says nothing about a hole with a different backing inside.
matte = np.full((700, 700, 3), (199, 160, 177), dtype=np.uint8)
paper = matte.copy()
cv2.circle(paper, (350, 350), 300, (243, 243, 243), -1)
assert round_print_outline(paper, 5) is not None
with_opening = paper.copy()
cv2.circle(with_opening, (350, 350), 38, tuple(map(int, matte[0, 0])), -1)
assert round_print_outline(with_opening, 5) is None
assert round_print_outline(matte, 5) is None

# Only the measured cast shadow opens a paper-coloured centre. A printed
# circle with the same diameter and an intact centre stays solid.
ppm = 8
yy, xx = np.ogrid[:1120, :1120]
distance = np.hypot(xx - 560, yy - 560) / ppm
angle = np.arctan2(yy - 560, xx - 560)
solid = np.where((distance < 60)[..., None], 247, np.array([199, 160, 177])).astype(np.uint8)
outline = round_print_outline(solid, ppm)
assert outline is not None and round_print_opening(solid, outline, ppm) is None
width = np.where(distance < 7.53, .28, .065)
dark_ring = 110 * np.exp(-.5 * ((distance - 7.53) / width)**2)
ink = solid - np.rint(dark_ring[..., None]).astype(np.uint8)
assert round_print_opening(ink, outline, ppm) is None
directional = np.maximum(0, np.sin(angle + 1.9))
printed_arc = 110 * directional * np.exp(-.5 * ((distance - 7.53) / .16)**2)
arc_scan = solid - np.rint(printed_arc[..., None]).astype(np.uint8)
assert round_print_opening(arc_scan, outline, ppm) is None
opening_scan = solid - np.rint((dark_ring * directional)[..., None]).astype(np.uint8)
opening = round_print_opening(opening_scan, outline, ppm)
assert opening is not None and 7.5 <= opening[2] / ppm <= 7.9
opaque, _, _ = refine_sticker_edge(opening_scan, *outline, ppm)
clear, _, _ = refine_sticker_edge(opening_scan, *outline, ppm, opening=opening)
cy, cx = np.array(clear.shape[:2]) // 2
assert clear[cy, cx, 3] == 0 and opaque[cy, cx, 3] == 255
assert np.array_equal(clear[..., :3], opaque[..., :3])
assert np.array_equal(clear[:, :cx - 9 * ppm], opaque[:, :cx - 9 * ppm])

round_print = C.Scan('round print', 140, 140, round_print=True, tracks=3)
assert parts([disc, round_print, credit_leaf, flap], {'packaging': 'maxi', 'disc_count': 1}) == {
    'round print': 'extra', 'flap': 'front', 'credits': 'insert', 'disc': 'cd',
}
assert parts([disc, round_print, credit_leaf, flap], {'packaging': 'maxi', 'disc_count': 2})['round print'] != 'extra'

ambiguous_circle = C.Scan('disc-sized print', 137, 137, disc=120, round_print=True)
assert parts([disc, ambiguous_circle], {'packaging': 'cardsleeve'}) == {
    'disc': 'cd', 'disc-sized print': 'extra',
}
assert parts([ambiguous_circle], {'packaging': 'cardsleeve'}) == {'disc-sized print': 'cd'}
assert parts([disc, ambiguous_circle], {'packaging': 'cardsleeve', 'disc_count': 2}) == {
    'disc': 'cd1', 'disc-sized print': 'cd2',
}

reverse_leaves = [C.Scan('reverse insert', 136, 135, compact_maxi='insert', maxi_mm=(137, 120)),
                  C.Scan('reverse flap', 156, 120, compact_maxi='front', maxi_mm=(156.5, 120))]
assert parts([*reverse_leaves, credit_leaf, disc, flap]) == {
    'reverse insert': 'inside_02', 'reverse flap': 'inside_01', 'credits': 'insert', 'disc': 'cd', 'flap': 'front',
}
credit_leaf.print_credits = 0
assert not any(role.startswith('inside_') for role in parts([*reverse_leaves, credit_leaf, disc, flap]).values())

# A track sheet with a complete square outline and the flap's height can
# be the insert even when the scanner backing hides its size in the preview.
square_track_sheet = C.Scan('track sheet', 143, 142, tracks=2, maxi_mm=(122, 120))
assert parts([disc, square_track_sheet, flap])['track sheet'] == 'insert'
assert parts([disc, square_track_sheet, flap], {'packaging': 'cardsleeve'})['track sheet'] != 'insert'
assert parts([disc, square_track_sheet, flap, C.Scan('second sheet', 122, 120, tracks=2,
                                                 maxi_mm=(122, 120))])['track sheet'] != 'insert'

# When the edge measurement returns the whole glass, only a confirmed insert outline is accepted.
front = S('front', 156, 121, cover=390)
unknown_size = S('panel', 216, 297)
with patch.object(C, 'has_maxi_insert_outline', return_value=True) as outline:
    assert parts([front, unknown_size, S('disc', 216, 297, disc=120)])['panel'] == 'insert'
    outline.assert_called_once_with('panel')
with patch.object(C, 'has_maxi_insert_outline', return_value=False):
    assert parts([front, unknown_size])['panel'] == 'unknown'
with patch.object(C, 'has_maxi_insert_outline', return_value=True):
    assert parts([front, unknown_size, S('other', 216, 297)])['panel'] == 'unknown'
with patch.object(C, 'has_maxi_insert_outline', side_effect=AssertionError('no maxi front')):
    assert parts([S('square-front', 121, 121, cover=400), unknown_size])['panel'] == 'unknown'

# Selecting a maxi case supplies one more fact, even without a Discogs photo.
maxi_paper = [S('inside', 130, 120), S('cd', 120, 120, disc=120), S('outside', 166, 120)]
assert parts(maxi_paper, {'packaging': 'maxi'}) == {'inside': 'insert', 'cd': 'cd', 'outside': 'front'}

# A shorter folded insert needs an independently matched front and barcode.
front = S('measured front', 155, 124, cover=210)
insert = S('measured insert', 128, 121)
release = {'packaging': 'maxi', 'barcodes': ['5099747518420']}
panel = np.zeros((1416, 1810, 4), dtype=np.uint8)
inner = np.zeros((1393, 1470, 4), dtype=np.uint8)
with patch('scan_dpi.read', return_value=300), patch.object(cv2, 'imread', side_effect=[panel, inner]), \
        patch('scan_loose_maxi.scanned_panel', side_effect=[('front', panel, {}), ('insert', inner, {})]), \
        patch.object(C, 'cd_barcodes', return_value={'5099747518420'}) as barcode:
    assert C.separate_maxi_pair([front, insert], release) == (front, insert)
    barcode.assert_called_once_with(front.path)
with patch('scan_dpi.read', return_value=300), patch.object(cv2, 'imread', side_effect=[panel, inner]), \
        patch('scan_loose_maxi.scanned_panel', side_effect=[('front', panel, {}), ('insert', inner, {})]), \
        patch.object(C, 'cd_barcodes', return_value={'5099747518413'}):
    assert C.separate_maxi_pair([front, insert], release) is None
assert parts(maxi_paper, {'packaging': 'unknown'}) == {'inside': 'unknown', 'cd': 'cd', 'outside': 'unknown'}
assert parts(maxi_paper + [S('other', 155, 120)], {'packaging': 'maxi'})['outside'] == 'unknown'

# A cardboard sleeve has a back, also when the paper sides are the same size.
card_paper = [S('front', 126, 125, cover=200), S('other', 126, 125), S('disc', 120, 120, disc=120)]
assert parts(card_paper, {'packaging': 'cardsleeve'}) == {'front': 'front', 'other': 'back', 'disc': 'cd'}
assert parts(card_paper, {'packaging': 'slimjewel'})['other'] == 'insert'
# On a scan of an opened maxi sleeve, overall glass dimensions are not card dimensions.
opened = [S('cover', 215, 297), S('insert', 215, 297), S('disc', 120, 120, disc=120)]
with patch.object(C, 'has_maxi_insert_outline', side_effect=lambda path: path == 'insert'), \
     patch.object(C, 'maxi_cover_on_glass', return_value=True) as cover_match:
    assert parts(opened, {'packaging': 'maxi', 'cover': object()}) == {'cover': 'front', 'insert': 'insert', 'disc': 'cd'}
    assert cover_match.call_args.args[0] == 'cover'

# Two measured leaves supply the missing assignment on white as well as coloured glass.
a = C.Scan('fold-front', 245, 120, on_glass=True, opened='front')
b = C.Scan('fold-insert', 224, 120, on_glass=True, opened='insert')
c = C.Scan('promo-card', 127, 78, on_glass=True)
assert parts([a, b, c]) == {'fold-front': 'front', 'fold-insert': 'insert', 'promo-card': 'extra'}
assert parts([a, c]) == {'fold-front': 'unknown', 'promo-card': 'unknown'}
s = C.Scan('round-sticker-on-case', 288, 206, on_glass=True, opened='sticker')
assert parts([a, b, s])['round-sticker-on-case'] == 'sticker'
duplicate = C.Scan('second-front', 250, 121, on_glass=True, opened='front')
assert parts([a, b, duplicate])['fold-front'] == 'unknown'

# Two partial scans of the inner print make one slot only when a join is confirmed.
reverse = [C.Scan('reverse-left', 262, 121, on_glass=True), C.Scan('reverse-right', 237, 121, on_glass=True)]
with patch('scan_cd_sheet.reverse_spread', return_value=True) as join:
    result = C.classify([a, b, *reverse], REL)
    assert [files for part, files, _ in result if part == 'inside'] == [['reverse-left', 'reverse-right']]
    join.assert_called_once_with(['reverse-left', 'reverse-right'])
with patch('scan_cd_sheet.reverse_spread', return_value=False):
    assert all(part != 'inside' for part, _, _ in C.classify([a, b, *reverse], REL))

# With a confirmed outer cover, the other equally wide foldout is the inside.
digipak = {'packaging': 'digipak'}
o = C.Scan('outer', 286, 125, on_glass=True, opened='outside')
i = C.Scan('inner', 287, 125, on_glass=True)
assert parts([o, i], digipak) == {'outer': 'outside', 'inner': 'inside'}
assert parts([o, i]) == {'outer': 'unknown', 'inner': 'unknown'}

# test_superjewel_cross: two cross-shaped back cards, one with the barcode -> back, the other inlay
rel = {'packaging': 'superjewel', 'barcodes': ['724358117028']}
assert parts([S('i', 156, 134), S('b', 164, 138, codes={'724358117028'})], rel) == {'i': 'inlay', 'b': 'back'}

# jewel case: back card with barcode + its other side -> back, inlay; square with front -> insert
rel = {'packaging': 'jewel', 'barcodes': ['094635324020']}
assert parts([S('f', 125, 124, cover=500), S('i', 125, 123), S('b', 157, 121, codes={'094635324020'}),
              S('l', 154, 122), S('c', 124, 124, disc=120)], rel) == \
    {'f': 'front', 'i': 'insert', 'b': 'back', 'l': 'inlay', 'c': 'cd'}

# The booklet glass margin can exceed the normal same-card tolerance. Only a
# measured square, on a set with a barcoded tray, resolves that ambiguity.
rear = C.Scan('tray-back', 150, 118, codes={'094635324020'})
front = S('front', 119.5, 119.5, cover=200)
page = C.Scan('page', 129, 123, booklet_mm=(120, 120))
assert parts([front, page, rear], rel)['page'] == 'insert'
assert parts([front, page], rel)['page'] != 'insert'
assert parts([front, page, C.Scan('another', 129, 123, booklet_mm=(120, 120)), rear], rel)['page'] == 'booklet_01'

# Matching features in repeated artwork are insufficient to identify the front.
outside = C.Scan('front', 127, 125, cover=100, cover_mm=(96, 96), whole_cover_match=True)
inside = C.Scan('reverse', 132, 129, cover=150, cover_mm=(96, 96))
assert parts([inside, rear, outside], rel) == {'reverse':'insert', 'tray-back':'back', 'front':'front'}
assert parts([inside, outside], rel)['front'] == 'unknown'
inside.whole_cover_match = True
assert parts([inside, rear, outside], rel)['front'] == 'unknown'

import cv2 as cv
import numpy as np
photo = np.full((140,140,3), 235, np.uint8)
cv.putText(photo, 'PRINT', (8,40), cv.FONT_HERSHEY_SIMPLEX, .9, (20,20,20), 2)
frame = np.float32([[1,0,0],[0,1,0]])
assert C.whole_cover_matches(photo, photo, frame)
different = photo.copy()
different[60:125,10:133] = 50
assert not C.whole_cover_matches(different, photo, frame)
assert not C.whole_cover_matches(photo, photo, frame + [[0,0,50],[0,0,0]])

# A code printed on a little sticker can occupy the same scan frame as a genuine rear card.
# Show the card-sized spread of ink before overruling an apparent sticker.
tray = np.full((1220,1580,3), 245, np.uint8)
cv.rectangle(tray,(42,22),(1548,1190),(25,25,25),3)
assert C.tray_print_spans_frame(tray, 10)
small = np.full_like(tray, 245)
cv.rectangle(small,(510,388),(1030,752),(25,25,25),3)
assert not C.tray_print_spans_frame(small, 10)

page = np.full((1290,1240,3), 245, np.uint8)
cv.rectangle(page,(20,40),(1218,1240),(30,30,30),-1)
assert C.square_booklet_size(page,10) == (120.0,119.8)
assert C.square_booklet_size(small,10) is None

# The cover underneath a measured sticker can match more strongly than the front.
overlaid = C.Scan('sticker-over-front', 124, 122, cover=140,
                 cover_mm=(124, 122), opened='sticker')
clean = C.Scan('clean-front', 124, 122, cover=100, cover_mm=(124, 122))
assert parts([overlaid, clean]) == {'sticker-over-front': 'sticker', 'clean-front': 'front'}
assert parts([clean, overlaid]) == {'clean-front': 'front', 'sticker-over-front': 'sticker'}

# test_square_card_never_sticker: a square card with rounded corners stays a card
assert parts([S('f', 126, 124, cover=100), S('k', 126, 125, sticker=True)])['k'] != 'sticker'
assert parts([S('s', 80, 50, sticker=True)])['s'] == 'sticker'

# test_booklet_numbering: separate pages/spreads -> booklet_01 ... in scan order
p = parts([S('front', 128, 130, cover=300)] + [S(f'p{i}', 243, 120) for i in range(1, 5)])
assert [p[f'p{i}'] for i in range(1, 5)] == ['booklet_01', 'booklet_02', 'booklet_03', 'booklet_04'], p

# test_no_fact_unknown: no fact at all -> no name, with the reason
g = C.classify([S('x', 200, 90)], REL)
assert g == [['unknown', ['x'], 'no fact for this part yet: choose it']], g

# more discs: cd1, cd2 in scan order
assert parts([S('a', 120, 120, disc=120), S('b', 120, 120, disc=120)]) == {'a': 'cd1', 'b': 'cd2'}

# read_codes: ISRC and UPC from text, normalised
assert C.codes_in('ISRC: NL-XA9-15-00003\nUPC: 00602547489760') == {'NLXA91500003', '602547489760'}

print('CD sorting: front/insert, back/inlay, cross shape, flap, booklet, sticker and unknown by facts.')

# Compare native precision, not an 8-bit thumbnail. A second disc may share
# the same design and still be a distinct scan.
import tempfile
import cv2
import numpy as np
from PIL import Image, TiffImagePlugin
from scan_cd_sheet import circle_matches_artwork

with tempfile.TemporaryDirectory() as work:
    paths = [Path(work) / f'scan-{n:02d}.tif' for n in (1, 2, 3)]
    disc = np.full((80, 80), 31000, dtype=np.uint16)
    tags = TiffImagePlugin.ImageFileDirectory_v2()
    tags[270] = 'A different TIFF description'
    Image.fromarray(disc).save(paths[0], dpi=(600, 600))
    Image.fromarray(disc).save(paths[1], dpi=(600, 600), tiffinfo=tags)
    disc[38:42, 38:42] += 1
    Image.fromarray(disc).save(paths[2], dpi=(600, 600))
    scans = [S(str(p), 120, 120, disc=120) for p in reversed(paths)]
    C.identify_duplicate_discs(scans)
    assert parts(scans) == {str(paths[2]): 'cd1', str(paths[1]): 'reference', str(paths[0]): 'cd2'}

# A digital crop is a reference. A second scan remains independent evidence,
# including when only one native alpha sample distinguishes the files.
with tempfile.TemporaryDirectory() as work:
    spread_path = Path(work) / 'spread.png'
    panel_path = Path(work) / 'panel.png'
    pixels = np.random.default_rng(16).integers(0, 256, (120, 290, 4), dtype=np.uint8)
    Image.fromarray(pixels).save(spread_path)
    panel = pixels[:, -130:].copy()
    Image.fromarray(panel).save(panel_path)

    outside = C.Scan(str(spread_path), 287, 115, cover=367, cover_mm=(110, 115),
                     on_glass=True, opened='front')
    inside = C.Scan(str(panel_path), 130, 115, on_glass=True, opened='insert')
    assert parts([outside, inside]) == {outside.path: 'front', inside.path: 'reference'}
    panel[12, 35, 3] ^= 1
    Image.fromarray(panel).save(panel_path)
    assert parts([outside, inside]) == {outside.path: 'front', inside.path: 'insert'}

# A strong outer rim can only corroborate a borderline disc with a real spindle wall.
from scan_slots import corroborated_cd

disc = np.full((1250, 1250, 3), 230, np.uint8)
cv2.circle(disc, (625, 625), 600, (115, 115, 115), -1)

def corroborates_disc(image):
    gray = cv2.medianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), 5)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    return corroborated_cd(image, (625, 625), 600, 10., gx, gy)

assert not corroborates_disc(disc)
cv2.circle(disc, (625, 625), 103, (222, 222, 222), -1)
cv2.circle(disc, (625, 625), 76, (12, 12, 12), -1)
cv2.circle(disc, (625, 625), 72, (238, 238, 238), -1)
assert corroborates_disc(disc)

# Real photograph detail survives exposure and small fit differences.
photo = np.random.default_rng(42).integers(35, 205, (35, 35, 3), dtype=np.uint8)
photo = cv2.resize(photo, (280, 280), interpolation=cv2.INTER_CUBIC)
same_artwork = (photo.astype(np.float32) * 1.15 + 15).astype(np.uint8)
assert circle_matches_artwork(same_artwork, photo, 140, 140, 75, 4)
overlay = same_artwork.copy()
cv2.circle(overlay, (140, 140), 75, (245, 245, 245), -1)
cv2.putText(overlay, 'CD', (106, 149), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (5, 5, 5), 3)
assert not circle_matches_artwork(overlay, photo, 140, 140, 75, 4)

# Dark scanner backing: measure the whole two-sided card, not artwork islands.
from scan_cd_sheet import dark_maxi_outline, dark_maxi_profile, matching_dark_maxi_profiles

canvas = np.full((655, 830, 3), 14, np.uint8)
cv2.fillPoly(canvas, [np.array([[22, 36], [198, 36], [208, 26], [802, 26],
                              [802, 625], [208, 625], [198, 615], [22, 615]])],
             (25, 30, 138))
cv2.rectangle(canvas, (215, 72), (451, 227), (50, 60, 170), -1)
shape = dark_maxi_outline(canvas, 5)
assert shape and all(abs(a-b) < .6 for a, b in zip(shape[0], (156, 119.8)))
reverse_canvas = cv2.flip(canvas, 1)
front_profile = dark_maxi_profile(shape, 5)
reverse_profile = dark_maxi_profile(dark_maxi_outline(reverse_canvas, 5), 5)
assert matching_dark_maxi_profiles(front_profile, reverse_profile)
# The scan mat can have pale ridges touching the paper edge.
with_glare = canvas.copy()
cv2.rectangle(with_glare, (320, 8), (323, 28), (85, 85, 85), -1)
glare_shape = dark_maxi_outline(with_glare, 5)
assert glare_shape is not None
assert np.max(np.abs(dark_maxi_profile(glare_shape, 5) - front_profile)) < .5
with_barcode = canvas.copy()
cv2.rectangle(with_barcode, (22, 105), (94, 290), (243, 243, 243), -1)
for y in range(110, 285, 8):
    cv2.line(with_barcode, (24, y), (87, y), (15, 15, 15), 1)
barcode_shape = dark_maxi_outline(with_barcode, 5)
assert barcode_shape is not None
assert cv2.pointPolygonTest(barcode_shape[1], (28, 196), False) >= 0



dark_front = C.Scan('dark-front', 156, 120, cover=330, cover_mm=(137, 120),
                    on_glass=True, dark_maxi=front_profile)
dark_inside = C.Scan('dark-inside', 156, 120, cover=60, cover_mm=(119, 105),
                     on_glass=True, dark_maxi=reverse_profile)
disc = S('disc', 127, 127, disc=120)
assert parts([dark_inside, disc, dark_front]) == {'dark-front': 'front', 'dark-inside': 'insert', 'disc': 'cd'}
other_front = C.Scan('other-front', 156, 120, cover=290, cover_mm=(137, 120),
                     on_glass=True, dark_maxi=front_profile)
assert parts([other_front, disc, dark_front]) == {'dark-front': 'unknown', 'other-front': 'unknown', 'disc': 'cd'}
canvas[:, :25] = (25, 30, 138)
assert dark_maxi_outline(canvas, 5) is None

# A complete registered outside is one physical sheet. A second paper side
# requires its own evidence even when the release specifies a single CD.
spread = C.Scan('folded', 278, 120, cover=160, cover_mm=(136, 120), on_glass=True,
                opened='front', full_outside=True)
disc = S('disc', 129, 128, disc=120)
repeat = C.Scan('other scan', 129, 128, duplicate_of=disc.path, repeat_print=True)
assert parts([spread, disc, repeat]) == {'folded': 'outside', 'disc': 'cd', 'other scan': 'reference'}

from scan_cd_sheet import dark_foldout_outline, foldout_outline, front_on_foldout
ppm = 5
sheet = np.full((680, 1450, 3), 9, np.uint8)
edge = np.int32([(25, 50), (150, 50), (162, 38), (1325, 38), (1338, 50), (1423, 50),
                 (1423, 624), (1338, 624), (1325, 638), (162, 638), (150, 624), (25, 624)])
cv2.fillPoly(sheet, [edge], (188, 195, 188))
# A scanner ruler touches the paper in a short section and extends beyond it.
cv2.rectangle(sheet, (235, 638), (325, 670), (157, 157, 158), -1)
folded = dark_foldout_outline(sheet, ppm)
assert folded is not None
assert cv2.pointPolygonTest(folded[1], (281., 652.), False) < 0
assert cv2.pointPolygonTest(folded[1], (281., 635.), False) >= 0
assert cv2.pointPolygonTest(folded[1], (85., 45.), False) < 0
photo_corners = np.float32([[105, 38], [785, 38], [785, 638], [105, 638]])
assert front_on_foldout(photo_corners, folded, ppm)
assert not front_on_foldout(photo_corners+[300, 0], folded, ppm)
assert dark_foldout_outline(sheet[:, :820], ppm) is None

# Only a documented single CD, a real spindle and distributed matching
# printing can turn an alternate optical exposure into a reference.
import scan_slots
def disc_print(seed):
    rng = np.random.default_rng(seed)
    fine = rng.integers(10, 230, (350, 350), dtype=np.uint8)
    noise = cv2.resize(fine, (720, 720), interpolation=cv2.INTER_CUBIC)
    base = np.full((720, 720), 205, np.uint8)
    yy, xx = np.ogrid[:720, :720]
    radius = np.hypot(xx-360, yy-360)
    annulus = (radius >= 127) & (radius <= 311)
    base[annulus] = noise[annulus]
    cv2.circle(base, (360, 360), 44, 35, -1)
    cv2.circle(base, (360, 360), 40, 175, -1)
    return cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)

original = disc_print(3)
turned = cv2.warpAffine(original, cv2.getRotationMatrix2D((360, 360), 3, 1), (720, 720))
exposed = (turned.astype(np.float32)*.65+15).astype(np.uint8)
images = {'detected': original, 'exposure': exposed, 'different': disc_print(4)}
physical = C.Scan('detected', 128, 128, disc=120)
alternate = C.Scan('exposure', 128, 128)
different = C.Scan('different', 128, 128)
with patch.object(scan_slots, 'thumb', side_effect=lambda path, work: (images[path], 1)), \
        patch('scan_dpi.read', return_value=25.4*5.6):
    C.identify_repeat_exposures([physical, alternate, different], {'disc_count': 2}, '')
    assert alternate.duplicate_of is None and different.duplicate_of is None
    C.identify_repeat_exposures([physical, alternate, different], {'disc_count': 1}, '')
    assert alternate.duplicate_of == physical.path and different.duplicate_of is None

# Light backing with a disconnected scanner strip must still show all the paper.
light_sheet = np.full((680, 1450, 3), 246, np.uint8)
cv2.fillPoly(light_sheet, [edge], (42, 49, 56))
light_sheet[:, :12] = 15
light_folded = foldout_outline(light_sheet, ppm)
assert light_folded is not None
assert front_on_foldout(photo_corners, light_folded, ppm)
assert foldout_outline(light_sheet[:, 100:], ppm) is None

# Edge-connected white artwork on both long sides. Its subtle paper-shadow
# is present across the image. Genuine recessed flap corners expose the glass.
for triangle in ([(540, 38), (635, 38), (590, 135)],
                 [(770, 638), (875, 638), (800, 550)]):
    cv2.fillPoly(light_sheet, [np.int32(triangle)], (235, 235, 235))
light_folded = foldout_outline(light_sheet, ppm)
assert light_folded is not None
contour = light_folded[1]
for point in ((590., 41.), (800., 633.), (70., 54.)):
    assert cv2.pointPolygonTest(contour, point, False) >= 0, point
for point in ((70., 40.), (1400., 40.), (590., 33.)):
    assert cv2.pointPolygonTest(contour, point, False) < 0, point

# The black frame joins a dark foldout at one side, and near-white
# print reaches the bottom. Keep the print and reject a frame-clipped sheet.
near_rail = np.full((1040, 2400, 3), 244, np.uint8)
near_rail[:, :13] = 9
outline = np.int32([(10, 46), (287, 46), (301, 30), (2040, 30), (2054, 47), (2362, 47),
                    (2362, 975), (2054, 975), (2040, 991), (301, 991), (287, 975), (10, 975)])
cv2.fillPoly(near_rail, [outline], (147, 92, 42))
near_rail[800:989, 780:1110] = 232
near_rail[988:992, 780:1110] = 223
folded = foldout_outline(near_rail, 8)
assert folded is not None
assert cv2.pointPolygonTest(folded[1], (20., 50.), False) > 0
assert cv2.pointPolygonTest(folded[1], (950., 982.), False) > 0
assert cv2.pointPolygonTest(folded[1], (5., 500.), False) < 0
assert cv2.pointPolygonTest(folded[1], (240., 35.), False) < 0
assert foldout_outline(near_rail[:, 15:], 8) is None

from PIL import Image
from scan_maxi_final import foldout_missing_paper
alpha = np.zeros(light_sheet.shape[:2], np.uint8)
cv2.fillPoly(alpha, [edge], 255)
raw = Image.fromarray(cv2.cvtColor(light_sheet, cv2.COLOR_BGR2RGB))
assert foldout_missing_paper(raw, np.eye(3), alpha, ppm) == []
alpha[38:125, 566:614] = 0
assert [f['side'] for f in foldout_missing_paper(raw, np.eye(3), alpha, ppm)] == ['top']

# A closed digipak can show the spine with the front but not with the back.
digipak = {'packaging': 'digipak', 'barcodes': ['4006381333931']}
spined = C.Scan('front panel', 151, 125, digipak_panel=True)
coded = C.Scan('back panel', 141, 125, codes={'4006381333931'}, digipak_panel=True)
digipak_disc = C.Scan('disc', 120, 120, disc=120)
parts = {paths[0]: part for part, paths, _ in C.classify([coded, digipak_disc, spined], digipak)}
assert parts == {'front panel': 'front', 'back panel': 'back', 'disc': 'cd'}
spined.h = 130
parts = {paths[0]: part for part, paths, _ in C.classify([coded, digipak_disc, spined], digipak)}
assert parts['front panel'] != 'front'

# The widest barcode exposure is used only when the back print registers.
# Separate panels of the same height get individual slots.
photo_front = C.Scan('photo front', 158, 125, cover=210, cover_mm=(137, 124), digipak_panel=True)
wide_back = C.Scan('wide back', 168, 125, codes={'4006381333931'}, digipak_panel=True)
inner = C.Scan('inside panel', 142, 125, digipak_panel=True)
another_inner = C.Scan('second inside panel', 147, 124, digipak_panel=True)
loose_panels = [coded, inner, wide_back, photo_front, another_inner]
with patch.object(C, 'same_back_print', return_value=True) as matches:
    roles = C.separate_digipak_panels(loose_panels, digipak)
    assert {scan.path: role for scan, role, _ in roles} == {
        'photo front': 'front', 'wide back': 'back', 'back panel': 'reference',
        'inside panel': 'inside_01', 'second inside panel': 'inside_02',
    }
    matches.assert_called_once_with(coded, wide_back)
with patch.object(C, 'same_back_print', return_value=False):
    assert C.separate_digipak_panels(loose_panels, digipak) == []
