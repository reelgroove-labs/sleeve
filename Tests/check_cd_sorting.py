"""Sorting CD scans on facts (scan_cd.classify), with synthetic scans."""
import sys
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Resources/Tools'))
import scan_cd as C

REL = {'packaging': 'unknown', 'barcodes': []}


def S(path, w, h, disc=None, codes=(), cover=0, tracks=0, sticker=False):
    return C.Scan(path, w, h, disc, set(codes), cover, tracks, sticker)


def parts(scans, rel=REL):
    return {f: p for p, fs, _ in C.classify(scans, rel) for f in fs}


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
