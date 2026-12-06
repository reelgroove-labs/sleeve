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

# test_superjewel_cross: two cross-shaped back cards, one with the barcode -> back, the other inlay
rel = {'packaging': 'superjewel', 'barcodes': ['724358117028']}
assert parts([S('i', 156, 134), S('b', 164, 138, codes={'724358117028'})], rel) == {'i': 'inlay', 'b': 'back'}

# jewel case: back card with barcode + its other side -> back, inlay; square with front -> insert
rel = {'packaging': 'jewel', 'barcodes': ['094635324020']}
assert parts([S('f', 125, 124, cover=500), S('i', 125, 123), S('b', 157, 121, codes={'094635324020'}),
              S('l', 154, 122), S('c', 124, 124, disc=120)], rel) == \
    {'f': 'front', 'i': 'insert', 'b': 'back', 'l': 'inlay', 'c': 'cd'}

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
