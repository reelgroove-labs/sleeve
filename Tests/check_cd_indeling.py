"""Cd-indeling op feiten (scan_cd.classify), met synthetische scans. (plan 2026-11-29, taak 3)"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Resources/Tools'))
import scan_cd as C

REL = {'packaging': 'unknown', 'barcodes': []}


def S(path, w, h, disc=None, codes=(), cover=0, tracks=0, sticker=False):
    return C.Scan(path, w, h, disc, set(codes), cover, tracks, sticker)


def parts(scans, rel=REL):
    return {f: p for p, fs, _ in C.classify(scans, rel) for f in fs}


# test_promo_insert: front op de hoesfoto, schijf, vierkant met codes (achterkant voorkaartje) -> insert
assert parts([S('f', 121, 121, cover=900), S('c', 121, 121, disc=120, codes={'NLXA91500003'}),
              S('b', 122, 121, codes={'NLXA91500003'})]) == {'f': 'front', 'c': 'cd', 'b': 'insert'}

# test_front_without_photo_by_codes: geen hoesfoto; de kant mét code is niet de voorkant
assert parts([S('a', 130, 126), S('b', 133, 130, codes={'NLXA91400001'}), S('c', 122, 124, disc=120)]) == \
    {'a': 'front', 'b': 'insert', 'c': 'cd'}

# test_maxisingle_inside_is_insert: maxi-single = één kaart: buiten de voorkant met flapje (±166 mm op de scan), binnen
# de credits met een smalle strook (±132 mm). Geen aparte achterkaart (André, 29 nov; Together Alone IT, Hail)
assert parts([S('f', 166, 128, cover=646), S('b', 132, 126), S('c', 120, 120, disc=120)]) == \
    {'f': 'front', 'b': 'insert', 'c': 'cd'}

# test_superjewel_cross: twee kruisvormige achterkaarten, één met de barcode -> back, de andere inlay
rel = {'packaging': 'superjewel', 'barcodes': ['724358117028']}
assert parts([S('i', 156, 134), S('b', 164, 138, codes={'724358117028'})], rel) == {'i': 'inlay', 'b': 'back'}

# jewelcase: achterkaart met barcode + andere kant -> back, inlay; vierkant met front -> insert
rel = {'packaging': 'jewel', 'barcodes': ['094635324020']}
assert parts([S('f', 125, 124, cover=500), S('i', 125, 123), S('b', 157, 121, codes={'094635324020'}),
              S('l', 154, 122), S('c', 124, 124, disc=120)], rel) == \
    {'f': 'front', 'i': 'insert', 'b': 'back', 'l': 'inlay', 'c': 'cd'}

# test_square_card_never_sticker: een vierkant kaartje met afgeronde hoeken blijft een kaartje
assert parts([S('f', 126, 124, cover=100), S('k', 126, 125, sticker=True)])['k'] != 'sticker'
assert parts([S('s', 80, 50, sticker=True)])['s'] == 'sticker'

# test_booklet_numbering: losse pagina's/spreads -> booklet_01 ... in scanvolgorde
p = parts([S('front', 128, 130, cover=300)] + [S(f'p{i}', 243, 120) for i in range(1, 5)])
assert [p[f'p{i}'] for i in range(1, 5)] == ['booklet_01', 'booklet_02', 'booklet_03', 'booklet_04'], p

# test_no_fact_unknown: geen enkel feit -> geen naam, met reden
g = C.classify([S('x', 200, 90)], REL)
assert g == [['unknown', ['x'], 'no fact for this part yet: choose it']], g

# meer schijven: cd1, cd2 in scanvolgorde
assert parts([S('a', 120, 120, disc=120), S('b', 120, 120, disc=120)]) == {'a': 'cd1', 'b': 'cd2'}

# read_codes: ISRC en UPC uit tekst, genormaliseerd
assert C.codes_in('ISRC: NL-XA9-15-00003\nUPC: 00602547489760') == {'NLXA91500003', '602547489760'}

print('Cd-indeling: front/insert, back/inlay, kruisvorm, flapje, boekje, sticker en onbekend op feiten.')
