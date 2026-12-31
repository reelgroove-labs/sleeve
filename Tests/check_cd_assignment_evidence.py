"""Ambiguous CD sleeve evidence, missing components and reordered scans."""
from itertools import permutations
from dataclasses import replace
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Resources/Tools'))
import scan_cd as C


def check_orders(scans, release, expected):
    for order in permutations(scans):
        groups = C.classify(order, release)
        assigned = {path: role for role, files, _ in groups for path in files}
        assert len(scans) == sum(len(files) for _, files, _ in groups)
        assert assigned == expected, (assigned, expected)
        assert all(reason for _, _, reason in groups)


code = '4006381333931'
other = '5099747518420'
card = {'packaging': 'cardsleeve', 'barcodes': [code]}
disc = C.Scan('x', 120, 120, disc=120)
first = C.Scan('a', 126, 125)
second = C.Scan('b', 125, 125, codes={other})
# A different pressing's code cannot identify a side of the selected card.
unresolved = {'a': 'unknown', 'b': 'unknown', 'x': 'cd'}
resolved = {'a': 'front', 'b': 'back', 'x': 'cd'}
check_orders([disc, first, second], card, unresolved)
# In the absence of release metadata the printed code is still useful.
check_orders([disc, first, second], {'packaging': 'cardsleeve'}, resolved)
check_orders([disc, first, second], dict(card, barcodes=['']), resolved)
first.codes = {other}
second.codes = {'0' + code}
check_orders([disc, first, second], card, resolved)
check_orders([first, second], card, {'a': 'front', 'b': 'back'})
first.codes = {code}
check_orders([disc, first, second], card, unresolved)
check_orders([second], card, {'b': 'unknown'})

# An equally tall, narrower notched panel can repeat the front's illustration.
# The separate sticker and a missing disc must not defeat the measured pair.
maxi = dict(card, packaging='maxi')
wide = C.Scan('p', 162, 120, compact_maxi='front', codes={code})
narrow = C.Scan('q', 131, 120, compact_maxi='insert', cover=500, cover_mm=(131, 120))
sticker = C.Scan('s', 62, 52, sticker=True, codes={code})
check_orders([wide, narrow, disc, sticker], maxi,
             {'p': 'front', 'q': 'insert', 'x': 'cd', 's': 'sticker'})
check_orders([wide, narrow, sticker], maxi,
             {'p': 'front', 'q': 'insert', 's': 'sticker'})
check_orders([wide, disc, sticker], maxi, {'p': 'front', 'x': 'cd', 's': 'sticker'})
check_orders([narrow, disc, sticker], maxi, {'q': 'unknown', 'x': 'cd', 's': 'sticker'})
# An unmatched code and missing insert cannot turn a flap into a back.
wide.codes = {other}
check_orders([wide, disc], maxi, {'p': 'unknown', 'x': 'cd'})

# Even without thumbnail measurements, a sticker cannot block the physical
# two-leaf check at full resolution.
wide.compact_maxi = narrow.compact_maxi = None
with patch.object(C, 'separate_maxi_pair', return_value=(wide, narrow)) as check:
    check_orders([wide, narrow, disc, sticker], maxi,
                 {'p': 'front', 'q': 'insert', 'x': 'cd', 's': 'sticker'})
    assert all({s.path for s in call.args[0]} == {'p', 'q'} for call in check.call_args_list)

print('CD assignment: card barcodes, notched maxi leaves, repeated art, stickers, missing inputs and order checked.')

# A small repeated detail can match dozens of keypoints at the correct
# physical scale. Without the matching front scan, verify the entire layout.
import cv2
import numpy as np
from scan_slots import real

photo = np.full((220, 220, 3), 250, np.uint8)
cv2.putText(photo, 'FACE', (4, 95), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 3)
reverse = photo.copy()
reverse[100:] = 10
matrix = np.float32([[1, 0, 0], [0, 1, 0]])
assert real(matrix)
isolated = C.Scan('card', 124, 125, cover=68, cover_mm=(124, 125))
with patch('scan_slots.thumb', return_value=(reverse, 1)) as thumb, \
        patch('scan_discogs.matches', return_value=[(68, 0, matrix, .01)]) as matches, \
        patch('scan_release_advice.printed_barcode', return_value=code) as reader:
    release = dict(card, cover=photo)
    check_orders([disc, isolated], release, {'x': 'cd', 'card': 'back'})
    check_orders([isolated], dict(release, barcodes=[]), {'card': 'back'})
    reader.return_value = other
    check_orders([isolated], release, {'card': 'unknown'})
    reader.return_value = ''
    check_orders([isolated], release, {'card': 'unknown'})
    reader.return_value = code
    matches.return_value = [(68, 0, matrix, .5)]
    check_orders([isolated], release, {'card': 'unknown'})
    thumb.return_value = (photo, 1)
    check_orders([disc, isolated], release, {'x': 'cd', 'card': 'front'})
print('Lone card: entire layout, repeated artwork patch and independently read barcode checked.')

# When the CD is missing, a loose round insert can still trigger the disc
# detector. An independently measured paper opening keeps the CD slot empty.
ring = C.Scan('ring', 137, 137, round_print=True, disc=120)
with patch.object(C, 'paper_opening_confirmed', return_value=True) as measured:
    check_orders([ring], card, {'ring': 'extra'})
    measured.assert_called_once_with('ring')
    check_orders([ring, first, second], card, {'ring': 'extra', 'a': 'unknown', 'b': 'unknown'})
    ring.disc = None
    check_orders([ring], card, {'ring': 'extra'})
    ring.disc = 120
    measured.return_value = False
    check_orders([ring], card, {'ring': 'cd'})
    measured.reset_mock()
    check_orders([ring, disc], card, {'ring': 'extra', 'x': 'cd'})
    check_orders([ring], dict(card, disc_count=2), {'ring': 'cd'})
    measured.assert_not_called()
print('CD-sized round print: paper opening, absent disc and multi-disc constraints checked.')

# A file picker may deliver the second side of a folded info sheet first.
front = C.Scan('cover', 126, 124, cover=200)
earlier = C.Scan('sheet_z_009.tif', 240, 120)
later = C.Scan('sheet_a_010.tif', 241, 121)
check_orders([front, earlier, later], {'packaging':'maxi'},
             {'cover':'front', earlier.path:'booklet_01', later.path:'booklet_02'})
print('Loose pages: independent of import order with a unique capture counter.')

# The reverse of an insert has exactly the same shape. If one narrow
# face is missing, a second wide panel makes a size-only choice unsafe.
flap = C.Scan('wide', 156, 120, compact_maxi='front', cover=120, cover_mm=(152,120))
inner = C.Scan('inner', 156, 120, compact_maxi='front')
leaf = C.Scan('narrow', 136, 120, compact_maxi='insert')
check_orders([flap, inner, leaf], {'packaging':'maxi'},
             {'wide':'front', 'inner':'unknown', 'narrow':'unknown'})
leaf.print_credits=4
check_orders([flap, inner, leaf], {'packaging':'maxi'},
             {'wide':'front', 'inner':'unknown', 'narrow':'insert'})
plain=C.Scan('paper', 121, 121)
with patch.object(C, 'separate_maxi_pair', return_value=(flap,plain)):
    check_orders([flap,plain], {'packaging':'maxi'}, {'wide':'front', 'paper':'insert'})
print('Missing maxi leaf or disc: physical panel evidence and ambiguity checked.')

# An independently measured cardboard back, with its CD but without its front.
carton = {'packaging': 'cardsleeve'}
second_ean = '5901234123457'
rear = C.Scan('y', 126, 125, on_glass=True, codes={code, '0' + code})
known_rear = {'x': 'cd', 'y': 'back'}
unconfirmed = {'x': 'cd', 'y': 'unknown'}
check_orders([disc, rear], card, known_rear)
check_orders([rear], card, {'y': 'unknown'})
check_orders([disc, rear], carton, unconfirmed)
strong = replace(rear, print_credits=3)
check_orders([disc, strong], carton, known_rear)
for weak in (replace(strong, print_credits=2), replace(strong, on_glass=False),
             replace(strong, whole_cover_match=True), replace(strong, codes={code, second_ean}),
             replace(strong, codes={'4006381333932'}), replace(strong, codes={'GBABC1234567'})):
    check_orders([disc, weak], carton, unconfirmed)
check_orders([disc, strong], dict(card, barcodes=[second_ean]), unconfirmed)
check_orders([disc, strong], dict(card, disc_count=2), unconfirmed)
check_orders([disc, strong], {'packaging':'auto'}, unconfirmed)
print('Single cardboard face: verified code, edition, physical card and independent text evidence checked.')

album = {'packaging': 'maxi'}
sheet = C.Scan('leaf', 136, 120, compact_maxi='insert', maxi_mm=(136, 120),
               on_glass=True, print_credits=3)
reverse_leaf = replace(sheet, path='other_leaf', print_credits=0)
outer = C.Scan('outer', 157, 120, compact_maxi='front', maxi_mm=(157, 120),
               on_glass=True, cover=800, cover_mm=(154, 120))
reverse_outer = replace(outer, path='other_outer', cover=0, cover_mm=None)
info = C.Scan('note', 126, 77, on_glass=True)
check_orders([disc, sheet], album, {'x':'cd', 'leaf':'insert'})
check_orders([disc, replace(sheet, tracks=2, print_credits=0)], album, {'x':'cd', 'leaf':'insert'})
for ambiguous in (replace(sheet, print_credits=2), replace(sheet, maxi_mm=None),
                  replace(sheet, whole_cover_match=True), replace(sheet, codes={code}),
                  replace(sheet, cover=900, cover_mm=(135,120))):
    check_orders([disc, ambiguous], album, {'x':'cd', 'leaf':'unknown'})
check_orders([disc, sheet], {'packaging':'auto'}, {'x':'cd', 'leaf':'unknown'})
check_orders([disc, info], album, {'x':'cd', 'note':'unknown'})
with patch.object(C, 'separate_maxi_pair', return_value=None):
    check_orders([disc, sheet, info], album, {'x':'cd', 'leaf':'insert', 'note':'extra'})
    check_orders([disc, outer, info], album, {'x':'cd', 'outer':'front', 'note':'extra'})
    check_orders([disc, sheet, replace(reverse_leaf, print_credits=4)], album,
                 {'x':'cd', 'leaf':'unknown', 'other_leaf':'unknown'})
    check_orders([disc, sheet, replace(reverse_leaf, maxi_mm=(133,120))], album,
                 {'x':'cd', 'leaf':'unknown', 'other_leaf':'unknown'})
for absent, expected_faces in (
    (outer, {'other_outer':'unknown', 'leaf':'insert', 'other_leaf':'inside_02'}),
    (sheet, {'outer':'front', 'other_outer':'inside_01', 'other_leaf':'unknown'}),
    (reverse_leaf, {'outer':'front', 'other_outer':'inside_01', 'leaf':'insert'}),
    (reverse_outer, {'outer':'front', 'leaf':'insert', 'other_leaf':'inside_02'}),
):
    check_orders([disc] + [s for s in (outer, reverse_outer, sheet, reverse_leaf) if s is not absent],
                 album, dict(expected_faces, x='cd'))
print('Partial maxi: opposite faces, ambiguous print, single measured leaf and loose information slip checked.')

# Two copies are not two sides. No assumed reverse if print is repeated,
# the reproduction of the cover is full-size or the release contradicts it.
copy_front = replace(outer, path='copy')
check_orders([disc, outer, copy_front, sheet], album,
             {'x':'cd','outer':'unknown','copy':'unknown','leaf':'unknown'})
check_orders([disc, outer, reverse_outer], album,
             {'x':'cd','outer':'front','other_outer':'unknown'})
for ambiguous in (replace(reverse_leaf, tracks=1), replace(reverse_leaf, print_credits=2),
                  replace(reverse_leaf, cover=900, cover_mm=(136, 120))):
    check_orders([disc, outer, sheet, ambiguous], album,
                 {'x':'cd','outer':'front','leaf':'unknown','other_leaf':'unknown'})
for issue in (dict(album, disc_count=2), dict(album, barcodes=[second_ean])):
    check_orders([disc, replace(outer, codes={code}), reverse_outer, sheet], issue,
                 {'x':'cd','outer':'front','other_outer':'unknown','leaf':'insert'})
check_orders([disc, sheet, info, replace(info, path='copy')], album,
             {'x':'cd','leaf':'unknown','note':'unknown','copy':'unknown'})
print('Partial maxi: duplicate fronts, repeated credits and conflicting release facts checked.')

# The raster includes a border. Only a full-size, registered wide picture
# plus a consistent code identifies the otherwise unmeasured flap.
padded = C.Scan('padded', 174, 136, frame_mm=(174,136), cover_mm=(156,120),
                cover=650, codes={code})
round_sheet = C.Scan('paper', 136, 136, round_print=True)
with patch.object(C, 'separate_maxi_pair', return_value=None), \
        patch.object(C, 'paper_opening_confirmed', return_value=True) as opening:
    check_orders([padded, reverse_leaf, round_sheet], album,
                 {'padded':'front','other_leaf':'insert','paper':'extra'})
    assert opening.called
    check_orders([disc, padded, round_sheet], album, {'x':'cd','padded':'front','paper':'extra'})
    opening.return_value = False
    check_orders([round_sheet], album, {'paper':'unknown'})
    for bad in (replace(padded, codes=set()), replace(padded, cover_mm=(90, 90)),
                replace(padded, cover=50), replace(padded, codes={second_ean})):
        check_orders([disc, bad], maxi, {'x':'cd','padded':'unknown'})
print('Maxi with backing margin: photo scale, physical height, barcode and paper opening checked.')
