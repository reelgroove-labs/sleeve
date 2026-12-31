"""Orientation of CD parts on facts: barcode and catalogue number as known text, words readable in one orientation,
photos of other versions."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Resources/Tools'))
import scan_cd_route as R

REL = {'artists': [{'name': 'Anouk'}], 'title': 'Graduated Fool', 'tracklist': [{'title': 'Too Long'}],
       'labels': [{'name': 'EMI', 'catno': '7243 5811702 8'}, {'name': 'Dino Music', 'catno': 'none'}],
       'identifiers': [{'type': 'Barcode', 'value': '7 24358 11702 8'}, {'type': 'Matrix / Runout', 'value': 'X 1'}]}
R.release_data = lambda url: REL

# test_codes_are_known_text: barcode and catalogue number of the release count as known text (not 'none', not the
# matrix); not for the disc (its rim text turns freely)
w = R.release_words('https://www.discogs.com/release/9911549')
assert '7 24358 11702 8' in w and '7243 5811702 8' in w and 'none' not in w and 'X 1' not in w, w
assert '7 24358 11702 8' not in R.release_words('https://www.discogs.com/release/9911549', disc=True)

# test_dictionary_words_one_rotation: real words in exactly one orientation decide which way is up
lines = {0: ['You', '&I', 'tn(DU]t'], 90: ['20'], 180: ['x] tn (D LO tL<', 'AOA'], 270: []}
assert R.word_orientation(lines) == 0
assert R.word_orientation({0: ['You'], 180: ['Hello']}) is None          # words in two orientations: no fact
assert R.word_orientation({0: ['tn', 'LO'], 180: []}) is None            # no real word: no fact

# test_other_versions_orientation: when the release itself has no clear photo, use photos of other versions
import numpy as np, cv2
rng = np.random.default_rng(1)
art = cv2.resize((rng.random((60, 60, 3)) * 255).astype(np.uint8), (600, 600), interpolation=cv2.INTER_NEAREST)
cv2.putText(art, 'ANOUK', (80, 300), cv2.FONT_HERSHEY_SIMPLEX, 4, (255, 255, 255), 12)
scan = cv2.rotate(art, cv2.ROTATE_90_COUNTERCLOCKWISE)                 # our scan is turned a quarter
assert R.orient_by_photos(scan, [art])[0] == 90
assert R.orient_by_photos(scan, [cv2.resize(art, (40, 40))]) is None   # photo too small: no fact
calls = []
R.release_photos = lambda url: calls.append('release') or [cv2.resize(art, (40, 40))]
R.version_photos = lambda url: calls.append('versions') or [art]
got = R.discogs_orientation(scan, 'https://www.discogs.com/release/9911549')
assert got and got[0] == 90 and calls == ['release', 'versions'] and got[2] == 'other versions', (got, calls)

# A borderline photo can propose a direction only for a disc. Coverage and
# agreement still matter, and unreadable print keeps the old fallback.
import scan_discogs as D
from unittest.mock import patch

affine = np.eye(2, 3)
opposite = cv2.getRotationMatrix2D((0, 0), 180, 1)
borderline = (34, 0, affine, .24)
for matches, accepted in (
    ([borderline], True),
    ([(34, 0, affine, .08)], False),
    ([(28, 0, affine, .24)], False),
    ([borderline, (32, 1, opposite, .23)], False),
):
    with patch.object(D, 'matches', return_value=matches):
        assert R.orient_by_photos(scan, [art], disc=True) is None
        assert R.orient_by_photos(scan, [art], allow_cd_hint=True) is None
        assert (R.orient_by_photos(scan, [art], disc=True, allow_cd_hint=True) is not None) == accepted

import scan_disc_baseline as B

disc = np.full((96, 96, 4), 170, np.uint8)
url = 'https://www.discogs.com/release/9911549'
with patch.object(D, 'matches', side_effect=[[borderline], [(64, 0, affine, .24)]]), \
        patch.object(B, 'checked_photo_print_angle') as read:
    assert R.discogs_orientation(disc, url, disc=True, allow_cd_hint=True) == (0, 64, 'other versions')
    read.assert_not_called()
with patch.object(D, 'matches', side_effect=[[borderline], []]), \
        patch.object(B, 'checked_photo_print_angle', return_value=None):
    assert R.discogs_orientation(disc, url, disc=True, allow_cd_hint=True) is None

for readings, expected in (
    ([(.08, 4)], R.ConfirmedCDPhoto(210, 34, .08, 4)),
    ([(.72, 4), (.04, 4)], R.ConfirmedCDPhoto(209.28, 34, .04, 4)),
    ([(.72, 4), (.41, 4)], None),
    ([None], None),
):
    with patch.object(B, 'checked_photo_print_angle', side_effect=readings) as read:
        assert R.confirm_cd_photo_hint(disc, url, 210, 34) == expected
        assert '724358117028' in read.call_args.kwargs['known_lines']

# Parallel rows can establish the tilt yet be gibberish in the wrong
# direction. The weaker photo path also needs a readable release anchor.
def vision_row(text, y):
    return f'0.9\t{text}\t0.36,{y};0.64,{y};0.64,{y + .04};0.36,{y + .04}'


straight_rows = [vision_row(text, y) for text, y in (
    ('727258117028', .51), ('WRITTEN BY', .44), ('PLAYING TIME', .37))]
with patch.object(B, 'fast_vision_rows', side_effect=[straight_rows, [], []] * 2 + [
        [vision_row('7243 5811702 8', .51), *straight_rows[1:]], [], []]), \
        patch.object(B, 'straight_ink_angle', return_value=0.), \
        patch('scan_disc_text_recovery.gradient_angle', return_value=0.):
    anchor = {'724358117028'}
    assert B.checked_photo_print_angle(disc, 0) == (0., 3)
    assert B.checked_photo_print_angle(disc, 0, known_lines=anchor) is None
    assert B.checked_photo_print_angle(disc, 0, known_lines=anchor) == (0., 3)

# test_cd_version_filter: recognise a CD version by major_formats (Discogs does not put 'CD' in 'format'); no bootleg
assert R.cd_version({'id': 7680168, 'format': 'Album, Copy Protected', 'major_formats': ['CD']})
assert not R.cd_version({'id': 35991697, 'format': 'Album, Unofficial Release', 'major_formats': ['CD']})
assert not R.cd_version({'id': 1, 'format': 'LP, Album', 'major_formats': ['Vinyl']})

# test_disc_text_tilt: the straight text lines on a CD label are horizontal; their shared angle is the tilt. Too few
# lines, or disagreement: no fact.
rows = [('ANOUK', -4.3, .30), ('Pretending As Always 3:50', -4.7, .25), ('Written by Anouk', -4.3, .30),
        ('ISRC: NL-XA9-13-00002', -4.1, .15), ('rim', 12.0, .40)]
assert abs(R.disc_text_tilt(rows) + 4.3) < .3, R.disc_text_tilt(rows)
assert R.disc_text_tilt([('A', -4.3, .3), ('B', 3.0, .3), ('C', 0.0, .3)]) is None        # disagree
assert R.disc_text_tilt([('A', -4.3, .3), ('B', -4.2, .3)]) is None                       # too few lines
assert R.disc_text_tilt([('A', .1, .3), ('B', 0, .3), ('C', -.1, .3)]) == 0.0             # already straight: do nothing
# Feet On The Ground NL: whole label at +48.8 degrees (the Discogs photo itself is tilted); rim text (-27) does not
# count
fotg = [('NICKY', 49.2, .18), ('MERO', 50.5, .17), ('rim', -27.1, .24), ('Feet On The Ground', 48.4, .28),
        ('Written by', 48.7, .46), ('ISRC', 48.5, .2), ('UPC', 49.1, .18), ('(c) 2014', 48.9, .42)]
assert abs(R.disc_text_tilt(fotg) - 48.8) < .3, R.disc_text_tilt(fotg)
# Hold Me: 4 of 7 lines at about 3 degrees; the rim text (57) and the largest line (-0.7) differ: still a fact
hold = [('rim', 57.1, .45), ('ANOUK', 3.1, .42), ('UNIVERSAL MUSIC', 3.3, .12), ('Hold Me 3:52', -0.7, .17),
        ('Written', 1.4, .25), ('Published by', 3.1, .43), ('(c) 2015', 3.0, .52)]
assert abs(R.disc_text_tilt(hold) - 3.1) < .3, R.disc_text_tilt(hold)

# A second OCR pass mistook an arc fragment, a headline box and a logo for
# three sloping lines on an already horizontal label.
slope_votes = [('rim print', -16.1, .20), ('artist', -16.4, .25), ('label logo', -17.4, .14)]
with patch.object(R, 'text_rows', return_value=slope_votes) as read:
    established = {'verdict': 'GOOD', 'read_upright': ['level: parallel label text (3 rows)']}
    assert R.initial_disc_text_tilt(None, established, 60) == 0.0
    read.assert_not_called()
    uncertain = dict(established, verdict='DOUBT')
    assert R.initial_disc_text_tilt(None, uncertain, 60) == -16.4

# A direction supported by parallel word detection can still leave the
# render visibly tilted. Require an independent check before and after.
original = np.zeros((32, 32, 4), dtype=np.uint8)
level = original.copy()

def orientation_result():
    return {'applied': 'CD crop', 'upright': dict(established, rotate_clockwise=60)}

for readings, corrected in (
    ([(1.25, 4), (0.03, 4)], True),
    ([(1.25, 4), (.55, 4)], False),
    ([(.10, 4)], False),
    ([None], False),
):
    result = orientation_result()
    turns = []
    with patch.object(B, 'checked_photo_print_angle', side_effect=readings):
        image = R.correct_cd_on_print(original, result, 600, lambda turn: turns.append(turn) or level)
    if corrected:
        assert image is level and turns == [58.75]
        assert result['verified_print_angle']['rows'] == 4
    else:
        assert image is None and 'verified_print_angle' not in result

# test_short_lines_tilt: with enhanced contrast Vision only reads short lines (copper text, about -13 degrees): short
# lines then count, but at least 4 must agree
gf = [('Thrp: Cooy', -14.0, .049), ('CREN L E', -13.2, .077), ('a thade', -13.7, .079), ('Pevandursed', -12.5, .066),
      ('moer', -11.3, .065), ('ir etr', -7.9, .091), ('K', 0.0, .031)]
assert R.disc_text_tilt(gf) is None                                     # normal requirement: too short
assert abs(R.disc_text_tilt(gf, min_width=.04, min_agree=4) + 13.2) < .6, R.disc_text_tilt(gf, min_width=.04, min_agree=4)

# test_rectangle_tilt: without usable text a small printed frame (a logo) gives the tilt
img = np.full((1200, 1200, 3), 140, np.uint8)
box = cv2.boxPoints(((600, 800), (240, 90), 12.0)).astype(np.int32)   # 12 degrees clockwise (image coordinates)
cv2.fillPoly(img, [box], (60, 90, 200))
t = R.rect_tilt(img, px_mm=10.0)
assert t is not None and abs(t + 12.0) < 1.0, t                         # y up: -12°

# A frame can break a zero-degree OCR tie only if two separated printed
# words also acquire level baselines. Test the glyphs with both ink polarities.
label = np.full((900, 900, 3), 170, np.uint8)
cv2.putText(label, 'ALBUM', (120, 447), cv2.FONT_HERSHEY_SIMPLEX, 1.35, (35, 35, 35), 2, cv2.LINE_AA)
cv2.rectangle(label, (630, 423), (792, 453), (30, 30, 30), -1)
cv2.putText(label, 'TRACK', (640, 447), cv2.FONT_HERSHEY_SIMPLEX, .9, (240, 240, 240), 2, cv2.LINE_AA)
matrix = cv2.getRotationMatrix2D((450, 450), 9, 1)
sloping = cv2.warpAffine(label, matrix, (900, 900), borderMode=cv2.BORDER_REPLICATE)
with patch.object(R, 'rect_tilt', return_value=9.0):
    assert R.frame_confirmed_by_glyphs(sloping, 9) == 9.0
    assert R.frame_confirmed_by_glyphs(label, 9) is None  # intentionally angled logo on level text
    sloping[:, 600:] = 170
    assert R.frame_confirmed_by_glyphs(sloping, 9) is None  # one word cannot confirm a frame
assert R.rect_tilt(np.full((600, 600, 3), 140, np.uint8), px_mm=10.0) is None   # nothing: no fact

# test_remaining_tilt: one disc was still 0.39 degrees off after levelling; less than 0.3 is left alone
assert R.remaining_tilt([.39, .45, .39, .41, .39]) == .39
assert R.remaining_tilt([-.27, -.19, -.27, -.29, -.15]) == 0.0                            # Together Alone IT: leave it as it is (owner's choice, 3 Dec)
assert R.remaining_tilt([.07, .01, .01, -.53, -.51, .03]) == 0.0                          # lines disagree
assert R.remaining_tilt([.67]) == 0.0                                                     # too few lines
import numpy as _np, cv2 as _cv
_im = _np.full((600, 3000), 255, _np.uint8)
for _x in range(300, 2700, 60):                                                           # block letters on a line at +0.4 degrees
    _y = 300 - (_x - 1500) * _np.tan(_np.radians(.4))
    _cv.rectangle(_im, (_x, int(round(_y)) - 30), (_x + 35, int(round(_y)) + 30), 0, -1)
assert abs(R.line_slope(_cv.GaussianBlur(_im, (0, 0), 2), (300, 255, 2700, 345)) - .4) < .05
# test_widen_hole: the hole becomes 16.0 mm around its own centre; the rest stays equal
import scan_cd_facts as _SF
_d = _np.full((1200, 1200, 4), 120, _np.uint8); _d[:, :, 3] = 255 - _SF.soft_disc(1200, 75, 603, 600)
_o = R.widen_hole(_d, 10.0); _ys, _xs = _np.nonzero(_o[:, :, 3] < 128)
assert abs(2 * (len(_xs) / _np.pi) ** .5 - 160) < 1 and abs(_xs.mean() - 603) < 1, (len(_xs), _xs.mean())
assert (_o[:500] == _d[:500]).all()
assert (R.widen_hole(_np.full((1200, 1200, 4), 255, _np.uint8), 10.0) == 255).all()       # no hole: do nothing
# Finishing a measured spindle wall preserves the native cut; an unmeasured
# hole still follows the standard fallback setting.
_measured = {'stack_ring': 'kept', 'hole_on_wall': True}
assert np.array_equal(R.finish_legacy_disc_crop(_d, _measured, 254, True), _d)
assert np.array_equal(R.finish_legacy_disc_crop(_d, {'stack_ring': 'kept'}, 254, True), _o)
# test_clear_ring: the clear plastic is removed up to the print (here 0.3 mm off centre); print on the plastic: do
# nothing
_yy, _xx = _np.mgrid[:1200, :1200]; _q = _np.hypot(_xx - 599.5, _yy - 599.5)
_d = _np.full((1200, 1200, 4), 225, _np.uint8); _d[:, :, 3] = 255 - _SF.soft_disc(1200, 80)
_d[_np.hypot(_xx - 602.5, _yy - 599.5) > 120, :3] = (120, 60, 40)
_d[_np.abs(_q - 100) < 3, :3] = 170                                                        # moulded ridge in the plastic: not print
_o = R.clear_ring(_d, 10.0); _h = _o[:, :, 3] < 128; _ys, _xs = _np.nonzero(_h)
assert abs(2 * (_h.sum() / _np.pi) ** .5 - 240) < 4 and abs(_xs.mean() - 602.5) < 1.5, (2 * (_h.sum() / _np.pi) ** .5, _xs.mean())
assert (_o[~_h & (_q > 135)] == _d[~_h & (_q > 135)]).all()
_d[580:620, 690:800, :3] = 10                                                              # print continues on the plastic (Girl)
assert (R.clear_ring(_d, 10.0) == _d).all()
# test_levelling_allowed: levelling is allowed when the orientation is certain, or when only the levelling itself gave
# doubt (no track lines, or levelled on the title only)
assert R.levelling_allowed({'verdict': 'GOOD'}, [])
assert R.levelling_allowed({'verdict': 'DOUBT'}, ['which way is up: label text was read, but no track rows could be levelled'])
assert R.levelling_allowed({'verdict': 'DOUBT'}, ['which way is up: the label was set straight on the title only (no tracklist read); a title can be printed at an angle'])
assert not R.levelling_allowed({'verdict': 'DOUBT'}, ['which way is up: no text could be read clearly'])

# test_version_votes: no single photo reaches 40 points, but photos of different versions agree on the same quarter
# turn -> that orientation; not when one photo contradicts it
import numpy as np
M0 = np.array([[1.0, 0, 0], [0, 1.0, 0]]); M90 = np.array([[0, -1.0, 0], [1.0, 0, 0]])
assert R.vote_orientation([(32, 0, M0, .3), (25, 5, M0, .2), (8, 2, M90, .01)]) == 0
assert R.vote_orientation([(32, 0, M0, .3), (28, 5, M90, .2)]) is None          # disagree
assert R.vote_orientation([(32, 0, M0, .3)]) is None                            # one photo: too few
assert R.vote_orientation([(22, 0, M0, .3), (21, 0, M0, .3)]) is None           # the same photo counts once

# Weak version matches can combine only when their original angles agree.
# In particular, rounding to a quarter turn must not undo the first rejection.
def photo(index, points, degrees, coverage=.4):
    return points, index, cv2.getRotationMatrix2D((0, 0), -degrees, 1), coverage

for group in (
    [photo(0, 50, 0), photo(1, 48, 20)],
    [photo(0, 31, 31), photo(1, 29, 32)],
    [photo(0, 31, 8), photo(1, 29, -8)],
    [photo(0, 31, 0), photo(1, 29, -8), photo(2, 28, 8)],
):
    assert R.vote_orientation(group) is None
    with patch.object(D, 'matches', side_effect=[[], group]) as match:
        assert R.discogs_orientation(scan, url) is None
        assert match.call_count == 2  # no second registration to vote

conflict = [photo(0, 50, 0), photo(1, 48, 20)]
with patch.object(D, 'matches', return_value=conflict), patch.object(R, 'version_photos') as versions:
    assert R.discogs_orientation(scan, url) is None
    versions.assert_not_called()
with patch.object(R, 'release_photos', return_value=[]), patch.object(R, 'version_photos', return_value=[]), \
        patch.object(R, '_small_for_match') as preview:
    assert R.discogs_orientation(scan, url) is None
    preview.assert_not_called()
for base in (0, 90, 180, 270):
    weak = [photo(0, 31, base - 2), photo(1, 27, base + 2),
            photo(0, 27, base - 2), photo(2, 22, np.nan)]
    with patch.object(D, 'matches', side_effect=[[], weak]):
        assert R.discogs_orientation(scan, url) == (base, 58, 'several photos of other versions agree')
assert D.matched_orientation([photo(0, 70, 179), photo(1, 68, -179)]) == (180, 70)
assert D.matched_orientation([photo(0, 70, 0), photo(1, 68, -8), photo(2, 67, 8)]) is None
assert D.matched_orientation([photo(0, 70, 0), photo(1, 68, 90, .02)]) == (0, 70)

# Free-angle text levelling keeps a cutout complete and preserves a solid rectangle.
import numpy as np, cv2
opaque = np.full((400, 500, 3), 230, np.uint8)
rows = [('line', -0.4, .5)] * 6
card = cv2.cvtColor(opaque, cv2.COLOR_BGR2BGRA)
for solid in (opaque, card):
    same, t = R.level_card(solid, rows)
    assert same is solid and t == 0.0
card[:10, :10, 3] = 0
out, t = R.level_card(card, rows)
assert t == -0.4 and out.shape[2] == 4 and out[0, 0, 3] == 0 and out[200, 250, 3] == 255, (t, out.shape)
same, t0 = R.level_card(card, [('line', 0.05, .5)] * 6)
assert t0 == 0.0 and same is card
assert R.level_card(card, [('line', -0.4, .5)] * 3)[1] == 0.0                     # too few lines: nothing

ring_rows = [('rim print', angle, .15) for angle in (-24.9, -25.4, -25.6, -25.8)]
assert R.disc_text_tilt(ring_rows, min_agree=4) is not None
assert R.disc_text_tilt(ring_rows, min_agree=4, max_angle=R.PHOTO_LEVEL_MAX_DEG) is None
print('CD orientation: barcode/catalogue number as known text; real words in one orientation; photos of other versions.')

# maxi-single front: the flap outline encloses the square outline and is more than 20 mm wider
import scan_cd_route as _R
assert _R.maxi_front_encloses([39.0, 0.5, 123.0, 122.0], [4.0, 1.0, 158.5, 120.5])
assert not _R.maxi_front_encloses([4.0, 1.0, 120.5, 121.0], None)
assert not _R.maxi_front_encloses([39.0, 0.5, 123.0, 122.0], [60.0, 1.0, 158.5, 120.5])   # does not enclose it
assert not _R.maxi_front_encloses([1.0, 1.0, 119.5, 120.0], [1.0, 1.0, 130.0, 120.0])      # not 20 mm wider
print('Maxi front with flap by facts.')

# card levelled on the straight lines of a printed frame: turn a frame 0.6 degrees and put it back
import numpy as _np, cv2 as _cv2
_k = _np.full((1000, 1000, 3), 230, _np.uint8); _cv2.rectangle(_k, (120, 120), (880, 880), (60, 60, 200), 6)
_M = _cv2.getRotationMatrix2D((500, 500), 0.6, 1.0); _s = _cv2.warpAffine(_k, _M, (1000, 1000), borderValue=(230, 230, 230))
_t = _R.frame_tilt(_s); assert _t is not None and abs(abs(_t) - .6) < .15, _t
_b, _t2 = _R.level_on_frame(_s); _r = _R.frame_tilt(_b[:, :, :3])
assert _r is None or abs(_r) < .15, _r
assert _R.frame_tilt(_k) is None or abs(_R.frame_tilt(_k)) < .15
print('Card straight on a printed frame.')

# artist and title (two lines) decide the orientation of a CD without a tracklist
assert _R.title_lines(['direction from the title (2 lines)', 'level: largest text', 'title only']) == 2
assert _R.title_lines(['direction from the title (1 lines)', 'title only']) == 1
assert _R.title_lines(['level: none']) == 0
print('CD orientation by artist and title.')

# levelling does not cut off any card: all opaque pixels stay
_card = _np.full((400, 300, 3), 200, _np.uint8)
_r = _R.rotate_keep_all(_card, 0.5)
assert _r.shape[0] > 400 and _r.shape[1] > 300 and abs(int((_r[:, :, 3] > 127).sum()) - 120000) < 1500, (_r.shape, int((_r[:, :, 3] > 127).sum()))
print('Straightening keeps the whole card.')

# A known release number can confirm orientation without waiting for accurate OCR.
import scan_cd_read as _N
from unittest.mock import patch
with patch.object(_N, 'number_votes', return_value=(0, '5099950922321')) as votes:
    assert _N.number_turn(card, ['5099950922321']) == (0, '5099950922321')
    votes.assert_called_once_with(card, {'5099950922321'}, '--fast-boxes')
with patch.object(_N, 'number_votes', side_effect=[None, (180, '5099950922321')]) as votes:
    assert _N.number_turn(card, ['5099950922321']) == (180, '5099950922321')
    assert [c.args[2] for c in votes.call_args_list] == ['--fast-boxes', '--boxes']

# Baselines are measured on ink. Axis-aligned OCR bounds deliberately overestimate the height.
import cv2
import numpy as np
from scan_disc_baseline import straight_ink_angle

ink = np.full((220, 650), 228, np.uint8)
cv2.putText(ink, '01 A printed tracklist', (38, 129), cv2.FONT_HERSHEY_SIMPLEX, 1.65, 16, 3, cv2.LINE_AA)
for angle in (-4.2, 0, 3.1):
    image = cv2.warpAffine(ink, cv2.getRotationMatrix2D((325, 110), angle, 1),
                           (650, 220), borderMode=cv2.BORDER_REPLICATE)
    measured = straight_ink_angle(image, (35, 75, 565, 155))
    assert measured is not None and abs(angle + measured) < .3, (angle, measured)
assert straight_ink_angle(np.full_like(ink, 128), (35, 75, 565, 155)) is None

# A second reader may confirm faint print only with two distinct, parallel
# release tracks in one direction. Bright labels never enter this fallback.
from unittest.mock import patch
from scan_disc_baseline import faint_track_turn, release_track

track_names = ['Winter Journey (Radio Version)', 'Through the Morning']
assert release_track('Winter Journey (Radio Version)', track_names) == track_names[0]
assert release_track('rhrough the mnrning', track_names) == track_names[1]
assert release_track('Radio Version', track_names) is None
assert release_track('Through the Morning', ['Through the Morning', 'Through the Morning (Live)']) is None

dark = np.full((1000, 1000, 4), 12, np.uint8)
dark[:, :, 3] = 255
cv2.putText(dark, track_names[0], (225, 300), cv2.FONT_HERSHEY_SIMPLEX, .9, (110, 110, 110, 255), 2)
cv2.putText(dark, track_names[1], (225, 355), cv2.FONT_HERSHEY_SIMPLEX, .9, (110, 110, 110, 255), 2)

def vision_line(text, x0, y0, x1, y1):
    return '0.5\t' + text + '\t' + ';'.join(
        f'{(x - 140) / 720},{1 - (y - 80) / 840}' for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1)))

first = vision_line(track_names[0], 223, 278, 674, 309)
second = vision_line(track_names[1], 223, 333, 568, 364)
input_disc = cv2.rotate(dark, cv2.ROTATE_90_COUNTERCLOCKWISE)
terms = ['Sample Artist', 'A release', *track_names]
for readings, expected in (([[], [first, second], [], []], True),
                           ([[], [first], [], []], False),
                           ([[], [first, second], [], [first, second]], False),
                           ([[], None, [], []], False)):
    with patch('scan_disc_baseline.fast_vision_rows', side_effect=readings):
        with patch('scan_disc_baseline.straight_ink_angle', return_value=0.6):
            got = faint_track_turn(input_disc, terms)
    assert (got is not None) == expected, got
    if expected:
        assert got == (89.4, track_names), got

with patch('scan_disc_baseline.fast_vision_rows', side_effect=[[], [first, second], [], []]):
    with patch('scan_disc_baseline.straight_ink_angle', side_effect=[-.5, .5]):
        assert faint_track_turn(input_disc, terms) is None

with patch('scan_disc_baseline.fast_vision_rows') as read:
    assert faint_track_turn(np.full_like(input_disc, 200), terms) is None
    read.assert_not_called()


# Photo alignment already establishes the direction; refine only from
# matching tracks, even if axis-aligned OCR boxes touch after rotation.
tilted_dark = cv2.warpAffine(dark, cv2.getRotationMatrix2D((500, 500), -2, 1),
                             (1000, 1000), borderMode=cv2.BORDER_REPLICATE)
touching = [vision_line(track_names[0], 223, 269, 674, 324),
            vision_line(track_names[1], 223, 322, 568, 376)]
with patch('scan_disc_baseline.fast_vision_rows', return_value=touching) as read:
    result = faint_track_turn(tilted_dark, terms, photo_aligned=True)
    assert result is not None and abs(result[0]+2) < .3, result
    read.assert_called_once()
with patch('scan_disc_baseline.fast_vision_rows', return_value=touching[:1]):
    assert faint_track_turn(tilted_dark, terms, photo_aligned=True) is None


# A small turn needs evidence from separated areas of the print. Several
# edges of the same logo alone cannot override the existing orientation.
from scan_disc_baseline import separated_print_rules

rules = np.full((1200, 1200, 3), 30, dtype=np.uint8)
matrix = cv2.getRotationMatrix2D((600, 600), .48, 1)
for y in (330, 355, 380):
    cv2.rectangle(rules, (410, y), (615, y + 3), (205, 205, 205), -1)
one_area = cv2.warpAffine(rules, matrix, (1200, 1200), borderMode=cv2.BORDER_REPLICATE)
assert separated_print_rules(one_area) is None
cv2.rectangle(rules, (740, 485), (915, 488), (205, 205, 205), -1)
two_areas = cv2.warpAffine(rules, matrix, (1200, 1200), borderMode=cv2.BORDER_REPLICATE)
tilt = separated_print_rules(two_areas)
assert tilt is not None and abs(tilt - .48) < .12, tilt
