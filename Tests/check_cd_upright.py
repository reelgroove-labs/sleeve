"""Stand van cd-onderdelen op feiten (cd-route): barcode/catalogusnummer als bekende tekst, leesbare woorden in
één stand, foto's van andere versies. (Na 0.5.62, 29 nov 2026)"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Resources/Tools'))
import scan_cd_route as R

REL = {'artists': [{'name': 'Anouk'}], 'title': 'Graduated Fool', 'tracklist': [{'title': 'Too Long'}],
       'labels': [{'name': 'EMI', 'catno': '7243 5811702 8'}, {'name': 'Dino Music', 'catno': 'none'}],
       'identifiers': [{'type': 'Barcode', 'value': '7 24358 11702 8'}, {'type': 'Matrix / Runout', 'value': 'X 1'}]}
R.release_data = lambda url: REL

# test_codes_are_known_text: barcode en catalogusnummer van de release tellen als bekende tekst (niet 'none',
# niet de matrix); niet voor de schijf (rand-tekst draait los)
w = R.release_words('https://www.discogs.com/release/9911549')
assert '7 24358 11702 8' in w and '7243 5811702 8' in w and 'none' not in w and 'X 1' not in w, w
assert '7 24358 11702 8' not in R.release_words('https://www.discogs.com/release/9911549', disc=True)

# test_dictionary_words_one_rotation: echte woorden in precies één stand bepalen de stand
lines = {0: ['You', '&I', 'tn(DU]t'], 90: ['20'], 180: ['x] tn (D LO tL<', 'AOA'], 270: []}
assert R.word_orientation(lines) == 0
assert R.word_orientation({0: ['You'], 180: ['Hello']}) is None          # twee standen met woorden: geen feit
assert R.word_orientation({0: ['tn', 'LO'], 180: []}) is None            # geen echt woord: geen feit

# test_other_versions_orientation: geeft de release zelf geen duidelijke foto, dan de foto's van andere versies
import numpy as np, cv2
rng = np.random.default_rng(1)
art = cv2.resize((rng.random((60, 60, 3)) * 255).astype(np.uint8), (600, 600), interpolation=cv2.INTER_NEAREST)
cv2.putText(art, 'ANOUK', (80, 300), cv2.FONT_HERSHEY_SIMPLEX, 4, (255, 255, 255), 12)
scan = cv2.rotate(art, cv2.ROTATE_90_COUNTERCLOCKWISE)                 # onze scan ligt een kwartslag gedraaid
assert R.orient_by_photos(scan, [art])[0] == 90
assert R.orient_by_photos(scan, [cv2.resize(art, (40, 40))]) is None   # te kleine foto: geen feit
calls = []
R.release_photos = lambda url: calls.append('release') or [cv2.resize(art, (40, 40))]
R.version_photos = lambda url: calls.append('versions') or [art]
got = R.discogs_orientation(scan, 'https://www.discogs.com/release/9911549')
assert got and got[0] == 90 and calls == ['release', 'versions'] and got[2] == 'other versions', (got, calls)

# test_cd_version_filter: een cd-versie herkennen aan major_formats (Discogs zet 'CD' niet in 'format'); geen bootleg
assert R.cd_version({'id': 7680168, 'format': 'Album, Copy Protected', 'major_formats': ['CD']})
assert not R.cd_version({'id': 35991697, 'format': 'Album, Unofficial Release', 'major_formats': ['CD']})
assert not R.cd_version({'id': 1, 'format': 'LP, Album', 'major_formats': ['Vinyl']})

# test_disc_text_tilt: de rechte tekstregels op een cd-label liggen horizontaal; hun gezamenlijke hoek is de scheefstand
# (Pretending As Always: ANOUK, titel, ISRC allemaal ±-4,3°). Te weinig of oneens: geen feit.
rows = [('ANOUK', -4.3, .30), ('Pretending As Always 3:50', -4.7, .25), ('Written by Anouk', -4.3, .30),
        ('ISRC: NL-XA9-13-00002', -4.1, .15), ('rand', 12.0, .40)]
assert abs(R.disc_text_tilt(rows) + 4.3) < .3, R.disc_text_tilt(rows)
assert R.disc_text_tilt([('A', -4.3, .3), ('B', 3.0, .3), ('C', 0.0, .3)]) is None        # oneens
assert R.disc_text_tilt([('A', -4.3, .3), ('B', -4.2, .3)]) is None                       # te weinig regels
assert R.disc_text_tilt([('A', .1, .3), ('B', 0, .3), ('C', -.1, .3)]) == 0.0             # al recht: niets doen
# Feet On The Ground NL: hele label op +48,8° (Discogs-foto zelf scheef); rand-tekst (-27°) telt niet mee
fotg = [('NICKY', 49.2, .18), ('MERO', 50.5, .17), ('rand', -27.1, .24), ('Feet On The Ground', 48.4, .28),
        ('Written by', 48.7, .46), ('ISRC', 48.5, .2), ('UPC', 49.1, .18), ('(c) 2014', 48.9, .42)]
assert abs(R.disc_text_tilt(fotg) - 48.8) < .3, R.disc_text_tilt(fotg)
# Hold Me: 4 van 7 regels op ±3°, de rand-tekst (57°) en de grootste regel (-0,7°) wijken af: wel een feit
hold = [('rand', 57.1, .45), ('ANOUK', 3.1, .42), ('UNIVERSAL MUSIC', 3.3, .12), ('Hold Me 3:52', -0.7, .17),
        ('Written', 1.4, .25), ('Published by', 3.1, .43), ('(c) 2015', 3.0, .52)]
assert abs(R.disc_text_tilt(hold) - 3.1) < .3, R.disc_text_tilt(hold)

# test_short_lines_tilt: op een contrastversterkt kanaal leest Vision alleen korte regels (GF cd, koperen tekst naast het
# Copy Control-logo, ±-13°): korte regels tellen dan mee, maar er moeten er minstens 4 het eens zijn
gf = [('Thrp: Cooy', -14.0, .049), ('CREN L E', -13.2, .077), ('a thade', -13.7, .079), ('Pevandursed', -12.5, .066),
      ('moer', -11.3, .065), ('ir etr', -7.9, .091), ('K', 0.0, .031)]
assert R.disc_text_tilt(gf) is None                                     # gewone eis: te kort
assert abs(R.disc_text_tilt(gf, min_width=.04, min_agree=4) + 13.2) < .6, R.disc_text_tilt(gf, min_width=.04, min_agree=4)

# test_rectangle_tilt: zonder bruikbare tekst geeft een gedrukt kadertje (dino music-logo) de scheefstand
img = np.full((1200, 1200, 3), 140, np.uint8)
box = cv2.boxPoints(((600, 800), (240, 90), 12.0)).astype(np.int32)   # 12° met de klok mee (beeldcoördinaten)
cv2.fillPoly(img, [box], (60, 90, 200))
t = R.rect_tilt(img, px_mm=10.0)
assert t is not None and abs(t + 12.0) < 1.0, t                         # y omhoog: -12°
assert R.rect_tilt(np.full((600, 600, 3), 140, np.uint8), px_mm=10.0) is None   # niets: geen feit

# test_remaining_tilt: Feet On The Ground UK stond na het waterpas zetten nog 0,39 graad scheef; minder dan 0,3 blijft staan
assert R.remaining_tilt([.39, .45, .39, .41, .39]) == .39
assert R.remaining_tilt([-.27, -.19, -.27, -.29, -.15]) == 0.0                            # Together Alone IT: zo laten (André 3 dec)
assert R.remaining_tilt([.07, .01, .01, -.53, -.51, .03]) == 0.0                          # regels het oneens
assert R.remaining_tilt([.67]) == 0.0                                                     # te weinig regels
import numpy as _np, cv2 as _cv
_im = _np.full((600, 3000), 255, _np.uint8)
for _x in range(300, 2700, 60):                                                           # blokletters op een regel van +0,4 graad
    _y = 300 - (_x - 1500) * _np.tan(_np.radians(.4))
    _cv.rectangle(_im, (_x, int(round(_y)) - 30), (_x + 35, int(round(_y)) + 30), 0, -1)
assert abs(R.line_slope(_cv.GaussianBlur(_im, (0, 0), 2), (300, 255, 2700, 345)) - .4) < .05
# test_widen_hole: het gat wordt 16,0 mm rond het eigen midden; de rest blijft gelijk
import scan_cd_feiten as _SF
_d = _np.full((1200, 1200, 4), 120, _np.uint8); _d[:, :, 3] = 255 - _SF.soft_disc(1200, 75, 603, 600)
_o = R.widen_hole(_d, 10.0); _ys, _xs = _np.nonzero(_o[:, :, 3] < 128)
assert abs(2 * (len(_xs) / _np.pi) ** .5 - 160) < 1 and abs(_xs.mean() - 603) < 1, (len(_xs), _xs.mean())
assert (_o[:500] == _d[:500]).all()
assert (R.widen_hole(_np.full((1200, 1200, 4), 255, _np.uint8), 10.0) == 255).all()       # geen gat: niets doen
# test_clear_ring: het heldere plastic weg tot aan de bedrukking (hier 0,3 mm naast het midden); drukwerk op het plastic: niets doen
_yy, _xx = _np.mgrid[:1200, :1200]; _q = _np.hypot(_xx - 599.5, _yy - 599.5)
_d = _np.full((1200, 1200, 4), 225, _np.uint8); _d[:, :, 3] = 255 - _SF.soft_disc(1200, 80)
_d[_np.hypot(_xx - 602.5, _yy - 599.5) > 120, :3] = (120, 60, 40)
_d[_np.abs(_q - 100) < 3, :3] = 170                                                        # geperst randje in het plastic: geen drukwerk
_o = R.clear_ring(_d, 10.0); _h = _o[:, :, 3] < 128; _ys, _xs = _np.nonzero(_h)
assert abs(2 * (_h.sum() / _np.pi) ** .5 - 240) < 4 and abs(_xs.mean() - 602.5) < 1.5, (2 * (_h.sum() / _np.pi) ** .5, _xs.mean())
assert (_o[~_h & (_q > 135)] == _d[~_h & (_q > 135)]).all()
_d[580:620, 690:800, :3] = 10                                                              # drukwerk loopt door op het plastic (Girl)
assert (R.clear_ring(_d, 10.0) == _d).all()
# test_levelling_allowed: waterpas zetten mag als de stand vaststaat, of als alleen het waterpas zetten twijfel gaf
# (geen trackregels; of alleen op de titel gezet: Together Alone IT/EMI)
assert R.levelling_allowed({'verdict': 'GOED'}, [])
assert R.levelling_allowed({'verdict': 'TWIJFEL'}, ['which way is up: label text was read, but no track rows could be levelled'])
assert R.levelling_allowed({'verdict': 'TWIJFEL'}, ['which way is up: the label was set straight on the title only (no tracklist read); a title can be printed at an angle'])
assert not R.levelling_allowed({'verdict': 'TWIJFEL'}, ['which way is up: no text could be read clearly'])

# test_version_votes: geen enkele foto haalt 40 punten, maar foto's van verschillende versies zeggen dezelfde kwartslag
# (GF CDX front: 32 en 59 punten op 0 graden) -> die stand; spreekt een foto het tegen, dan niet
import numpy as np
M0 = np.array([[1.0, 0, 0], [0, 1.0, 0]]); M90 = np.array([[0, -1.0, 0], [1.0, 0, 0]])
assert R.vote_orientation([(32, 0, M0, .3), (25, 5, M0, .2), (8, 2, M90, .01)]) == 0
assert R.vote_orientation([(32, 0, M0, .3), (28, 5, M90, .2)]) is None          # oneens
assert R.vote_orientation([(32, 0, M0, .3)]) is None                            # één foto: te weinig
assert R.vote_orientation([(22, 0, M0, .3), (21, 0, M0, .3)]) is None           # zelfde foto telt één keer

# test_card_level: een kaart met vijf lange regels op -0,4° wordt 0,4° gedraaid, met doorzichtige hoeken; recht = niets
import numpy as np, cv2
card = np.full((400, 500, 3), 230, np.uint8)
rows = [('regel', -0.4, .5)] * 6
out, t = R.level_card(card, rows)
assert t == -0.4 and out.shape[2] == 4 and out[0, 0, 3] == 0 and out[200, 250, 3] == 255, (t, out.shape)
same, t0 = R.level_card(card, [('regel', 0.05, .5)] * 6)
assert t0 == 0.0 and same is card
assert R.level_card(card, [('regel', -0.4, .5)] * 3)[1] == 0.0                     # te weinig regels: niets

print('Cd-stand: barcode/catalogusnummer als bekende tekst; echte woorden in één stand; foto’s van andere versies.')

# maxi-single-voorkant: de flapjesrand omsluit de vierkante rand en is ruim 20 mm breder (Together Alone IT, 2 dec)
import scan_cd_route as _R
assert _R.maxi_front_encloses([39.0, 0.5, 123.0, 122.0], [4.0, 1.0, 158.5, 120.5])
assert not _R.maxi_front_encloses([4.0, 1.0, 120.5, 121.0], None)
assert not _R.maxi_front_encloses([39.0, 0.5, 123.0, 122.0], [60.0, 1.0, 158.5, 120.5])   # omsluit niet
assert not _R.maxi_front_encloses([1.0, 1.0, 119.5, 120.0], [1.0, 1.0, 130.0, 120.0])      # niet 20 mm breder
print('Maxi-voorkant met flapje op feiten.')

# kaart recht op de rechte lijnen van een gedrukt kader (New Day-front, 2 dec): draai een kader 0,6 graden, zet het terug
import numpy as _np, cv2 as _cv2
_k = _np.full((1000, 1000, 3), 230, _np.uint8); _cv2.rectangle(_k, (120, 120), (880, 880), (60, 60, 200), 6)
_M = _cv2.getRotationMatrix2D((500, 500), 0.6, 1.0); _s = _cv2.warpAffine(_k, _M, (1000, 1000), borderValue=(230, 230, 230))
_t = _R.frame_tilt(_s); assert _t is not None and abs(abs(_t) - .6) < .15, _t
_b, _t2 = _R.level_on_frame(_s); _r = _R.frame_tilt(_b[:, :, :3])
assert _r is None or abs(_r) < .15, _r
assert _R.frame_tilt(_k) is None or abs(_R.frame_tilt(_k)) < .15
print('Kaart recht op een gedrukt kader.')

# artiest en titel (twee regels) bepalen de stand van een cd zonder tracklist (Together Alone EMI-album, 2 dec)
assert _R.title_lines(['direction from the title (2 lines)', 'level: largest text', 'title only']) == 2
assert _R.title_lines(['direction from the title (1 lines)', 'title only']) == 1
assert _R.title_lines(['level: none']) == 0
print('Cd-stand op artiest en titel.')

# rechtzetten snijdt geen karton af: alle ondoorzichtige pixels blijven (André 2 dec)
_card = _np.full((400, 300, 3), 200, _np.uint8)
_r = _R.rotate_keep_all(_card, 0.5)
assert _r.shape[0] > 400 and _r.shape[1] > 300 and abs(int((_r[:, :, 3] > 127).sum()) - 120000) < 1500, (_r.shape, int((_r[:, :, 3] > 127).sum()))
print('Rechtzetten houdt de hele kaart.')
