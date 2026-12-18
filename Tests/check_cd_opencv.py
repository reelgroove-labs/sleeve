"""Contract checks for the CD-only crop handoff and Sleeve orientation."""
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'Resources/Tools'))
import scan_cd_opencv

raw = (np.arange(24*20*4,dtype=np.uint16).reshape(24,20,4)*61)
raw[:4,:,3] = 0
with tempfile.TemporaryDirectory() as work:
    path = Path(work)/'crop.png'
    scan_cd_opencv.write_png(path,raw,600)
    assert np.array_equal(cv2.imread(str(path),cv2.IMREAD_UNCHANGED),raw)
    with Image.open(path) as image:
        assert abs(image.info['dpi'][0]-600) < .02

disc = np.zeros((40,42,4),np.uint16)
disc[:,:,:3] = 55000
cv2.circle(disc,(20,20),15,(55000,55000,55000,65535),-1)
spun = scan_cd_opencv.rotate_disc(disc,23.5)
assert spun.dtype == np.uint16 and spun.shape[:2] == (35,35)
assert (spun[spun[:,:,3] == 0,:3] == 0).all()
assert spun[spun.shape[0]//2,spun.shape[1]//2].tolist()==[55000,55000,55000,65535]

with patch.object(cv2,'imread',side_effect=AssertionError('unexpected crop attempt')):
    assert scan_cd_opencv.crop('never-opened.tif','front','vinyl',600) is None
    assert scan_cd_opencv.crop('never-opened.tif','front','cd-digipak',600) is None

card = np.zeros((1200,1200,3), np.uint8)
with patch.object(cv2,'imread',return_value=card), \
     patch('kartonnen_single.crop_card',return_value=(card,{})) as cut:
    result, kind = scan_cd_opencv.crop('card.tif','insert','cd-cardsleeve',254)
    assert result is card and kind == 'cardsleeve'
    cut.assert_called_once_with(card,254,.5,notes=[])

def card_with_shadow(source, dpi, margin, *, notes):
    notes.append('shadow at the end of the printed line')
    return card, {}

with patch.object(cv2, 'imread', return_value=card), patch('kartonnen_single.crop_card', card_with_shadow):
    _, kind, notes = scan_cd_opencv.crop('card.tif', 'back', 'cd-cardsleeve', 254)
    assert kind == 'cardsleeve' and notes == ['shadow at the end of the printed line']
# A failed or dimensionally invalid maxi guess must still allow jewelcase
# paper, and an ambiguous paper edge must remain on the existing route.
for part in ('front', 'insert', 'back', 'inlay', 'booklet_01'):
    with patch.object(cv2,'imread',return_value=card), \
         patch.object(scan_cd_opencv,'crop_maxi',side_effect=ValueError('not a maxi')), \
         patch('jewelcase_uitsnijden.crop_paper_with_edge_check',return_value=(card, [])) as cut:
        assert scan_cd_opencv.crop('jewel.tif',part,'cd',254)[1] == 'jewelcase paper'
        cut.assert_called_once_with(card,254,.5)
with patch.object(cv2,'imread',return_value=card), \
     patch.object(scan_cd_opencv,'crop_maxi',return_value=(card,'maxi front')), \
     patch('jewelcase_uitsnijden.crop_paper_with_edge_check') as cut:
    assert scan_cd_opencv.crop('maxi.tif','front','cd',254)[1] == 'maxi front'
    cut.assert_not_called()
with patch.object(cv2,'imread',return_value=card), \
     patch.object(scan_cd_opencv,'crop_maxi',return_value=None), \
     patch('jewelcase_uitsnijden.crop_paper_with_edge_check',side_effect=ValueError('no reliable edge')):
    assert scan_cd_opencv.crop('promo.tif','front','cd',254) is None
# A dark printed rectangle can be mistaken for the edge of pale paper.
# The same artwork on a visibly different backing should produce no warning.
pale_scan = np.full((1600, 1600, 3), 245, dtype=np.uint8)
pale_scan[200:1400, 200:1400] = 241
pale_scan[230:1370, 230:1370] = (50, 65, 56)
contrast_scan = pale_scan.copy()
contrast_scan[:200] = contrast_scan[1400:] = 190
contrast_scan[:, :200] = contrast_scan[:, 1400:] = 190
for scan, expected_size, expected_notes in ((pale_scan, 1131, 5), (contrast_scan, 1191, 0)):
    with patch.object(cv2, 'imread', return_value=scan):
        image, backend, *notes = scan_cd_opencv.crop('jewel.tif', 'front', 'cd', 254)
    assert backend == 'jewelcase paper' and image.shape[:2] == (expected_size,) * 2
    assert len(notes[0] if notes else []) == expected_notes

# With even less contrast the outer line is below the detector's threshold,
# but a front of this size still needs review.
pale_scan[pale_scan == 241] = 243
with patch.object(cv2, 'imread', return_value=pale_scan):
    image, backend, notes = scan_cd_opencv.crop('jewel.tif', 'front', 'cd', 254)
assert len(notes) == 1 and 'shorter than 115 mm' in notes[0]

# The artwork can yield a plausible booklet size even when small printed
# details sit outside it. Scattered specks on the glass are insufficient evidence.
nearly_white = np.full((1600, 1600, 3), 245, dtype=np.uint8)
nearly_white[200:1400, 200:1400] = 243
nearly_white[215:1385, 215:1385] = (50, 65, 56)
cv2.circle(nearly_white, (500, 177), 1, (20, 20, 20), -1)
cv2.circle(nearly_white, (167, 800), 1, (20, 20, 20), -1)
with patch.object(cv2, 'imread', return_value=nearly_white):
    image, backend, *notes = scan_cd_opencv.crop('jewel.tif', 'front', 'cd', 254)
assert image.shape[:2] == (1159, 1159) and not notes
for position in ((800, 207), (207, 800), (1392, 800), (800, 1392)):
    cv2.circle(nearly_white, position, 1, (20, 30, 225), -1)
with patch.object(cv2, 'imread', return_value=nearly_white):
    image, backend, *notes = scan_cd_opencv.crop('jewel.tif', 'front', 'cd', 254)
assert image.shape[:2] == (1190, 1190) and not notes
red = (image[:, :, 2] > 175) & (image[:, :, 0] < 65)
assert all(edge.any() for edge in (red[:5], red[-5:], red[:, :5], red[:, -5:]))
# The same loss can occur close to the corners rather than at edge middles.
corner_marks = nearly_white.copy()
corner_marks[(corner_marks[:, :, 2] > 175) & (corner_marks[:, :, 0] < 65)] = 243
for position in ((220, 207), (1392, 220), (1379, 1392), (207, 1379)):
    cv2.circle(corner_marks, position, 1, (20, 30, 225), -1)
with patch.object(cv2, 'imread', return_value=corner_marks):
    image, backend, *notes = scan_cd_opencv.crop('jewel.tif', 'front', 'cd', 254)
assert image.shape[:2] == (1190, 1190) and not notes
red = (image[:, :, 2] > 175) & (image[:, :, 0] < 65)
assert all(edge.any() for edge in (red[:5], red[-5:], red[:, :5], red[:, -5:]))

# A second physical contour is insufficient when the proposed inset would
# still cut the detected marks.
edge_marks = nearly_white.copy()
edge_marks[(edge_marks[:, :, 2] > 175) & (edge_marks[:, :, 0] < 65)] = 243
for position in ((800, 202), (202, 800), (1397, 800), (800, 1397)):
    cv2.circle(edge_marks, position, 1, (20, 30, 225), -1)
with patch.object(cv2, 'imread', return_value=edge_marks):
    image, backend, notes = scan_cd_opencv.crop('jewel.tif', 'front', 'cd', 254)
assert image.shape[:2] == (1159, 1159)
assert len(notes) == 4 and all('possible printed marks' in note for note in notes)

# Without a separately measurable boundary, keep the warning and original cut.
nearly_white[nearly_white == 243] = 245
with patch.object(cv2, 'imread', return_value=nearly_white):
    image, backend, notes = scan_cd_opencv.crop('jewel.tif', 'front', 'cd', 254)
assert max(image.shape[:2]) < 1170, image.shape
assert len(notes) == 4 and all('possible printed marks' in note for note in notes)

# Dark tray stock reaching the right scan edge. The bright printed line
# inside the right spine must not substitute for the missing outer edge.
from jewelcase_uitsnijden import crop_tight_tray_card
tray_scan = np.full((1250, 1550, 3), 248, dtype=np.uint8)
tray_scan[25:1225, 25:] = (65, 75, 85)
tray_scan[60:1190, 1508:1515] = (230, 240, 240)
tray, uncertain = crop_tight_tray_card(tray_scan, 254)
assert uncertain and np.array_equal(tray[50, -45:], tray_scan[75, -45:])
assert np.any(tray[:, -45:, 0] == 230)

# Three measured paper edges and a fourth extending through the frame.
# Preserve the available scan at that edge and identify the missing measurement.
from jewelcase_uitsnijden import crop_tight_jewel_paper, tight_paper_corners
clipped = np.full((1260,1240,3), 245, np.uint8)
clipped[25:1225,:1200] = (35,75,120)
clipped[60:1180,20:24] = 220
seen = tight_paper_corners(clipped,254,False)
assert seen is not None and seen[1] == [3]
result, notes = crop_tight_jewel_paper(clipped,254,'front')
assert len(notes) == 1 and 'left' in notes[0]
assert np.any(result[result.shape[0]//2,:30,0] == 220)
# A frame with too little evidence cannot establish a full paper crop.
clipped[:25,:1200] = (35,75,120)
assert tight_paper_corners(clipped,254,False) is None

# A visible light tray on neutral backing, slightly rotated in the frame.
paper = np.full((1250,1560,3), 237, np.uint8)
paper[35:1215,30:1530] = (174,203,219)
paper[90:1150,40:47] = (35,60,90)
rotation = cv2.getRotationMatrix2D((780,625),.9,1.)
tilted = cv2.warpAffine(paper,rotation,(1560,1250),borderMode=cv2.BORDER_REPLICATE)
result, notes = crop_tight_jewel_paper(tilted,254,'back')
assert not notes and np.max(np.abs(np.array(result.shape[:2])-[1180,1500])) < 4
assert np.any(result[500,:23,0] < 60)

# Transparent specks at the scan frame must not send an otherwise opaque
# tray card to a crop that can mistake its spines for backing.
tray_rgba = cv2.cvtColor(tilted, cv2.COLOR_BGR2BGRA)
tray_rgba[0, :20, 3] = 0
tray_rgba[-1, -3:, 3] = 127
for part in ('back', 'inlay'):
    with patch.object(cv2, 'imread', return_value=tray_rgba):
        recovered, kind, tray_notes = scan_cd_opencv.crop('tray.png', part, 'cd', 254)
    assert kind == 'jewelcase paper' and not tray_notes
    assert np.array_equal(recovered, result)
with patch.object(cv2, 'imread', return_value=tray_rgba):
    assert scan_cd_opencv.crop('tray.png', 'front', 'cd', 254) is None
tray_rgba[10, 10, 3] = 0
with patch.object(cv2, 'imread', return_value=tray_rgba):
    assert scan_cd_opencv.crop('tray.png', 'back', 'cd', 254) is None
border_corners = np.float32([[3, 10], [1503, 10], [1503, 1190], [3, 1190]])
with patch('jewelcase_uitsnijden.tight_paper_corners', return_value=(border_corners, [], [])):
    assert crop_tight_jewel_paper(tilted, 254, 'back', frame_guard=4) is None

# A light paper edge followed by a dark cast shadow is distinct from a
# printed black band that ends abruptly at the backing.
from jewelcase_uitsnijden import shadow_overhang_insets
shadow_scan = np.full((1300, 1300, 3), 230, np.uint8)
shadow_scan[1233:1268] = np.rint(36+194*np.linspace(0, 1, 35)**1.5).astype(np.uint8)[:, None, None]
transform = np.float64([[1, 0, -50], [0, 1, -50], [0, 0, 1]])
measured = shadow_overhang_insets(shadow_scan, transform, (1200, 1200), 600, [])
assert measured[:2] == [0, 0] and 27 <= measured[2] <= 31 and measured[3] == 0, measured
assert shadow_overhang_insets(shadow_scan, transform, (1200, 1200), 600, [2]) == [0, 0, 0, 0]
shadow_scan[1233:1268] = 36
assert shadow_overhang_insets(shadow_scan, transform, (1200, 1200), 600, []) == [0, 0, 0, 0]

# An unresolved line with scanner backing still present at the frame is not
# a clipped original. Let the standard crop inspect the shadow and paper.
with patch('jewelcase_uitsnijden._parallel_frame_edge',
           side_effect=[None, (0,29), (0,34), (0,29)]):
    assert tight_paper_corners(paper,254,True) is None

# An open booklet can cast a broad shadow at the fold. Local samples refine
# the guide from the opposite edge, while the gradual transition keeps its warning.
from jewelcase_uitsnijden import _refine_parallel_edge
yy, xx = np.ogrid[:180, :1300]
gradient = 180+65/(1+np.exp(-(yy-(53+.025*xx))/4))
band = cv2.cvtColor(np.rint(gradient).astype(np.uint8), cv2.COLOR_GRAY2BGR)
refined, diffuse = _refine_parallel_edge(band, (.035, 41), 600/25.4)
assert diffuse and abs(refined[0]-.025) < .002 and abs(refined[1]-53) < 2

# Dark scanner shadow can be smoother than the card even when their
# median tones are similar. The card edge must have distributed support.
from kartonnen_single import contains_coloured_print, textured_shadow_boundary
scan_band = np.full((154, 1500, 3), 245, np.uint8)
scan_band[32:71] = np.linspace(240, 82, 39).astype(np.uint8)[:, None, None]
scan_band[71:] = (86+(np.arange(1500)%2)*20).astype(np.uint8)[None, :, None]
line, support = textured_shadow_boundary(scan_band, 24)
assert len(support) >= 10 and abs(np.polyval(line, 750)-71) <= 5, line
scan_band[71:, 250:] = 94
assert textured_shadow_boundary(scan_band, 24) is None

# A run of coloured ink between the two edge candidates is not scanner shadow.
outer, inner = (0, 40), (0, 65)
assert not contains_coloured_print(scan_band, outer, inner, 24)
scan_band[47:53, 300:340] = (120, 55, 25)
assert not contains_coloured_print(scan_band, outer, inner, 24)
scan_band[47:53, 300:410] = (120, 55, 25)
assert contains_coloured_print(scan_band, outer, inner, 24)
assert contains_coloured_print(scan_band.astype(np.uint16)*257, outer, inner, 24)

# A pale printed face can lack the coarse texture needed for a dark-card edge.
# Its smooth shadow falls away from the lid, then brightens on the card.
from kartonnen_single import pale_card_shadow, protect_card_lettering
profile = np.interp(np.arange(154), [0, 40, 74, 94, 153], [245, 220, 136, 225, 230])
pale = np.repeat(np.uint8(profile)[:, None, None], 1400, axis=1).repeat(3, axis=2)
coarse = np.array([0., 48.])
surface = pale_card_shadow(pale, 24, coarse)
assert surface is not None and abs(np.polyval(surface[0], 700)-74) < 1
with_ink = pale.copy()
with_ink[54:64, 250:450] = (120, 55, 25)
assert pale_card_shadow(with_ink, 24, coarse) is None
pale[74:] = pale[74]
assert pale_card_shadow(pale, 24, coarse) is None

# A reliably measured earlier surface must win when the regular edge and
# its inset would cut a sustained line of small printed characters.
credits = np.full((154, 1400, 3), 205, np.uint8)
for x in range(40, 1300, 120):
    cv2.putText(credits, 'Credit', (x, 109), cv2.FONT_HERSHEY_SIMPLEX, .7, (35, 35, 35), 1)
regular = np.array([0., 91.])
surface = (np.array([0., 82.]), np.array([[0, 82], [1399, 82]]))
protected = protect_card_lettering(credits, 24, regular, surface, .5)
assert protected is not None and 82 <= np.polyval(protected[0], 700)+12 <= 92
assert protect_card_lettering(credits, 24, np.array([0., 65.]), surface, .5) is None
credits[:, 250:] = 205
assert protect_card_lettering(credits, 24, regular, surface, .5) is None

# A recovered line can also cross an adjacent side. Keep its final two
# strokes without extending a side for an uninterrupted dark stock edge.
from kartonnen_single import terminal_ink_extent
end = np.full((78, 82, 3), 215, np.uint8)
end[:, 69:] = 53
end[26:45, 43:47] = end[26:30, 43:55] = end[26:45, 52:56] = 40
end[23:45, 60:63] = 40
assert terminal_ink_extent(end, 48, 24, 17) == 17
end[:, 40:69] = 215
assert terminal_ink_extent(end, 48, 24, 17) == 0

# The letter and a sustained shadow can reach the same cut. Check the
# diffuse recovery on the glass in the raw scan before reporting the conflict.
from kartonnen_single import scanner_shadow_beyond_cut
source = np.full((1200, 1200, 3), 205, np.uint8)
matrix = np.float64([[1, 0, -60], [0, 1, -60], [0, 0, 1]])
outward = np.interp(np.arange(50), [0, 6, 16, 33, 49], [55, 55, 150, 244, 246])
source[60-np.arange(50)] = np.uint8(outward)[:, None, None]
assert scanner_shadow_beyond_cut(source, matrix, 1000, 0, 24)
assert not scanner_shadow_beyond_cut(source, matrix, 1000, 2, 24)
source[60-np.arange(50)] = np.where(np.arange(50) < 6, 45, 245).astype(np.uint8)[:, None, None]
assert not scanner_shadow_beyond_cut(source, matrix, 1000, 0, 24)  # sharp black stripe on white


# A continuous metallic rim qualifies. A short stroke or a dark band without recovery does not.
from cd_uitsnijden import printed_rim_circle, reflective_rim_inset
tone = np.full((22, 72), 150.)
alpha = np.full_like(tone, 255.)
tone[3:9, 20:34] = 110.
assert reflective_rim_inset(tone, alpha, 600/25.4) == 9
tone[3:9, 26:34] = 150.
assert reflective_rim_inset(tone, alpha, 600/25.4) == 0
tone[3:, 20:34] = 110.
assert reflective_rim_inset(tone, alpha, 600/25.4) == 0

# A light printed field and a broad dark rim with a reflection have
# different centers. Fit the boundary of the field even when the seed is offset.
dpi = 300
ppm = dpi / 25.4
print_center = np.array([748, 753])
print_radius = 58.6 * ppm
y, x = np.ogrid[:1500, :1500]
depth = np.hypot(x - print_center[0], y - print_center[1]) - print_radius
gray = np.select(
    [depth < 0, depth < .35 * ppm, depth < .65 * ppm, depth < 1.6 * ppm],
    [229, 50, 207, 127], default=245,
).astype(np.uint8)
coarse = np.array([751, 750, print_radius + ppm])
fitted = printed_rim_circle(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), coarse, dpi)
assert np.linalg.norm(fitted[:2] - print_center) < .5, fitted
assert print_radius - .25 * ppm < fitted[2] < print_radius, fitted
gray[depth >= 0] = 70
assert printed_rim_circle(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), coarse, dpi) is None
# A laterally displaced pale print can cross the old circle. Keep the
# letters on the tight side and remove the metal on the opposite side.
coarse = np.array([print_center[0] - .8*ppm, print_center[1], print_radius])
gray = np.select([depth < 0, depth < .8*ppm], [231, 110], default=241).astype(np.uint8)
cv2.circle(gray, (int(print_center[0]+print_radius-6), print_center[1]), 2, 45, -1)
fitted = printed_rim_circle(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), coarse, dpi)
assert fitted is not None and np.linalg.norm(fitted[:2]-print_center) < .6, fitted
assert print_radius-.25*ppm < fitted[2] < print_radius
gray[depth >= 0] = 90
assert printed_rim_circle(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), coarse, dpi) is None
# Dark ink ending at bare metal has reversed contrast, followed by a
# brighter reflection. The crop follows the same displaced centre.
gray = np.select([depth < 0, depth < .8*ppm], [17, 100], default=230).astype(np.uint8)
fitted = printed_rim_circle(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), coarse, dpi)
assert fitted is not None and np.linalg.norm(fitted[:2]-print_center) < .6, fitted
gray[depth >= 0] = 100
assert printed_rim_circle(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), coarse, dpi) is None
print('CD crop handoff: native pixels and DPI, vinyl isolation and the cardsleeve insert slot.')

# A pale arc on dark material is safe to remove when the repeated strokes
# of the rim lettering are confined to a distinct band further inside.
from cd_uitsnijden import light_rim_on_black_inset

ppm = 600 / 25.4
no_print = np.full((110, 8640), 16, np.uint8)
no_print[:10, 500:900] = np.arange(32, 22, -1)[:, None]
with_print = no_print.copy()
for x in range(1300, 2300, 200):
    cv2.putText(with_print, 'RIGHTS', (x, 75), cv2.FONT_HERSHEY_SIMPLEX, 1.3, 36, 2, cv2.LINE_AA)
close_print = with_print.copy()
for x in range(1300, 2300, 200):
    cv2.putText(close_print, 'RIGHTS', (x, 32), cv2.FONT_HERSHEY_SIMPLEX, 1.3, 36, 2, cv2.LINE_AA)
short_print = with_print.copy()
cv2.putText(short_print, 'RIGHTS', (7100, 25), cv2.FONT_HERSHEY_SIMPLEX, 1.3, 36, 2, cv2.LINE_AA)
no_rim = with_print.copy()
no_rim[:10] = 16


def light_inset(profile):
    colour = cv2.cvtColor(profile, cv2.COLOR_GRAY2BGR).astype(np.float32)
    return light_rim_on_black_inset(colour, ppm)


assert light_inset(with_print) == 13
assert light_inset(np.roll(with_print, -700, axis=1)) == 13
assert not any(map(light_inset, (no_print, close_print, short_print, no_rim, with_print + 120)))

# A reflected arc can displace the preview fit. The corrected hole must be
# supported around the hub on the original scan, with the old fit retained
# for a genuinely ambiguous second candidate.
from cd_uitsnijden import recover_spindle_wall

hub = np.full((700, 700, 3), 202, np.uint8)
centre = np.array([350., 350.])
wall = np.r_[centre, 177.]
cv2.circle(hub, (350, 350), 177, (40, 40, 40), 5, cv2.LINE_AA)
wrong = np.array([417., 394., 179.])
with patch('cd_uitsnijden.native_hole_wall', return_value=wall):
    repaired, audit = recover_spindle_wall(hub, wrong, centre, 600)
    assert np.array_equal(repaired, wall) and audit['status'] == 'repaired', audit
    unchanged, audit = recover_spindle_wall(hub, wall, centre, 600)
    assert np.array_equal(unchanged, wall) and audit is None
    unchanged, audit = recover_spindle_wall(np.full_like(hub, 202), wrong, centre, 600)
    assert np.array_equal(unchanged, wrong) and audit['status'] == 'conflict'

# A physical notch survives while sub-millimetre fluctuations along the
# straight shelf do not become vertices in the final mask.
sheet = np.full((1290, 1640, 3), 15, np.uint8)
cv2.fillPoly(sheet, [np.array([[40, 67], [370, 67], [390, 47], [1600, 47],
                             [1600, 1247], [390, 1247], [370, 1227], [40, 1227]])],
             (25, 30, 138))
for x in range(500, 1400, 45):
    sheet[45:47, x:x+12] = (25, 30, 138)
cut = scan_cd_opencv.crop_dark_maxi(sheet, 254)
assert cut is not None
alpha = cut[..., 3]
top = (alpha > 127).argmax(axis=0)
assert np.ptp(top[550:1300]) <= 1
assert 16 <= np.median(top[30:230]) - np.median(top[550:1300]) <= 24

# A folded sheet may have two long parallel paper edges that meet in a
# short offset at the crease. A coarse polygon can spread that offset over
# a wide bevel. Correct only where the raw image supports both features.
coarse = np.array([[30, 30], [30, 195], [175, 195], [315, 189],
                   [510, 189], [510, 30]], dtype=np.float32)
pose = np.eye(2, 3)


def folded_source(join, crease):
    canvas = np.full((235, 540, 3), 15, np.uint8)
    paper = np.array([[25, 25], [25, 200], *join, [515, 194], [515, 25]])
    cv2.fillPoly(canvas, [paper], (220, 220, 220))
    if crease:
        cv2.line(canvas, (249, 26), (249, 197), (135, 135, 135), 2)
    return canvas


short_edge = [(247, 200), (251, 194)]
source = folded_source(short_edge, True)
repaired = scan_cd_opencv.refit_folded_joints(source, coarse, 1, pose, 15)
assert np.array_equal(repaired[[0, 1, 2, 5, 6, 7]], coarse)
assert np.allclose(repaired[3:5], [[247, 195], [251, 189]], atol=2), repaired
assert np.array_equal(scan_cd_opencv.refit_folded_joints(source, repaired, 1, pose, 15), repaired)
for ambiguous in (folded_source([(175, 200), (315, 194)], True),
                  folded_source(short_edge, False)):
    assert np.array_equal(scan_cd_opencv.refit_folded_joints(ambiguous, coarse, 1, pose, 15), coarse)

# The upper fold and a reversed contour use the same physical measurements.
reflected = coarse[::-1].copy()
reflected[:, 1] = source.shape[0] - 1 - reflected[:, 1]
upper = scan_cd_opencv.refit_folded_joints(cv2.flip(source, 0), reflected, 1, pose, 15)
expected = repaired[::-1].copy()
expected[:, 1] = source.shape[0] - 1 - expected[:, 1]
assert np.allclose(upper, expected, atol=1), upper

# A compact scan with a scanner border and a light backing can still have
# a measurable dark print boundary distinct from its reflective plastic.
from cd_uitsnijden import dark_print_on_light_backing

ppm = 300 / 25.4
compact = np.full((1570, 1515, 3), 242, np.uint8)
cv2.rectangle(compact, (0, 0), (1514, 12), (30, 30, 30), -1)
center = (762, 772)
for radius, tone in ((60, 135), (58.35, 22), (8.2, 112), (7.5, 238)):
    cv2.circle(compact, center, round(radius*ppm), (tone,)*3, -1, cv2.LINE_AA)
cv2.putText(compact, 'TRACKLIST', (800, 710), 0, 1.8, (220,)*3, 3, cv2.LINE_AA)
rendered = dark_print_on_light_backing(compact, 300)
assert rendered is not None
assert 116 < rendered.shape[1]/ppm < 117.5
assert rendered[rendered.shape[0]//2, rendered.shape[1]//2, 3] == 0
assert np.any((rendered[..., 0] > 200) & (rendered[..., 3] == 255))
ambiguous = compact.copy()
cv2.ellipse(ambiguous, center, (round(58.35*ppm),)*2, 0, 0, 90, (135,)*3, -1)
assert dark_print_on_light_backing(ambiguous, 300) is None

# A pale reflection can be local to a coloured CD. Leave the opposite arc,
# the printed field and the centre opening pixel-identical.
from cd_uitsnijden import trim_pale_arc_on_colour

yy, xx = np.ogrid[:1450,:1450]
distance = np.hypot(xx-725, yy-725)
circle = np.clip(690.5-distance, 0, 1)
circle[distance < 89] = 0
arc_disc = np.full((1450,1450,4), (175, 131, 48, 255), np.uint8)
arc_disc[:,:,3] = np.rint(circle*255).astype(np.uint8)
shine = (distance >= 687) & (yy >= 725+590)
arc_disc[shine,:3] = (214, 219, 225)
original = arc_disc.copy()
assert trim_pale_arc_on_colour(arc_disc,300) > 0
assert np.array_equal(arc_disc[:725],original[:725])
assert np.array_equal(arc_disc[distance<680],original[distance<680])
assert np.array_equal(arc_disc[:,:,:3],original[:,:,:3])
assert arc_disc[1414,725,3] == 0 and original[1414,725,3] == 255

# A hairline on the current cut can still be connected to the plastic in
# the source. A separate printed line and a nearby label stroke must survive.
from cd_uitsnijden import refine_visible_plastic_arc

ppm = 12
centre = 350
radius = 290
yy, xx = np.ogrid[:700, :700]
distance = np.hypot(xx-centre, yy-centre)
alpha = np.rint(255*np.clip(radius+.5-distance, 0, 1)).astype(np.uint8)
before = alpha.copy()
sectors = 24
angles = np.linspace(0, 2*np.pi, sectors*30, endpoint=False)
depths = np.arange(-34, 18)
radial = radius-depths[:, None]
points = np.float32(np.dstack((centre+radial*np.cos(angles), centre-radial*np.sin(angles))))
degrees = np.rad2deg(angles)
shine = (degrees > 190) & (degrees < 245)
printed_line = (degrees > 25) & (degrees < 75)
near_letters = (degrees > 100) & (degrees < 155)
tones = np.full((len(depths), len(angles)), 17, np.float32)
tones[depths < -25] = 235
tones[np.ix_((depths >= -24) & (depths <= 2), shine | near_letters)] = 115
tones[np.ix_((depths >= 0) & (depths <= 2), printed_line)] = 115
tones[np.ix_(depths == 5, near_letters)] = 235
assert refine_visible_plastic_arc(alpha, distance, (centre, centre, radius), points,
                                 tones, tones, 34, ppm, sectors) > 0
direction = np.rad2deg(np.arctan2(centre-yy, xx-centre)) % 360
changed = alpha != before
assert changed.any() and np.all(alpha <= before)
assert np.all((direction[changed] > 180) & (direction[changed] < 255))
assert np.array_equal(alpha[distance < radius-4], before[distance < radius-4])
