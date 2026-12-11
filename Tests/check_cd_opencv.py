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
    cut.assert_called_once_with(card,254,.5)
# A failed or dimensionally invalid maxi guess must still allow jewelcase
# paper, and an ambiguous paper edge must remain on the existing route.
for part in ('front', 'insert', 'back', 'inlay', 'booklet_01'):
    with patch.object(cv2,'imread',return_value=card), \
         patch.object(scan_cd_opencv,'crop_maxi',side_effect=ValueError('not a maxi')), \
         patch('jewelcase_uitsnijden.crop_paper',return_value=card) as cut:
        assert scan_cd_opencv.crop('jewel.tif',part,'cd',254)[1] == 'jewelcase paper'
        cut.assert_called_once_with(card,254,.5)
with patch.object(cv2,'imread',return_value=card), \
     patch.object(scan_cd_opencv,'crop_maxi',return_value=(card,'maxi front')), \
     patch('jewelcase_uitsnijden.crop_paper') as cut:
    assert scan_cd_opencv.crop('maxi.tif','front','cd',254)[1] == 'maxi front'
    cut.assert_not_called()
with patch.object(cv2,'imread',return_value=card), \
     patch.object(scan_cd_opencv,'crop_maxi',return_value=None), \
     patch('jewelcase_uitsnijden.crop_paper',side_effect=ValueError('no reliable edge')):
    assert scan_cd_opencv.crop('promo.tif','front','cd',254) is None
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
print('CD crop handoff: native pixels and DPI, vinyl isolation and the cardsleeve insert slot.')
