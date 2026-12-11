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
