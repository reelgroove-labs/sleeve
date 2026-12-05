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
import scan_cd_route
import scan_upright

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

img = np.arange(60*80*3,dtype=np.uint8).reshape(60,80,3)
with patch.object(scan_upright,'read_image',return_value={0:['ANOUK'],90:[],180:[],270:[]}):
    actual, stats = scan_cd_route.opencv_orientation(img,'scan.png','cardsleeve',{},[],600)
    assert stats['verdict']=='DOUBT' and np.array_equal(img,actual)
with patch.object(scan_upright,'read_image',return_value={
        0:['Readable words running along the edge in another direction'],
        90:['This track list contains several readable words','A second line confirms the direction'],
        180:[],270:[]}):
    actual, stats = scan_cd_route.opencv_orientation(img,'scan.png','cardsleeve',{},[],600)
    assert stats['verdict']=='DOUBT' and np.array_equal(img,actual)
actual, stats = scan_cd_route.opencv_orientation(img,'scan.png','cardsleeve',{'rotate':90},[],600)
assert stats['verdict']=='GOOD' and np.array_equal(actual,cv2.rotate(img,cv2.ROTATE_90_CLOCKWISE))
with patch.object(scan_upright,'read_image',side_effect=AssertionError('rotation already chosen')):
    actual, stats = scan_cd_route.opencv_orientation(img,'scan.png','cardsleeve',{'rotate':0},[],600)
    assert stats['verdict']=='GOOD' and np.array_equal(img,actual)
print('CD crop handoff: native pixels and DPI, vinyl isolation, conservative orientation and exact quarter turns.')
