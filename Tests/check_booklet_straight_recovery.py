"""A straight trim is bounded by the new, independently measured paper."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Resources' / 'Tools'))
from scan_vinyl_booklet import straight_recovery

image = np.full((18, 200, 4), 255, np.uint8)
flat = np.zeros(200, int)
assert not straight_recovery(image, 6, flat, 24)
image[:1,:,3] = 0
image[1:3,:80,3] = 0
image[3,:80,3] = 175
assert straight_recovery(image, 6, flat, 24) == 4
assert not straight_recovery(image, 4, flat, 24)
assert not straight_recovery(image, 6, flat, 12)
assert not straight_recovery(image, 6, flat+1, 24)
image[3,100,3] = 0
assert not straight_recovery(image, 6, flat, 24)
print('PASS: straight extension, no loss beyond verified new rows')

import tempfile
import cv2 as cv
from scan_vinyl_booklet import finish_straight_margin
with tempfile.TemporaryDirectory() as folder:
    path = Path(folder)/'page.png'
    image[3,100,3] = 255
    assert cv.imwrite(str(path), image)
    review = dict(status='unmeasured',repaired=[dict(side='top',pixels=6,kind='original booklet edge recovered')])
    frames = {'tile':np.eye(3).tolist()}
    assert finish_straight_margin(path,review,24,frames) is review
    assert np.array_equal(cv.imread(str(path),-1),image)
    review['status']='verified'
    fixed = finish_straight_margin(path,review,24,frames)
    assert np.array_equal(cv.imread(str(path),-1),image[4:])
    assert fixed['booklet_source_frames']['tile'][1][2]==-4
    assert fixed['repaired'][0]['pixels']==2
    assert finish_straight_margin(path,fixed,24,frames) is fixed
