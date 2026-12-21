"""The edition photo gives direction, and a complete printed title can confirm its tilt."""
from pathlib import Path
import sys
from unittest.mock import patch

import cv2 as cv
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'Resources/Tools'))
from scan_disc_baseline import photo_title_baseline

size=1600
part=np.full((size,size,3),(72,28,140),np.uint8)
cv.putText(part,'Find the Morning Light',(395,355),cv.FONT_HERSHEY_SIMPLEX,2.1,(182,179,174),4,cv.LINE_AA)
rotation=cv.getRotationMatrix2D((size/2,size/2),-10.,1)
part=cv.warpAffine(part,rotation,(size,size),borderValue=(72,28,140))

result=photo_title_baseline(part,['Example Artist','Find the Morning Light'])
assert result is not None and abs(result+10)<.35,result
with patch('scan_disc_baseline.fast_vision_rows',return_value=[]):
    assert photo_title_baseline(part,['Example Artist','Find the Morning Light']) is None

print('Confirmed a 10° photo error from the full printed title and rejected absent evidence.')
