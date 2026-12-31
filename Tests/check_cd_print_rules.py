"""Printed rules determine slope. Independent reading evidence resolves the direction."""
from pathlib import Path
import sys
from unittest.mock import patch
import cv2 as cv
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'Resources/Tools'))
from scan_disc_baseline import recover_rule_turn, parallel_rule_angle

def turn(src, angle):
    return cv.warpAffine(src, cv.getRotationMatrix2D((600,600),-angle,1), (1200,1200))

page=np.full((1200,1200,4),255,np.uint8)
cv.line(page,(220,410),(450,410),(0,0,0,255),5)
assert parallel_rule_angle(page) is None
for y in (436,492,550):
    cv.line(page,(220,y),(450,y),(0,0,0,255),4)
rows=['0.93\tText 01\tbox','0.91\tMore words\tbox']
for skew in (2.6,-71.8,124.4):
    image=turn(page,skew)
    def render(delta):return turn(page,skew+delta)
    with patch('scan_disc_text_recovery.tesseract_rows',side_effect=[rows,[]] if skew<90 else [[],rows]):
        got=recover_rule_turn(image,render)
        assert got and abs(got[1]+skew)<.16 and got[3]<.18,got and got[1:]
    with patch('scan_disc_text_recovery.tesseract_rows',return_value=rows):
        assert recover_rule_turn(image,render) is None
    with patch('scan_disc_text_recovery.tesseract_rows',side_effect=[rows,[]]):
        assert recover_rule_turn(image,lambda _:image) is None
print('CD rules: tilt, quarter turn, inverted text, ambiguous reading, single line and failed render checked.')

# A reference can be tilted. Require an independent third reading and veto
# equally plausible opposite text. Vertical marks alone are not sufficient.
skew=56.2
image=turn(page,skew)
with patch('scan_disc_text_recovery.tesseract_rows',side_effect=[rows,[]]):
    assert recover_rule_turn(image,render,check_photo=True) is None
with patch('scan_disc_text_recovery.tesseract_rows',side_effect=[rows+['0.94\tCatalogue\tbox'],[]]):
    got=recover_rule_turn(image,render,check_photo=True)
    assert got and abs(got[1]+skew)<.16
assert recover_rule_turn(turn(page,90),render,check_photo=True) is None
print('Photo disagreement checks passed.')
