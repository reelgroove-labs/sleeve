"""Vinyl alignment, paper confirmation and sorting must remain evidence based."""
from pathlib import Path
import sys
import cv2 as cv
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'Resources/Tools'))
from scan_label import dark_paper_support, sorting_saturation
from scan_sticker import oversized_probe
from scan_paper_registration import register_paper

# Weak paper-to-vinyl transition, with no printed circle or strong gradient.
dpi = 254
p = dpi/25.4
im = np.full((1100,1100,3),14,np.uint8)
ellipse = (550,550,1000,1000,0.)
assert dark_paper_support(im,ellipse,p)==0
cv.circle(im,(550,550),500,(26,26,26),-1)
assert dark_paper_support(im,ellipse,p)>.9
assert not dark_paper_support(im,(555,550,1000,1000,0.),p)
missing = im.copy()
missing[:120] = 14
assert not dark_paper_support(missing,ellipse,p)
ring = np.full_like(im,14)
cv.circle(ring,(550,550),500,(110,110,110),2)
assert not dark_paper_support(ring,ellipse,p)
assert not dark_paper_support(im,(490,550,1000,1000,0.),p)
colors=np.array([[[0,0,2],[9,9,10],[100,80,40],[0,255,255]]],np.uint8)
sat=sorting_saturation(colors)
assert sat[0,:2].max()<=8 and np.array_equal(sat[:,2:],cv.cvtColor(colors,cv.COLOR_BGR2HSV)[:,2:,1])
assert oversized_probe(3600,4000,5000,7100,600)
assert not oversized_probe(1500,3600,5000,7100,600) # can shrink below the threshold
assert not oversized_probe(1200,1200,5000,7100,600)
gray=np.full((640,640),210,np.uint8)
mask=np.ones(gray.shape,bool)
assert register_paper(gray,gray,mask,vinyl_tile=True,faint_print=True) is None
print('Faint label, missing sectors, circle drift, printed ring, saturation, sticker margins and blank paper OK')
