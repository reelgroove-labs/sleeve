"""A moving highlight requires a quiet margin and a confirmed overlap."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'Resources'/'Tools'))
from scan_vinyl_overlap import dark_fold_trim

ppm=24
w=7200
z=60
x=np.arange(w)
y=np.arange(66)[:,None]
def ridge(offset):
    pos=21+9*np.sin(x/900)+offset
    value=20+105*np.exp(-((y-pos)/3)**2)
    return np.repeat(value.astype(np.uint8)[:,:,None],3,axis=2)
def scan(img):
    return np.pad(img,((z,0),(0,0),(0,0)),constant_values=220)
image=ridge(0)
a=('one',scan(image),x<4350,z)
b=('two',scan(ridge(6)),x>3020,z)
def measure(v,scans=(a,b),length=w+29):
    return dark_fold_trim(v,scans,ppm,length)
assert 34<=measure(image)['pixels']<=38
assert not measure(image,[a])
assert not measure(image,[a,('two',a[1],b[2],z)])
assert not measure(image,[a,('two',b[1],x>4480,z)])
assert not measure(image,length=w)
rule=image.copy()
rule[:]=20
rule[17:21]=125
assert not measure(rule)
for y0 in (5,22,44):
    for color in (160,255,[40,135,55]):
        copy=image.copy()
        copy[y0:y0+12,143:148]=color
        assert not measure(copy), (y0,color)
print('Dark fold, no overlap, fixed line, printed strokes and dimensions passed.')

from PIL import Image
from scan_vinyl_final import residual_fold
cover=Image.new('RGB',(w,w+29),(20,20,20))
cover.paste(Image.fromarray(image))
assert residual_fold(cover,ppm)=='top'
assert residual_fold(cover.crop((0,measure(image)['pixels'],w,w+29)),ppm) is None
cover.paste(Image.fromarray(rule))
assert residual_fold(cover,ppm) is None
