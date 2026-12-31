"""Small source-backed corrections must fail closed on missing evidence."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'Resources'/'Tools'))
from scan_jacket_margin import corner_mattes
from scan_leaf_transition import dark_margin
from scan_facts_route import pale_spindle_rim

tone=np.array([185,155,165],np.uint8)
im=np.full((1000,1000,3),245,np.uint8)
im[:12,:24]=tone
strip=np.vstack([np.tile(tone,(32,180,1)),im[:60,:180]])
sources=[[(strip,np.ones(180,bool),32)],[],[],[]]
assert not corner_mattes(im,[tone,tone],[[],[],[],[]],20)
assert not corner_mattes(im,[],sources,20)
[(turn,alpha)]=corner_mattes(im,[tone,tone],sources,20)
assert turn==0 and not alpha[0,0] and alpha[20,30]==255
im[4:7,5:7]=0
assert not corner_mattes(im,[tone,tone],sources,20)

a=np.full((100,100,3),25,np.uint8)
a[:53]=tone
b=a.copy()
b[51:53]=30
saved=a[60:80]
assert dark_margin([a,b],saved,60,20)
assert not dark_margin([a],saved,60,20)
b[65:69]=210
assert not dark_margin([a,b],saved,60,20)

y,x=np.indices((240,240))
r=np.hypot(x-120,y-120)
img=np.full((240,240,3),235,np.uint8)
prior=[120,120,84,.8]
assert pale_spindle_rim(img,prior,24) is None
img[abs(r-87)<1]=65
fixed=pale_spindle_rim(img,prior,24)
assert fixed and abs(fixed[2]-87)<1
img[:120]=235
assert pale_spindle_rim(img,prior,24) is None
print('PASS: overlap, missing evidence, corner ink, partial and complete rim')

# A short grey cast at a white corner can accompany the violet backing.
im[:30,:30]=245
im[:7,:19]=155
im[:7,:8]=tone
strip[:32]=tone
strip[32:]=im[:60,:180]
[(turn,alpha)]=corner_mattes(im,[tone,tone],sources,20)
assert alpha[3,14]==0 and alpha[11,14]==255
im[4,14]=25
checked=corner_mattes(im,[tone,tone],sources,20)
assert not checked or checked[0][1][4,14]==255
print('PASS: compact cast, adjacent blank stock and dark ink')
