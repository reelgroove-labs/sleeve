"""Small scanner-coloured corners require source evidence and a blank strip."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'Resources'/'Tools'))
from scan_jacket_margin import corner_trim, backing
from scan_leaf_orientation import booklet_direction

blank=np.full((640,640,3),245,np.uint8)
swatch=np.array([185,155,165])
assert backing(blank) is None
tone=backing(np.full_like(blank,swatch))
assert np.array_equal(tone,swatch)
palette=[tone,tone]
assert corner_trim(blank,palette,10) is None
assert booklet_direction(blank) is None
for n in range(4):
    a=blank.copy()
    a[:3,:4]=swatch
    a=np.rot90(a,n)
    assert corner_trim(a,[],10) is None
    assert corner_trim(a,[tone],10) is None
    out,record=corner_trim(a,palette,10)
    assert record['pixels']==3 and np.array_equal(out,np.rot90(blank[3:],n))
    a=np.rot90(a,-n)
    a[0,55:58]=0
    a[32:36,1]=0
    assert corner_trim(a,palette,10) is None
    a[:21,:21]=swatch
    assert corner_trim(a,palette,10) is None
print('PASS: all corners, no evidence, dark text, blank and oversized.')

from scan_leaf_transition import transition
band=np.full((110,170,3),255,np.uint8)
band[:50]=swatch
band[50:60]=[205,195,205]
assert transition(band,60,20,False) is not None
band[54:59,75:80]=25
assert transition(band,60,20,False) is None
assert transition(blank[:110,:170],60,20,False) is None
assert transition(blank[:110,:170],60,20,True) is None
fade=blank.copy()
fade[:3,:3]=swatch
fade[:7,0]=[220,210,214]
fade[0,0]=swatch
out,record=corner_trim(fade,palette,12)
assert not np.any(out!=245)
print('PASS: fading fringe, shadow, local ink and absent backing.')
