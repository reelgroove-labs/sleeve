"""Stationary glass contamination, moving vinyl and no clean overlap."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'Resources'/'Tools'))
import numpy as np
from scan_glass_marks import recover

def test_glass_marks():
    rng=np.random.default_rng(42)
    paper=np.full((640,960,3),[26,45,20],np.uint8)
    paper[::6]+=3
    images=[paper[:,x:x+640].copy() for x in (0,182,320)]
    maps=[np.array([[1.,0,x],[0,1,0],[0,0,1]]) for x in (0,182,320)]
    y,x=rng.integers(287,354,(2,180))
    for image in images:
        image[y,x]+=55
    out=np.dstack([paper,np.full(paper.shape[:2],255,np.uint8)])
    out[y,x,:3]+=55
    original=out.copy()
    assert not recover(out,images[:2],maps[:2],12)
    assert not recover(out,images,[maps[0]]*3,12)
    assert not recover(out,[images[0],paper[:,:640],paper[:,:640]],maps,12)
    assert np.array_equal(out,original)
    assert recover(out,images,maps,12)>0
    assert np.array_equal(out[:,:,:3],paper)
    assert np.array_equal(out[:,:,3],original[:,:,3])
    assert not recover(out,images,maps,12)

if __name__=='__main__':
    test_glass_marks()
    print('Glass marks OK')
