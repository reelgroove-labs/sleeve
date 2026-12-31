"""A shadow across a bright, partly exposed opening can bias a circular cut."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'Resources/Tools'))
from scan_label import exposed_opening

def test_backing():
    for dpi in (300,600,1200):
        pm=dpi/25.4
        size=round(13*pm)
        y,x=(np.indices((size,size))-size/2)/pm
        centre=size/2
        for sign in (-1,1):
            # Asymmetric shadow; edge outside the old circle on one side.
            hole=np.hypot(x,y-sign*.29)<3.71
            light=220-200*np.clip((sign*y-1.6)/1.2,0,1)
            raw=np.uint8(np.repeat(np.where(hole,light,40)[:,:,None],3,axis=2))
            initial=(centre,centre,3.5*pm)
            fit=exposed_opening(raw,initial,pm)
            assert fit is not None, (dpi,sign)
            assert np.linalg.norm(np.array(fit)-[centre,centre+sign*.29*pm,3.71*pm])<.08*pm
            assert exposed_opening(raw,fit,pm) is None
            assert exposed_opening(np.full_like(raw,70),initial,pm) is None
            ambiguous=raw.copy()
            ambiguous[:,:int(centre+.5*pm)]=40
            assert exposed_opening(ambiguous,initial,pm) is None

if __name__=='__main__':
    test_backing()
    print('Shadowed, corrected, blank and ambiguous spindle checks passed')
