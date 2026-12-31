"""Partial bore walls can validate a source fit, but never invent a radius."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'Resources/Tools'))
from scan_spindle_overlap import corroborate_visible_rim

def views(dpi, diameter):
    pm=dpi/25.4
    length=round(12.2*pm)
    y,x=(np.indices((length,length))-(length-1)/2)/pm
    hole=np.hypot(x-.1,y+.14)<diameter/2
    tiles=[]
    for a in np.arange(5)*1.25:
        visible=x*np.cos(a)+y*np.sin(a)<1.9
        lightness=np.uint8(np.where(hole,np.where(visible,220,12),52))
        tiles.append(np.dstack((lightness,*[np.full_like(lightness,128)]*2)))
    return tiles

for dpi in (300,600,1200):
    for diameter in (7.12,7.53):
        tiles=views(dpi,diameter)
        result=corroborate_visible_rim(tiles,dpi,diameter)
        assert result is not None, (dpi,diameter)
        x,y,r,coverage=result
        assert np.hypot(x-.1,y+.14)<.08 and r*2==diameter and coverage>=.75
        assert corroborate_visible_rim(tiles,dpi,diameter+.65) is None
        assert corroborate_visible_rim(tiles[:3],dpi,diameter) is None
        assert corroborate_visible_rim([tiles[0]]*5,dpi,diameter) is None
        assert corroborate_visible_rim([np.full_like(tiles[0],n) for n in range(5)],dpi,diameter) is None
print('Partial rims, conflicting sizes, missing evidence, repeated and blank scans passed')
