"""White scan backing versus a genuine reflection in the sticker stock."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Resources' / 'Tools'))
from scan_sticker import round_rect_mask, trim_white_fringe

radius = 45
base = round_rect_mask(750, 360, radius)
def trial(stock, mark, outside=238):
    image = np.full((*base.shape, 3), stock, dtype=np.uint8)
    image[base == 0] = outside
    image[mark] = 235
    mask = base.copy()
    prior = image.copy()
    count = trim_white_fringe(image, mask, radius, 24)
    assert np.array_equal(image, prior)
    assert count == np.count_nonzero(mask!=base)
    assert np.all(mask <= base)
    assert np.array_equal(mask[6:-6, 6:-6],base[6:-6]) or np.all(mask[20:-20,20:-20]==255)
    return mask

long = np.s_[:2,330:610]
short = np.s_[:6,540:558]
foil = (65,120,165)
a = trial(foil,long)
assert np.all((a[:,70:-70]>=128).argmax(0)==3)
assert np.array_equal(trial(foil,short),base)
assert np.array_equal(trial(foil,long,outside=25),base)
assert np.array_equal(trial(foil,np.s_[2:5,300:640]),base)
assert np.array_equal(trial(foil,np.s_[:8,330:610]),base)
b = trial(35,np.s_[:1,40:51])
assert np.all(b[0,40:51]==0)
assert np.array_equal(b[:,75:],base[:,75:])
print('PASS: sticker sides, curved shoulder, foil reflection, internal line and dark backing')
