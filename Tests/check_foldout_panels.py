"""Only a confirmed fold can create overlapping-free, exact panel crops."""
from pathlib import Path
import sys
import tempfile

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Resources/Tools'))
from scan_foldout_panels import export, measured_seam

ppm = 24
x = np.arange(145)
crease = np.clip(40 + 55*np.exp(-.5*((x-74)/4)**2), 0, 255).astype(np.uint8)
printed = np.where(abs(x-74) <= 5, 95, 40).astype(np.uint8)
def paper(profile):
    return np.broadcast_to(profile[None, :, None], (360, len(x), 3)).copy()

cut = measured_seam(paper(crease), ppm)
assert cut is not None and abs(cut-74) <= 1
assert measured_seam(paper(printed), ppm) is None
broken = paper(crease)
broken[120:240] = 40
assert measured_seam(broken, ppm) is None

with tempfile.TemporaryDirectory() as work:
    raster = np.arange(80*160*4, dtype=np.uint8).reshape((80,160,4))
    source = Path(work)/'cover_outside.png'
    Image.fromarray(raster).save(source, dpi=(600, 600))
    for front_left in (True, False):
        panels = export(source, {'column': 91, 'front_left': front_left})
        assert [p['part'] for p in panels] == ['front', 'insert']
        left_right = panels if front_left else panels[::-1]
        images = [Image.open(p['path']) for p in left_right]
        assert all(abs(im.info['dpi'][0]-600) < .1 for im in images)
        assert np.array_equal(np.concatenate([np.asarray(im) for im in images], axis=1), raster)
        assert export(source, {'column': 91, 'front_left': front_left}) == []
        for im, p in zip(images, left_right):
            im.close()
            Path(p['path']).unlink()

print('Foldout: shaded crease, printed line, missing fold and pixel-exact panel exports.')

from scan_foldout_panels import insert_fold_lip
strip = paper(crease)
trim = insert_fold_lip(strip, 74, True, ppm)
assert 3 <= trim <= 12
assert insert_fold_lip(strip[:, ::-1], strip.shape[1]-74, False, ppm) == trim
strip[150:185, 74:77] = (230, 15, 80)
assert insert_fold_lip(strip, 74, True, ppm) == 0

from scan_foldout_panels import insert_bottom_line
alpha = np.full((300, 1000), 255, np.uint8)
alpha[-8:, 190:] = 0
raw = np.full((100, 1000, 3), 24, np.uint8)
raw[94:] = 242
assert insert_bottom_line(alpha, raw, 210, ppm) is not None
raw[86:, 190:] = 242
assert insert_bottom_line(alpha, raw, 210, ppm) is None
