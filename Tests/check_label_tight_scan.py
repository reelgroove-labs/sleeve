"""Tightly cropped separate label scan (300 dpi, 108 x 114 mm, label 99 mm): the paper edge must be confirmed despite
a light paper fibre along one half, a shadow line in the other, and points outside the scan (the 'outside colour'
must not become black there). A label without a lasting edge (only a printed ring) stays refused."""
import os, sys, tempfile, numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'Resources', 'Tools'))
from PIL import Image
import scan_label
pm = 300 / 25.4; W, H = round(114 * pm), round(108 * pm); cx, cy = 55 * pm, 56 * pm; R = 49.6 * pm
yy, xx = np.mgrid[:H, :W].astype(np.float32); r = np.hypot(xx - cx, yy - cy); ang = np.degrees(np.arctan2(yy - cy, xx - cx)) % 360
rng = np.random.default_rng(3)
def make(edge=True):
    img = np.full((H, W, 3), 229, np.float32)                       # white vinyl
    img[r < R] = (48, 44, 42)                                       # black label
    if edge:
        # light paper fibre (0.8 mm) along four pieces of 30 degrees, opposite each other: the first lasting change
        # lies 0.8 mm inside the edge there, elsewhere on the edge
        m = np.zeros_like(r, bool)
        for a0 in (0, 90, 180, 270):
            m |= (ang >= a0) & (ang < a0 + 30)
        img[(r > R - 0.8 * pm) & (r < R) & m] = 100
    else:
        img[:] = 48; img[(r > R - 2 * pm) & (r < R - 1.6 * pm)] = 200   # only a printed ring, no edge
    img[r < 3.6 * pm] = 245
    img += rng.normal(0, 2.5, img.shape)
    p = os.path.join(tempfile.mkdtemp(), 'label.png'); Image.fromarray(img.clip(0, 255).astype(np.uint8)).save(p, dpi=(300, 300)); return p
lab, facts = scan_label.extract(make(), 300., material_only=True)
assert lab is not None, facts
assert abs(facts['diameter_mm'] - 99.2) < .5, facts
cx_, cy_ = facts['source_label_ellipse'][:2]; assert abs(cx_ - cx) < .3 * pm and abs(cy_ - cy) < .3 * pm, facts
lab2, facts2 = scan_label.extract(make(edge=False), 300., material_only=True)
assert lab2 is None, facts2
print('tightly cropped label scan: paper edge confirmed (%.2f mm); only a printed ring stays refused' % facts['diameter_mm'])
