"""Label and vinyl have nearly the same colour: over a quarter of the circumference the paper edge is not visible in
colour (it changes 2.5 mm too early or too late) but it is in texture (smooth paper, grainy vinyl). The texture
edge may confirm those directions when it lies on the colour ellipse; without a texture difference, or with a
texture edge elsewhere, the label stays refused."""
import os, sys, tempfile, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'Resources', 'Tools'))
from PIL import Image
import scan_label
pm = 300 / 25.4; W = H = round(130 * pm); cx = cy = 65 * pm; R = 49.6 * pm
yy, xx = np.mgrid[:H, :W].astype(np.float32); r = np.hypot(xx - cx, yy - cy); ang = np.degrees(np.arctan2(yy - cy, xx - cx)) % 360
def make(vinyl_grain=14., grain_from=R):
    rng = np.random.default_rng(7)
    img = np.full((H, W, 3), (205, 120, 45), np.float32)               # orange vinyl
    late = (ang % 90 >= 20) & (ang % 90 < 31.25)                       # on four pieces the colour changes 2.5 mm too late,
    early = (ang % 90 >= 31.25) & (ang % 90 < 42.5)                    # on four others 2.5 mm too early (a quarter together)
    img[r < R] = (225, 150, 80)                                        # slightly lighter orange label
    img[(r >= R) & (r < R + 2.5 * pm) & late] = (225, 150, 80)        # vinyl in label colour up to 2.5 mm outside the edge
    img[(r >= R - 2.5 * pm) & (r < R) & early] = (205, 120, 45)       # paper in vinyl colour from 2.5 mm inside the edge
    img[(r < R - 12 * pm) & (r > R - 14 * pm)] = (40, 40, 40)             # printed ring further inwards
    img[r < 3.6 * pm] = 245
    img += rng.normal(0, 1.2, img.shape)                               # smooth paper
    img[r >= grain_from] += rng.normal(0, vinyl_grain, ((r >= grain_from).sum(), 1))   # grain of the vinyl
    p = os.path.join(tempfile.mkdtemp(), 'label.png'); Image.fromarray(img.clip(0, 255).astype(np.uint8)).save(p, dpi=(300, 300)); return p
lab, facts = scan_label.extract(make(), 300., material_only=True)
assert lab is not None, facts
assert abs(facts['diameter_mm'] - 99.2) < .5, facts
cx_, cy_ = facts['source_label_ellipse'][:2]; assert abs(cx_ - cx) < .3 * pm and abs(cy_ - cy) < .3 * pm, facts
lab2, facts2 = scan_label.extract(make(vinyl_grain=1.2), 300., material_only=True)
assert lab2 is None, facts2
lab3, facts3 = scan_label.extract(make(grain_from=R + 2.5 * pm), 300., material_only=True)
assert lab3 is None, facts3
print('label in the vinyl colour: paper edge confirmed by texture (%.2f mm); without a texture difference, or with a texture edge '
      'next to the colour edge, it stays refused' % facts['diameter_mm'])
