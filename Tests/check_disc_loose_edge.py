"""Record size (0.5.54, 0.5.57). Side A and B of one record are equally large, but one record got 295.1 and 293.4 mm.
The cut was the smallest distance over all directions, and on side B the outer edge lay 1.1-1.3 mm inwards in three
directions. Directions whose outer edge is not on the circle do not count. The inside of the rounded rim is not a
fixed place either: it shines from about 2 mm inside the edge on the light side and from 1 mm on the shadow side.
So the cut lies at a fixed distance inside the measured outer circle. Synthetic: the same record with and without a
1.3 mm dent over 25 degrees, and with shine over 10 or 150 degrees; the cut must stay equal."""
import os, sys, json, math, subprocess, tempfile, numpy as np, cv2
HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'Resources', 'Tools')
DPI = 200; pm = DPI / 25.4; R = 150.2 * pm; N = int(320 * pm)


def disc(notch, shine=0, shadow=False):
    yy, xx = np.mgrid[0:N, 0:N].astype(np.float32); c = N / 2
    d = np.hypot(xx - c, yy - c); ang = (np.degrees(np.arctan2(yy - c, xx - c)) + 360) % 360
    edge = np.full_like(d, R)
    if notch:
        edge[(ang >= 330) & (ang < 355)] = R - 1.3 * pm          # outer edge 1.3 mm inwards here
    img = np.full((N, N, 3), 235, np.float32)                   # white lid
    inside = d < edge
    img[inside] = 40                                            # flat vinyl
    rim = inside & (d > edge - 0.6 * pm)                        # narrow shine on the rounded rim
    img[rim] = 70
    if shadow:                                                  # shadow in the rounded rim, 1.6 to 0.6 mm inside the edge
        img[inside & (d > edge - 1.6 * pm) & (d <= edge - 0.6 * pm)] = 22
    if shine:                                                   # light side: shine from 1.6 to 0.6 mm inside the edge
        img[inside & (d > edge - 1.6 * pm) & (d <= edge - 0.6 * pm) & (ang < shine)] = 170
    img = cv2.GaussianBlur(img, (0, 0), 0.6).astype(np.uint8)
    return img


def cut(img, work, name):
    raw = os.path.join(work, name + '_raw.png'); out = os.path.join(work, name + '_crop.png')
    cv2.imwrite(raw, np.dstack([img, np.full(img.shape[:2], 255, np.uint8)]))
    json.dump({'scale': 1.0, 'dpi': DPI, 'scans': [{'scan': 's.tif', 'corners': [[-60, -60], [N + 60, -60], [N + 60, N + 60], [-60, N + 60]]}]},
              open(raw + '.scans.json', 'w'))
    r = subprocess.run([sys.executable, os.path.join(HERE, 'scan_feiten.py'), raw, 'sidea', '--format', 'vinyl', '--out', out],
                       capture_output=True, text=True)
    f = json.load(open(out + '.feiten.json'))
    assert 'cut_diameter_mm' in f, (r.stdout[-800:], r.stderr[-800:])
    return f['cut_diameter_mm']


work = tempfile.mkdtemp()
plain, dented = cut(disc(False), work, 'plain'), cut(disc(True), work, 'dented')
little, much = cut(disc(False, 10), work, 'little'), cut(disc(False, 150), work, 'much')
assert abs(plain - dented) <= 0.3, f'a dent in 25 degrees of the outer edge changed the cut: {plain} -> {dented} mm'
assert abs(little - much) <= 0.3, f'gloss on more of the edge changed the cut: {little} (10 degrees) -> {much} (150 degrees) mm'
shaded = cut(disc(False, 0, True), work, 'shaded')
# 0.5.57: a shadow in the rim that stays within the 2.75 mm that is removed anyway does not change the cut
assert abs(plain - shaded) <= 0.3, f'shadow in the edge (1 mm) changed the cut: {plain} -> {shaded} mm'
assert abs(plain - (2 * 150.2 - 1.5)) <= 0.4, f'cut not 0.75 mm inside the outer edge: {plain} mm'
print(f'record: cut {plain} mm, with a dent in the outer edge {dented} mm, gloss on 10/150 degrees {little}/{much} mm, shadow in the edge {shaded} mm')
