"""Thin dark line on the cut of a sleeve: remove at most 0.5 mm; print up to the edge and a wide printed border stay."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'Resources', 'Tools'))
import scan_feiten as SF

px_mm = 600 / 25.4
cap = round(SF.EDGE_LINE_MAX_MM * px_mm)


def sheet():
    img = np.full((2400, 2000, 3), 236, np.uint8)
    rng = np.random.default_rng(1)
    return np.clip(img.astype(int) + rng.integers(-3, 4, img.shape), 0, 255).astype(np.uint8)


# 1. wavy dark line of 6-10 px along the whole right side: removed, only on the right, at most 0.5 mm
img = sheet()
for y in range(img.shape[0]):
    wdt = 6 + int(2 + 2 * np.sin(y / 90))
    img[y, -wdt:] = 25
out, cut = SF.trim_dark_edge_lines(img, px_mm)
assert cut[0] == cut[2] == cut[3] == 0, cut
assert 9 <= cut[1] <= cap, cut
assert out[:, -3:].min() > 150, 'line not removed'

# 2. line of 15 px (wider than 0.5 mm): do not cut more than 0.5 mm, at most cap
img = sheet(); img[:, -15:] = 25
_, cut = SF.trim_dark_edge_lines(img, px_mm)
assert cut[1] == 0, cut                                  # median wider than cap: printed border, stays

# 3. black print up to the edge over 8% of the side: stays whole
img = sheet(); img[100:300, -400:] = 20
_, cut = SF.trim_dark_edge_lines(img, px_mm)
assert cut == (0, 0, 0, 0), cut

# 4. wide printed black frame of 3 mm all around: stays whole
img = sheet(); k = round(3 * px_mm)
img[:k] = img[-k:] = 20; img[:, :k] = img[:, -k:] = 20
_, cut = SF.trim_dark_edge_lines(img, px_mm)
assert cut == (0, 0, 0, 0), cut

# 5. clean sleeve: nothing
_, cut = SF.trim_dark_edge_lines(sheet(), px_mm)
assert cut == (0, 0, 0, 0), cut

print('edge line: 5 cases right')
