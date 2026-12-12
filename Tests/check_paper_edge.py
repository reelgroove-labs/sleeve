"""Paper along the cut: a very faint border (below 20 levels) is not visible and only gives a note; a clear strip (20
or more) still gives doubt. Booklets with 9-14 levels were called negligible by the owner; a real strip measured
40."""
import os, sys, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'Resources', 'Tools'))
import scan_facts as SF
px_mm = 600 / 25.4
def page(depth):
    img = np.full((1800, 1800, 3), 252, np.uint8)
    rng = np.random.default_rng(1); img = np.clip(img.astype(np.int16) + rng.integers(-2, 3, img.shape), 0, 255).astype(np.uint8)
    band = round(.8 * px_mm) + 1; img[:, -band:] = 252 - depth       # right edge 0.8 mm darker
    return img
for depth, expect in ((12, 'GOOD'), (30, 'DOUBT')):
    r = {'verdict': 'GOOD', 'why': []}
    SF.report_vinyl_edge_tone(r, page(depth), px_mm, False)
    assert r['verdict'] == expect, (depth, r)
    if expect == 'GOOD':
        assert r.get('paper_edge_faint') and 'not visible' in r.get('applied', ''), r
    else:
        assert any(w.startswith('paper tone near the cut') for w in r['why']), r
r = {'verdict': 'GOOD', 'why': []}; SF.report_vinyl_edge_tone(r, page(0), px_mm, False)
assert r['verdict'] == 'GOOD' and not r.get('paper_edge_faint'), r
print('paper edge: light rim (12) GOOD with a note, strip (30) DOUBT, clean paper nothing')

# A missing row on the export fringe can be trimmed. An interior hole
# must stay a failure, even when the same image has an uncovered fringe.
coverage = np.ones((80, 100), dtype=bool)
coverage[-1, 10:40] = False
assert SF.trim_unscanned_fringe(coverage, 2) == (0, 0, 1, 0)
coverage[50, 50] = False
assert SF.trim_unscanned_fringe(coverage, 2) == (0, 0, 0, 0)

# Native-resolution vinyl needs Lab only in the measured rim bands.
from unittest.mock import patch
wide = np.full((420, 820, 3), (90, 146, 180), np.uint8)
wide[:, -9:] = 40
with patch.object(SF.cv2, 'cvtColor', wraps=SF.cv2.cvtColor) as convert:
    crop, trim = SF.trim_edge_lines(wide, 1200 / 25.4, None)
    assert trim == (0, 9, 0, 0) and np.array_equal(crop, wide[:, :-9])
    assert all(call.args[0].shape[0] <= 190 for call in convert.call_args_list)
