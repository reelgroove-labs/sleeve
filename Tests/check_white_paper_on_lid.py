"""White paper on the white lid (0.5.57): the edge of white paper on a white background is not visible. A booklet page
was cut 4-6 mm inside its edge and reported as good. Now, when the paper just inside the cut is nearly as light as
the background just outside it, Sleeve reports doubt with the reason (scan again with dark paper behind it). With
dark paper behind it: no message."""
import os, sys, json, tempfile, numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'Resources', 'Tools'))
import scan_feitenroute as FR
DPI = 150; pm = DPI / 25.4
def raw_with(background):
    W, H = int(330 * pm), int(330 * pm); img = np.full((H, W, 4), 255, np.uint8); img[:, :, :3] = background
    x0, y0 = int(15 * pm), int(15 * pm); img[y0:y0 + int(300 * pm), x0:x0 + int(300 * pm), :3] = 253     # white paper
    p = os.path.join(tempfile.mkdtemp(), 'insert_raw.png'); cv2.imwrite(p, img)
    json.dump({'dpi': DPI, 'scans': []}, open(p + '.scans.json', 'w'))
    return p
facts = {'verdict': 'GOED', 'precise_mm': [15.0, 15.0, 300.0, 300.0]}
lid = FR.paper_on_lid(raw_with(230), facts)
dark = FR.paper_on_lid(raw_with(40), facts)
assert lid and 'white paper on the white scanner lid' in lid and 'dark paper behind it' in lid, lid
assert dark is None, dark
print('white paper on the white lid: doubt with a reason; with dark paper behind it: no message')
