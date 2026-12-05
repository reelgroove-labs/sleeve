"""CD card on coloured paper that is smaller than the glass, with white lid around it (R U Kiddin' Me, 5 Dec 2026).
The card is measured, not the paper; the white lid outside the paper and a small flaw in the paper do not count. A
maxi-single front card with its flap beyond the sleeve photo is a front. Synthetic, at the thumbnail scale of
sorting (5.4 px/mm)."""
import sys
from pathlib import Path
import cv2, numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'Resources/Tools')); sys.path.insert(0, str(ROOT / 'Resources'))
import scan_cd as C

ppm = 5.4
px = lambda mm: int(round(mm * ppm))
W, H = px(216), px(297)
rng = np.random.default_rng(5)


def glass(paper, card, flaw=False):
    """BGR scan of the whole glass: white lid, purple paper (x, y, w, h mm), a card (x, y, w, h mm)."""
    a = np.full((H, W, 3), 245, np.uint8)
    x, y, w, h = map(px, paper); a[y:y + h, x:x + w] = (216, 189, 192)           # BGR of the purple paper
    x, y, w, h = map(px, card)
    a[y:y + h, x:x + w] = 240                                                  # white card ...
    a[y + px(20):y + h - px(20), x + px(15):x + w - px(15)] = (130, 110, 90)  # ... with a photo on it
    if flaw:
        fx, fy = px(paper[0] + 2), px(paper[1] + 100); a[fy:fy + px(6), fx:fx + px(4)] = 235    # dent at the paper edge
    a = np.clip(a.astype(np.int16) + rng.integers(-2, 3, a.shape), 0, 255).astype(np.uint8)
    return a


# purple paper 205 x 214 mm on the glass (white lid around it), a 157 x 120 mm maxi front card on it
r = C.card_box_on_glass(glass((5, 40, 205, 214), (45, 80, 120, 157)), ppm)
assert r and abs(r[0] - 157) < 1.5 and abs(r[1] - 120) < 1.5, r[:2]
# the same with a small flaw at the edge of the paper: still only the card
r = C.card_box_on_glass(glass((5, 40, 205, 214), (45, 80, 125, 125), flaw=True), ppm)
assert r and abs(r[0] - 125) < 1.5 and abs(r[1] - 125) < 1.5, r[:2]

# a maxi front with a flap: the sleeve photo covers 135 of 159 mm and the full width; that is the front
s = C.Scan('f', 159.1, 121.0, cover=506, cover_mm=(134.9, 118.7), on_glass=True)
assert C.cover_fits(s)
# not on the glass (no measured card) or a photo much smaller than the card: no front
assert not C.cover_fits(C.Scan('f', 159.1, 121.0, cover=506, cover_mm=(134.9, 118.7)))
assert not C.cover_fits(C.Scan('f', 159.1, 121.0, cover=506, cover_mm=(99.0, 99.0), on_glass=True))
print('CD card on coloured paper: the card is measured, not the paper; a maxi front with flap is a front.')
