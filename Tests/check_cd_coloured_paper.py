"""CD card on coloured paper that is smaller than the glass, with white lid around it (R U Kiddin' Me, 5 Dec 2026).
The card is measured, not the paper; the white lid outside the paper and a small flaw in the paper do not count. A
maxi-single front card with its flap beyond the sleeve photo is a front. Synthetic, at the thumbnail scale of
sorting (5.4 px/mm)."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import cv2, numpy as np
from PIL import Image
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

# A narrow margin leaves the raw scan larger than a CD card. Use the paper size for sorting.
sample = glass((5, 40, 205, 214), (45, 80, 125, 125))[px(73):px(212), px(38):px(177)]
with TemporaryDirectory() as work, patch.object(C, 'ocr_text', return_value=''), patch.object(C, 'cd_barcodes', return_value=set()):
    raw = str(Path(work) / 'cardsleeve.tif')
    Image.fromarray(cv2.cvtColor(sample, cv2.COLOR_BGR2RGB)).save(raw, dpi=(137, 137))
    card = C.measure(raw, work, {'packaging': 'cardsleeve'})
    assert card.shape == 'square' and card.on_glass and abs(card.long - 125) < 1.5, card

# a maxi front with a flap: the sleeve photo covers 135 of 159 mm and the full width; that is the front
s = C.Scan('f', 159.1, 121.0, cover=506, cover_mm=(134.9, 118.7), on_glass=True)
assert C.cover_fits(s)
# not on the glass (no measured card) or a photo much smaller than the card: no front
assert not C.cover_fits(C.Scan('f', 159.1, 121.0, cover=506, cover_mm=(134.9, 118.7)))
assert not C.cover_fits(C.Scan('f', 159.1, 121.0, cover=506, cover_mm=(99.0, 99.0), on_glass=True))
print('CD card on coloured paper: the card is measured, not the paper; a maxi front with flap is a front.')

# The proposed cut crosses printed ink. Keep it when no earlier edge is
# measurable, and recover the real edge when the white paper extends beyond it.
from scan_cd_sheet import printed_flap_edge

flap = np.full((156, 1000, 3), 250, np.uint8)
flap[104:124, 180:470] = 45
assert printed_flap_edge(flap, 12, (0, 110)) == (0, 110)
flap[44:104] = 243
flap[104:, :180] = 243
flap[104:, 470:] = 243
flap[124:, 180:470] = 243
angle, offset = printed_flap_edge(flap, 12, (0, 110))
assert abs(offset - 44) < 3 and abs(angle) < .01

# Short recesses can be measured on an insert if both corners support them.
from scan_cd_sheet import notch_depths

depth = np.r_[np.full(60, 16.), np.linspace(16., 1., 12), np.zeros(928)]
measured = notch_depths(depth, 12, min_length=5)
assert measured[72] > 0 and not measured[80:].any()
assert np.max(np.abs(np.diff(measured[60:80]))) <= 2
square_depth = np.r_[np.full(72, 16.), np.zeros(928)]
assert np.count_nonzero(notch_depths(square_depth, 12, min_length=5)) == 72

# A scan can make a circular sticker slightly oval. Recover the native
# edge from a rough circle, on both black and white paper. A missing
# quarter of the edge must not become a clean crop.
from scan_cd_sheet import refine_sticker_edge

for paper in ((240, 240, 240), (16, 16, 16)):
    sample = np.full((1000, 1000, 3), (145, 189, 225), np.uint8)
    backing = sample.copy()
    cv2.ellipse(sample, (490, 505), (342, 354), 12, 0, 360, paper, -1, cv2.LINE_AA)
    cv2.putText(sample, 'Typeface', (322, 501), cv2.FONT_HERSHEY_SIMPLEX, 2, (120, 120, 120), 4)
    result = refine_sticker_edge(sample, 497, 510, 355, 23.62)
    assert result is not None
    sticker, supported, radius_mm = result
    assert supported > .90 and abs(radius_mm - 14.73) < .20
    opaque = sticker[:, :, 3] == 255
    assert not np.any(np.all(sticker[opaque, :3] == (145, 189, 225), axis=1))
    sample[:505, :490] = backing[:505, :490]
    assert refine_sticker_edge(sample, 497, 510, 355, 23.62) is None
