"""Arranging (0.5.51), two facts with synthetic scans at 2 px/mm. 1. A sheet with one nearly empty piece started a new
stack, although later scans clearly fit the first pieces. Two successive stacks that are each not a whole sleeve,
together cover exactly one sheet and really overlap, belong together. Two loose sheets without shared print stay
apart. 2. A shape with rounded corners that is also on another scan of the stack is print; a sticker on the shrink
wrap is only on its own scan."""
import os, sys, tempfile, numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'Resources', 'Tools'))
import scan_slots as V

P = V.PXMM                                   # 2 px/mm
rng = np.random.default_rng(11)


def textured(h, w, seed):
    r = np.random.default_rng(seed)
    img = np.full((h, w), 235, np.uint8)
    for _ in range(int(h * w / 900)):
        x, y = int(r.integers(0, w)), int(r.integers(0, h))
        cv2.circle(img, (x, y), int(r.integers(2, 9)), int(r.integers(20, 200)), -1)
    return img


# 1. One sheet of 310 x 440 mm in four scans of the glass (216 x 297 mm), top and bottom. Where top and bottom overlap
# there is no print on the left, so the bottom left scan hardly overlaps the scans above it, while the bottom right
# scan does.
H, W = int(440 * P), int(310 * P)
sheet = textured(H, W, 1)
sheet[int(143 * P):int(297 * P), :int(222 * P)] = 235        # empty strip on the left in the overlap
gh, gw = int(297 * P), int(216 * P)
def glass(y, x):
    g = np.full((gh, gw), 250, np.uint8)
    part = sheet[y:y + gh, x:x + gw]; g[:part.shape[0], :part.shape[1]] = part
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
scans = {'s1': glass(0, 0), 's2': glass(0, W - gw), 's3': glass(H - gh, 0), 's4': glass(H - gh, W - gw)}
order = ['s1', 's2', 's3', 's4']
V.number_key = lambda p: order.index(p)
feats = {k: V.features(v) for k, v in scans.items()}
groups = V.stacks(order, feats, {k: None for k in order})
assert groups == [order], groups

# Two loose sheets without shared print: stay two stacks.
other = textured(H, W, 7)
def glass2(img, y, x):
    g = np.full((gh, gw), 250, np.uint8); part = img[y:y + gh, x:x + gw]; g[:part.shape[0], :part.shape[1]] = part
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
two = {'a1': glass2(sheet, 0, 0), 'a2': glass2(sheet, 0, W - gw), 'b1': glass2(other, 0, 0), 'b2': glass2(other, 0, W - gw)}
order2 = ['a1', 'a2', 'b1', 'b2']
V.number_key = lambda p: order2.index(p)
feats2 = {k: V.features(v) for k, v in two.items()}
groups2 = V.stacks(order2, feats2, {k: None for k in order2})
assert groups2 == [['a1', 'a2'], ['b1', 'b2']], groups2

# 2. Print or sticker: scans at 300 dpi.
pm = 300 / 25.4
cover = cv2.cvtColor(textured(int(150 * pm / 2), int(150 * pm / 2), 3), cv2.COLOR_GRAY2BGR)
cover = cv2.resize(cover, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
def tile(img, x, y, w, h, colour):
    m = np.zeros(img.shape[:2], np.uint8); r = int(5 * pm)
    cv2.rectangle(m, (x + r, y), (x + w - r, y + h), 255, -1); cv2.rectangle(m, (x, y + r), (x + w, y + h - r), 255, -1)
    for cx, cy in ((x + r, y + r), (x + w - r, y + r), (x + r, y + h - r), (x + w - r, y + h - r)):
        cv2.circle(m, (cx, cy), r, 255, -1)
    img[m > 0] = colour
    return img
work = tempfile.mkdtemp()
from PIL import Image
def save(img, name):
    p = os.path.join(work, name); Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).save(p, dpi=(300, 300)); return p
printed = tile(cover.copy(), int(40 * pm), int(40 * pm), int(40 * pm), int(35 * pm), (60, 140, 210))   # tile in the print
a = save(printed, 'a.png'); b = save(printed[int(10 * pm):, int(5 * pm):].copy(), 'b.png')
stick = tile(cover.copy(), int(60 * pm), int(30 * pm), int(33 * pm), int(80 * pm), (25, 25, 25))         # sticker on the shrink wrap
cv2.putText(stick, 'MUSIC ON VINYL', (int(64 * pm), int(70 * pm)), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (200, 200, 200), 3)
c = save(stick, 'c.png'); d = save(cover.copy(), 'd.png')
assert V.shape_in_print(a, [b], work), 'tile in the print not recognised'
assert not V.shape_in_print(c, [d], work), 'sticker on the wrap seen as print'
print('slots: an almost empty piece of a sheet stays with its sheet, separate sheets stay apart; '
      'a shape in the print is not a sticker, a sticker on the wrap is')

# A confirmed printed side overrides scan order, including a disc with one
# unlettered side and a scan of C initially grouped with B.
V.number_key = lambda name: int(name)
records = [['side', ['1', '2'], 'rim'], ['side', ['3', '4'], 'rim'],
           ['side', ['5', '6'], 'rim'], ['side', ['7', '8'], 'rim']]
reads = {'2': 'sidea', '3': 'sideb', '4': 'sidec', '5': 'sidec'}
assert [(row[0], row[1]) for row in V.partial_printed_sides(records, records, reads, V.SIDES)] == [
    ('sidea', ['1', '2']), ('sideb', ['3']), ('sidec', ['4', '5', '6']), ('sided', ['7', '8'])]

records = [['side', ['1', '2'], 'rim'], ['side', ['3', '4'], 'rim'],
           ['side', ['5', '6'], 'rim'], ['side', ['7', '8'], 'rim']]
reads = dict.fromkeys(('4', '5', '6'), 'sidec')
assert [(row[0], row[1]) for row in V.partial_printed_sides(records, records, reads, V.SIDES)] == [
    ('sidea', ['1', '2']), ('sideb', ['3']), ('sidec', ['4', '5', '6']), ('sided', ['7', '8'])]

# A single conflicting reading without corroboration is unresolved.
records = [['side', ['1', '2'], 'rim'], ['side', ['3', '4'], 'rim'],
           ['side', ['5', '6'], 'rim'], ['side', ['7', '8'], 'rim']]
reads = {'4': 'sidec'}
assert all(row[0] == 'unknown' for row in V.partial_printed_sides(records, records, reads, V.SIDES))

# Labels with identical artwork can have different letters. In a multi-disc
# release, an unread label must not inherit another label's side by overlap.
records = [['sidea', ['18', '22'], 'A stack'], ['sideb', ['23', '27'], 'B stack']]
V.label_side = lambda path, circle, **kwargs: 'sideb' if path == '27' else None
V.link = lambda *args: (100, 0, 0)
assert [row[1] for row in V.place_label_scans(records, {'22': (), '27': ()}, {'22': True, '27': True}, V.SIDES)] == [
    ['18', '22'], ['23', '27']]
