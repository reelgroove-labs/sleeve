#!/usr/bin/env python3
"""Opened CD card on coloured paper (CD only; vinyl does not use this).

A maxi single is a folded card: front and tracklist panel are attached. When closed, the flap of the front sticks
out behind the tracklist panel. Opened on coloured paper the tracklist panel is free, with the notches visible; the
front may run off the glass (owner, 3 Dec, Everything and Hail). Facts:
1. the paper: one plain, coloured area along the edge of the glass scan (the lid itself has no colour);
2. the fold: where the Discogs sleeve photo ends on this scan, at the straight transition in the print there;
3. the edge: the border between card and paper, measured across the outline. The shadow on the paper is not part of
the card.
Without coloured paper or without a fold: None, and everything stays as it was. (Claude, 3 Dec 2026)"""
import os, sys
import cv2, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
CHROMA_MIN = 8.0       # OpenCV Lab: paper has colour, the lid does not
RING_MIN = .25         # part of the scan edge that the paper covers
LEAF_MM = ((115, 142), (112, 130))   # size of one CD panel
FOLD_MM = 1.5          # how far from the edge of the sleeve photo the fold is searched
CREASE_MM = 4.0        # without a step in the print: how far from that edge the crease of the fold is searched
CREASE_WIDTH_MM = .34  # the crease is a dark line narrower than this on each side (R U Kiddin' Me: 2 mm from the photo edge)


def sheet_colour(small):
    """Lab colour of the coloured paper along the scan edge, or None."""
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    b = max(4, int(.03 * min(lab.shape[:2])))
    ring = np.concatenate([lab[b:2 * b].reshape(-1, 3), lab[-2 * b:-b].reshape(-1, 3), lab[:, b:2 * b].reshape(-1, 3), lab[:, -2 * b:-b].reshape(-1, 3)])
    col = ring[np.hypot(ring[:, 1] - 128, ring[:, 2] - 128) >= CHROMA_MIN]
    if len(col) < RING_MIN * len(ring):
        return None
    c = np.median(col, 0)
    same = np.abs(ring - c).max(1) < 12
    return c if same.sum() >= RING_MIN * len(ring) else None


def fit(x, y, deg=1):
    """Curve (degree deg) through most points; (coefficients, median deviation)."""
    x, y = np.asarray(x, float), np.asarray(y, float); k = np.isfinite(y)
    for _ in range(8):
        c = np.polyfit(x[k], y[k], deg); r = np.abs(y - np.polyval(c, x)); lim = max(1.0, 2.5 * np.nanmedian(r[k]))
        k = np.isfinite(y) & (np.nan_to_num(r, nan=1e9) < lim)
    return c, float(np.median(r[k]))


def loop(v, sig):
    """Gauss along a closed line."""
    n = int(4 * sig) + 1; g = np.exp(-.5 * (np.arange(-n, n + 1) / sig) ** 2); g /= g.sum()
    return np.convolve(np.r_[v[-n:], v, v[:n]], g, 'valid')


def cover_fold(small, f, photos):
    """(number of quarter turns anticlockwise, fold line (a, b) y = a x + b on the rotated scan), or None. Fact: the
    sleeve photo runs off the scan on one side; the side opposite is the fold."""
    import scan_discogs as D, scan_slots as V
    h, w = small.shape[:2]
    for k, n, M in D.matches(small, photos):
        if k < 40 or not V.real(M):
            continue
        ch, cw = photos[n].shape[:2]
        q = (cv2.invertAffineTransform(M) @ np.float32([[0, 0, 1], [cw, 0, 1], [cw, ch, 1], [0, ch, 1]]).T).T
        for side in range(4):                              # which side of the scan the photo passes
            # rotate the points so that this side is at the bottom
            p, (pw, ph) = q.copy(), (w, h)
            for _ in range(side):
                p = np.stack([p[:, 1], pw - p[:, 0]], 1); pw, ph = ph, pw
            low = p[np.argsort(p[:, 1])]
            if low[2:, 1].min() > ph + .02 * ph and (low[:2, 1] > .1 * ph).all() and (low[:2, 1] < .95 * ph).all():
                e = low[:2][np.argsort(low[:2, 0])] / f
                a = (e[1, 1] - e[0, 1]) / (e[1, 0] - e[0, 0])
                if abs(a) < .1:
                    return side, (a, e[0, 1] - a * e[0, 0]), (e[0, 0], e[1, 0])
    return None


def outline(lab, ct, bg, fa, fb):
    """Smooth outline of the card (n x 2): straight sides as one line, small corners and notches as measured."""
    p = np.stack([loop(ct[:, 0].astype(float), 4), loop(ct[:, 1].astype(float), 4)], 1)
    q = np.r_[p, p[:1]]; s = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
    u = np.arange(0, int(s[-1])).astype(float)
    p = np.stack([np.interp(u, s, q[:, 0]), np.interp(u, s, q[:, 1])], 1); n = len(p)
    t = np.roll(p, -5, 0) - np.roll(p, 5, 0); t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-6)
    nr = np.stack([t[:, 1], -t[:, 0]], 1)
    if cv2.contourArea((p + 3 * nr).astype(np.float32)) < cv2.contourArea(p.astype(np.float32)):
        nr = -nr                                           # points outwards
    off = np.arange(-20, 12.01, .5)
    X, Y = (p[:, :1] + nr[:, :1] * off).astype(np.float32), (p[:, 1:] + nr[:, 1:] * off).astype(np.float32)
    P = np.vstack([cv2.remap(lab, X[i:i + 8000], Y[i:i + 8000], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) for i in range(0, n, 8000)])
    P = cv2.blur(np.vstack([P[-6:], P, P[:6]]), (1, 7))[6:-6]             # average along the edge: removes halftone and fibres
    ins = np.median(P[:, :14], 1)                          # the card itself, 13-20 px inwards
    hit = np.linalg.norm(P - ins[:, None], axis=2) > .4 * np.linalg.norm(bg - ins, axis=1)[:, None]
    hit[:, :14] = False
    d = np.where(hit.any(1), off[np.argmax(hit, 1)], np.nan)
    # a change right where the search starts is the print changing inside the card, not the edge (R U Kiddin' Me
    # insert: dark print up to the left side, there half the points 13 px inwards): no measurement there
    d[d <= off[14]] = np.nan
    e = p + nr * np.nan_to_num(d)[:, None]
    ok = np.isfinite(d)
    fold = np.abs(p[:, 1] - (fa * p[:, 0] + fb)) < 8
    e[fold] = p[fold]; e[fold, 1] = fa * e[fold, 0] + fb; ok |= fold
    # corners: where the direction turns more than 20 degrees over 2 x 60 px (an edge of a few px is not a corner)
    k = 60
    q = np.stack([loop(e[:, 0], 6), loop(e[:, 1], 6)], 1)
    v1, v2 = q - np.roll(q, k, 0), np.roll(q, -k, 0) - q
    turn = np.degrees(np.abs(np.arctan2(v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0], (v1 * v2).sum(1))))
    bend = turn > 20
    st = int(np.argmax(bend)); roll = lambda z: np.roll(z, -st, 0)         # start in a corner
    e, ok, bend, fold = roll(e), roll(ok), roll(bend), roll(fold)
    cuts = np.flatnonzero(np.diff(np.r_[1, bend.astype(int), 1]))
    runs = [(a, b) for a, b in zip(cuts[::2], cuts[1::2])]                 # straight pieces
    long_ = [(a, b) for a, b in runs if b - a > 150]
    if len(long_) < 4:
        return None
    sides = []
    for a, b in long_:
        z, g = e[a:b], ok[a:b]
        c0 = z[0]; ax = z[-1] - z[0]; L = np.hypot(*ax); ax = ax / L; ay = np.array([-ax[1], ax[0]])
        x, y = (z - c0) @ ax, (z - c0) @ ay
        y = np.where(g, y, np.nan)
        c, res = fit(x, y, 1 if fold[a:b].mean() > .5 or b - a < 600 else 2)
        sides.append((a, b, c0, ax, ay, c, L, res))
    out = []
    for i, (a, b, c0, ax, ay, c, L, res) in enumerate(sides):
        xs = np.arange(0, L + 1, 4.0)
        out.append(c0 + xs[:, None] * ax + np.polyval(c, xs)[:, None] * ay)
        a2, b2, c2, ax2, ay2, d2, L2, _ = sides[(i + 1) % len(sides)]
        gap = (a2 - b) % n
        if gap < 2.6 * k:                                  # one normal corner: extend both sides to where they cross
            g1 = np.polyval(np.polyder(c), L); d1 = ax + g1 * ay; p1 = out[-1][-1]
            g2 = np.polyval(np.polyder(d2), 0.0); e2 = ax2 + g2 * ay2; p2 = c2 + np.polyval(d2, 0.0) * ay2
            A = np.array([d1, -e2]).T
            if abs(np.linalg.det(A)) > .3:
                out.append((p1 + np.linalg.solve(A, p2 - p1)[0] * d1)[None])
                continue
        # notch (die-cut): one straight slanted line between two parallel sides, with small rounded corners. The line
        # comes from the middle of the slanted side; the rounding is the one that fits the measured edge best.
        idx = (b - 20 + np.arange(gap + 40)) % n; z = e[idx][ok[idx]]
        l1 = (out[-1][-1], ax + np.polyval(np.polyder(c), L) * ay); l2 = (c2 + np.polyval(d2, 0.0) * ay2, ax2 + np.polyval(np.polyder(d2), 0.0) * ay2)
        if abs(float(l1[1] @ l2[1])) / (np.hypot(*l1[1]) * np.hypot(*l2[1])) < .5:
            got = corner_notch(z, l1, l2, out)
            if got is None:
                return None
            out += got
            continue
        h1 = np.abs((z - l1[0]) @ ay); h2 = np.abs((z - l2[0]) @ ay)
        mid = z[(h1 > .25 * (h1 + h2)) & (h2 > .25 * (h1 + h2))]
        if len(mid) < 15:
            return None
        u_ = np.linalg.svd(mid - mid.mean(0), full_matrices=False)[2][0]; c_ = np.median(mid, 0)
        cross = lambda l: l[0] + np.linalg.solve(np.array([l[1], -u_]).T, c_ - l[0])[0] * l[1]
        q1, q2 = cross(l1), cross(l2)
        un = (q2 - q1) / np.hypot(*(q2 - q1)); w = np.linspace(0, 1, 9)[:, None]
        n1, n2 = l1[1] / np.hypot(*l1[1]), l2[1] / np.hypot(*l2[1])
        arc = lambda q_, i_, o_, r_: (1 - w) ** 2 * (q_ - r_ * i_) + 2 * w * (1 - w) * q_ + w ** 2 * (q_ + r_ * o_)
        def miss(r_, q_, i_, o_):
            return np.linalg.norm(arc(q_, i_, o_, r_)[:, None] - z[None], axis=2).min(1).mean()
        # both small corners come from the same die; the inner one (at the short, narrow side) is protected and so not
        # dented
        r_ = min(range(2, 25), key=lambda v: miss(v, q1, n1, un) if L < L2 else miss(v, q2, un, n2))
        while len(out[-1]) > 1 and (out[-1][-1] - (q1 - r_ * n1)) @ n1 > 0:
            out[-1] = out[-1][:-1]
        out += [arc(q1, n1, un, r_), arc(q2, un, n2, r_)]
    return np.vstack(out), [round(s_[7], 2) for s_ in sides], sides


def corner_notch(z, l1, l2, out):
    """Fact (owner, 5 Dec, R U Kiddin' Me maxi insert): a notch can sit in a square corner. From one side a slanted cut
    goes inwards, then a short piece runs parallel to that side (about 5 mm: shorter than a measured straight side),
    then the square corner to the other side. On the outline that is either side 1 - notch - corner - side 2 or side 1
    - corner - notch - side 2. z: the measured edge between both sides; l1, l2: (point, direction) of both sides.
    Returns the pieces of the outline (the end of side 1 in out is trimmed), or None."""
    t1 = l1[1] / np.hypot(*l1[1]); t2 = l2[1] / np.hypot(*l2[1])
    p1 = np.array([-t1[1], t1[0]]); p1 = p1 if t2 @ p1 > 0 else -p1      # inwards from side 1: where side 2 goes
    p2 = np.array([-t2[1], t2[0]]); p2 = p2 if -t1 @ p2 > 0 else -p2     # inwards from side 2: where side 1 comes from
    d1, d2 = (z - l1[0]) @ p1, (z - l2[0]) @ p2
    on1, on2 = np.abs(d1) < 3, np.abs(d2) < 3
    if not on1.any() or not on2.any():
        return None
    first = d2[on1].min() > d1[on2].min()                  # the notch at side 1: its line runs on far from side 2

    def cross(p, t, q, u):
        A = np.array([t, -u]).T
        if abs(np.linalg.det(A)) < .05:
            return None
        return p + np.linalg.solve(A, q - p)[0] * t
    lp, lt, lp_, dn, do = (l1[0], t1, p1, d1, d2) if first else (l2[0], t2, p2, d2, d1)
    cand = do > 3                                          # not on the other side's line
    if cand.sum() < 15 or dn[cand].max() < 3:
        return None
    D = float(np.median(dn[cand][dn[cand] > .8 * dn[cand].max()]))      # depth: the short parallel piece
    mid = z[cand & (dn > .25 * D) & (dn < .75 * D)]
    if len(mid) < 15:
        return None
    u_ = np.linalg.svd(mid - mid.mean(0), full_matrices=False)[2][0]; c_ = np.median(mid, 0)
    qa = cross(lp, lt, c_, u_); qb = cross(lp + D * lp_, lt, c_, u_)    # on the side, on the short piece
    k_ = cross(lp + D * lp_, lt, l2[0], t2) if first else cross(lp + D * lp_, lt, l1[0], t1)
    if qa is None or qb is None or k_ is None:
        return None
    w = np.linspace(0, 1, 9)[:, None]
    arc = lambda q_, i_, o_, r_: (1 - w) ** 2 * (q_ - r_ * i_) + 2 * w * (1 - w) * q_ + w ** 2 * (q_ + r_ * o_)
    if first:                                              # side 1 - qa - qb - corner - side 2
        un = (qb - qa) / max(np.hypot(*(qb - qa)), 1e-6); bends = ((qa, t1, un), (qb, un, t1))
    else:                                                  # side 1 - corner - qb - qa - side 2
        un = (qa - qb) / max(np.hypot(*(qa - qb)), 1e-6); bends = ((qb, t2, un), (qa, un, t2))
    miss = lambda r_: sum(np.linalg.norm(arc(q_, i_, o_, r_)[:, None] - z[None], axis=2).min(1).mean() for q_, i_, o_ in bends)
    r_ = min(range(2, 25), key=miss)
    end = bends[0][0] - r_ * t1 if first else k_
    while len(out[-1]) > 1 and (out[-1][-1] - end) @ t1 > 0:
        out[-1] = out[-1][:-1]
    pieces = [arc(q_, i_, o_, r_) for q_, i_, o_ in bends]
    return pieces + [k_[None]] if first else [k_[None]] + pieces


def print_tilt(img, alpha, pm):
    """How many degrees (anticlockwise) the print still has to turn to be level; 0.0 if that is not certain. Fact: on
    a level image text lines coincide in rows and letter stems in columns. Both must give the same angle.
    (Everything: the card is not cut square; straightened on its sides, the text was 0.2 degrees off.)"""
    g = cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2GRAY).astype(np.float32); k = int(2.5 * pm)
    g = np.abs(g - cv2.GaussianBlur(g, (0, 0), .6 * pm)) * cv2.erode((alpha > 250).astype(np.uint8), np.ones((k, k), np.uint8))
    h, w = g.shape; c = (w / 2, h / 2)
    def sharp(t, ax):
        return float((np.diff(cv2.warpAffine(g, cv2.getRotationMatrix2D(c, float(t), 1), (w, h)).sum(ax)) ** 2).sum())
    best = []
    for ax in (0, 1):
        ts = np.arange(-.8, .801, .1); v = [sharp(t, ax) for t in ts]; i = int(np.argmax(v))
        if i in (0, len(ts) - 1) or v[i] < 1.5 * np.median(v):
            return 0.0
        best.append(float(max(np.arange(ts[i] - .1, ts[i] + .101, .02), key=lambda t: sharp(t, ax))))
    return round(sum(best) / 2, 3) if abs(best[0] - best[1]) <= .12 else 0.0


def paper_in_dents(out, al, bg, pm, fold):
    """A small dent in the edge: there the coloured paper lies inside the straight line. Paper colour attached to the
    outside (at most 0.5 mm deep) becomes transparent. The card itself is the colour 0.6-1.2 mm inwards; the busier
    it is (halftone), the clearer the paper colour must be. There is no paper along the fold (line through two
    points)."""
    inside = cv2.distanceTransform(np.pad((al > 0).astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    lab = cv2.GaussianBlur(cv2.cvtColor(out, cv2.COLOR_BGR2LAB).astype(np.float32), (0, 0), 1.0)
    core = ((inside >= .6 * pm) & (inside < 1.2 * pm)).astype(np.float32); kz = (int(3 * pm), int(3 * pm))
    n = np.maximum(cv2.blur(core, kz), 1e-4); mean = lambda z: cv2.blur(z * core, kz) / n
    card = np.dstack([mean(lab[:, :, i]) for i in (1, 2)]); full = bg[1:] - card
    tint = ((lab[:, :, 1:] - card) * full).sum(2) / np.maximum((full ** 2).sum(2), 1)      # 0 = card, 1 = paper; shadow does not count
    need = np.clip(5 * np.sqrt(np.maximum(mean(tint ** 2), 0)), .15, .8)
    (x0, y0), (x1, y1) = fold; yy, xx = np.mgrid[:al.shape[0], :al.shape[1]]
    far = np.abs((x1 - x0) * (yy - y0) - (y1 - y0) * (xx - x0)) / np.hypot(x1 - x0, y1 - y0) > pm
    cl = mean(lab[:, :, 0]); sure = np.abs(lab[:, :, 0] - cl) > 12      # only a tint, as light as the card, is not paper
    tint = ((inside > 0) & (inside < .5 * pm) & (tint > need) & far).astype(np.uint8)
    # a real dent is at least 3 px deep over a length of 12 px; elsewhere the edge stays a straight line
    k, l, st, _ = cv2.connectedComponentsWithStats((tint & sure & (inside >= 3)).astype(np.uint8))
    core = np.isin(l, [i for i in range(1, k) if max(st[i, 2], st[i, 3]) >= 12]).astype(np.uint8)
    take = (tint > 0) & (cv2.dilate(core, np.ones((31, 31), np.uint8)) > 0)
    k, l = cv2.connectedComponents(take.astype(np.uint8), connectivity=4)
    take &= np.isin(l, np.unique(l[take & (inside < 1.5)]))        # only what is attached to the outside
    al = al.copy(); al[take] = 0
    return al, int(take.sum())


def panel(path, photos, dpi):
    """{'img': straightened BGRA, 'mm': (long, short)} of the free panel of an opened card, or None."""
    if not dpi or not photos:
        return None
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        return None
    pm = dpi / 25.4; f = min(1.0, 1600 / max(img.shape[:2]))
    if min(img.shape[:2]) / pm < 175:
        return None                                        # not a scan of the whole glass plate
    small = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    bg = sheet_colour(small)
    got = cover_fold(small, f, photos) if bg is not None else None
    if got is None:
        return None
    side, (a, b), (x0, x1) = got
    if side:
        img = np.ascontiguousarray(np.rot90(img, side))
    H, W = img.shape[:2]
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.5)
    r = int(FOLD_MM * pm); fx, fy = [], []
    for x in range(int(max(x0, 0)) + 3 * r, int(min(x1, W)) - 3 * r, 4):
        y = int(a * x + b)
        if y - r < 0 or y + r >= H:
            continue
        col = g[y - r:y + r + 1, x - 6:x + 7].mean(1); dd = np.abs(col[4:] - col[:-4]); j = int(dd.argmax())
        if dd[j] > 25:
            fx.append(x); fy.append(y - r + j + 2)
    if len(fx) < 100:
        # Fact (owner, 5 Dec, R U Kiddin' Me maxi): the photo can run on over the fold. Then the print has no step
        # there and the photo ends about 2 mm from the fold; the fold is the crease: a thin dark line across the card.
        rc, s_ = int(CREASE_MM * pm), max(2, int(round(CREASE_WIDTH_MM * pm)))
        fx, fy = [], []
        for x in range(int(max(x0, 0)) + 3 * r, int(min(x1, W)) - 3 * r, 4):
            y = int(a * x + b)
            if y - rc - s_ < 0 or y + rc + s_ >= H:
                continue
            col = g[y - rc - s_:y + rc + s_ + 1, x - 6:x + 7].mean(1)
            dip = (col[:-2 * s_] + col[2 * s_:]) / 2 - col[s_:-s_]; j = int(dip.argmax())
            if dip[j] > 25:
                fx.append(x); fy.append(y - rc + j)
    if len(fx) < 100:
        return None
    (a, b), res = fit(fx, fy)
    if res > 1.5:
        return None                                        # no straight fold
    b -= 1.0
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    bl = cv2.GaussianBlur(lab, (0, 0), 1.5)
    # deviation from the paper: mainly the hue; shadow on the paper is darker paper
    m = (np.sqrt(.15 * (bl[..., 0] - bg[0]) ** 2 + (bl[..., 1] - bg[1]) ** 2 + (bl[..., 2] - bg[2]) ** 2) > 9).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    m[np.arange(H)[:, None] > a * np.arange(W)[None] + b] = 0
    n, l, st, _ = cv2.connectedComponentsWithStats(m)
    xm = int((max(x0, 0) + min(x1, W)) / 2); ids = l[int(a * xm + b) - 40:int(a * xm + b) - 5, xm - 400:xm + 400]
    ids = ids[ids > 0]
    if not ids.size:
        return None
    k = int(np.bincount(ids).argmax())
    if st[k, 0] <= 2 or st[k, 1] <= 2 or st[k, 0] + st[k, 2] >= W - 2:
        return None                                        # the panel runs off the glass or off the paper
    c = cv2.morphologyEx((l == k).astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    ct = max(cv2.findContours(c, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)[:, 0]
    o = outline(lab, ct, bg, a, b)
    if o is None:
        return None
    poly, dev, sides = o
    # straighten on the two long sides next to the fold
    up = sorted((s_ for s_ in sides if abs(s_[3][1]) > .9), key=lambda s_: -s_[6])[:2]
    ang = float(np.mean([np.degrees(np.arctan(s_[3][0] / s_[3][1])) for s_ in up]))
    def place(deg):
        M = cv2.getRotationMatrix2D((W / 2, H / 2), deg, 1.0); P = poly @ M[:, :2].T + M[:, 2]
        x_, y_ = np.floor(P.min(0)) - 2; X_, Y_ = np.ceil(P.max(0)) + 2
        M[:, 2] -= (x_, y_)
        return M, P - (x_, y_), int(X_ - x_), int(Y_ - y_)
    M, P, w, h = place(-ang)
    al = np.zeros((h, w), np.uint8); cv2.fillPoly(al, [np.round(P).astype(np.int32)], 255)
    tilt = print_tilt(cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), al, pm)
    M, P, w, h = place(-ang + tilt)
    out = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    al = np.zeros((h * 4, w * 4), np.uint8); cv2.fillPoly(al, [np.round((P * 4 + 2)).astype(np.int32)], 255)
    al = cv2.erode(al, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))       # 1 px inwards: take no colour of the paper along
    al = cv2.resize(al, (w, h), interpolation=cv2.INTER_AREA)
    al = np.where(al >= 128, 255, 0).astype(np.uint8)
    al, dents = paper_in_dents(out, al, bg, pm, [M @ (x, a * x + b, 1.0) for x in (0.0, float(W))])
    ys, xs = np.nonzero(al)
    out = np.dstack([out, al])[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    mm = sorted((out.shape[0] / pm, out.shape[1] / pm), reverse=True)
    if not (LEAF_MM[0][0] <= mm[0] <= LEAF_MM[0][1] and LEAF_MM[1][0] <= mm[1] <= LEAF_MM[1][1]):
        return None
    return {'img': out, 'mm': [round(v, 1) for v in mm], 'side_fit_px': dev, 'fold_fit_px': round(res, 2), 'deskew_deg': round(ang, 2),
            'print_tilt_deg': tilt, 'paper_in_dents_px': dents}
