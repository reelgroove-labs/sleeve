#!/usr/bin/env python3
"""Opengeklapte cd-kaart op gekleurd papier (alleen cd; vinyl gebruikt dit niet).

Een maxi-single is een gevouwen kaart: voorkant en tracklistkant zitten aan elkaar vast. Dichtgevouwen steekt het flapje
van de voorkant achter de tracklistkant uit. Opengeklapt op gekleurd papier ligt de tracklistkant vrij, met de
inkepingen zichtbaar; de voorkant mag van het glas lopen (André 3 dec, Everything en Hail).
Feiten:
  1. het papier: één effen, gekleurd vlak langs de rand van de glasscan (de klep zelf is kleurloos);
  2. de vouw: waar de Discogs-hoesfoto op deze scan ophoudt, op de rechte overgang in het drukwerk daar;
  3. de rand: de grens tussen kaart en papier, gemeten dwars op de omtrek. De schaduw op het papier hoort niet bij de kaart.
Zonder gekleurd papier of zonder vouw: None, en alles blijft zoals het was.
(Claude, 3 dec 2026)
"""
import os, sys
import cv2, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
CHROMA_MIN = 8.0       # OpenCV-Lab: papier is gekleurd, de klep niet
RING_MIN = .25         # deel van de scanrand dat het papier beslaat
LEAF_MM = ((115, 142), (112, 130))   # maat van één cd-paneel
FOLD_MM = 1.5          # zo ver van de rand van de hoesfoto wordt de vouw gezocht


def sheet_colour(small):
    """Lab-kleur van het gekleurde papier langs de scanrand, of None."""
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
    """Kromme (graad deg) door de meeste punten; (coëfficiënten, middelste afwijking)."""
    x, y = np.asarray(x, float), np.asarray(y, float); k = np.isfinite(y)
    for _ in range(8):
        c = np.polyfit(x[k], y[k], deg); r = np.abs(y - np.polyval(c, x)); lim = max(1.0, 2.5 * np.nanmedian(r[k]))
        k = np.isfinite(y) & (np.nan_to_num(r, nan=1e9) < lim)
    return c, float(np.median(r[k]))


def loop(v, sig):
    """Gauss langs een gesloten lijn."""
    n = int(4 * sig) + 1; g = np.exp(-.5 * (np.arange(-n, n + 1) / sig) ** 2); g /= g.sum()
    return np.convolve(np.r_[v[-n:], v, v[:n]], g, 'valid')


def cover_fold(small, f, photos):
    """(aantal kwartslagen tegen de klok, vouwlijn (a, b) y = a x + b op de gedraaide scan) - of None.
    Feit: de hoesfoto loopt aan één kant van de scan af; de zijde daartegenover is de vouw."""
    import scan_discogs as D, scan_vakken as V
    h, w = small.shape[:2]
    for k, n, M in D.matches(small, photos):
        if k < 40 or not V.real(M):
            continue
        ch, cw = photos[n].shape[:2]
        q = (cv2.invertAffineTransform(M) @ np.float32([[0, 0, 1], [cw, 0, 1], [cw, ch, 1], [0, ch, 1]]).T).T
        for side in range(4):                              # welke zijde van de scan steekt de foto voorbij
            # draai de punten zo dat die zijde onder ligt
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
    """Gladde omtrek van de kaart (n x 2): rechte zijden als één lijn, hoekjes en inkepingen zoals gemeten."""
    p = np.stack([loop(ct[:, 0].astype(float), 4), loop(ct[:, 1].astype(float), 4)], 1)
    q = np.r_[p, p[:1]]; s = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
    u = np.arange(0, int(s[-1])).astype(float)
    p = np.stack([np.interp(u, s, q[:, 0]), np.interp(u, s, q[:, 1])], 1); n = len(p)
    t = np.roll(p, -5, 0) - np.roll(p, 5, 0); t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-6)
    nr = np.stack([t[:, 1], -t[:, 0]], 1)
    if cv2.contourArea((p + 3 * nr).astype(np.float32)) < cv2.contourArea(p.astype(np.float32)):
        nr = -nr                                           # wijst naar buiten
    off = np.arange(-20, 12.01, .5)
    X, Y = (p[:, :1] + nr[:, :1] * off).astype(np.float32), (p[:, 1:] + nr[:, 1:] * off).astype(np.float32)
    P = np.vstack([cv2.remap(lab, X[i:i + 8000], Y[i:i + 8000], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) for i in range(0, n, 8000)])
    P = cv2.blur(np.vstack([P[-6:], P, P[:6]]), (1, 7))[6:-6]             # langs de rand middelen: raster en vezels weg
    ins = np.median(P[:, :14], 1)                          # de kaart zelf, 13-20 px naar binnen
    hit = np.linalg.norm(P - ins[:, None], axis=2) > .4 * np.linalg.norm(bg - ins, axis=1)[:, None]
    hit[:, :14] = False
    d = np.where(hit.any(1), off[np.argmax(hit, 1)], np.nan)
    e = p + nr * np.nan_to_num(d)[:, None]
    ok = np.isfinite(d)
    fold = np.abs(p[:, 1] - (fa * p[:, 0] + fb)) < 8
    e[fold] = p[fold]; e[fold, 1] = fa * e[fold, 0] + fb; ok |= fold
    # hoeken: waar de richting over 2 x 60 px meer dan 20 graden draait (een randje van een paar px is geen hoek)
    k = 60
    q = np.stack([loop(e[:, 0], 6), loop(e[:, 1], 6)], 1)
    v1, v2 = q - np.roll(q, k, 0), np.roll(q, -k, 0) - q
    turn = np.degrees(np.abs(np.arctan2(v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0], (v1 * v2).sum(1))))
    bend = turn > 20
    st = int(np.argmax(bend)); roll = lambda z: np.roll(z, -st, 0)         # beginnen in een hoek
    e, ok, bend, fold = roll(e), roll(ok), roll(bend), roll(fold)
    cuts = np.flatnonzero(np.diff(np.r_[1, bend.astype(int), 1]))
    runs = [(a, b) for a, b in zip(cuts[::2], cuts[1::2])]                 # rechte stukken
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
        if gap < 2.6 * k:                                  # één gewone hoek: de twee zijden doorgetrokken tot hun snijpunt
            g1 = np.polyval(np.polyder(c), L); d1 = ax + g1 * ay; p1 = out[-1][-1]
            g2 = np.polyval(np.polyder(d2), 0.0); e2 = ax2 + g2 * ay2; p2 = c2 + np.polyval(d2, 0.0) * ay2
            A = np.array([d1, -e2]).T
            if abs(np.linalg.det(A)) > .3:
                out.append((p1 + np.linalg.solve(A, p2 - p1)[0] * d1)[None])
                continue
        # inkeping (gestanst): één rechte schuine lijn tussen twee evenwijdige zijden, met ronde hoekjes. De lijn komt uit het
        # midden van de schuine kant; de ronding is die welke het best bij de gemeten rand past.
        idx = (b - 20 + np.arange(gap + 40)) % n; z = e[idx][ok[idx]]
        l1 = (out[-1][-1], ax + np.polyval(np.polyder(c), L) * ay); l2 = (c2 + np.polyval(d2, 0.0) * ay2, ax2 + np.polyval(np.polyder(d2), 0.0) * ay2)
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
        # beide hoekjes komen uit dezelfde stans; het binnenhoekje (bij de korte, smalle zijde) is beschermd en dus niet gedeukt
        r_ = min(range(2, 25), key=lambda v: miss(v, q1, n1, un) if L < L2 else miss(v, q2, un, n2))
        while len(out[-1]) > 1 and (out[-1][-1] - (q1 - r_ * n1)) @ n1 > 0:
            out[-1] = out[-1][:-1]
        out += [arc(q1, n1, un, r_), arc(q2, un, n2, r_)]
    return np.vstack(out), [round(s_[7], 2) for s_ in sides], sides


def print_tilt(img, alpha, pm):
    """Hoeveel graden (tegen de klok) het drukwerk nog moet draaien om waterpas te staan; 0.0 als dat niet zeker is.
    Feit: op een waterpas beeld vallen tekstregels in rijen en letterstokken in kolommen samen. Beide moeten dezelfde hoek
    geven. (Everything: de kaart is niet haaks gesneden; rechtgezet op de zijkanten stond de tekst 0,2 graad scheef.)"""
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
    """Een deukje in de rand: daar ligt het gekleurde papier binnen de rechte lijn. Papierkleur die aan de buitenkant vastzit
    (hooguit 0,5 mm diep) wordt doorzichtig. De kaart zelf is de kleur 0,6-1,2 mm naar binnen; hoe onrustiger die is (raster),
    hoe duidelijker de papierkleur moet zijn. Langs de vouw (lijn door twee punten) ligt geen papier."""
    inside = cv2.distanceTransform(np.pad((al > 0).astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    lab = cv2.GaussianBlur(cv2.cvtColor(out, cv2.COLOR_BGR2LAB).astype(np.float32), (0, 0), 1.0)
    core = ((inside >= .6 * pm) & (inside < 1.2 * pm)).astype(np.float32); kz = (int(3 * pm), int(3 * pm))
    n = np.maximum(cv2.blur(core, kz), 1e-4); mean = lambda z: cv2.blur(z * core, kz) / n
    card = np.dstack([mean(lab[:, :, i]) for i in (1, 2)]); full = bg[1:] - card
    tint = ((lab[:, :, 1:] - card) * full).sum(2) / np.maximum((full ** 2).sum(2), 1)      # 0 = kaart, 1 = papier; schaduw telt niet
    need = np.clip(5 * np.sqrt(np.maximum(mean(tint ** 2), 0)), .15, .8)
    (x0, y0), (x1, y1) = fold; yy, xx = np.mgrid[:al.shape[0], :al.shape[1]]
    far = np.abs((x1 - x0) * (yy - y0) - (y1 - y0) * (xx - x0)) / np.hypot(x1 - x0, y1 - y0) > pm
    cl = mean(lab[:, :, 0]); sure = np.abs(lab[:, :, 0] - cl) > 12      # alleen een zweem, even licht als het karton, is geen papier
    tint = ((inside > 0) & (inside < .5 * pm) & (tint > need) & far).astype(np.uint8)
    # een echt deukje is minstens 3 px diep over een stuk van 12 px; daarbuiten blijft de rand een rechte lijn
    k, l, st, _ = cv2.connectedComponentsWithStats((tint & sure & (inside >= 3)).astype(np.uint8))
    core = np.isin(l, [i for i in range(1, k) if max(st[i, 2], st[i, 3]) >= 12]).astype(np.uint8)
    take = (tint > 0) & (cv2.dilate(core, np.ones((31, 31), np.uint8)) > 0)
    k, l = cv2.connectedComponents(take.astype(np.uint8), connectivity=4)
    take &= np.isin(l, np.unique(l[take & (inside < 1.5)]))        # alleen wat aan de buitenkant vastzit
    al = al.copy(); al[take] = 0
    return al, int(take.sum())


def panel(path, photos, dpi):
    """{'img': BGRA rechtgezet, 'mm': (lang, kort)} van het vrije paneel van een opengeklapte kaart, of None."""
    if not dpi or not photos:
        return None
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        return None
    pm = dpi / 25.4; f = min(1.0, 1600 / max(img.shape[:2]))
    if min(img.shape[:2]) / pm < 175:
        return None                                        # geen scan van de hele glasplaat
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
        return None
    (a, b), res = fit(fx, fy)
    if res > 1.5:
        return None                                        # geen rechte vouw
    b -= 1.0
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    bl = cv2.GaussianBlur(lab, (0, 0), 1.5)
    # afwijking van het papier: vooral de tint; schaduw op het papier is donkerder papier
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
        return None                                        # het paneel loopt van het glas of van het papier af
    c = cv2.morphologyEx((l == k).astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    ct = max(cv2.findContours(c, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)[:, 0]
    o = outline(lab, ct, bg, a, b)
    if o is None:
        return None
    poly, dev, sides = o
    # rechtzetten op de twee lange zijden naast de vouw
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
    al = cv2.erode(al, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))       # 1 px naar binnen: geen kleur van het papier mee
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
