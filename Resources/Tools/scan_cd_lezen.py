#!/usr/bin/env python3
"""Moeilijk leesbare tekst op cd-onderdelen, alleen als de stand nog niet vaststaat (alleen cd; vinyl gebruikt dit niet).

arc_turn:    tekst in een boog op een cd-label (Graduated Fool: losse koperen letters). De ring wordt uitgerold en de letters
             worden tegen elkaar geschoven. Feit: tekst met de bovenkant naar buiten staat boven in het midden, tekst met de
             bovenkant naar binnen onder in het midden. Artiest en titel moeten dezelfde stand geven.
number_turn: een klein nummer tussen drukwerklijnen op een kaart (Who's Your Momma). De lijnen worden weggefilterd; het
             nummer moet een nummer van deze release zijn en in precies één stand leesbaar zijn.
(Claude, 3 dec 2026)
"""
import difflib, os, re, subprocess, sys, tempfile, time
import cv2, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
TURN = {0: None, 90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
# Feit (3 dec): is macOS het leesmodel kwijt, dan kost één leesbeurt 2 minuten in plaats van 0,4 s, en wie eerder afbreekt
# krijgt het model nooit klaar. Dus één lange grens voor al het lezen samen. Niet op tijd = fout: het onderdeel houdt zijn twijfel.
BUDGET = 300
END = [0.0]


def ocr(img):
    """Regels die rechtop staan. macOS leest ook op zijn kop: de hoeken van het tekstvak zeggen hoe de regel staat."""
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, 't.png'); cv2.imwrite(f, img)
        r = subprocess.run([os.path.join(HERE, 'sleeve_ocr'), f, '--boxes'], capture_output=True, text=True,
                           timeout=max(.1, END[0] - time.monotonic()))
    out = []
    for l in r.stdout.splitlines():
        q = l.split('\t')
        if len(q) < 3:
            continue
        tl, tr = (tuple(float(v) for v in c.split(',')) for c in q[2].split(';')[:2])
        if (tr[0] - tl[0]) * img.shape[1] > abs(tr[1] - tl[1]) * img.shape[0]:
            out.append(q[1])
    return out


def norm(t):
    return re.sub(r'[^A-Z0-9]', '', t.upper())


def same(read, known):
    return len(known) >= 4 and difflib.SequenceMatcher(None, read, known).ratio() >= .8


def letters(img):
    """Uitgerolde ring (hoogte = straal, buiten boven): masker van losse letters, op kleur én licht."""
    lab = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32), (0, 0), 1.5)
    dev = np.abs(lab - cv2.GaussianBlur(lab, (0, 0), 40))
    return np.max([dev[..., c] / max(2.2, 1.48 * 4.5 * float(np.median(dev[..., c]))) for c in range(3)], 0)


def arc_turn(bgr, known):
    """(graden met de klok mee om rechtop te komen, [gelezen]) of None. known: artiest en titel(s)."""
    END[0] = time.monotonic() + BUDGET
    h, w = bgr.shape[:2]; R = min(h, w) / 2
    names = {norm(k) for k in known if len(norm(k)) >= 4}
    r0, r1 = R * .6, R * .985; n = int(np.pi * (r0 + r1) * .5)            # halve schaal langs de omtrek
    th = np.arange(int(n * 2)) * 2 * np.pi / n; rr = np.arange(r1, r0, -2.0)[:, None]
    u = cv2.remap(cv2.GaussianBlur(bgr, (0, 0), 1.0), (w / 2 + rr * np.sin(th)[None]).astype(np.float32),
                  (h / 2 - rr * np.cos(th)[None]).astype(np.float32), cv2.INTER_LINEAR)   # twee rondjes: een woord over de naad blijft heel
    m = (letters(u) > 1).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    k, _, st, ce = cv2.connectedComponentsWithStats(m)
    px = R / 58.5 / 2                                      # px per mm op deze strook
    box = [tuple(st[i, :4]) + (ce[i][0],) for i in range(1, k) if 1.8 * px <= st[i, 3] <= 9 * px and st[i, 2] <= 9 * px]
    found = []
    if not box:
        return None
    hs = np.array([b[3] for b in box]); ys = np.array([b[1] + b[3] / 2 for b in box])
    rows = []
    for b, hh, y in sorted(zip(box, hs, ys), key=lambda z: -z[1]):         # rijen van even hoge letters op dezelfde straal
        for row in rows:
            if abs(row[0] - y) < .25 * hh and abs(row[1] - hh) < .25 * hh:
                row[2].append(b); break
        else:
            rows.append([y, hh, [b]])
    for y, hh, bs in rows:
        bs = sorted(bs, key=lambda b: b[0])
        if len(bs) < 8:
            continue
        sp = [bs[i][0] - bs[i - 1][0] - bs[i - 1][2] for i in range(1, len(bs))]
        gaps = [0] + [i + 1 for i, v in enumerate(sp) if v > max(1.5 * hh, 3 * float(np.median(sp)))] + [len(bs)]   # een spatie hoort bij de zin
        for a, e in zip(gaps, gaps[1:]):
            g = bs[a:e]
            if not 4 <= len(g) <= 40:
                continue
            pad = max(3, int(.18 * hh)); H = int(1.6 * hh); parts = [np.full((H, 2 * H), 255, np.uint8)]
            for x, yy, ww, h2, _ in g:
                t = np.full((H, ww + 2 * pad), 255, np.uint8); top = (H - h2) // 2
                t[top:top + h2, pad:pad + ww] = 255 - 255 * m[yy:yy + h2, x:x + ww]; parts.append(t)
            line = np.hstack(parts + [parts[0]]); line = cv2.copyMakeBorder(line, H // 2, H // 2, 0, 0, cv2.BORDER_CONSTANT, value=255)
            s = 64 / hh; line = cv2.GaussianBlur(cv2.resize(line, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC), (0, 0), 1.2)
            mid = (g[0][0] + g[-1][0] + g[-1][2]) / 2 / n * 360 % 360
            for out in (True, False):
                text = norm(''.join(ocr(line if out else cv2.rotate(line, cv2.ROTATE_180))))
                hit = next((q for q in names if same(text, q)), None)
                if hit:
                    found.append((hit, (mid if out else mid + 180) % 360))
    if len({f[0] for f in found}) < 2:
        return None                                        # één woord is te weinig: artiest én titel
    v = np.exp(1j * np.radians([f[1] for f in found])); c = np.degrees(np.angle(v.mean())) % 360
    if max(abs((f[1] - c + 180) % 360 - 180) for f in found) > 12:
        return None
    return round(float(-c) % 360, 1), sorted({f[0] for f in found})


def number_turn(bgr, numbers):
    """(graden met de klok mee, nummer) of None. numbers: barcodes en catalogusnummers van de release."""
    END[0] = time.monotonic() + BUDGET
    known = {re.sub(r'\D', '', x) for x in numbers}; known = {k.lstrip('0') for k in known if len(k) >= 7}
    if not known:
        return None
    hits = {}
    for deg, r in TURN.items():
        g = cv2.cvtColor(bgr if r is None else cv2.rotate(bgr, r), cv2.COLOR_BGR2GRAY)
        # wat over 40 mm naast elkaar gelijk blijft is een lijn of vlak; losse tekst blijft over
        med = np.median(np.stack([np.roll(g, d, 1) for d in range(-480, 481, 80)]), 0).astype(np.float32)
        d = np.abs(g.astype(np.float32) - med)
        t = 255 - np.clip(d * 1.6, 0, 255).astype(np.uint8)
        H, W = t.shape; T = 900
        for y in range(0, H - 1, 600):
            for x in range(0, W - 1, 600):
                p = t[y:y + T, x:x + T]
                if (p < 120).mean() < .0005:
                    continue
                for txt in ocr(cv2.resize(p, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)):
                    z = re.sub(r'\D', '', txt).lstrip('0')
                    for k in known:
                        if len(z) >= 7 and (z in k or k in z or difflib.SequenceMatcher(None, z, k).ratio() >= .85):
                            hits[deg] = z
    return (next(iter(hits)), next(iter(hits.values()))) if len(hits) == 1 else None
