#!/usr/bin/env python3
"""Hard-to-read text on CD parts, only when the orientation is not known yet (CD only; vinyl does not use this).

arc_turn: text in an arc on a CD label (Graduated Fool: separate copper letters). The ring is unrolled and the
letters are moved together. Fact: text with its top outwards is centred at the top, text with its top inwards is
centred at the bottom. Artist and title must give the same orientation.

number_turn: a small number between printed lines on a card (Who's Your Momma). The lines are filtered out; the
number must be a number of this release and readable in exactly one orientation. (Claude, 3 Dec 2026)"""
import difflib, os, re, subprocess, sys, tempfile, time
import cv2, numpy as np
import scan_upright as R

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
TURN = {0: None, 90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
# Fact (3 Dec): when macOS has lost the reading model, one read takes 2 minutes instead of 0.4 s, and stopping early
# means the model never gets ready. So one long limit for all reading together. Not in time = error: the part keeps
# its doubt.
BUDGET = 300
END = [0.0]


def ocr(img, mode='--boxes'):
    """Lines that are upright. macOS also reads upside down: the corners of the text box tell how the line stands."""
    if R.CD_OCR_JOB and (R.ocr_unavailable() or time.monotonic() >= END[0]):
        return []
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, 't.png'); cv2.imwrite(f, img)
        if R.CD_OCR_JOB:
            lines = R.read_boxes(f, fast_only=mode == '--fast-boxes')
        else:
            lines = subprocess.run([os.path.join(HERE, 'sleeve_ocr'), f, mode], capture_output=True, text=True,
                                   timeout=max(.1, END[0] - time.monotonic())).stdout
    out = []
    for l in lines.splitlines():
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
    """Unrolled ring (height = radius, outside on top): mask of separate letters, on colour and light."""
    lab = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32), (0, 0), 1.5)
    dev = np.abs(lab - cv2.GaussianBlur(lab, (0, 0), 40))
    return np.max([dev[..., c] / max(2.2, 1.48 * 4.5 * float(np.median(dev[..., c]))) for c in range(3)], 0)


def arc_turn(bgr, known):
    """(degrees clockwise to get upright, [texts read]) or None. known: artist and title(s)."""
    END[0] = time.monotonic() + BUDGET
    h, w = bgr.shape[:2]; R = min(h, w) / 2
    names = {norm(k) for k in known if len(norm(k)) >= 4}
    r0, r1 = R * .6, R * .985; n = int(np.pi * (r0 + r1) * .5)            # half scale along the circumference
    th = np.arange(int(n * 2)) * 2 * np.pi / n; rr = np.arange(r1, r0, -2.0)[:, None]
    u = cv2.remap(cv2.GaussianBlur(bgr, (0, 0), 1.0), (w / 2 + rr * np.sin(th)[None]).astype(np.float32),
                  (h / 2 - rr * np.cos(th)[None]).astype(np.float32), cv2.INTER_LINEAR)   # two turns: a word across the seam stays whole
    m = (letters(u) > 1).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    k, _, st, ce = cv2.connectedComponentsWithStats(m)
    px = R / 58.5 / 2                                      # px per mm on this strip
    box = [tuple(st[i, :4]) + (ce[i][0],) for i in range(1, k) if 1.8 * px <= st[i, 3] <= 9 * px and st[i, 2] <= 9 * px]
    found = []
    if not box:
        return None
    hs = np.array([b[3] for b in box]); ys = np.array([b[1] + b[3] / 2 for b in box])
    rows = []
    for b, hh, y in sorted(zip(box, hs, ys), key=lambda z: -z[1]):         # rows of letters of equal height on the same radius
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
        gaps = [0] + [i + 1 for i, v in enumerate(sp) if v > max(1.5 * hh, 3 * float(np.median(sp)))] + [len(bs)]   # a space belongs to the sentence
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
                matches = [(difflib.SequenceMatcher(None, text, name).ratio(), name)
                           for name in names if same(text, name)]
                if matches:
                    score, name = max(matches)
                    found.append((name, (mid if out else mid + 180) % 360, score))
    if os.environ.get('SLEEVE_CD_TESSERACT') != '1':
        if len({name for name, _, _ in found}) < 2:
            return None
        votes = [angle for _, angle, _ in found]
        center = np.degrees(np.angle(np.exp(1j * np.radians(votes)).mean())) % 360
        if any(abs((angle - center + 180) % 360 - 180) > 12 for angle in votes):
            return None
        return round(float(-center) % 360, 1), sorted({name for name, _, _ in found})
    angles = {}
    for name in {match[0] for match in found}:
        best = max(score for key, _, score in found if key == name)
        strong = [angle for key, angle, score in found if key == name and score >= best - .02]
        # The strip repeats across the seam. Give each word one vote, and
        # prefer its complete reading over shortened fragments of that word.
        center = np.degrees(np.angle(np.exp(1j * np.radians(strong)).mean())) % 360
        if any(abs((angle - center + 180) % 360 - 180) > 4 for angle in strong):
            continue
        angles[name] = center
    if len(angles) < 2:
        return None
    votes = list(angles.values())
    center = np.degrees(np.angle(np.exp(1j * np.radians(votes)).mean())) % 360
    if any(abs((angle - center + 180) % 360 - 180) > 4 for angle in votes):
        return None
    return round(float(-center) % 360, 2), sorted(angles)



def number_turn(bgr, numbers):
    """(degrees clockwise, number) or None. numbers: barcodes and catalogue numbers of the release."""
    known = {re.sub(r'\D', '', x) for x in numbers}; known = {k.lstrip('0') for k in known if len(k) >= 7}
    if not known:
        return None
    # An exact known number needs no fuzzy matching or accurate-model warmup.
    END[0] = time.monotonic() + 30
    try:
        quick = number_votes(bgr, known, '--fast-boxes')
    except subprocess.TimeoutExpired:
        quick = None
    if quick is not None:
        return quick
    END[0] = time.monotonic() + BUDGET
    if R.CD_OCR_JOB and (R.accurate_is_slow() or R.ocr_unavailable()):
        return None
    return number_votes(bgr, known, '--boxes')


def number_votes(bgr, known, mode):
    hits = {}
    for deg, r in TURN.items():
        g = cv2.cvtColor(bgr if r is None else cv2.rotate(bgr, r), cv2.COLOR_BGR2GRAY)
        # what stays the same over 40 mm side by side is a line or area; separate text remains
        med = np.median(np.stack([np.roll(g, d, 1) for d in range(-480, 481, 80)]), 0).astype(np.float32)
        d = np.abs(g.astype(np.float32) - med)
        t = 255 - np.clip(d * 1.6, 0, 255).astype(np.uint8)
        H, W = t.shape; T = 900
        for y in range(0, H - 1, 600):
            for x in range(0, W - 1, 600):
                p = t[y:y + T, x:x + T]
                if (p < 120).mean() < .0005:
                    continue
                if time.monotonic() >= END[0]:
                    return None
                for txt in ocr(cv2.resize(p, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC), mode):
                    z = re.sub(r'\D', '', txt).lstrip('0')
                    if mode == '--fast-boxes':
                        if z in known:
                            hits[deg] = z
                    elif len(z) >= 7 and any(z in k or k in z or difflib.SequenceMatcher(None, z, k).ratio() >= .85
                                             for k in known):
                        hits[deg] = z
    return (next(iter(hits)), next(iter(hits.values()))) if len(hits) == 1 else None
