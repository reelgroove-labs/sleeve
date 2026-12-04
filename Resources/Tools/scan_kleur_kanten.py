#!/usr/bin/env python3
"""Fact: side A and side B (and C and D) are the same record, so the same vinyl. Colour differences come from the
scanner (every side is scanned and exposed separately).

Measures the colour of the vinyl (ring between label and edge) on both sides and evens out the difference to the
middle. Colour and light only, no shape.

Usage: scan_kleur_kanten.py sideA.png sideB.png   (the files are updated)"""
import sys, cv2, numpy as np


def ring_colour(img):
    h, w = img.shape[:2]; yy, xx = np.ogrid[:h, :w]
    r = np.hypot(xx - w / 2, yy - h / 2) / (w / 2)
    m = (r > .45) & (r < .9) & (img[:, :, 3] > 250)
    if m.sum() < 1000:
        return None                                   # too little vinyl visible to measure
    lin = (img[:, :, :3][m].astype(np.float32) / 255) ** 2.2        # compare in linear light
    return np.median(lin, 0)


DARK = (12 / 255) ** 2.2        # a channel in which the vinyl is (almost) black measures nothing
SCANNER = (0.85, 1.18)          # the most one record can differ in light between two scans


def gains(ca, cb, first_only=False):
    """Fact: two scans of the same record differ by a small change in exposure per channel. Returns the correction to
    the middle per side, or None if the difference is larger than a scanner can explain (then the sides really
    differ, such as marbled vinyl). A channel in which the vinyl is almost black (red on blue vinyl) says nothing
    about exposure and stays as it is. (Without this a white label turned blue-green: 0.5.27, Urban Solitude blue.)"""
    target = cb if first_only else (ca + cb) / 2; out = []   # first_only: side 1 to side 2 (which is already evened out)
    for c in (ca, cb):
        g = target / np.maximum(c, 1e-6)
        g[np.minimum(ca, cb) < DARK] = 1.0
        out.append(g)
    if any((g < SCANNER[0]).any() or (g > SCANNER[1]).any() for g in out):
        return None
    return out


def main():
    a, b = sys.argv[1], sys.argv[2]; first_only = '--first-only' in sys.argv[3:]
    A = cv2.imread(a, cv2.IMREAD_UNCHANGED); B = cv2.imread(b, cv2.IMREAD_UNCHANGED)
    if any(x is None or x.ndim != 3 or x.shape[2] != 4 for x in (A, B)):
        print('a side could not be read as a cut-out image; both kept as scanned'); return
    ca, cb = ring_colour(A), ring_colour(B)
    if ca is None or cb is None:
        print('too little vinyl visible to compare the colour; both kept as scanned'); return
    found = gains(ca, cb, first_only)
    if found is None:
        print('sides differ more in colour than a scanner explains; both kept as scanned'); return
    for path, img, gain in ((a, A, found[0]), (b, B, found[1]))[:1 if first_only else 2]:
        if np.allclose(gain, 1.0, atol=.004):
            print(path.split('/')[-1], 'already the same colour; kept as scanned'); continue
        lin = (img[:, :, :3].astype(np.float32) / 255) ** 2.2 * gain
        img[:, :, :3] = np.clip(lin ** (1 / 2.2) * 255 + .5, 0, 255).astype(np.uint8)
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None
        with Image.open(path) as im:
            keep = {k: im.info[k] for k in ('dpi', 'icc_profile') if k in im.info}   # dpi and colour profile stay (archive)
        out = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA))
        out.save(path, **keep)
        print(path.split('/')[-1], 'gain per channel (B,G,R):', np.round(gain, 3).tolist())


if __name__ == '__main__':
    main()
