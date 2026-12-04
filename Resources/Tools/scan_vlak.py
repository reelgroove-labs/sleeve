#!/usr/bin/env python3
"""Option: even out the brightness of plain vinyl (owner's choice, 14 Nov, 'option 1').

White vinyl sometimes shows light grey patches after scanning (light of the scanner, the edge of the glass): Queen
2021 side A, brightness 95 against 99. Measured, not invented: per spot the brightness of the vinyl over a few mm
(mean of the surroundings), compared with how light the vinyl is all around at the same distance from the centre
(90th percentile). So what is the same all around (the rounded edge, the run-out) stays as it is. Where it is
darker, only the brightness goes up (all three colours by the same factor); grooves, dust and scratches stay as
scanned.

Only for plain vinyl (one colour), only brightening, at most 8 L. Label and hole stay untouched. Off by default;
when it happens, the result says so.

Usage as a program: scan_vlak.py <in.png> <out.png>  (prints one json line)"""
import json, sys

import cv2
import numpy as np

MAX_L = 8.0          # at most this many L units lighter
PLAIN = 0.90         # plain: this much of the vinyl must lie within ΔE 12 of the median colour
INNER = 0.30         # nothing within 30% of the radius (hole); the label is excluded by colour (LP label 100 mm: 33%)


def level(img, dpi):
    """img: BGR or BGRA, the cut-out record (round, centre = centre of the image). Returns (img, info)."""
    h, w = img.shape[:2]
    alpha = img[..., 3] if img.ndim == 3 and img.shape[2] == 4 else np.full((h, w), 255, np.uint8)
    bgr = img[..., :3]
    k = max(1, int(round(dpi / 150)))                      # work at about 150 dpi (0.17 mm): includes a narrow strip along the edge
    sw, sh = max(8, w // k), max(8, h // k)
    lab = cv2.cvtColor(cv2.resize(bgr, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2LAB).astype(np.float32)
    am = cv2.resize(alpha, (sw, sh), interpolation=cv2.INTER_AREA) > 250
    yy, xx = np.mgrid[0:sh, 0:sw]
    r = np.hypot(xx - sw / 2, yy - sh / 2) / (min(sw, sh) / 2)
    ring = am & (r > INNER + .05) & (r < .97)
    if ring.sum() < 100:
        return img, {'levelled': False, 'why': 'too little vinyl to measure'}
    med = np.median(lab[ring], 0)
    dE = np.linalg.norm(lab - med, axis=2)
    plain = float((dE[ring] < 12).mean())
    if plain < PLAIN:
        return img, {'levelled': False, 'plain': round(plain, 3),
                     'why': f'the vinyl is not one plain colour ({100 * plain:.0f}% near its main colour); tone not levelled'}
    if med[0] * 100 / 255 < 60:
        # dark vinyl: there the patches are gloss (lighter), not shadow; brightening would spread the gloss everywhere
        return img, {'levelled': False, 'plain': round(plain, 3), 'why': 'only light vinyl is levelled (dark vinyl shows gloss, not shade)'}
    vin = am & (r > INNER) & (dE < 12)
    # Measure all around: at each distance from the centre the record is even by itself (the rounded edge and the run-
    # out are also equally light all around). A spot darker than the rest at the same distance is scan light, not
    # record. In polar coordinates: 0.5 mm in radius and 1 degree around, so a strip of a few mm along the edge counts
    # too (Queen 2021 side A top right: 96.5 -> 98.5 with 99.2 all around; measuring broader made the neighbours
    # overshoot).
    L = lab[..., 0] * 100 / 255
    c = (sw / 2, sh / 2); Rp = min(sw, sh) / 2; NA = 1440
    pol = lambda a_: cv2.warpPolar(a_, (int(Rp), NA), c, Rp, cv2.WARP_POLAR_LINEAR)
    PL, PM = pol(L.astype(np.float32)), pol(vin.astype(np.float32))
    mm_px = 25.4 / dpi * k
    sr = max(.5 / mm_px, 1.0); st = 1 / 360 * NA
    blur = lambda a_: cv2.GaussianBlur(cv2.copyMakeBorder(a_, int(4 * st), int(4 * st), 0, 0, cv2.BORDER_WRAP), (0, 0), sigmaX=sr, sigmaY=st)[int(4 * st):-int(4 * st)]
    lp = blur(PL * PM) / np.maximum(blur(PM), 1e-3)
    ok = blur(PM) > .3
    target = np.full(lp.shape[1], np.nan, np.float32)
    for col in range(lp.shape[1]):
        v_ = lp[ok[:, col], col]
        if len(v_) > NA * .5:
            target[col] = np.percentile(v_, 90)
    if np.isnan(target).all():
        return img, {'levelled': False, 'why': 'too little vinyl to measure'}
    d = np.clip(target[None, :] - lp, 0, MAX_L)
    d[:, np.isnan(target)] = 0; d[~ok] = 0
    d = cv2.GaussianBlur(d.astype(np.float32), (0, 0), 1.0)
    # back to the flat image with an own conversion (cv2.warpPolar with WARP_INVERSE_MAP sometimes filled in random
    # values, 15 Nov: 98 L on a CD); outside the circle 0, wrapping around
    ang = (np.arctan2(yy - c[1], xx - c[0]) % (2 * np.pi)) / (2 * np.pi) * NA
    rad = np.hypot(xx - c[0], yy - c[1]) / Rp * PL.shape[1]
    wrap = lambda a_: np.vstack([a_[-1:], a_, a_[:1]]).astype(np.float32)
    back = lambda a_: cv2.remap(wrap(a_), rad.astype(np.float32), (ang + 1).astype(np.float32), cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    D = back(d) * (am & (r > INNER))
    lpc = back(np.nan_to_num(lp, nan=99))
    if float(D[vin].max()) < .5:
        return img, {'levelled': False, 'plain': round(plain, 3), 'why': 'the vinyl tone is already even'}
    gain = 1 + D / np.maximum(lpc, 20)                     # same factor for B, G and R: only lighter, same colour
    G = cv2.resize(gain, (w, h), interpolation=cv2.INTER_CUBIC)[..., None]
    out = np.clip(bgr.astype(np.float32) * G, 0, 255)
    out = np.where(G > 1.0005, out.round(), bgr).astype(np.uint8)   # where nothing changes: exactly the original
    res = np.dstack([out, alpha]) if img.ndim == 3 and img.shape[2] == 4 else out
    return res, {'levelled': True, 'plain': round(plain, 3), 'max_L': round(float(D[vin].max()), 1),
                 'mean_L': round(float(D[vin].mean()), 2)}


def main():
    src, dst = sys.argv[1], sys.argv[2]
    img = cv2.imread(src, cv2.IMREAD_UNCHANGED)
    dpi = 0.0
    try:
        from PIL import Image
        with Image.open(src) as im:
            dpi = float((im.info.get('dpi') or (0, 0))[0])
    except Exception:
        pass
    if not dpi:
        dpi = img.shape[1] / (300 / 25.4)                  # LP size as fallback
    out, info = level(img, dpi)
    cv2.imwrite(dst, out)
    print(json.dumps(info))


if __name__ == '__main__':
    main()
