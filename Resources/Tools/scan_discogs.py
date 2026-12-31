#!/usr/bin/env python3
"""Matches the orientation and colour of a (stitched) scan to Discogs.

Fetches the photos of a Discogs release, finds the photo that fits the scan best (same label or sleeve) and takes
over:
- the orientation: upright as on Discogs (record: exact angle, label straight; sleeve: in steps of 90 degrees,
scan_stitch already straightens)
- the colour: the main colour (for example orange vinyl) is moved to the Discogs colour; white, black and grey stay
as they are

Usage:
  python3 scan_discogs.py scan.png https://www.discogs.com/release/33664818-...
  python3 scan_discogs.py scan.png own_photo.jpg      (own reference photo)
    [--out other.png]   default: overwrite scan.png
    [--orientation-only]   orientation only   [--colour-only]   colour only
Works without a Discogs account (public API)."""
import argparse, io, json, math, os, re, sys, urllib.request
import numpy as np
import cv2
from PIL import Image
Image.MAX_IMAGE_PIXELS = None

UA = 'Sleeve/0.3.1'
MAX_PHOTO_SKEW = 6.0   # degrees: a smaller deviation of a Discogs photo means it was photographed at an angle


def get(url):
    """Fetches through scan_net: once per address, remembered, retried on 'too many requests'."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import scan_net
    return scan_net.fetch(url)


def release_images(url, with_metadata=False):
    m = re.search(r'/release/(\d+)', url)
    if not m:
        mm = re.search(r'/master/(\d+)', url)
        if not mm:
            sys.exit('no Discogs release found in the link')
        master = json.loads(get(f'https://api.discogs.com/masters/{mm.group(1)}'))
        rid = master['main_release']
    else:
        rid = m.group(1)
    rel = json.loads(get(f'https://api.discogs.com/releases/{rid}'))
    out = []; roles=[]
    for im in rel.get('images', []):
        try:
            data = get(im['uri'])
            arr = np.asarray(Image.open(io.BytesIO(data)).convert('RGB'))
            out.append(cv2.cvtColor(arr, cv2.COLOR_RGB2BGR));roles.append(im.get("type","secondary"))
        except Exception:
            pass
    if with_metadata:return rel.get('title',''),out,roles
    return rel.get('title', ''), out


def on_white(rgba):
    bgr = rgba[..., :3].astype(np.float32); a = rgba[..., 3:4].astype(np.float32) / 255
    return (bgr * a + 255 * (1 - a)).astype(np.uint8)


_PHOTO_FEATS = {}


def _photo_feats(sift, im):
    """Points of a Discogs photo: computed once (the same photo is compared with every scan)."""
    import hashlib
    key = (im.shape, hashlib.blake2b(np.ascontiguousarray(im).tobytes(), digest_size=16).digest())
    if key not in _PHOTO_FEATS:
        _PHOTO_FEATS[key] = sift.detectAndCompute(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), None)
    return _PHOTO_FEATS[key]


def matches(ours, imgs, with_coverage=False):
    """All Discogs photos that match: [(matches, index, transform ours -> discogs)], best first."""
    sift = cv2.SIFT_create(4000)
    g = cv2.cvtColor(ours, cv2.COLOR_BGR2GRAY)
    k1, d1 = sift.detectAndCompute(g, None)
    found = []
    if d1 is None or len(d1) < 10:
        return found
    for n, im in enumerate(imgs):
        k2, d2 = _photo_feats(sift, im)
        if d2 is None or len(d2) < 10:
            continue
        m = cv2.BFMatcher().knnMatch(d1, d2, k=2)
        good = [a for a, b in (x for x in m if len(x) == 2) if a.distance < 0.75 * b.distance]
        if len(good) < 12:
            continue
        src = np.float32([k1[x.queryIdx].pt for x in good]); dst = np.float32([k2[x.trainIdx].pt for x in good])
        M, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=4)
        if M is None:
            continue
        k = int(inl.sum())
        if k >= 20:
            selected=inl.ravel()>0
            coverage=min(cv2.contourArea(cv2.convexHull(points[selected]))/(image.shape[0]*image.shape[1]) for points,image in [(src,ours),(dst,im)])
            found.append((k,n,M,coverage) if with_coverage else (k,n,M))
    return sorted(found, key=lambda x: -x[0])


def orientation_matches(found):
    """Keep the strongest usable transform per photo, best first."""
    photos = {}
    for match in sorted(found, key=lambda row: -row[0]):
        _, index, matrix, _ = match
        if np.isfinite(matrix).all() and math.hypot(matrix[0, 0], matrix[1, 0]) > .05:
            photos.setdefault(index, match)
    return list(photos.values())


def agreed_photo_angle(matches, disc=False):
    """Require agreement before rounding. Unwrap angles around the best photo."""
    if not matches:
        return None
    angles = [math.degrees(math.atan2(matrix[1, 0], matrix[0, 0])) % 360
              for _, _, matrix, _ in matches]
    deltas = [(value - angles[0] + 180) % 360 - 180 for value in angles]
    if max(deltas) - min(deltas) > 10:
        return None
    if disc:
        return angles[0]
    quarter = round(angles[0] / 90) * 90 % 360
    if any(abs((value - quarter + 180) % 360 - 180) > 12 for value in angles):
        return None
    return quarter


def matched_orientation(found, disc=False, *, allow_cd_hint=False):
    """Use a clear photo match, comparing every strong rival on the circle."""
    valid = orientation_matches(found)
    if not valid:
        return None
    inliers, _, _, coverage = valid[0]
    if inliers < 40 and not (disc and allow_cd_hint and inliers >= 30 and coverage >= .15):
        return None
    # A small logo on another page is not evidence against a full cover.
    contenders = [match for match in valid if match[0] > .8 * inliers
                  and not (coverage >= .1 and match[3] < .25 * coverage)]
    angle = agreed_photo_angle(contenders, disc)
    return (angle, inliers) if angle is not None else None


def hsv_f(bgr):
    h = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV_FULL).astype(np.float32)
    return h[..., 0] * 360 / 256, h[..., 1] / 255, h[..., 2] / 255


def main():
    return main_with_memory()


def main_with_memory():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('scan'); p.add_argument('discogs', help='Discogs link or your own reference photo')
    p.add_argument('extra', nargs='*', help='more reference photos of your own')
    p.add_argument('--out'); p.add_argument('--orientation-only', action='store_true'); p.add_argument('--colour-only', action='store_true')
    a = p.parse_args()
    with Image.open(a.scan) as original:
        source_mode=original.mode
        metadata = {key:original.info[key] for key in ('dpi','icc_profile') if key in original.info}
    from scan_memory import MemoryLease
    with MemoryLease(39 if metadata else 27,phase='Comparing rotation with Discogs'):
        return apply_reference(a,source_mode,metadata)


def apply_reference(a,source_mode,metadata):
    raw = cv2.imread(a.scan, cv2.IMREAD_UNCHANGED)
    if raw is None:
        sys.exit(f'can’t read {a.scan}')
    if raw.ndim == 2:
        raw = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGRA)
    if raw.shape[2] == 3:
        raw = np.dstack([raw, np.full(raw.shape[:2], 255, np.uint8)])
    if os.path.exists(a.discogs):                       # own reference photo(s) instead of Discogs
        title = os.path.basename(a.discogs); imgs = []
        for pth in [a.discogs] + (a.extra or []):
            arr = np.asarray(Image.open(pth).convert('RGB'))
            s0 = 1600 / max(arr.shape[:2])
            if s0 < 1:
                arr = cv2.resize(arr, None, fx=s0, fy=s0, interpolation=cv2.INTER_AREA)
            imgs.append(cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
    else:
        title, imgs = release_images(a.discogs)
    if not imgs:
        sys.exit('no photos found for this Discogs release')
    s = 1000 / max(raw.shape[:2])
    small = cv2.resize(raw, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    ours = on_white(small)
    detailed = matches(ours, imgs,with_coverage=True)
    found=[item[:3] for item in detailed]
    if not found:
        sys.exit(f'no Discogs photo found that matches the scan ({title})')
    k, n, M = found[0]
    ang = float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))     # angle ours -> discogs (image coordinates)
    round_ = small[..., 3].mean() / 255 < 0.9                 # transparent corners = record
    print(f'Discogs: {title} — photo {n + 1} fits best ({k} matches)')
    if detailed[0][3]>=.20:print(f'SLEEVE_REFERENCE_IDENTITY {n+1}')

    out = raw
    del raw
    changed=False
    # colour: compare only coloured parts of the scan with the same spot on Discogs
    if not a.orientation_only:
        best = None                                           # photo with the largest coloured area
        for _, nn, MM in found:
            Mi = cv2.invertAffineTransform(MM)
            ref = cv2.warpAffine(imgs[nn], Mi, (ours.shape[1], ours.shape[0]), flags=cv2.INTER_AREA, borderValue=(0, 0, 0))
            cover = cv2.warpAffine(np.ones(imgs[nn].shape[:2], np.uint8), Mi, (ours.shape[1], ours.shape[0])) > 0
            b1 = cv2.GaussianBlur(ours, (0, 0), 3); b2 = cv2.GaussianBlur(ref, (0, 0), 3)
            h1, s1, v1 = hsv_f(b1); h2, s2, v2 = hsv_f(b2)
            mm = cover & (small[..., 3] > 128) & (s1 > 0.35) & (v1 > 0.25) & (s2 > 0.25)
            mm = cv2.erode(mm.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
            if best is None or mm.sum() > best[0]:
                best = (mm.sum(), nn, mm, h1, s1, v1, h2, s2, v2)
        _, nc, m, h1, s1, v1, h2, s2, v2 = best
        if m.sum() > 0.02 * m.size:
            changed=True
            # main colour of the scan (circular mean of the hue)
            hc = np.degrees(np.arctan2(np.sin(np.radians(h1[m])).mean(), np.cos(np.radians(h1[m])).mean())) % 360
            near = m & (np.abs(((h1 - hc + 180) % 360) - 180) < 25)
            dh = float(np.median(((h2[near] - h1[near] + 180) % 360) - 180))
            sr = float(np.median(s2[near] / np.maximum(s1[near], 1e-3)))
            vr = float(np.median(v2[near] / np.maximum(v1[near], 1e-3)))
            dh = float(np.clip(dh, -30, 30)); sr = float(np.clip(sr, 0.75, 1.35)); vr = float(np.clip(vr, 0.8, 1.25))
            for y0 in range(0, out.shape[0], 256):         # in strips: little memory at 1200 dpi
                blk = out[y0:y0 + 256, :, :3]
                H, S, V = hsv_f(blk)
                w = np.clip(1 - np.abs(((H - hc + 180) % 360) - 180) / 35, 0, 1) * np.clip((S - 0.2) / 0.2, 0, 1)
                H = (H + dh * w) % 360; S = np.clip(S * (1 + (sr - 1) * w), 0, 1); V = np.clip(V * (1 + (vr - 1) * w), 0, 1)
                hsv = np.dstack([H * 256 / 360, S * 255, V * 255]).clip(0, 255).astype(np.uint8)
                out[y0:y0 + 256, :, :3] = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR_FULL)
            print(f'color (photo {nc + 1}): main hue {hc:.0f} degrees -> {dh:+.1f}, saturation x{sr:.2f}, brightness x{vr:.2f}')
        else:
            print('color: too little colored area to compare, not adjusted')
    # orientation
    if not a.colour_only:
        # Record: the label is already straightened on its own text. A Discogs photo is often a few degrees off itself
        # (Urban Solitude: -1.9 to +3.5), then take over the quarter turn only. If the photo differs a lot, the label
        # text was designed at an angle (FIRE: +35 degrees): then follow the photo.
        rot = 90 * round(ang / 90)
        if round_ and abs(ang - rot) > MAX_PHOTO_SKEW:
            rot = ang
        if abs(rot) >= 0.2:
            changed=True
            if rot % 90 == 0 and (not round_ or out.shape[0] == out.shape[1]):
                # Exact quarter turns need no interpolation, padding or lost edge pixels.
                out = np.ascontiguousarray(np.rot90(out, -int(round(rot / 90))))
            else:
                h, w = out.shape[:2]
                turn = -rot
                if round_:
                    # The Discogs photo is often slightly off itself (Hotel New York side A: 1.5 degrees). After
                    # following the photo, measure the straight text lines on the label and straighten that remainder
                    # too (one rotation).
                    from scan_cutout import text_line_angle, TEXT_LINE_MIN
                    trial = cv2.warpAffine(out, cv2.getRotationMatrix2D((w / 2, h / 2), turn, 1.0), (w, h), flags=cv2.INTER_LINEAR)
                    s = min(h, w); lb = int(s * .18)
                    label = Image.fromarray(np.ascontiguousarray(trial[h // 2 - lb:h // 2 + lb, w // 2 - lb:w // 2 + lb, :3][..., ::-1]))
                    rest = text_line_angle(label)
                    if rest is not None and abs(rest) >= TEXT_LINE_MIN:
                        turn += rest
                        print(f'text lines re-measured after the Discogs photo: another {rest:+.1f} degrees adjusted')
                R = cv2.getRotationMatrix2D((w / 2, h / 2), turn, 1.0)
                out = cv2.warpAffine(out, R, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
            how='exactly as the Discogs photo' if rot % 90 else 'per quarter turn'
            print(f'orientation: rotated {rot:+.1f} degrees ({"record" if round_ else "cover"}, {how}; Discogs photo was {ang:+.1f})')
    destination=a.out or a.scan
    if not changed and source_mode=='RGBA' and os.path.splitext(destination)[1].lower()==os.path.splitext(a.scan)[1].lower():
        if os.path.abspath(destination)!=os.path.abspath(a.scan):
            import shutil
            shutil.copy2(a.scan,destination)
        print('image unchanged; saving again skipped')
        print('done:',destination)
        return
    if metadata:
        Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGRA2RGBA)).save(a.out or a.scan, compress_level=1, **metadata)
    else:
        cv2.imwrite(a.out or a.scan, out, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    print('done:', a.out or a.scan)


if __name__ == '__main__':
    main()
