#!/usr/bin/env python3
"""Cuts a sticker out of one scan (the sticker on its plastic sleeve).

Facts only:
  rectangle with frame   a closed rectangle with rounded corners (the printed frame of a Music On Vinyl sticker);
the edge of the sticker lies outside it at the same distance all around. That distance is searched on all four
sides at once (the weakest side counts).
  rectangle without      a closed rectangle with rounded corners that is itself the edge (strip "new album").
  circle                 an edge that runs all around, perpendicular to the radius (round sticker), measured
precisely in 180 directions with a circle fitted through it.

Cut out with transparent corners (rectangle: rounded corners; circle: a true circle). Doubt if the edge cannot be
seen all around. Straightening happens later in the route, on the text (scan_upright).

Usage: scan_sticker.py scan.png --out sticker.png [--dpi 600]
Output: one JSON line {verdict, why, shape, size_mm, dpi, angle, ...}"""
import argparse, json, math, os, sys
import numpy as np, cv2

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
WORK = 1600            # work on an image of about 1600 px (long side)
FILL = 0.95            # a rectangle with rounded corners fills at least this much of its bounding rectangle
RIM_CIRCLE = 0.6       # this much of a circle must be visible as a continuous edge


def load(path):
    im = cv2.imread(path, cv2.IMREAD_COLOR)
    if im is None:
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None
        with Image.open(path) as p:
            im = cv2.cvtColor(np.asarray(p.convert('RGB')), cv2.COLOR_RGB2BGR)
    return im


def closed_rects(g, w, h, lo=30, hi=90):
    """Closed, almost rectangular shapes (frame or edge): the inside of the edges."""
    e = cv2.dilate(cv2.Canny(g, lo, hi), np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(255 - e, connectivity=4)
    out = []
    for i in range(1, n):
        x, y, ww, hh, a = st[i]
        if x == 0 or y == 0 or x + ww >= w or y + hh >= h or a < 0.005 * w * h:
            continue
        c = max(cv2.findContours((lab[y:y + hh, x:x + ww] == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
        c = c + np.array([x, y])
        r = cv2.minAreaRect(c); ra = r[1][0] * r[1][1]; ca = cv2.contourArea(cv2.convexHull(c))
        if ra > 0 and ca / ra > FILL:
            out.append((ra, r, ca, c))
    return sorted(out, key=lambda t: -t[0])


def outer_offset(im, rect, ang):
    """Edge of the sticker outside the frame: per side the jump in colour going outwards; the distance with a clear
    jump on all four sides. Returns (distance px, weakest strength, deskewed image, frame)."""
    h, w = im.shape[:2]; c0 = rect[0]
    R = cv2.getRotationMatrix2D(c0, ang, 1.0)
    rot = cv2.warpAffine(im, R, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    bp = np.c_[cv2.boxPoints(rect), np.ones(4)] @ R.T
    L, T = bp.min(0); Rr, B = bp.max(0); W0, H0 = Rr - L, B - T
    lab = cv2.cvtColor(rot, cv2.COLOR_BGR2LAB).astype(np.float32)
    reach = int(0.12 * min(W0, H0)); k = 4
    # colour of the sticker inside the frame (centre of the shape)
    c_in = np.median(lab[int(T + .2 * H0):int(B - .2 * H0), int(L + .2 * W0):int(Rr - .2 * W0)].reshape(-1, 3), 0)
    def prof(name):
        if name in ('top', 'bottom'):
            xs = np.arange(max(0, int(L + .15 * W0)), min(w, int(Rr - .15 * W0))); base, sg = (T, -1) if name == 'top' else (B, 1)
            rows = [int(base + sg * d) for d in range(reach) if 0 <= int(base + sg * d) < h]
            p = np.array([np.median(lab[r, xs], 0) for r in rows])
        else:
            ys = np.arange(max(0, int(T + .15 * H0)), min(h, int(B - .15 * H0))); base, sg = (L, -1) if name == 'left' else (Rr, 1)
            cols = [int(base + sg * d) for d in range(reach) if 0 <= int(base + sg * d) < w]
            p = np.array([np.median(lab[ys, c], 0) for c in cols])
        j = np.zeros(len(p))
        if len(p) > 2 * k:
            j[k:-k] = np.linalg.norm(p[2 * k:] - p[:-2 * k], axis=1)
        j[:max(k + 2, int(.01 * min(W0, H0)))] = 0
        # Printed frame: outside the frame line it is still sticker (same colour as inside). So a jump only counts if
        # its inner side is sticker, not the dark frame line (that gave a cut inside the edge: TA gold, US white, GF
        # silver 1-1.5 mm too small).
        dist = np.linalg.norm(p - c_in, axis=1) if len(p) else np.zeros(0)
        if len(p) > 2 * k and (dist[2:] < 30).any():
            ok = np.zeros(len(p), bool); ok[k:] = dist[:-k] < 30
            j[~ok] = 0
        return j
    J = {s: prof(s) for s in ('top', 'bottom', 'left', 'right')}
    n = min(len(j) for j in J.values())
    # the nearest distance where all four sides have a clear jump (a busy background has jumps everywhere further out;
    # the edge of the sticker is the first)
    best = (None, 0.0); first = None
    for o in range(k + 2, n - 2):
        s = min(float(j[max(0, o - 2):o + 3].max()) / max(float(j.max()), 1e-6) for j in J.values())
        if s > best[1] + 1e-6:
            best = (o, s)
        if first is None and s >= .5:
            first = (o, s)
    if first is not None:
        # the same jump can be stronger a few pixels further: take the strongest within 3 px, the top of that first
        # jump (averaged over the four sides), one pixel inwards (the edge pixel is mixed)
        o0 = first[0]
        prof_ = np.mean([j / max(float(j.max()), 1e-6) for j in (J[s_][:n] for s_ in J)], 0)
        o = o0 + int(np.argmax(prof_[o0:min(n, o0 + 3)]))
        best = (max(k + 1, o - 1), first[1])
    return best[0], best[1], rot, (L, T, Rr, B)


def trim_sticker_sides(crop, mask, radius, px_mm, palettes):
    """Continue a measured backing transition smoothly past the corner."""
    reach = round(.40 * px_mm)
    if reach < 3 or not palettes:
        return 0
    bg, fg = np.median(palettes, axis=0)
    trimmed = 0
    for turn in range(4):
        image = np.rot90(crop, turn)
        edge = np.rot90(mask, turn)
        shoulder = round(.74 * radius)
        source = np.ascontiguousarray(image[:round(1.45 * px_mm), shoulder:image.shape[1]-shoulder, :3])
        strip = cv2.cvtColor(source, cv2.COLOR_BGR2LAB).astype(np.float32)
        strip = cv2.GaussianBlur(strip, (0, 0), max(.8, .14 * px_mm), sigmaY=max(.6, .05 * px_mm))
        ink = np.median(strip[round(.72 * px_mm):], axis=0)
        hue = ink[:, 1:] - bg[1:]
        strength = np.sum(hue**2, axis=1)
        same_ink = (strength >= 19.**2) & (np.linalg.norm(ink[:, 1:] - fg[1:], axis=1) <= 16.)
        fraction = np.sum((strip[:, :, 1:] - bg[1:]) * hue, axis=2) / np.maximum(strength, 1.)
        stays = (fraction >= .61)
        stays = stays[:-2] & stays[1:-1] & stays[2:]
        depths = np.argmax(stays, axis=0).astype(np.float32)
        usable = same_ink & stays.any(axis=0) & (depths >= 2.) & (depths <= reach)
        # A long run of measured backing can move a side. Ignore isolated
        # highlights, then smooth the depth so the corner has no step.
        continuous = cv2.morphologyEx(np.uint8(usable)[None], cv2.MORPH_OPEN,
                                      np.ones((1, max(3, round(2.4 * px_mm))), np.uint8))[0] > 0
        if continuous.sum() < max(round(5 * px_mm), round(.045 * len(depths))):
            continue
        depths *= continuous
        profile = cv2.GaussianBlur(depths[None], (0, 0), max(1., .42 * px_mm))[0]
        # Limit the adjustment where it meets the measured rounded mask.
        # If both cuts already agree at a shoulder, keep the full profile.
        along = np.arange(len(profile))
        first = np.argmax(edge[:, shoulder:edge.shape[1]-shoulder] >= 128, axis=0)
        near_start = first[0] + np.minimum(along / max(1., .42 * px_mm), 1.) * reach
        near_end = first[-1] + np.minimum(along[::-1] / max(1., .42 * px_mm), 1.) * reach
        profile = np.minimum(profile, np.minimum(near_start, near_end))
        alpha = edge[:reach+1, shoulder:edge.shape[1]-shoulder]
        keep = np.uint8(np.rint(np.clip(np.arange(reach+1)[:, None] - profile + .5, 0., 1.) * 255))
        keep[:, profile <= .5] = 255
        replacement = np.minimum(alpha, keep)
        trimmed += np.count_nonzero(replacement != alpha)
        alpha[:] = replacement
    return trimmed


def trim_corner_backing(crop, mask, radius, px_mm):
    """Keep the rounded shape, clearing only the backing at a measured corner."""
    reach = max(3, round(.40 * px_mm))
    size = min(round(radius + 1.6 * px_mm), min(mask.shape) // 4)
    if size < 4 * reach:
        return 0
    trimmed = 0
    palettes = []
    for ys in (slice(0, size), slice(-size, None)):
        for xs in (slice(0, size), slice(-size, None)):
            alpha = mask[ys, xs]
            inside = np.uint8(alpha >= 128)
            depth = cv2.distanceTransform(inside, cv2.DIST_L2, 5)
            exterior = cv2.distanceTransform(1 - inside, cv2.DIST_L2, 5)
            lab = cv2.cvtColor(crop[ys, xs, :3], cv2.COLOR_BGR2LAB).astype(np.float32)
            bg_samples = lab[(exterior >= reach) & (exterior <= 2 * reach)]
            fg_samples = lab[(depth >= 2 * reach) & (depth <= 3 * reach)]
            if min(len(bg_samples), len(fg_samples)) < 30:
                continue
            bg, fg = np.median(bg_samples, axis=0), np.median(fg_samples, axis=0)
            # Neutral backing must be distinguishable from the local print
            # in both luminance and chroma. Foil highlights are kept.
            if bg[0] - fg[0] < 23 or np.linalg.norm(fg[1:] - bg[1:]) < 22:
                continue
            palettes.append((bg, fg))
            smooth = cv2.GaussianBlur(lab, (0, 0), max(.65, .05 * px_mm))
            bg_dist = np.linalg.norm(smooth - bg, axis=2)
            fg_dist = np.linalg.norm(smooth - fg, axis=2)
            hue = fg[1:] - bg[1:]
            chroma = (smooth[:, :, 1:] - bg[1:]) @ hue / float(hue @ hue)
            likely = ((alpha > 0) & (depth <= reach) & (smooth[:, :, 0] > fg[0] + 10)
                      & ((bg_dist < .76 * fg_dist) | (chroma <= .48)))
            reachable = np.uint8((alpha == 0) | likely)
            y, x = np.unravel_index(exterior.argmax(), exterior.shape)
            cv2.floodFill(reachable, None, (int(x), int(y)), 2, flags=8)
            remove = likely & (reachable == 2)
            if np.count_nonzero(remove) < reach * 2:
                continue
            shape = np.uint8(inside & ~remove)
            signed = (cv2.distanceTransform(shape, cv2.DIST_L2, 5)
                      - cv2.distanceTransform(1 - shape, cv2.DIST_L2, 5))
            edge = cv2.GaussianBlur(signed, (0, 0), max(.7, .055 * px_mm))
            keep = np.uint8(np.rint(np.clip(edge + .5, 0., 1.) * 255))
            near = cv2.dilate(np.uint8(remove), np.ones((5, 5), np.uint8)) > 0
            replacement = np.where(near, np.minimum(alpha, keep), alpha)
            # A rounded sticker cannot have a concave bite in a shoulder.
            # Reject the corner proposal rather than filling in a flat step.
            if any(np.any((np.maximum.accumulate(replacement, axis=axis) >= 128)
                          & (np.flip(np.maximum.accumulate(np.flip(replacement, axis), axis=axis), axis) >= 128)
                          & (replacement < 128)) for axis in (0, 1)):
                continue
            trimmed += np.count_nonzero(replacement != alpha)
            alpha[:] = replacement
    return trimmed + trim_sticker_sides(crop, mask, radius, px_mm, palettes)


def trim_white_fringe(crop, mask, radius, px_mm):
    """Refine a straight cut or a rounded shoulder, never individual columns."""
    reach = round(.18 * px_mm)
    h, w = mask.shape
    if reach < 2 or not .6 * px_mm <= radius < min(h, w) / 5:
        return 0
    original = mask.copy()
    for turn in range(4):
        image = np.rot90(crop, turn)
        edge = np.rot90(original, turn)
        n = edge.shape[1]
        span = int(np.ceil(radius + .55 * px_mm))
        if span * 3 >= n:
            continue
        # Compare mixed edge pixels with the local stock, and require
        # a light neutral backing visible outside the rounded silhouette.
        start = (edge[:span] >= 128).argmax(axis=0)
        columns = np.arange(n)
        sample = image[start + np.arange(3 * reach)[:, None], columns, :3].astype(np.float32)
        ink = np.median(sample[2 * reach:], axis=0)
        white = sample[:reach].min(axis=2)
        bright = (white > 155) & (white > ink.min(axis=1) + 40)
        depth = np.logical_and.accumulate(bright, axis=0).sum(axis=0)
        central = depth[span:-span]
        # A foil highlight may cross the cut, but must not move the edge.
        long = (np.mean(central > 0) >= .08 and np.mean(central == reach) < .01
                and np.percentile(ink[span:-span], 95, axis=0).max() < 220)
        for flip in (False, True):
            sl = slice(None, None, -1 if flip else 1)
            corner = image[:reach, sl, :3][:, :reach].astype(np.float32)
            backing = np.median(corner, axis=(0, 1))
            if backing.min() < 170 or np.ptp(backing) > 30:
                continue
            target = np.rot90(mask, turn)[:, sl]
            if long:
                inset = min(reach, int(np.percentile(central[central > 0], 99)) + 1)
                # Refit both tangent corners to the same straight line.
                outline = round_rect_mask(n, 2 * span, radius)
                target[:inset] = 0
                np.minimum(target[inset:inset + span], outline[:span], out=target[inset:inset + span])
                break
            # A thin white crescent close to a tangent on dark neutral
            # stock. Fade the correction out before the straight section.
            shoulder = slice(round(.45 * radius), span)
            local = depth[sl][shoulder]
            tone = np.median(ink[sl][shoulder], axis=0)
            if (tone.max() > 90 or np.ptp(tone) > 20 or np.any(local >= reach)
                    or np.count_nonzero(local) < max(5, round(.25 * px_mm))):
                continue
            inset = min(reach, int(local.max()) + 1)
            y, x = np.mgrid[:span, :span] + .5
            distance = radius - np.hypot(np.maximum(radius - x, 0), np.maximum(radius - y, 0))
            t = np.clip((x - radius) / (span - radius), 0, 1)
            shift = inset * (1 - t*t*(3 - 2*t)) * np.clip((radius-y)/radius, 0, 1)
            alpha = np.rint(255 * np.clip(distance - shift + .5, 0, 1)).astype(np.uint8)
            np.minimum(target[:span, :span], alpha, out=target[:span, :span])
    return int(np.count_nonzero(mask != original))


def round_rect_mask(cw, ch, r):
    m = np.zeros((ch * 4, cw * 4), np.uint8); rr = max(1, int(r * 4))
    cv2.rectangle(m, (rr, 0), (cw * 4 - rr, ch * 4), 255, -1); cv2.rectangle(m, (0, rr), (cw * 4, ch * 4 - rr), 255, -1)
    for x_, y_ in ((rr, rr), (cw * 4 - rr, rr), (rr, ch * 4 - rr), (cw * 4 - rr, ch * 4 - rr)):
        cv2.circle(m, (x_, y_), rr, 255, -1, cv2.LINE_AA)
    return cv2.resize(m, (cw, ch), interpolation=cv2.INTER_AREA)


def find_circle(im):
    """Round sticker: edge continuous all around and perpendicular to the radius; then precise (180 directions)."""
    h, w = im.shape[:2]
    g = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (0, 0), 2).astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0); gy = cv2.Sobel(g, cv2.CV_32F, 0, 1); mag = np.hypot(gx, gy)
    c = cv2.HoughCircles(g.astype(np.uint8), cv2.HOUGH_GRADIENT, dp=1, minDist=20, param1=80, param2=30,
                         minRadius=int(.08 * min(h, w)), maxRadius=int(.5 * min(h, w)))
    best = None
    for x, y, r in (c[0][:30] if c is not None else []):
        hits = n = 0
        for a in np.linspace(0, 2 * np.pi, 360, endpoint=False):
            xs, ys = int(x + r * math.cos(a)), int(y + r * math.sin(a))
            if 2 <= xs < w - 2 and 2 <= ys < h - 2:
                n += 1; win = mag[ys - 2:ys + 3, xs - 2:xs + 3]; j = np.unravel_index(np.argmax(win), win.shape); yy, xx = ys - 2 + j[0], xs - 2 + j[1]
                hits += mag[yy, xx] > 25 and abs(gx[yy, xx] * math.cos(a) + gy[yy, xx] * math.sin(a)) / max(mag[yy, xx], 1e-6) > .8
        if n > 300 and (best is None or hits / n > best[0]):
            best = (hits / n, x, y, r)
    if best is None:
        return None
    s, x, y, r = best
    pts = []
    for a in np.linspace(0, 2 * np.pi, 180, endpoint=False):
        rs = np.arange(r - 8, r + 8, .5); xs = x + rs * math.cos(a); ys = y + rs * math.sin(a)
        v = cv2.remap(g, xs.astype(np.float32).reshape(1, -1), ys.astype(np.float32).reshape(1, -1), cv2.INTER_LINEAR)[0]
        i = int(np.argmax(np.abs(np.diff(v)))); pts.append((x + rs[i] * math.cos(a), y + rs[i] * math.sin(a)))
    P = np.array(pts); D, E, F = np.linalg.lstsq(np.c_[P, np.ones(len(P))], -(P ** 2).sum(1), rcond=None)[0]
    return s, -D / 2, -E / 2, math.sqrt(max(D * D / 4 + E * E / 4 - F, 1))


def circle_crop(full, cx, cy, r):
    """Cut just inside a measured round sticker, with antialiasing at its edge."""
    n = int(2 * r) + 2
    x0, y0 = int(round(cx - r)), int(round(cy - r))
    crop = np.zeros((n, n, 4), np.uint8)
    sx0, sy0 = max(0, x0), max(0, y0)
    sub = full[sy0:y0 + n, sx0:x0 + n]
    crop[sy0 - y0:sy0 - y0 + sub.shape[0], sx0 - x0:sx0 - x0 + sub.shape[1], :3] = sub
    yy, xx = np.mgrid[0:n, 0:n]
    distance = np.hypot(xx - (cx - x0), yy - (cy - y0))
    crop[:, :, 3] = (np.clip(r - .7 - distance + .5, 0, 1) * 255).astype(np.uint8)
    return crop


def oversized_probe(cw, ch, width, height, dpi):
    """The last colour check can trim at most 1.5 mm per edge."""
    margin = 2*math.ceil(1.5*(dpi or 300.)/25.4)
    return round(max(0,cw-margin)*max(0,ch-margin)/(width*height),4) > .15


def main():
    p = argparse.ArgumentParser(); p.add_argument('scan'); p.add_argument('--out', required=True); p.add_argument('--dpi', type=float, default=0.0)
    p.add_argument('--vinyl', action='store_true', help='check the scanner backing at framed vinyl sticker edges')
    p.add_argument('--small-probe',action='store_true',help='reject oversized sticker candidates before rendering')
    a = p.parse_args()
    full = load(a.scan); H, W = full.shape[:2]
    dpi = a.dpi
    if not dpi:
        try:
            import scan_dpi; dpi = scan_dpi.read(a.scan) or 0.0
        except Exception:
            dpi = 0.0
    s = min(1.0, WORK / max(H, W)); im = cv2.resize(full, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else full.copy()
    h, w = im.shape[:2]; g = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (0, 0), 2)
    res = {'verdict': 'GOOD', 'why': []}
    rects = closed_rects(g, w, h)
    if not rects:
        # A gold sticker on a busy sleeve gives no closed edge at the normal thresholds (Deena & Jim 2023 white,
        # Paradise 2022: the separate sticker scan); with lower thresholds it does
        rects = closed_rects(g, w, h, 15, 45)
    if not rects:
        # The sticker touches the edge of the scan somewhere (the scanner cropped tightly: Hotel New York 2023, FBOW
        # 2023 red): there is no edge line there, so the outline is not closed. A strip in the colour of the
        # background (median along the scan edge) around it closes it; the shape that is found is shifted back
        # afterwards.
        P_ = 20
        ring = np.concatenate([g[:2].ravel(), g[-2:].ravel(), g[:, :2].ravel(), g[:, -2:].ravel()])
        gp = cv2.copyMakeBorder(g, P_, P_, P_, P_, cv2.BORDER_CONSTANT, value=int(np.median(ring)))
        found = closed_rects(gp, w + 2 * P_, h + 2 * P_, 15, 45)
        rects = [(ra, ((r[0][0] - P_, r[0][1] - P_), r[1], r[2]), ca, c - P_) for ra, r, ca, c in found]
    if not rects:
        # The edge line has a gap somewhere (little difference between sticker and background in one place: Hotel New
        # York 2023, 00 18). Fact: the sticker is darker (or lighter) than the background: split on brightness (Otsu);
        # the largest shape that does not touch the scan edge and almost fills its rectangle.
        _, th = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        for m_ in (255 - th, th):
            m_ = cv2.morphologyEx(m_, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
            n_, lab_, st_, _ = cv2.connectedComponentsWithStats(m_, connectivity=4)
            for i_ in sorted(range(1, n_), key=lambda k: -st_[k][4])[:2]:
                x_, y_, ww_, hh_, a_ = st_[i_]
                if x_ <= 1 or y_ <= 1 or x_ + ww_ >= w - 1 or y_ + hh_ >= h - 1 or a_ < .1 * w * h:
                    continue
                c_ = max(cv2.findContours((lab_ == i_).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
                r_ = cv2.minAreaRect(c_); ra_ = r_[1][0] * r_[1][1]; ca_ = cv2.contourArea(cv2.convexHull(c_))
                if ra_ > 0 and ca_ / ra_ > FILL:
                    rects = [(ra_, r_, ca_, c_)]; break
            if rects:
                break
    circ = find_circle(im)
    choice = None
    if rects:
        ra, rect, ca, cont = rects[0]
        ang = ((rect[2] + 45) % 90) - 45                     # only the skew (-45..45); reading the text takes care of a quarter turn
        # (OpenCV sometimes gives the angle as -89.8 instead of 0.2: the scan then turned almost a quarter and on a
        # small scan part of the sticker fell outside the image: Hotel New York 2022, Who's Your Momma 2022, Fake It
        # 2021)
        off, strength, rot, (L, T, Rr, B) = outer_offset(im, rect, ang)
        r_in = math.sqrt(max(0, (ra - ca) / (4 - math.pi)))
        choice = ('rect', rect, ang, off, strength, r_in, ra, cont)
    if circ and circ[0] >= RIM_CIRCLE and (choice is None or math.pi * circ[3] ** 2 > choice[6] * 1.1):
        choice = ('circle',) + circ
    if choice is None:
        res.update(verdict='FAILED', why=['no sticker found: no closed rounded rectangle and no round edge in this scan'])
        print(json.dumps(res)); return
    if choice[0] == 'circle':
        _, rim, cx, cy, r = choice
        cx, cy, r = cx / s, cy / s, r / s
        crop = circle_crop(full, cx, cy, r)
        if rim < .75 and dpi and not a.vinyl:
            from scan_cd_sheet import refine_sticker_edge

            ppm = dpi / 25.4
            measured = refine_sticker_edge(full, cx, cy, r, ppm)
            if measured is not None and abs(measured[2] - r / ppm) <= .2:
                crop, rim, radius_mm = measured
                r = radius_mm * ppm
                res['rim_seen_native'] = round(rim, 3)
        res.update(shape='circle', angle=0.0, rim_seen=round(rim, 2), area_frac=round(math.pi * r * r / (W * H), 4))
        if rim < .75:
            res['verdict'] = 'DOUBT'; res['why'].append(f'the round edge is visible on only {100 * rim:.0f}% of the circle')
    else:
        _, rect, ang, off, strength, r_in, ra, cont = choice
        R = cv2.getRotationMatrix2D((rect[0][0] / s, rect[0][1] / s), ang, 1.0)
        rotf = cv2.warpAffine(full, R, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        bp = np.c_[cv2.boxPoints(((rect[0][0] / s, rect[0][1] / s), (rect[1][0] / s, rect[1][1] / s), rect[2])), np.ones(4)] @ R.T
        L, T = bp.min(0); Rr, B = bp.max(0)
        # Frame or edge? Just outside a printed frame it is still sticker (same colour as inside); just outside the
        # edge of the sticker it is background. (Strip "new album": no frame, the closed shape is the edge.)
        labr = cv2.cvtColor(rotf, cv2.COLOR_BGR2LAB).astype(np.float32)
        gap = max(3, int(.004 * max(Rr - L, B - T)))
        xs_ = slice(int(L + .3 * (Rr - L)), int(L + .7 * (Rr - L))); ys_ = slice(int(T + .3 * (B - T)), int(T + .7 * (B - T)))
        def band(y0, y1, x0, x1):
            y0, y1, x0, x1 = max(0, int(y0)), min(H, int(y1)), max(0, int(x0)), min(W, int(x1))
            return labr[y0:y1, x0:x1].reshape(-1, 3)
        ins = np.concatenate([band(T + 2 * gap, T + 4 * gap, xs_.start, xs_.stop), band(B - 4 * gap, B - 2 * gap, xs_.start, xs_.stop),
                              band(ys_.start, ys_.stop, L + 2 * gap, L + 4 * gap), band(ys_.start, ys_.stop, Rr - 4 * gap, Rr - 2 * gap)])
        o = (off / s) if (off is not None and strength >= .35) else 0.0
        # Fact: just inside the cut it is sticker, not background. Move inwards from the edge that was found until the
        # strip just inside the cut has the colour of the sticker (measured further inside); so no rim of background
        # comes along, whether the shape was the frame or already the edge (strip "new album").
        st_c = np.median(ins, 0) if len(ins) else None
        while st_c is not None and o > -2 * gap:
            b_ = np.concatenate([band(T - o, T - o + 2, xs_.start, xs_.stop), band(B + o - 2, B + o, xs_.start, xs_.stop),
                                 band(ys_.start, ys_.stop, L - o, L - o + 2), band(ys_.start, ys_.stop, Rr + o - 2, Rr + o)])
            if len(b_) and float(np.linalg.norm(np.median(b_, 0) - st_c)) < 30:
                break
            o -= 1
        # Once more per side: the strip just inside that one side must have sticker colour itself (the median over
        # four sides left a rim of background at the bottom if only that side failed: Queen 2021 sticker).
        side_in = {}
        if st_c is not None:
            for nm in ('T', 'B', 'L', 'R'):
                os_ = o
                while os_ > -2 * gap:
                    b_ = {'T': band(T - os_, T - os_ + 2, xs_.start, xs_.stop), 'B': band(B + os_ - 2, B + os_, xs_.start, xs_.stop),
                          'L': band(ys_.start, ys_.stop, L - os_, L - os_ + 2), 'R': band(ys_.start, ys_.stop, Rr + os_ - 2, Rr + os_)}[nm]
                    if len(b_) and float(np.linalg.norm(np.median(b_, 0) - st_c)) < 30:
                        break
                    os_ -= 1
                # A narrow shadow line along one edge (Queen 2021, bottom: 3 px, L 25-37 against 58 right next to it)
                # still resembles the sticker in colour. Fact: the outermost pixel that remains is clearly darker (≥
                # 15 L) than the sticker 3-6 px further inwards on the same side -> remove it too (at most 5 px).
                # Positions as the crop will have them (rounded, cut 1 px outwards).
                for _ in range(5):
                    k_ = int(round(o - os_))
                    if nm == 'T':
                        e0 = int(round(T - (o - 1))) + k_; edge_ = band(e0, e0 + 1, xs_.start, xs_.stop); in_ = band(e0 + 3, e0 + 6, xs_.start, xs_.stop)
                    elif nm == 'B':
                        e0 = int(round(B + (o - 1))) - 1 - k_; edge_ = band(e0, e0 + 1, xs_.start, xs_.stop); in_ = band(e0 - 5, e0 - 2, xs_.start, xs_.stop)
                    elif nm == 'L':
                        e0 = int(round(L - (o - 1))) + k_; edge_ = band(ys_.start, ys_.stop, e0, e0 + 1); in_ = band(ys_.start, ys_.stop, e0 + 3, e0 + 6)
                    else:
                        e0 = int(round(Rr + (o - 1))) - 1 - k_; edge_ = band(ys_.start, ys_.stop, e0, e0 + 1); in_ = band(ys_.start, ys_.stop, e0 - 5, e0 - 2)
                    if len(edge_) and len(in_) and (np.median(in_[:, 0]) - np.median(edge_[:, 0])) * 100 / 255 >= 15:
                        os_ -= 1
                    else:
                        break
                side_in[nm] = int(round(o - os_))                  # how many pixels this side must move further inwards
        o -= 1                                                     # the edge pixel is mixed
        res.update(shape='rectangle with frame' if o > 2 * gap else 'rectangle', edge_from_shape_px=round(o, 1))
        L, T, Rr, B = L - o, T - o, Rr + o, B + o
        # The edge was found on the reduced image (one working pixel is about 4 px). Place it precisely per side at
        # full resolution (see below). With a frame: the frame need not be centred (TA gold, GF silver: up to 0.7 mm
        # difference). Without a frame: the shadow of the sticker was included in the cut (TA yellow right about 8 px,
        # GF green right and bottom). If measuring does not work on all four sides, the old way stays (shape + clean-
        # up by colour).
        framed = True
        if framed:
            def prof_out(nm, u0, u1):
                us = np.arange(u0, u1)
                if nm in 'TB':
                    xs = slice(int(L + .3 * (Rr - L)), int(L + .7 * (Rr - L)))
                    rows = (int(round(T)) - us) if nm == 'T' else (int(round(B)) - 1 + us)
                    return np.array([np.median(labr[r, xs], 0) if 0 <= r < H else np.full(3, np.nan) for r in rows])
                ys = slice(int(T + .3 * (B - T)), int(T + .7 * (B - T)))
                cols = (int(round(L)) - us) if nm == 'L' else (int(round(Rr)) - 1 + us)
                return np.array([np.median(labr[ys, c], 0) if 0 <= c < W else np.full(3, np.nan) for c in cols])
            ext = {}; cols_ = []
            for nm in 'TBLR':
                P = prof_out(nm, -20, 46)                          # index i = u + 20
                ok_ = ~np.isnan(P).any(1)
                if not ok_[:24].all():
                    continue
                last_ = int(np.nonzero(ok_)[0].max())        # furthest spot still on the scan
                if last_ < 32:
                    # Less than about 1 mm of background on the scan on this side (Trails of Fails 2022 standard,
                    # bottom: a strip of photo up to the scan edge). Then from inside to outside: the edge is where
                    # the colour clearly (2 px in a row) deviates from the sticker. (Sticker colour measured deeper
                    # inside, u -60..-40: the strip may already lie inside the coarse cut.)
                    Q = prof_out(nm, -60, 46); okq = ~np.isnan(Q).any(1)
                    if okq[:20].all():
                        st_in = np.median(Q[0:20], 0)
                        far_ = [float(np.linalg.norm(Q[i] - st_in)) > 30 if okq[i] else True for i in range(len(Q))]
                        j_ = next((i for i in range(20, len(Q) - 1) if far_[i] and far_[i + 1]), None)
                        if j_ is not None:
                            ext[nm] = j_ - 1 - 60
                    continue
                # Sticker colour: median over u -20..-2 (after the coarse step the frame line lies further inwards; a
                # haze along the edge falls in it only for a small part and does not count in the median).
                st_ = np.median(P[0:19], 0); bg_ = np.median(P[max(30, min(50, last_ - 9)):min(60, last_ + 1)], 0); gap_ = float(np.linalg.norm(bg_ - st_))
                # Sleeve 0.5.56, fact: the coarse cut can lie up to about 12 px outside the edge (Who's Your Momma
                # 2016 silver, the sticker on the shrink wrap: 10 px of white at the bottom). Then u -20..-2 is half
                # sticker, half background, the measured sticker colour is a mixture and the edge was not found (a
                # white rim remained). So measure the sticker colour deeper inside (u -60..-40; inside the frame it is
                # the same sticker).
                Q_ = prof_out(nm, -60, -40)
                if not np.isnan(Q_).any():
                    st_deep = np.median(Q_, 0)
                    if float(np.linalg.norm(st_ - st_deep)) > 12 and float(np.linalg.norm(bg_ - st_deep)) > gap_:
                        st_ = st_deep; gap_ = float(np.linalg.norm(bg_ - st_))
                if gap_ < 16:
                    continue                                       # background resembles the sticker: nothing to measure
                # The edge lies where the colour is a quarter of the way from the sticker to the background, not
                # halfway: where the sticker comes loose a little, a grey haze of about 7 px runs along the edge (TA
                # gold right, US white top) and halfway put the cut in the middle of that haze (white rim).
                thr = .25 * gap_
                cols_.append((st_, thr))
                # From the background inwards to the first sticker colour (3 px in a row): haze and shadow fall
                # outside it and the frame line further on is never reached (GF silver).
                near = np.linalg.norm(P - st_, axis=1) <= thr
                i_ = next((i for i in range(min(49, last_ - 1), 1, -1) if near[i - 2:i + 1].all()), None)
                if i_ is not None:
                    # The outermost pixels are often mixed: a shiny rim (cut edge that catches light) or the dark rim
                    # of the cut. Move inwards as long as the colour clearly deviates from the sticker (at most 4 px).
                    for _ in range(4):
                        if float(np.linalg.norm(P[i_] - st_)) > 12:
                            i_ -= 1
                        else:
                            break
                    ext[nm] = i_ - 20                              # last pixel that is still sticker
            if len(ext) >= 3:
                # (a side without background on the scan stays where the coarse step put it)
                T, B, L, Rr = T - ext.get('T', 0), B + ext.get('B', 0), L - ext.get('L', 0), Rr + ext.get('R', 0)
                side_in = {}                                       # the cut now lies on the edge on every side
                res['edge_refined_px'] = {k_: int(v_) for k_, v_ in ext.items()}
            else:
                framed = False
        crop = rotf[max(0, int(round(T))):int(round(B)), max(0, int(round(L))):int(round(Rr))]
        ch, cw = crop.shape[:2]
        if a.small_probe and oversized_probe(cw,ch,W,H,dpi):
            print(json.dumps(dict(verdict='FAILED',why=['too large for a small sticker'])))
            return
        # the shape of the frame itself (with its real corners), o larger all around: the shape of the sticker
        cf = (np.c_[cont.reshape(-1, 2) / s, np.ones(len(cont))] @ R.T) - [max(0, int(round(T))), max(0, int(round(L)))][::-1]
        m4 = np.zeros((ch * 4, cw * 4), np.uint8)
        cv2.fillPoly(m4, [np.round(cv2.convexHull(cf.astype(np.float32)).reshape(-1, 2) * 4).astype(np.int32)], 255)
        if abs(o) >= .25:
            # o > 0: the sticker is larger than its frame all around; o < 0: the edge lies inside the frame, then the
            # shape shrinks along (otherwise the corners of the frame remained instead of round corners)
            rr = int(round(abs(o) * 4)); se_ = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rr + 1, 2 * rr + 1))
            m4 = cv2.dilate(m4, se_) if o > 0 else cv2.erode(m4, se_)
        mask = cv2.resize(m4, (cw, ch), interpolation=cv2.INTER_AREA)
        if framed:
            # Corners: the corner of the sticker is not that of the frame plus o (not the same centre; TA gold: frame
            # about 67 px, sticker about 65 px with 49 px in between). Measured on colour: along the diagonal of each
            # corner the distance d to the first sticker colour; a round corner with radius r touches both sides, d =
            # r (root 2 - 1). Median of the four corners (a damaged corner does not count).
            st_m = np.median([c_[0] for c_ in cols_], 0); thr_m = float(np.median([c_[1] for c_ in cols_]))
            lab_c = cv2.cvtColor(cv2.GaussianBlur(crop, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
            rs_ = []
            for sy, sx in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                y0_, x0_ = (0 if sy > 0 else ch - 1), (0 if sx > 0 else cw - 1)
                inside_ = [np.linalg.norm(lab_c[y0_ + sy * t, x0_ + sx * t] - st_m) < thr_m for t in range(min(ch, cw) // 4)]
                t_ = next((t for t in range(len(inside_) - 5) if all(inside_[t:t + 5])), None)
                if t_ is not None:
                    rs_.append(t_ * math.sqrt(2) / (math.sqrt(2) - 1))
            r_c = float(np.median(rs_)) if rs_ else r_in / s + o
            res['corner_radius_px'] = round(r_c, 1)
            mask = round_rect_mask(cw, ch, max(1.0, r_c))
        # Corners by colour: the corner of the sticker can be rounder than its frame. In each corner box, whatever has
        # the colour of the background (measured just outside the straight sides) and is attached to the outer corner
        # becomes transparent.
        labf = cv2.cvtColor(rotf, cv2.COLOR_BGR2LAB).astype(np.float32)
        t0, l0 = max(0, int(round(T))), max(0, int(round(L)))
        band = max(3, int(o * .6)) if o > 0 else 4
        mid = lambda a_, b_: slice(int(a_ + .3 * (b_ - a_)), int(a_ + .7 * (b_ - a_)))
        outside = np.concatenate([labf[max(0, t0 - band):t0, mid(l0, l0 + cw)].reshape(-1, 3), labf[t0 + ch:t0 + ch + band, mid(l0, l0 + cw)].reshape(-1, 3),
                                  labf[mid(t0, t0 + ch), max(0, l0 - band):l0].reshape(-1, 3), labf[mid(t0, t0 + ch), l0 + cw:l0 + cw + band].reshape(-1, 3)])
        lc = labf[t0:t0 + ch, l0:l0 + cw]
        inside = np.concatenate([lc[band:2 * band, mid(0, cw)].reshape(-1, 3), lc[ch - 2 * band:ch - band, mid(0, cw)].reshape(-1, 3),
                                 lc[mid(0, ch), band:2 * band].reshape(-1, 3), lc[mid(0, ch), cw - 2 * band:cw - band].reshape(-1, 3)])
        if not framed and len(outside) > 20 and len(inside) > 20:   # after refining: sides and corners already follow the colour
            bg_c, st_c = np.median(outside, 0), np.median(inside, 0)
            if np.linalg.norm(bg_c - st_c) > 12:
                q = int(min(cw, ch) * .12)
                for (y0, x0) in ((0, 0), (0, cw - q), (ch - q, 0), (ch - q, cw - q)):
                    sub = lc[y0:y0 + q, x0:x0 + q]
                    is_bg = (np.linalg.norm(sub - bg_c, axis=2) < .5 * np.linalg.norm(sub - st_c, axis=2)).astype(np.uint8)   # clearly background
                    cy_, cx_ = (0 if y0 == 0 else q - 1), (0 if x0 == 0 else q - 1)
                    if is_bg[cy_, cx_]:
                        ff = is_bg.copy(); m_ = np.zeros((q + 2, q + 2), np.uint8)
                        cv2.floodFill(ff, m_, (cx_, cy_), 2)
                        cut_ = cv2.dilate((ff == 2).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0   # and the mixed edge pixel
                        mask[y0:y0 + q, x0:x0 + q][cut_] = 0
                # Also check the straight sides. Only remove pixels close to the contour that resemble the measured
                # background and can be reached from outside.
                depth = cv2.distanceTransform(np.pad((mask >= 128).astype(np.uint8), 1),
                                              cv2.DIST_L2, 5)[1:-1, 1:-1]
                limit = max(2, round((dpi or 300) / 25.4 * .18))
                uncertain = (mask > 0) & (depth <= limit)
                colors = lc[uncertain]
                near_bg = np.linalg.norm(colors - bg_c, axis=1)
                near_sticker = np.linalg.norm(colors - st_c, axis=1)
                removable = mask == 0
                removable[uncertain] = near_bg < .6 * near_sticker
                outside_mask = np.pad(removable.astype(np.uint8), 1, constant_values=1)
                cv2.floodFill(outside_mask, None, (0, 0), 2)
                mask[outside_mask[1:-1, 1:-1] == 2] = 0
                mask = cv2.GaussianBlur(mask, (3, 3), 0)
        for nm, k_ in side_in.items():
            if k_ > 0:
                k_ = min(k_, ch // 4, cw // 4)
                if nm == 'T': mask[:k_] = 0
                elif nm == 'B': mask[ch - k_:] = 0
                elif nm == 'L': mask[:, :k_] = 0
                else: mask[:, cw - k_:] = 0
        if any(v > 0 for v in side_in.values()):
            res['side_trim_px'] = {k: v for k, v in side_in.items() if v > 0}
        # Last check per side on the crop itself. Fact: the outermost rows must be sticker. From outside inwards (at
        # most 1.5 mm) to 3 rows in a row that resemble the sticker (the band 1.5-3 mm inside the cut); what lies
        # before that is sleeve or shadow (Fake It 2021: 0.3 mm of dark sleeve at the top beyond a shiny line).
        pmm_ = (dpi or 300.0) / 25.4
        labc = cv2.cvtColor(crop[:, :, :3], cv2.COLOR_BGR2LAB).astype(np.float32)
        cut_ = {}
        for nm in 'TBLR':
            v_ = {'T': labc, 'B': labc[::-1], 'L': labc.transpose(1, 0, 2), 'R': labc.transpose(1, 0, 2)[::-1]}[nm]
            n_ = v_.shape[1]; mid_ = slice(int(.2 * n_), int(.8 * n_))
            prof_ = np.median(v_[:int(3.2 * pmm_), mid_], axis=1)
            if len(prof_) < int(3 * pmm_):
                continue
            ref_ = np.median(prof_[int(1.5 * pmm_):int(3 * pmm_)], axis=0)
            dist_ = np.linalg.norm(prof_ - ref_, axis=1)
            near_ = (dist_ <= 25) | (prof_[:, 0] >= ref_[0] + 20)          # sticker, or its light cut edge
            lim_ = int(1.5 * pmm_)
            i_ = next((i for i in range(lim_) if near_[i:i + 3].all()), 0)
            if i_ >= 2 and dist_[:i_].mean() > 25:
                cut_[nm] = i_
        if cut_:
            t_, b_, l_, r_ = cut_.get('T', 0), cut_.get('B', 0), cut_.get('L', 0), cut_.get('R', 0)
            crop = crop[t_:crop.shape[0] - b_, l_:crop.shape[1] - r_]
            mask = round_rect_mask(crop.shape[1], crop.shape[0], max(1.0, res.get('corner_radius_px') or (r_in / s))) if framed \
                else mask[t_:mask.shape[0] - b_, l_:mask.shape[1] - r_]
            res['edge_trim_px'] = cut_
        if framed and a.vinyl:
            cleared = trim_corner_backing(crop, mask, r_c, pmm_)
            cleared += trim_white_fringe(crop, mask, r_c, pmm_)
            if cleared:
                res['corner_backing_pixels'] = cleared
        crop = np.dstack([crop, mask])
        res['angle'] = round(ang, 2)
        res['area_frac'] = round(crop.shape[0] * crop.shape[1] / (W * H), 4)
        res['corner_px'] = round(r_in / s, 1)          # radius of the corners of the shape that was found (0 = sharp corners)
        if off is not None and strength < .35:
            res['verdict'] = 'DOUBT'; res['why'].append('the edge of the sticker is not equally visible on all four sides')
    cv2.imwrite(a.out, crop)
    try:
        from PIL import Image
        if dpi:
            with Image.open(a.out) as im_:
                im_.load(); im_.save(a.out, dpi=(dpi, dpi))
    except Exception:
        pass
    res['dpi'] = dpi
    res['size_mm'] = [round(crop.shape[1] / dpi * 25.4, 1), round(crop.shape[0] / dpi * 25.4, 1)] if dpi else None
    if not dpi:
        res['why'].append('the scan has no resolution (dpi) stored: no size in mm')
    print(json.dumps(res, ensure_ascii=False))


if __name__ == '__main__':
    main()
