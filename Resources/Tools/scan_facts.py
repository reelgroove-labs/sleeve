#!/usr/bin/env python3
"""Cutting by facts, without rules.

Input: a stitched image with the whole scans in it (scan_stitch.py --shape raw) plus its .scans.json (where each
scan lies and the dpi).

Facts (no agreements, but how a record simply is):
- a flatbed does not stretch: 1 mm is the same number of pixels everywhere (dpi);
- an LP sleeve is a square of about 307-317 mm, an insert about 290-306 mm;
- a 12" record is round, about 290-304 mm (including the rounded edge);
- the edge of a scan is not an edge of the sleeve.

Method: find the shape of the right size whose outline best lies on edges in the image. Per side (or all around,
for the record) it is measured which part of the outline really lies on a visible edge. Clearly visible everywhere:
GOOD. Not somewhere: DOUBT, with a proposal; the user decides."""
import argparse, json, math, os, sys
import numpy as np, cv2

# Facts per format and part: rectangle (width, height in mm, each (min, max); may also lie rotated) or disc (diameter
# (min, max), centre hole in mm).
SHAPES = {
    'vinyl': {
        # sleeve about 31 cm (the comparison of front and back in the bridge has the last word)
        'front': ('rect', (305, 318), (305, 318), True), 'back': ('rect', (305, 318), (305, 318), True),
        'inlay': ('rect', (305, 318), (305, 318), True),
        # gatefold: two panels side by side, 2 : 1
        'inside': ('rect', (605, 640), (305, 318), False),
        # insert/lyric sheet/booklet: rectangle, not necessarily square (Music On Vinyl: 303 x 308 and 300 x 300;
        # booklet Urban Solitude: 291 x 291). Lower limit 288: the booklet measures 290.2-290.9. Not wider: at 280 a
        # coloured band in the print (283 mm) beat the paper edge (MOV sheet, 12 Nov).
        'insert': ('rect', (288, 312), (288, 312), False),
        'sidea': ('disc', (296, 304), 7.24), 'sideb': ('disc', (296, 304), 7.24),
        'sidec': ('disc', (296, 304), 7.24), 'sided': ('disc', (296, 304), 7.24),
    },
    'cd': {                      # jewel case: booklet 120 x 120, tray inlay about 151 x 118 (with spines), disc 120, hole 15
        'front': ('rect', (117, 123), (117, 123), True), 'inside': ('rect', (117, 123), (117, 123), True),
        'insert': ('rect', (117, 123), (117, 123), True),
        'back': ('rect', (136, 154), (114, 120), False), 'inlay': ('rect', (136, 154), (114, 120), False),
        'cd': ('disc', (117, 122), 15.0), 'cd1': ('disc', (117, 122), 15.0), 'cd2': ('disc', (117, 122), 15.0),
    },
}
# Other CD packaging (standard sizes of manufacturers; a few mm difference per factory, so a range; Sleeve measures
# the real edge within it):¶- slim jewel case: booklet 120 x 120, no back card in the tray¶- Super Jewel Box: same
# outer size as a jewel case (142 x 125); booklet 120 x 120, back card different and not published unambiguously: wide
# range¶- digipak/digifile: closed about 139-142 x 125, opened two panels¶- cardboard sleeve (CD wallet): about 5 inch
# = 127 x 127
_DISC = ('disc', (117, 122), 15.0)
_BOOKLET = ('rect', (117, 123), (117, 123), True)
SHAPES['cd-slimjewel'] = {'front': _BOOKLET, 'back': _BOOKLET, 'insert': _BOOKLET, 'inside': _BOOKLET,
                          'cd': _DISC, 'cd1': _DISC, 'cd2': _DISC}
SHAPES['cd-superjewel'] = {'front': _BOOKLET, 'insert': _BOOKLET, 'inside': _BOOKLET,
                           'back': ('rect', (118, 152), (114, 127), False), 'inlay': ('rect', (118, 152), (114, 127), False),
                           'cd': _DISC, 'cd1': _DISC, 'cd2': _DISC}
SHAPES['cd-digipak'] = {'front': ('rect', (136, 144), (122, 128), False), 'back': ('rect', (136, 144), (122, 128), False),
                        'inside': ('rect', (268, 290), (122, 128), False), 'insert': _BOOKLET,
                        'cd': _DISC, 'cd1': _DISC, 'cd2': _DISC}
SHAPES['cd-cardsleeve'] = {'front': ('rect', (123, 131), (123, 131), True), 'back': ('rect', (123, 131), (123, 131), True),
                           'insert': _BOOKLET, 'inside': ('rect', (123, 131), (123, 131), True),
                           'cd': _DISC, 'cd1': _DISC, 'cd2': _DISC}
PART_SHAPE = {k: ('disc' if v[0] == 'disc' else 'sleeve') for f in SHAPES.values() for k, v in f.items()}
CD_SHEET_CHROMA = 8.0             # a sheet with this much colour (Lab chroma, OpenCV scale) is coloured
CD_EXTEND_MAX_MM = 2.5            # how far the cut may move outwards according to the print
CD_PRINT_PAD_MM = 0.1             # cut just inside the end of the print
HOLE_EDGE_MIN = 25.0              # colour difference (0-255) inside/outside the measured hole edge above which it is a real edge
HOLE_CENTRE_MM = 0.4               # how far a measured hole may lie from the centre of the disc (otherwise it is not the hole)
WORK_PX_MM = 2.0                 # working scale for the search
ON_CIRCLE = 0.9                  # this much of the measured directions must lie on the circle
DISC_EDGE_MM = 1.0               # fact: the edge of a record is rounded, about 1 mm wide; the scanner
                                 # shows it as gloss or shadow. The cut is on the flat record.
HOLE_12_MM = 7.24                # fact (standard): the centre hole of a 12" record is 7.24 mm
ANALYSIS_DPI = 300.0              # work at this resolution; the final image gets the full resolution
SCAN_EDGE_MM = 0.6               # fact: the shadow of the scanner edge is at least about 0.5 mm wide; within it an edge is no evidence
SCAN_EDGE_MAX_MM = 2.5           # ... and measured up to about 2 mm on a coloured sheet (brightness 138 -> 191); measured per scan edge, see shading_widths
RIM_CUT_MM = 0.25                # cut just inside the inner side of the rounded edge
VINYL_RIM_MM = 0.75              # record (0.5.54): the cut lies this far inside the measured outer circle. Fact: side A and B of one record are the same
                                 # size; the outer circle was measured equal on both sides (US green 300.60/300.44),
                                 # the inner side of the rounded edge was not: it lies at 1.2 (shadow side) to 2.2 mm
                                 # (light side) per direction, and the old finder found the outer edge or a step in
                                 # the edge per direction (US green 295.1/293.4, HNY red 295.1/293.8). With the 2 mm
                                 # rim removed (VINYL_INSET_MM) the image ends 2.75 mm inside the outer edge: past the
                                 # rounded edge, and at the size side A already had in the archive.
VINYL_INSET_MM = 2.0             # this much is removed all around afterwards (scan_facts_route.VINYL_INSET_MM, same value)
FLAT_START = os.environ.get('SLEEVE_FLAT_START', '1') != '0'   # cut where the colour of the flat vinyl begins (0.5.32)
FLAT_DE = 3.0                    # ... within this ΔE of the flat vinyl counts as flat
EDGE_FLOOR = 3.0                 # smallest step (Sobel) that can be an edge; white on white is weak, so low
ROUND_MM = 0.75                  # a record is round: no direction deviates more than this
SQUARE_MM = 1.5                  # a sleeve is square: width and height differ at most this much
SEEN = 0.5                       # this much of a side on a visible edge = that side has been seen


def load(path):
    im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if im is None:
        sys.exit('cannot read ' + path)
    alpha = im[:, :, 3] > 0 if im.shape[2] == 4 else np.ones(im.shape[:2], bool)
    return im[:, :, :3], alpha


def scan_border_mask(meta, shape, scale, width_px, widths=None, px_mm=None):
    """Pixels close to the edge of a scan (at working scale): an edge is no evidence there. widths: per scan, per
    side, the measured width of the edge shadow in mm (shading_widths)."""
    m = np.zeros(shape, np.uint8)
    for k, s in enumerate(meta['scans']):
        cor = np.array(s['corners'], np.float32) * scale
        if widths is None:
            cv2.polylines(m, [np.round(cor).astype(np.int32)], True, 1, int(width_px))
            continue
        for i in range(4):
            a, b = np.round(cor[i]).astype(int), np.round(cor[(i + 1) % 4]).astype(int)
            cv2.line(m, tuple(int(v) for v in a), tuple(int(v) for v in b), 1, int(max(2, round(2 * widths[k][i] * px_mm))))
    return m > 0


def shading_widths(bgr, alpha, meta, scale, px_mm):
    """Fact: along the edge of a scan the brightness falls off (shadow of the scanner edge), and that shadow ends
    where the colour becomes flat. Measured per scan and per side where that side is on the outside of the stitched
    image: the distance from the edge to the first flat piece (0.6 mm long, colour difference < 3). On a white lid
    that is about 0.5 mm, on a coloured sheet up to about 2 mm. Cannot be measured (side lies inside, or there is
    no flat piece): the fixed lower limit."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[:, :, 0] *= 100 / 255
    H, W = alpha.shape; ds = np.arange(0, 4.0, 0.125); win = int(round(0.6 / 0.125)); out = []
    for s in meta['scans']:
        cor = np.array(s['corners'], np.float32) * scale; centre = cor.mean(0); row = []
        for i in range(4):
            a, b = cor[i], cor[(i + 1) % 4]
            d = (b - a) / max(np.linalg.norm(b - a), 1e-6); n = np.array([-d[1], d[0]], np.float32)
            if n @ (centre - a) < 0:
                n = -n
            profs = []
            for t in np.linspace(.1, .9, 48):
                base = a + t * (b - a); o = base - 0.8 * px_mm * n
                ox, oy = int(round(o[0])), int(round(o[1]))
                if 0 <= ox < W and 0 <= oy < H and alpha[oy, ox]:
                    continue                               # another scan lies against this one: not an outer edge
                pts = base[None, :] + (ds[:, None] * px_mm) * n[None, :]
                xi = np.round(pts[:, 0]).astype(int); yi = np.round(pts[:, 1]).astype(int)
                ok = (xi >= 0) & (yi >= 0) & (xi < W) & (yi < H)
                ok[ok] = alpha[yi[ok], xi[ok]]             # the stitched image sometimes starts half a mm inside the scan edge
                if not ok[ds >= 1.0].all():
                    continue
                prof = np.full((len(ds), 3), np.nan, np.float32); prof[ok] = lab[yi[ok], xi[ok]]
                profs.append(prof)
            width = SCAN_EDGE_MM
            if len(profs) >= 10:
                P = np.nanmedian(np.array(profs), 0)
                first = int(np.argmax(~np.isnan(P[:, 0])))
                for j in range(first, len(ds) - win):
                    if np.linalg.norm(P[j:j + win + 1] - P[j], axis=1).max() < 3.0:
                        width = float(min(SCAN_EDGE_MAX_MM, max(SCAN_EDGE_MM, ds[j]))); break
                    # Fact: the shadow falls off gradually; a paper edge is a step (colour difference >= 10 within
                    # 0.25 mm). If the part lies close to the scan edge, the strip ends before that step.
                    if np.linalg.norm(P[j + 2] - P[j]) >= 10.0:
                        width = float(min(SCAN_EDGE_MAX_MM, max(SCAN_EDGE_MM, ds[j] - 0.125))); break
                else:
                    width = SCAN_EDGE_MAX_MM
            row.append(width)
        out.append(row)
    return out


def edge_maps(bgr, alpha, border, ):
    """Edge pixels per direction. An edge is where the brightness clearly steps in one direction (more than the noise
    of the paper) and much more strongly than in the other direction (text steps in all directions)."""
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g = cv2.GaussianBlur(g, (0, 0), 0.8)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0); gy = cv2.Sobel(g, cv2.CV_32F, 0, 1)
    inside = cv2.erode(alpha.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    valid = inside & ~border
    mag = np.hypot(gx, gy)
    noise = float(np.median(mag[valid])) + 1e-3
    t = max(3.0 * noise, EDGE_FLOOR)                  # paper scanned flat: almost no noise, so only a real step counts
    eh = (np.abs(gy) > t) & (np.abs(gy) > 2 * np.abs(gx)) & valid      # horizontal edge
    ev = (np.abs(gx) > t) & (np.abs(gx) > 2 * np.abs(gy)) & valid      # vertical edge
    k = np.ones((3, 3), np.uint8)
    eh = cv2.dilate(eh.astype(np.uint8), k) > 0                         # half a pixel of play
    ev = cv2.dilate(ev.astype(np.uint8), k) > 0
    return eh, ev, valid, mag, t


def seg_sums(a, S, axis):
    """Sum of a over segments of length S along axis, for every start point."""
    c = np.cumsum(np.pad(a.astype(np.float32), [(1, 0), (0, 0)] if axis == 0 else [(0, 0), (1, 0)]), axis=axis)
    return (c[S:] - c[:-S]) if axis == 0 else (c[:, S:] - c[:, :-S])


def side_cover(eh, ev, valid, x0, y0, Sx, Sy):
    """Per side: part of the scanned outline that lies on an edge, and how much was scanned."""
    out = {}
    for name, edge, sl in (('top', eh, (y0, slice(x0, x0 + Sx))), ('bottom', eh, (y0 + Sy, slice(x0, x0 + Sx))),
                           ('left', ev, (slice(y0, y0 + Sy), x0)), ('right', ev, (slice(y0, y0 + Sy), x0 + Sx))):
        v = valid[sl]; e = edge[sl] & v
        out[name] = {'cover': float(e.sum() / max(v.sum(), 1)) if v.sum() >= .5 * max(v.size, 1) else 0.0, 'scanned': float(v.mean()) if v.size else 0.0}
    return out


OUTER_MIN_PX = 6                 # 3 mm (working scale 2 px/mm): how much larger the outermost box must be to explain print along the edge
OUTER_TIE = 0.03                 # how little two boxes may differ in edge evidence (sum over four sides) to be called 'equally good'


def background_outside(lab, valid, x0, y0, Sx, Sy):
    """Fact: outside each side of the sheet lies the background: scanned, and another colour than just inside the
    side. A 'side' on the edge of a scan has nothing scanned outside it and so does not count. lab/valid at working
    scale (2 px per mm); strips of 0.5 to 1.5 mm on both sides."""
    h, w = valid.shape
    def strips(horizontal, pos, a0, a1, outward):
        out = []
        for sign in (outward, -outward):
            lo, hi = sorted((pos + sign * 1, pos + sign * 3))
            if lo < 0 or hi >= (h if horizontal else w):
                return None
            sl = (slice(lo, hi + 1), slice(a0, a1)) if horizontal else (slice(a0, a1), slice(lo, hi + 1))
            v = valid[sl]
            if v.mean() < .8:
                return None
            out.append(np.median(lab[sl][v], 0))
        return out
    for horizontal, pos, a0, a1, outward in ((True, y0, x0, x0 + Sx, -1), (True, y0 + Sy, x0, x0 + Sx, +1),
                                             (False, x0, y0, y0 + Sy, -1), (False, x0 + Sx, y0, y0 + Sy, +1)):
        got = strips(horizontal, pos, a0, a1, outward)
        if got is None or np.linalg.norm(got[0] - got[1]) < 8.0:
            return False
    return True


def find_rect(eh0, ev0, valid0, sizes, angles, outer_wins=False, lab0=None):
    """Rectangle (Sx, Sy from 'sizes', in px) that lies best on edges (coarse). outer_wins: if two boxes lie equally
    well on edges, the outermost is the sheet. Fact: print lies inside the paper. A black bar along the edge of a
    sheet gives two equally strong edges (white-black and black-background); the inner one is print. (MOV sheet, 12
    Nov: 13 mm too narrow.)"""
    h, w = eh0.shape; c = (w / 2, h / 2); best = None; found = []
    for ang in angles:
        R = cv2.getRotationMatrix2D(c, ang, 1.0)
        rot = lambda a: cv2.warpAffine(a.astype(np.uint8), R, (w, h), flags=cv2.INTER_NEAREST) > 0
        eh, ev, valid = rot(eh0), rot(ev0), rot(valid0)
        cache_h, cache_v = {}, {}
        for Sx, Sy in sizes:
            if Sx >= w or Sy >= h:
                continue
            # fact: a side only counts if most of it was scanned (usable)
            if Sx not in cache_h:
                vs = seg_sums(valid, Sx, 1)
                cache_h[Sx] = np.where(vs >= .5 * Sx, seg_sums(eh & valid, Sx, 1) / np.maximum(vs, 1), 0)   # [y, x0]
            if Sy not in cache_v:
                vs = seg_sums(valid, Sy, 0)
                cache_v[Sy] = np.where(vs >= .5 * Sy, seg_sums(ev & valid, Sy, 0) / np.maximum(vs, 1), 0)   # [y0, x]
            th, tv = cache_h[Sx], cache_v[Sy]
            ny, nx = h - Sy, w - Sx
            score = th[:ny, :nx] + th[Sy:Sy + ny, :nx] + tv[:ny, :nx] + tv[:ny, Sx:Sx + nx]
            i = int(np.argmax(score)); y0, x0 = divmod(i, nx)
            if best is None or score[y0, x0] > best[0]:
                best = (float(score[y0, x0]), ang, x0, y0, Sx, Sy)
            if outer_wins:
                found.append((float(score[y0, x0]), ang, x0, y0, Sx, Sy))
    if outer_wins and best is not None and lab0 is not None:
        even = sorted((f for f in found if f[0] >= best[0] - OUTER_TIE), key=lambda f: (f[4] * f[5], f[0]), reverse=True)
        turned = {}
        for f in even[:400]:
            if f[4] * f[5] <= best[4] * best[5]:
                break                                      # no larger box that lies equally well
            if f[4] < best[4] + OUTER_MIN_PX and f[5] < best[5] + OUTER_MIN_PX:
                continue                                   # hardly larger: that is measuring noise, not a bar of print
            if f[1] not in turned:
                R = cv2.getRotationMatrix2D(c, f[1], 1.0)
                turned[f[1]] = (cv2.warpAffine(lab0, R, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE),
                                cv2.warpAffine(valid0.astype(np.uint8), R, (w, h), flags=cv2.INTER_NEAREST) > 0)
            if background_outside(*turned[f[1]], *f[2:]):
                best = f; break
    return best


def refine_sides(eh, ev, valid, x0, y0, Sx, Sy, xr, yr, reach):
    """Shift each side a little on its own (a sleeve need not be exactly square), within the facts."""
    def best_line(edge, fixed_range, positions, horizontal):
        scores = []
        for p in positions:
            if horizontal:
                v = valid[p, fixed_range]; e = edge[p, fixed_range] & v
            else:
                v = valid[fixed_range, p]; e = edge[fixed_range, p] & v
            scores.append(e.sum() / max(v.sum(), 1) if v.sum() >= .5 * max(v.size, 1) else 0.0)
        return positions[int(np.argmax(scores))]
    h, w = eh.shape
    xs = slice(x0, x0 + Sx); ys = slice(y0, y0 + Sy)
    top = best_line(eh, xs, list(range(max(0, y0 - reach), min(h, y0 + reach + 1))), True)
    bottom = best_line(eh, xs, list(range(max(0, y0 + Sy - reach), min(h, y0 + Sy + reach + 1))), True)
    left = best_line(ev, ys, list(range(max(0, x0 - reach), min(w, x0 + reach + 1))), False)
    right = best_line(ev, ys, list(range(max(0, x0 + Sx - reach), min(w, x0 + Sx + reach + 1))), False)
    if not (yr[0] <= bottom - top <= yr[1]):
        top, bottom = y0, y0 + Sy
    if not (xr[0] <= right - left <= xr[1]):
        left, right = x0, x0 + Sx
    return left, top, right - left, bottom - top


def find_disc(bgr, alpha, border, lo, hi):
    """Circle with a diameter between lo and hi px whose outline lies best on an edge (also the thin dividing line of
    white vinyl on the white lid)."""
    g = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 0.8)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0); gy = cv2.Sobel(g, cv2.CV_32F, 0, 1)
    mag = np.hypot(gx, gy)
    valid = (cv2.erode(alpha.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & ~border
    t = max(3.0 * (float(np.median(mag[valid])) + 1e-3), EDGE_FLOOR)
    edge = ((mag > t) & valid).astype(np.float32)
    best = None
    for d in range(int(lo), int(hi) + 1, 1):
        r = d / 2.0; size = int(math.ceil(r)) * 2 + 3
        ring = np.zeros((size, size), np.float32)
        cv2.circle(ring, (size // 2, size // 2), int(round(r)), 1.0, 1)
        n = ring.sum()
        cov = cv2.filter2D(edge, -1, ring / n, borderType=cv2.BORDER_CONSTANT)
        scanned = cv2.filter2D(valid.astype(np.float32), -1, ring / n, borderType=cv2.BORDER_CONSTANT)
        score = cov / np.maximum(scanned, 1e-3) * (scanned > .5)
        i = int(np.argmax(score)); cy, cx = divmod(i, score.shape[1])
        if best is None or score[cy, cx] > best[0]:
            best = (float(score[cy, cx]), cx, cy, r, float(scanned[cy, cx]))
    # all around: in which directions the outline lies on an edge (36 sectors of 10 degrees)
    _, cx, cy, r, _ = best
    sectors = []
    for k in range(36):
        a = np.radians(np.arange(k * 10, k * 10 + 10, 0.25))
        x = np.clip(np.round(cx + r * np.cos(a)).astype(int), 0, edge.shape[1] - 1)
        y = np.clip(np.round(cy + r * np.sin(a)).astype(int), 0, edge.shape[0] - 1)
        e = cv2.dilate(edge, np.ones((3, 3), np.uint8))[y, x]; v = valid[y, x]
        sectors.append(None if v.mean() < .5 else float((e * v).sum() / max(v.sum(), 1)))
    return best, sectors


def precise_circle(img, alpha, cx, cy, r, reach, round_px, n=72, inner=False, fixed_centre=False, outermost=False, median=False):
    """The record precisely, at full resolution. In n directions the mean brightness profile along the radius; the
    edge of the record is the strongest step there. Through those points the best fitting circle (a record is
    round). Returns (cx, cy, r, deviation per direction in px, or None where not scanned)."""
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.0)
    H, W = g.shape
    radii = np.arange(r - reach, r + reach, 0.5)
    pts, idx = [], []
    for k in range(n):
        angs = np.radians(np.linspace(k * 360 / n, (k + 1) * 360 / n, 9, endpoint=False))
        xs = cx + np.outer(np.cos(angs), radii); ys = cy + np.outer(np.sin(angs), radii)
        ok = (xs >= 0) & (xs < W - 1) & (ys >= 0) & (ys < H - 1)
        xi = np.clip(xs, 0, W - 2).astype(np.float32); yi = np.clip(ys, 0, H - 2).astype(np.float32)
        vals = cv2.remap(g, xi, yi, cv2.INTER_LINEAR)
        av = cv2.remap(alpha.astype(np.float32), xi, yi, cv2.INTER_NEAREST) > 0
        good = ok & av
        if good.mean() < .9:
            continue
        prof = (vals * good).sum(0) / np.maximum(good.sum(0), 1)
        d = np.abs(np.diff(prof)); d[:2] = 0; d[-2:] = 0
        if inner:
            # inner side of the rounded edge: the first clear step from the flat vinyl
            strong = np.nonzero(d >= .5 * d.max())[0]
            if outermost:                                  # from outside to inside: the first step
                i = int(strong.max()) if len(strong) else int(np.argmax(d))
            else:
                i = int(strong.min()) if len(strong) else int(np.argmax(d))
        else:
            i = int(np.argmax(d))
        rr = radii[i] + 0.25; a = np.radians((k + .5) * 360 / n)
        pts.append((cx + rr * np.cos(a), cy + rr * np.sin(a))); idx.append(k)
    P = np.array(pts)
    if len(P) < 3:                                         # edge cannot be measured anywhere: nothing to adjust
        return cx, cy, r, [None] * n
    if fixed_centre:                                       # same centre, measure only the radius (median: scratches do not count)
        d_all = np.hypot(P[:, 0] - cx, P[:, 1] - cy)
        if outermost or median:                            # CD: the edge is equal all around, the median counts
            return cx, cy, float(np.median(d_all)), [None] * n
        # inside the flat vinyl everywhere: the smallest distance (5th percentile, so one scratch does not count)
        return cx, cy, float(np.percentile(d_all, 5)), [None] * n
    def fit(Q):
        # least squares: x^2+y^2 + D x + E y + F = 0
        A = np.c_[Q, np.ones(len(Q))]; bvec = -(Q ** 2).sum(1)
        D, E, F = np.linalg.lstsq(A, bvec, rcond=None)[0]
        return -D / 2, -E / 2, math.sqrt(D * D / 4 + E * E / 4 - F)
    # A scratch or smear close to the edge can be stronger than the edge in one direction; such a point does not lie
    # on the circle. Fit again without those points.
    use = np.ones(len(P), bool)
    for _ in range(5):
        ncx, ncy, nr = fit(P[use])
        new_use = np.abs(np.hypot(P[:, 0] - ncx, P[:, 1] - ncy) - nr) <= round_px
        if new_use.sum() < 3 or (new_use == use).all():
            break
        use = new_use
    dev = [None] * n
    for k, (x, y) in zip(idx, P):
        dev[k] = float(math.hypot(x - ncx, y - ncy) - nr)
    return ncx, ncy, nr, dev


def rim_end(bgr, alpha, X, Y, r_outer, px_mm, n=144, reach_mm=5.0, flat_de=2.0):
    """Fact: the background shines through the thin, rounded edge of a record (white vinyl on a purple sheet gets a
    lilac rim). That is the colour of the background, not of the record. The record itself starts where the colour
    is no longer shifted towards the background, compared with the flat record further on (3 to 5 mm inside the
    edge). An edge that is darker or glossier than the record (thick translucent vinyl, black vinyl) belongs to the
    record and does not count here. Returns that distance in mm from the outer edge; None if it cannot be measured
    all around or if the background has the same colour as the record (white on white)."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32); lab[:, :, 0] *= 100 / 255
    H, W = alpha.shape; ang = np.linspace(0, 2 * math.pi, n, endpoint=False)
    def ring(d_mm):
        r = r_outer - d_mm * px_mm
        xs = np.round(X + r * np.cos(ang)).astype(int); ys = np.round(Y + r * np.sin(ang)).astype(int)
        ok = (xs >= 0) & (ys >= 0) & (xs < W) & (ys < H); ok[ok] = alpha[ys[ok], xs[ok]]
        return np.median(lab[ys[ok], xs[ok]], 0) if ok.sum() >= n * .5 else None
    ds = np.arange(0.0, reach_mm + 1e-6, 0.125); P = [ring(d) for d in ds]
    back = [ring(-d) for d in (1.0, 1.5, 2.0)]
    if any(p is None for p in P) or any(b is None for b in back):
        return None
    P = np.array(P); plateau = np.median(P[ds >= 3.0], 0); lid = np.median(np.array(back), 0)
    to_lid = lid - plateau; gap = float(to_lid @ to_lid)
    if gap < 8.0 ** 2:
        return None
    # Only with a coloured background: there shining through can be recognised by colour. On the white lid a lighter
    # edge cannot be told from gloss on dark vinyl (it made Together Alone 1.3 mm smaller per side): there the first
    # step stays the cut.
    if float(np.hypot(lid[1] - 128, lid[2] - 128)) < 8.0:
        return None
    dev = P - plateau
    t = dev @ to_lid / gap                                  # 0 = colour of the record, 1 = colour of the background
    side = np.linalg.norm(dev - t[:, None] * to_lid[None, :], axis=1)
    tinted = (t > .05) & (side < 6.0) & (ds < 3.0)          # more than 5% of the way to the background colour
    return 0.0 if not tinted.any() else float(ds[np.nonzero(tinted)[0].max()] + 0.125)


def swap_pixels(path, shape_full, crop, shape, result, disc, rect):
    """Option to even out seams: the edges were found on the normal image; the same crop (same window, angle and
    trimming) from the evened-out image of exactly the same canvas. Only colour/tone changes, not the shape and
    size."""
    other, _ = load(path)
    if other.shape != tuple(shape_full[:2]) + (3,):
        result.setdefault('notes', []).append('seam levelling skipped: the levelled image is not the same canvas')
        return crop
    if shape == 'disc':
        x0, y0, n = disc
        if x0 is None or n is None:
            return crop
        win = np.zeros((n, n, 3), np.uint8)
        sx0, sy0 = max(0, x0), max(0, y0); sx1, sy1 = min(other.shape[1], x0 + n), min(other.shape[0], y0 + n)
        win[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = other[sy0:sy1, sx0:sx1]
        out = crop.copy(); out[:, :, :3] = win[:crop.shape[0], :crop.shape[1]]
    else:
        ang, T, B, L, R, tr = rect
        Hf, Wf = other.shape[:2]
        big = cv2.warpAffine(other, cv2.getRotationMatrix2D((Wf / 2, Hf / 2), ang, 1.0), (Wf, Hf), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        out = big[int(round(T)) + tr[0]:int(round(B)) - tr[2], int(round(L)) + tr[3]:int(round(R)) - tr[1]]
        if out.shape[:2] != crop.shape[:2]:
            result.setdefault('notes', []).append('seam levelling skipped: the cut did not line up')
            return crop
        if crop.ndim == 3 and crop.shape[2] == 4:
            out = np.dstack([out, crop[:, :, 3]])
    result['seam_levelled'] = True
    return out


def soft_disc(n, r):
    """A true circle (radius r px, centre n/2) with a soft edge of one pixel. cv2.circle draws a large circle as a
    72-gon: up to 0.14 mm outside the circle for an LP (visible as small kinks, 14 Nov)."""
    out = np.empty((n, n), np.uint8); xx = (np.arange(n, dtype=np.float32) - n / 2) ** 2
    for y0 in range(0, n, 1024):
        yy = (np.arange(y0, min(n, y0 + 1024), dtype=np.float32) - n / 2) ** 2
        d = np.sqrt(yy[:, None] + xx[None, :])
        out[y0:y0 + len(yy)] = (np.clip(r - d + 0.5, 0, 1) * 255 + .5).astype(np.uint8)
    return out


def flat_start(bgr, alpha, X, Y, r_outer, px_mm, n=144, reach_mm=5.0, max_mm=2.5, sectors=24):
    """Fact: the flat vinyl has the same colour as the record 3 to 5 mm inside the edge. The rounded edge deviates
    from it (shadow, gloss, background shining through) and gradually becomes the flat part. Per piece of the
    outline (sectors) the start of the flat part: the first ring from inside that deviates more than FLAT_DE. The
    light of the scanner comes from one side, so the edge looks wider on the shadow side; that is why the median
    over the pieces counts, not the widest side (TA and blue vinyl became 2 to 3 mm too small otherwise; HNY side
    B: falls off up to about 1.9 mm, equal all around). Returns the distance in mm from the outer edge, or None if
    it cannot be measured all around."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32); lab[:, :, 0] *= 100 / 255
    H, W = alpha.shape; ang = np.linspace(0, 2 * math.pi, n, endpoint=False)
    ds = np.arange(-2.0, reach_mm + 1e-6, 0.125)          # negative: outside the record (the lid or the sheet)
    V = np.full((len(ds), n, 3), np.nan, np.float32)
    for i, d in enumerate(ds):
        r = r_outer - d * px_mm
        xs = np.round(X + r * np.cos(ang)).astype(int); ys = np.round(Y + r * np.sin(ang)).astype(int)
        ok = (xs >= 0) & (ys >= 0) & (xs < W) & (ys < H); ok[ok] = alpha[ys[ok], xs[ok]]
        V[i, ok] = lab[ys[ok], xs[ok]]
    flat = ds >= 3.0; rim = (ds >= 0) & (ds < 3.0); outside = (ds <= -1.0); found = []
    for sec in np.array_split(np.arange(n), sectors):
        S = V[:, sec]
        if np.isnan(S[ds >= 0]).any(axis=2).mean() > .2 or np.isnan(S[outside]).all():
            continue                                        # this piece was not (completely) scanned
        P = np.nanmedian(S, 1); plateau = np.median(P[flat], 0)
        D = P - plateau; dev = np.linalg.norm(D, axis=1)
        # Only shadow counts as edge: clearly darker than the flat vinyl. Lighter is shining through (the lid through
        # thick coloured vinyl) or gloss; that is real record (blue vinyl was otherwise cut 1.5 mm into even vinyl)
        # and there the first step stays the cut.
        away = D[:, 0] < -.5 * dev
        tol = max(FLAT_DE, 3 * float(np.percentile(dev[flat], 90)))
        out = np.nonzero(rim & (dev > tol) & away)[0]
        found.append(float(ds[out.max()] + 0.125) if len(out) else 0.0)
    if len(found) < sectors // 2:
        return None
    d = float(np.median(found))
    return d if d <= max_mm else None


def find_hole(img, r, reach):
    """The centre hole: the circle with the radius of the hole (fact) within 'reach' of the centre of the record whose
    outline lies best on an edge. Returns (x, y, part of the outline on an edge)."""
    h, w = img.shape[:2]; c = w // 2
    lo, hi = int(c - reach - r - 4), int(c + reach + r + 4)
    g = cv2.GaussianBlur(cv2.cvtColor(img[lo:hi, lo:hi], cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.0)
    mag = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    edge = (mag > 3.0 * (np.median(mag) + 1e-3)).astype(np.float32)
    edge = cv2.dilate(edge, np.ones((3, 3), np.uint8))
    size = int(np.ceil(r)) * 2 + 3; ring = np.zeros((size, size), np.float32)
    cv2.circle(ring, (size // 2, size // 2), int(round(r)), 1.0, 1)
    cov = cv2.filter2D(edge, -1, ring / ring.sum(), borderType=cv2.BORDER_CONSTANT)
    m = np.zeros_like(cov); cc = (hi - lo) // 2
    cv2.circle(m, (cc, cc), int(reach), 1, -1)
    cov = cov * m
    y, x = divmod(int(np.argmax(cov)), cov.shape[1])
    return lo + x, lo + y, float(cov[y, x])


def supported_standard_hole(img, hx, hy, standard_radius, fitted_radius, px_mm, coverage):
    """Prefer a directly observed spindle edge over a larger printed ring.

    This never caps an enlarged hole by its nominal size: the nominal circle
    must already have strong measured coverage and a material transition on
    the same majority of its circumference. Unchanged small fits and absent
    inner edges preserve the existing result.
    """
    span=max(2.,.3*px_mm)
    # Both edges need disjoint inside/outside sampling intervals. Nearby
    # fits describe the same worn spindle rim, not a separate printed ring.
    if fitted_radius <= standard_radius + 2*span or coverage < ON_CIRCLE:
        return False
    angles=np.linspace(0,2*math.pi,72,endpoint=False)
    rings=[]
    for radius in [standard_radius-span,standard_radius+span]:
        x=(hx+radius*np.cos(angles)).astype(np.float32).reshape(1,-1)
        y=(hy+radius*np.sin(angles)).astype(np.float32).reshape(1,-1)
        rings.append(cv2.remap(img,x,y,cv2.INTER_LINEAR)[0].astype(np.float32))
    contrast=np.linalg.norm(rings[0]-rings[1],axis=1)
    return bool(np.mean(contrast>HOLE_EDGE_MIN)>=ON_CIRCLE)


def registered_label_spindle(measurement, centre, px_mm, *, max_offset_mm=1.2):
    """Accept a registered native label measurement at the actual disc centre."""
    if measurement is None or not np.isfinite(measurement).all():
        return None
    x, y, radius, coverage = measurement
    if (.72 <= coverage <= 1.0 and 6.4 <= 2*radius/px_mm <= 8.4
            and math.hypot(x-centre[0],y-centre[1]) <= max_offset_mm*px_mm):
        return x, y, radius, coverage
    return None


def corroborate_offset_spindle(measurement, centre, px_mm, crop, origin, scale):
    """A slightly off-centre cut is safe when the stitched spindle independently agrees."""
    candidate = registered_label_spindle(measurement, centre, px_mm*scale, max_offset_mm=2.)
    if candidate is None:
        return None
    from scan_label import fit_circle
    x, y, radius, _ = candidate
    hx, hy, radius = x/scale-origin[0], y/scale-origin[1], radius/scale
    reach = math.ceil(radius+1.5*px_mm)
    left, top = int(hx)-reach, int(hy)-reach
    section = crop[top:top+2*reach+1,left:left+2*reach+1]
    hx, hy = hx-left, hy-top
    _, _, coverage = find_hole(crop,radius,2.*px_mm)
    if coverage < .72:
        return None
    points = hole_outline(section,hx,hy,radius,top=1.18)
    use = np.abs(np.hypot(points[:,0]-hx,points[:,1]-hy)-radius) <= .32*px_mm
    if use.mean() < .72 or min(sector.mean() for sector in np.array_split(use,4)) < .5:
        return None
    cx, cy, observed_radius = fit_circle(points[use])
    if math.hypot(cx-hx,cy-hy) <= .35*px_mm and abs(observed_radius-radius) <= .25*px_mm:
        return candidate
    return None


def cut_label_spindle(crop, x, y, radius):
    """Apply the label's circle in this crop with a native one-pixel alpha edge."""
    left, top = max(0,math.floor(x-radius-1)), max(0,math.floor(y-radius-1))
    right, bottom = min(crop.shape[1],math.ceil(x+radius+2)), min(crop.shape[0],math.ceil(y+radius+2))
    yy, xx = np.ogrid[top:bottom,left:right]
    edge = np.uint8(np.rint(255*np.clip(np.hypot(xx-x,yy-y)-radius+.5,0,1)))
    alpha = crop[top:bottom,left:right,3]
    np.minimum(alpha,edge,out=alpha)


def hole_outline(img, hx, hy, r, n=72, outermost=False, top=1.7):
    """The real hole as scanned (may be worn or not quite round): in n directions from the centre of the hole the
    strongest step between 0.7 and 1.6 times the standard radius. Returns the outline as points."""
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.0)
    radii = np.arange(.7 * r, top * r, .5); pts = []
    for k in range(n):
        a = 2 * np.pi * (k + .5) / n
        xs = (hx + radii * np.cos(a)).astype(np.float32); ys = (hy + radii * np.sin(a)).astype(np.float32)
        prof = cv2.remap(g, xs.reshape(1, -1), ys.reshape(1, -1), cv2.INTER_LINEAR).ravel()
        d = np.abs(np.diff(np.convolve(prof, np.ones(3) / 3, 'same'))); d[:1] = 0; d[-1:] = 0
        if outermost:                                      # the outermost clear step: where the printed label starts
            strong = np.nonzero(d >= .5 * d.max())[0]
            rr = radii[int(strong.max()) + 1] if len(strong) else radii[int(np.argmax(d)) + 1]
        else:
            rr = radii[int(np.argmax(d)) + 1]
        pts.append((rr, a))
    rs = np.array([p[0] for p in pts])
    rs = np.maximum(rs, np.median(rs) - .15 * r)            # a loose scratch inside does not pull the edge inwards
    return np.array([[hx + q * np.cos(a), hy + q * np.sin(a)] for q, (_, a) in zip(rs, pts)], np.float32)


def edge_coverage(g, ok, horizontal, pos, a0, a1, px_mm, segs=10):
    """Fact: a real edge runs straight along the whole side. In how many of the pieces along the side is there a step
    of at least 3 grey levels at this place (within 0.4 mm; averaged over 0.25 mm on each side)? A spot or scratch
    reaches that in only one or two pieces."""
    kk = max(2, int(.25 * px_mm)); tol = max(2, int(.4 * px_mm)); hits = n = 0
    cuts = np.linspace(a0 + .05 * (a1 - a0), a1 - .05 * (a1 - a0), segs + 1)
    for c0, c1 in zip(cuts[:-1], cuts[1:]):
        lo, hi = int(pos) - tol - kk - 1, int(pos) + tol + kk + 2
        if lo < 0 or hi > (g.shape[0] if horizontal else g.shape[1]):
            continue
        if horizontal:
            band = g[lo:hi, int(c0):int(c1)]; m = ok[lo:hi, int(c0):int(c1)]; ax = 1
        else:
            band = g[int(c0):int(c1), lo:hi]; m = ok[int(c0):int(c1), lo:hi]; ax = 0
        if m.mean() < .5:
            continue
        prof = (band * m).sum(ax) / np.maximum(m.sum(ax), 1); n += 1
        best = 0.0
        for j in range(kk, len(prof) - kk):
            best = max(best, abs(prof[j:j + kk].mean() - prof[j - kk:j].mean()))
        hits += best >= 3
    return hits / n if n else 0.0


def precise_edges(img, alpha, L, T, R, B, reach, segments=False, candidates=False, faint=False):
    """Places each side precisely on the paper edge, at full resolution. Per side the mean brightness profile across
    the edge (middle 80% of the side, scanned pixels only). The paper edge is the innermost clear step: a shadow
    always falls outside the paper, never inside."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    near_px = reach * 0.4                                 # about 1.2 mm with a search range of 3 mm
    def profile(horizontal, pos, a0, a1, whole=False):
        lo, hi = int(round(pos - reach)), int(round(pos + reach))
        lim = g.shape[0] if horizontal else g.shape[1]
        lo, hi = max(0, lo), min(lim, hi)                  # do not search outside the image
        if hi - lo < 4:
            return lo, np.full(max(hi - lo, 1), np.nan)
        span = slice(int(a0), int(a1)) if whole else slice(int(a0 + .1 * (a1 - a0)), int(a1 - .1 * (a1 - a0)))
        if horizontal:
            band, ok = g[lo:hi, span], alpha[lo:hi, span]
            cnt = ok.sum(1); prof = (band * ok).sum(1) / np.maximum(cnt, 1)
        else:
            band, ok = g[span, lo:hi], alpha[span, lo:hi]
            cnt = ok.sum(0); prof = (band * ok).sum(0) / np.maximum(cnt, 1)
        full = band.shape[1] if horizontal else band.shape[0]
        # where less than half of the side was scanned (and usable), that position does not count
        weak = cnt < .5 * max(full, 1)
        # not scanned does not count, also not in smoothing (average over the scanned neighbours only)
        okv = (~weak).astype(np.float64); val = np.where(weak, 0.0, prof)
        num = np.convolve(val, np.ones(3), 'same'); den = np.convolve(okv, np.ones(3), 'same')
        prof = np.where(weak, np.nan, num / np.maximum(den, 1e-9))
        return lo, prof
    def edge(horizontal, pos, a0, a1, inward, whole=False):
        lo, prof = profile(horizontal, pos, a0, a1, whole)
        d = np.abs(np.diff(prof)); d = np.nan_to_num(d, nan=0.0); d[:2] = 0; d[-2:] = 0
        if faint and len(prof) > 8:
            # weak edge (white card on white lid): the step between about 0.25 mm left and right, averaged over the
            # whole side; noise is small then, a real edge remains
            kk = max(2, int(reach / 16)); pv = np.nan_to_num(prof, nan=float(np.nanmedian(prof)))
            cs = np.concatenate([[0], np.cumsum(pv)])
            step_ = np.zeros(len(pv) - 1)
            for i in range(kk, len(pv) - kk):
                step_[i - 1] = abs((cs[i + kk] - cs[i]) - (cs[i] - cs[i - kk])) / kk
            d = np.maximum(d, step_); d[:2] = 0; d[-2:] = 0
        if d.max() <= 0 or np.isnan(prof).mean() > .5:
            return [pos] if candidates else pos            # nothing to measure: the coarse box stays
        # clear steps: at least half as strong as the strongest. With faint (CD card): also a weak but straight edge
        # along the whole side (white card on white lid), well above the noise.
        noise = float(np.median(np.abs(np.diff(np.nan_to_num(prof, nan=0.0))))) if len(prof) > 2 else 0.0
        floor = max(3.0, 6 * noise) if faint else .5 * d.max()
        peaks = [i for i in range(1, len(d) - 1) if d[i] >= d[i - 1] and d[i] >= d[i + 1] and d[i] >= floor]
        # the coarse box (whole side on an edge, to about 0.5 mm) is the evidence; within about 1.2 mm of it the
        # innermost step (a shadow falls outside the paper); otherwise the innermost overall
        if candidates:                                     # all clear edges (the facts choose from them later)
            return sorted(lo + j + 1 for j in peaks)
        near = [i for i in peaks if abs(lo + i + 1 - pos) <= near_px]
        pool = near or peaks
        i = max(pool) if inward > 0 else min(pool)            # innermost step
        return lo + i + 1 if inward > 0 else lo + i + 1
    if segments:
        # slope per side: measure the edge in 10 pieces and fit a straight line
        slopes = []
        for horizontal, pos, a0, a1, inward in ((False, L, T, B, +1), (True, T, L, R, +1), (False, R, T, B, -1), (True, B, L, R, -1)):
            cuts = np.linspace(a0 + .1 * (a1 - a0), a1 - .1 * (a1 - a0), 11)
            mids = (cuts[:-1] + cuts[1:]) / 2
            pts = np.array([edge(horizontal, pos, c0, c1, inward, True) for c0, c1 in zip(cuts[:-1], cuts[1:])], float)
            fit = np.polyfit(mids, pts, 1); resid = np.abs(pts - np.polyval(fit, mids))
            keep = resid <= max(2.0, np.median(resid) * 3)
            if keep.sum() >= 5:
                fit = np.polyfit(mids[keep], pts[keep], 1)
            # vertical side: x = a + b*y ; horizontal side: y = a + b*x. Same direction of rotation: b_h = -b_v
            slopes.append(fit[0] if horizontal else -fit[0])
        return float(np.median(slopes)), slopes
    return (edge(False, L, T, B, +1), edge(True, T, L, R, +1), edge(False, R, T, B, -1), edge(True, B, L, R, -1))


def missing_part(result, covered, px_mm):
    """Fact: a result consists of scanned pixels only. If a piece of the shape falls outside all scans, that piece is
    not there: DOUBT, with the place."""
    gap = ~covered
    area = gap.sum() / px_mm ** 2
    if area < 1.0:                                         # less than 1 mm2: nothing
        return
    h, w = gap.shape; ys, xs = np.nonzero(gap)
    where = ('top' if ys.mean() < h / 3 else 'bottom' if ys.mean() > 2 * h / 3 else 'middle') + '-' + \
            ('left' if xs.mean() < w / 3 else 'right' if xs.mean() > 2 * w / 3 else 'centre')
    result['verdict'] = 'FAILED'                             # a missing piece = scan again (owner's decision)
    result.setdefault('why', []).append(f'not scanned: {area:.0f} mm2 ({gap.mean():.1%}) at {where} (before turning upright)')
    result['message'] = (f'Sleeve can do no more than this: {area:.0f} mm2 at {where} is not on any scan. '
                         'Scan that part again (a black sheet under the lid makes the edges clear), '
                         'or fill it in yourself, for example in Photoshop. Sleeve does not invent image.')


def trim_unscanned_fringe(covered, limit):
    """Minimum trim of a narrow uncovered fringe; never conceal an interior hole."""
    if limit <= 0 or min(covered.shape) <= 2 * limit:
        return (0, 0, 0, 0)
    if not covered[limit:-limit, limit:-limit].all():
        return (0, 0, 0, 0)

    def cut(rows):
        bad = np.flatnonzero(~rows[:limit].all(axis=1))
        return int(bad[-1]) + 1 if bad.size else 0

    top = cut(covered[:, limit:-limit])
    right = cut(covered[limit:-limit, ::-1].T)
    bottom = cut(covered[::-1, limit:-limit])
    left = cut(covered[limit:-limit, :].T)
    # Reject the proposed cut if any uncovered pixels would remain.
    h, w = covered.shape
    if not covered[top:h-bottom, left:w-right].all():
        return (0, 0, 0, 0)
    return top, right, bottom, left


CD_EDGE_MAX_MM = 0.6    # CD: an edge piece up to this wide that deviates from the paper next to it is not print
CD_EDGE_WIN_MM = 3.0    # CD: length of the pieces along a side on which the edge is measured
CD_EDGE_SEG_MM = 0.25   # how wide the piece of paper is that the edge piece is compared with
CD_EDGE_PAD_MM = 0.04   # and this much extra (half pixels of the cut)
CD_EDGE_STRONG = 40.0    # CD, extra rounds: only a line that deviates this much from the paper (a dark edge line)
# 21 Nov: 5 reacted to the record's own raised edge (the light falls differently per angle): measured on 20 exported
# sides (TA gold/yellow/clear, US white, GF silver/green/pink) at most 8.5; a real dark edge
# (Tests/check_source_checks.py: -24 levels) measures 18 or more. Limit in between.
VINYL_EDGE_WARNING = 12.0        # darkness in OpenCV levels above neighbouring vinyl
PAPER_EDGE_WARNING = 20.0        # paper along the cut: only visible from 20 levels darker than the paper 2.5-4.5 mm further on.
# Fact (booklets HNY p3 top edge 13, US p2/p3 right edge 9 and 14, 26 Nov): rims of 9-14 levels over at most 0.8 mm on
# white paper can hardly be seen at true size (owner: negligible); a real strip measured 40. Below that only note it.
PAPER_EDGE_NOTE = 6.0
CD_EDGE_TOL = 6.0       # deviation (Lab, OpenCV scale 0-255) above which an edge piece counts
FAR_FROM_LID = 60.0   # Lab distance paper-lid above which a side may be trimmed piece by piece (white lid)


def vinyl_edge_tone(crop, px_mm, disc):
    """Compare the finished edge with nearby material, without moving the cut."""
    if disc:
        h, w = crop.shape[:2]
        theta = np.arange(360, dtype=np.float32) * (np.pi / 180)
        radius = min(w, h) / 2
        # Measure the two physical bands, not three isolated pixels. Sparse
        # radial samples alias fine grooves and can report a dark rim even
        # when the corresponding source and output bands agree.
        near = np.linspace(.45, 1., max(2, math.ceil(.55 * px_mm) + 1))
        inner = np.linspace(3., 4., max(2, math.ceil(px_mm) + 1))
        distances = np.float32(np.r_[near, inner]) * px_mm
        radii = radius - distances[:, None]
        x = (w - 1) / 2 + radii * np.cos(theta)
        y = (h - 1) / 2 + radii * np.sin(theta)
        samples = cv2.remap(crop, x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR)
        valid = (samples[:, :, 3] >= 250).all(axis=0)
        luminance = samples[:, :, :3].mean(axis=2)
        delta = (np.median(luminance[len(near):], axis=0)
                 - np.median(luminance[:len(near)], axis=0))
        sectors = []
        for k in range(12):
            section = slice(k * 30, (k + 1) * 30)
            if valid[section].sum() >= 24:
                sectors.append((k * 30 + 15, float(np.quantile(delta[section][valid[section]], .8))))
        return {'sectors': sectors}
    near = max(1, round(.8 * px_mm))
    start, stop = round(2.5 * px_mm), round(4.5 * px_mm)
    measurements = {}
    for name, view in (('top', crop), ('right', crop.transpose(1, 0, 2)[::-1]),
                       ('bottom', crop[::-1]), ('left', crop.transpose(1, 0, 2))):
        if view.shape[0] < stop or stop <= start:
            continue
        margin = round(view.shape[1] * .06)
        values = []
        for block in np.array_split(view[:, margin:view.shape[1] - margin], 12, axis=1):
            if block.shape[1] == 0:
                continue
            near_paper = np.quantile(block[:near, :, :3].min(axis=2), .8)
            inner_paper = np.quantile(block[start:stop, :, :3].min(axis=2), .8)
            if near_paper >= 205 and inner_paper >= 225:
                values.append(float(inner_paper - near_paper))
        if values:
            measurements[name] = values
    return measurements


def gradual_paper(crop, side, px_mm):
    """The paper gets gradually darker towards the edge (its own hue, yellowed or printed), not a shadow or strip of
    background. Fact: the hue between 0.8 and 2 mm from the cut is already at least a third of the way to the edge
    hue; with a shadow or strip the whole difference is in the outermost 0.8 mm or so."""
    view = {'top': crop, 'right': crop.transpose(1, 0, 2)[::-1], 'bottom': crop[::-1], 'left': crop.transpose(1, 0, 2)}[side]
    n = view.shape[1]; m = view[:, int(.06 * n):int(.94 * n), :3].min(axis=2).astype(np.float32)
    a, b, c = round(.8 * px_mm), round(2 * px_mm), round(4.5 * px_mm)
    if m.shape[0] < c:
        return False
    edge_ = float(np.median(m[:a])); mid_ = float(np.median(m[a:b])); inner_ = float(np.median(m[round(2.5 * px_mm):c]))
    if inner_ - edge_ < 3:
        return True
    return (inner_ - mid_) >= (inner_ - edge_) / 3


def report_vinyl_edge_tone(result, crop, px_mm, disc):
    measurements = vinyl_edge_tone(crop, px_mm, disc)
    if disc:
        findings = [f'{angle}° ({delta:.0f})' for angle, delta in measurements['sectors'] if delta >= VINYL_EDGE_WARNING]
        note = 'record tone near the cut: darker than the nearby vinyl at '
    else:
        darker = {side: values for side, values in measurements.items()
                  if sum(value >= PAPER_EDGE_NOTE for value in values) >= 2 and not gradual_paper(crop, side, px_mm)}
        findings = [f'{side} ({max(values):.0f})' for side, values in darker.items()
                    if sum(value >= PAPER_EDGE_WARNING for value in values) >= 2]
        faint = [f'{side} ({max(values):.0f})' for side, values in darker.items() if f'{side} ({max(values):.0f})' not in findings]
        if faint:
            result['paper_edge_faint'] = faint
            result['applied'] = (result.get('applied', '') + ' paper slightly darker near the cut on the ' + ', '.join(faint)
                                 + f' (levels out of 255; below {PAPER_EDGE_WARNING:.0f}, not visible)').strip()
        note = 'paper tone near the cut: darker than nearby paper on the '
    if findings:
        result['verdict'] = 'DOUBT'
        result.setdefault('why', []).append(note + ', '.join(findings) + ' (levels out of 255)')


def white_margin_shadow(view, px_mm):
    """Find a narrow edge shadow bounded by stable, near-white blank paper."""
    search = max(2, round(1.5 * px_mm))
    inner = max(search + 1, round(2.5 * px_mm))
    depth = round(4 * px_mm)
    span = max(8, round(5 * px_mm))
    step = max(1, round(4 * px_mm))
    if view.shape[0] < depth or view.shape[1] < span:
        return 0
    candidates = []
    for start in range(0, view.shape[1] - span + 1, step):
        band = view[:depth, start:start + span]
        rows = np.median(band, axis=1)
        paper = np.median(rows[inner:], axis=0)
        if paper[0] < 235 or np.linalg.norm(paper[1:] - 128) > 14:
            continue
        delta = paper[0] - rows[:, 0]
        if np.max(np.abs(delta[search:])) > 5 or np.max(delta[:3]) < 10:
            continue
        dark = np.flatnonzero(delta[:search] > 8)
        if dark.size:
            candidates.append((start, int(dark[-1]) + 1))
    # Confirm a continuous strip in adjacent measurements and use its typical
    # depth. A short mark, isolated crease or printing at the edge is retained.
    connected = [width for i, (start, width) in enumerate(candidates)
                 if any(abs(other - start) == step and abs(other_width - width) <= .35 * px_mm
                        for other, other_width in candidates[max(0, i-1):i+2])]
    if len(connected) < 4:
        return 0
    # Before changing the rectangular cut, check that the exposed margin of
    # the entire edge has the same blank-paper character.
    brightness = view[inner:depth, :, 0]
    if np.quantile(brightness, .03) < 226:
        return 0
    cut = min(search, int(np.ceil(np.quantile(connected, .97) + .08 * px_mm)))
    # A straight edge shadow is constant along the edge. Printed strokes,
    # including pale ink, vary along it. Protect those measured strokes even
    # when they occupy too little area to affect a global paper percentile.
    light = view[:depth, :, 0]
    width = max(3, round(.9 * px_mm) | 1)
    local = cv2.GaussianBlur(light, (width, 1), .25 * px_mm)
    strokes = (local - light > 3).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(strokes, 8)
    for index in range(1, count):
        x, y, w, h, area = stats[index]
        if y < cut and y + h >= inner and w >= .15 * px_mm and area >= .04 * px_mm**2:
            return 0
    return cut


def trim_white_insert_sides(image, px_mm, protected_boxes=()):
    """Check the two upright side margins after the print has been oriented."""
    sides = image.transpose(1, 0, 2)
    reach = round(4 * px_mm)
    if reach < 3 or image.shape[1] < 2 * reach:
        return image, (0, 0)
    near = [np.ascontiguousarray(view[:reach, :, :3]) for view in (sides, sides[::-1])]
    left, right = (white_margin_shadow(cv2.cvtColor(view, cv2.COLOR_BGR2LAB).astype(np.float32), px_mm)
                   for view in near)
    # A measured text box is positive evidence of print, including sparse
    # halftone ink that a whole-edge paper percentile can miss.
    for x0, y0, x1, y1 in protected_boxes:
        if x0 < left:
            left = 0
        if x1 > image.shape[1] - right:
            right = 0
    return image[:, left:image.shape[1] - right], (left, right)


def level_white_insert_sides(image, px_mm):
    """Use the nearby blank paper as the light reference for a shaded margin."""
    depth = round(14 * px_mm)
    reference = round(10 * px_mm)
    span = round(7 * px_mm)
    if span < 12 or image.shape[1] < 4 * depth or image.shape[0] < 4 * span:
        return 0
    changed = 0
    for side in (image, image[:, ::-1]):
        edge = side[:, :depth, :3]
        rows = np.arange(len(edge))
        centres, corrections = [], []
        for start in range(0, len(edge), span):
            band = edge[start:start + span:3]
            centres.append(min(len(edge) - 1, start + len(band)*1.5))
            profile = np.quantile(band, .65, axis=0).astype(np.float32)
            paper = np.median(profile[reference:], axis=0)
            # Require blank, neutral paper in the reference band and a
            # broad loss of light towards the outer edge.
            white_reference = band[:, reference:]
            white = ((white_reference.min(axis=2) > 220)
                     & (np.ptp(white_reference, axis=2) < 22))
            valid = white.mean() > .92 and paper.min() >= 230
            difference = paper - profile
            loss = difference.mean(axis=1)
            if (not valid or np.median(loss[:max(2,round(2*px_mm))]) < 6
                    or np.ptp(profile[reference:].mean(axis=1)) > 5):
                difference[:] = 0
            corrections.append(np.clip(difference, 0, 18))
        if not np.any(corrections):
            continue
        field = np.stack([np.interp(rows, centres, values) for values in
                          np.asarray(corrections).reshape(len(centres), -1).T], axis=1)
        field = field.reshape(len(edge), depth, 3).astype(np.float32)
        field = cv2.GaussianBlur(field, (0, 0), max(1, .65 * px_mm))
        distance = np.arange(depth, dtype=np.float32)
        taper = np.clip((depth - 1 - distance) / max(1, depth-reference), 0, 1)
        near_white = np.clip((edge.min(axis=2).astype(np.float32) - 213) / 20, 0, 1)
        near_white *= np.clip((24 - np.ptp(edge, axis=2).astype(np.float32)) / 10, 0, 1)
        applied = field * (near_white * taper[None, :])[..., None]
        changed += np.count_nonzero(applied.max(axis=2) >= .5)
        edge[:] = np.clip(np.rint(edge.astype(np.float32) + applied), 0, 255).astype(np.uint8)
    return changed


def scanner_shadow_on_coloured_edge(view, px_mm):
    """Measure a long desaturated strip along a coloured cover's outer edge."""
    depth = round(4 * px_mm)
    length = round(5 * px_mm)
    limit = round(1.6 * px_mm)
    if depth <= limit or length < 4 or view.shape[1] < 10 * length:
        return 0
    lab = cv2.cvtColor(np.ascontiguousarray(view[:depth, :, :3]),
                       cv2.COLOR_BGR2LAB).astype(np.float32)
    widths = []
    for start in range(length, lab.shape[1] - 2 * length, length):
        rows = np.median(lab[:, start:start + length], axis=1)
        interior = np.median(rows[round(2.1 * px_mm):], axis=0)
        chroma = np.linalg.norm(interior[1:] - 128)
        if chroma < 15:
            continue
        darkness = interior[0] - rows[:, 0]
        desaturation = chroma - np.linalg.norm(rows[:, 1:] - 128, axis=1)
        affected = np.flatnonzero((darkness[:limit] >= 7) & (desaturation[:limit] >= 5))
        stable = np.max(np.abs(darkness[round(1.8 * px_mm):])) <= 6
        if affected.size and affected[0] < .5 * px_mm and stable:
            widths.append(affected[-1] + 1)
    if len(widths) * length < .45 * lab.shape[1]:
        return 0
    trim = round(float(np.quantile(widths, .9)))
    # Protect dark artwork on the part of the edge that would be cut.
    if np.quantile(lab[:trim + 1, :, 0], .02) < 92:
        return 0
    return trim


def inset_worn_corner(view, px_mm):
    """Limit cropping of a worn outer strip on light, unprinted margins."""
    limit = round(1.45 * px_mm)
    outside = round(2.35 * px_mm)
    depth = round(3.25 * px_mm)
    span = round(1.5 * px_mm)
    step = max(2, span // 2)
    if span < 5 or view.shape[0] < depth:
        return 0
    lab = cv2.cvtColor(np.ascontiguousarray(view[:depth, :, :3]), cv2.COLOR_BGR2LAB)
    # Evaluate corner wear near the ends of the side. A mark in the middle
    # does not justify taking off an entire side.
    reach = min(round(34 * px_mm), lab.shape[1] // 4)
    trims = []
    for corner in (lab[:, :reach], lab[:, -reach:]):
        candidates = []
        for x in range(0, reach - span + 1, step):
            profile = np.median(corner[:, x:x + span], axis=1)
            white = np.median(profile[outside:], axis=0)
            if white[0] < 205 or np.linalg.norm(white[1:] - 128) > 30:
                continue
            dark = white[0] - profile[:, 0]
            if dark[:limit].max() < 18 or np.max(np.abs(dark[outside:])) > 4:
                continue
            affected = np.flatnonzero(dark[:outside] > 6)
            if (affected.size and affected[0] < .75 * px_mm and affected[-1] < limit
                    and np.max(np.abs(dark[limit:outside])) <= 5):
                candidates.append((x, affected[-1] + 1))
        # Require a sustained marking in at least three consecutive windows.
        xs = {x for x, width in candidates if width >= .35 * px_mm}
        if any(x + step in xs and x + 2 * step in xs for x in xs):
            trims.append(max(width for _, width in candidates))
    trim = max(trims, default=0)
    if trim:
        margin = cv2.medianBlur(lab[:trim + 1, :, 0], 5)
        _, _, components, _ = cv2.connectedComponentsWithStats(np.uint8(margin < 105))
        if any(area >= max(8, round(.2 * px_mm**2)) for area in components[1:, cv2.CC_STAT_AREA]):
            return 0
    return int(trim)


def trim_cover_sides(image, px_mm):
    """Trim a measured scanner strip or bounded wear along a cover side."""
    sides = image.transpose(1, 0, 2)
    left = max(scanner_shadow_on_coloured_edge(sides, px_mm), inset_worn_corner(sides, px_mm))
    right = max(scanner_shadow_on_coloured_edge(sides[::-1], px_mm), inset_worn_corner(sides[::-1], px_mm))
    return image[:, left:image.shape[1] - right], (left, right)


EDGE_LINE_MAX_MM = 0.5      # owner, 25 Nov 2026: cut away at most 0.5 mm of such an edge line
EDGE_LINE_COVER = 0.90      # the line runs along (almost) the whole side; print up to the edge rarely does
EDGE_LINE_DARK = 40         # this much darker in L than the light paper right next to it


def dark_edge_line(view, px_mm):
    """view: rows from the edge inwards x positions along the side x BGR. Width in px of a narrow dark line that lies
    exactly on the cut along almost the whole side, next to light paper; otherwise 0."""
    cap = int(round(EDGE_LINE_MAX_MM * px_mm))
    a, b = int(round(1.0 * px_mm)), int(round(2.0 * px_mm))
    if cap < 1 or view.shape[0] < b + 1 or view.shape[1] < 50:
        return 0
    L = cv2.cvtColor(np.ascontiguousarray(view[:b + 1, :, :3]), cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
    L = cv2.blur(L, (5, 1))                                 # average a little along the side (dust, grain)
    paper = np.median(L[a:b], axis=0)                       # the paper at 1-2 mm from the edge, per position
    dark = L[:cap + 3] < (paper - EDGE_LINE_DARK)[None, :]
    inner = np.argmax(~dark, axis=0)                        # first light row from the edge
    inner[dark.all(axis=0)] = cap + 3
    ok = dark[:3].any(axis=0) & (paper > 150)               # line on the cut, next to light paper (not in dark print)
    if ok.mean() < EDGE_LINE_COVER:
        return 0
    widths = inner[ok]
    if np.median(widths) > cap:                             # wider than a thin line: a printed border, which stays
        return 0
    return int(min(cap, np.quantile(widths, .99) + 1))


def trim_dark_edge_lines(img, px_mm):
    """Fact: a narrow dark line (at most EDGE_LINE_MAX_MM) exactly on the cut of a light sleeve along almost a whole
    side is the cardboard edge or its shadow, not print (HNY red back, right: already present in the original scans
    0005/0008). Cut away per side; a side without such a line stays whole. Returns (image, (top, right, bottom,
    left))."""
    t = dark_edge_line(img, px_mm)
    bt = dark_edge_line(img[::-1], px_mm)
    l = dark_edge_line(img.transpose(1, 0, 2), px_mm)
    r = dark_edge_line(img.transpose(1, 0, 2)[::-1], px_mm)
    h, w = img.shape[:2]
    return img[t:h - bt, l:w - r], (t, r, bt, l)


def trim_edge_lines(img, px_mm, lid_lab, max_mm=1.0, shadow_mm=2.5, cd=False):
    """Fact: whatever has the colour of the lid along the edge (measured just outside the part in the same scan), or
    its shadow (darker and more colourless than the print), is lid and not print. Per side, remove the outermost
    rows as long as they are closer to the lid than to the print next to them; at most max_mm."""
    # measure the paper next to it at 2-3 mm from the edge: a wide shadow reaches about 1.5 mm
    a, b = int(3.0 * px_mm), max(int(4.0 * px_mm), int(3.0 * px_mm) + 2); m = max(1, int(max_mm * px_mm))
    m_shadow = int(shadow_mm * px_mm)                    # fact: the cardboard edge of a sleeve is about 2-3 mm and not part of the front
    def cut(rows, shadow_ok=True, far=0.0):                # rows: Lab per row/column from the edge inwards
        paper = np.median(rows[a:b], 0)
        if far and (lid_lab is None or np.linalg.norm(paper - lid_lab) < far):
            return 0                                       # paper resembles the lid: nothing can be said per piece
        k = 0
        while k < m_shadow:
            r = rows[k]
            to_paper = np.linalg.norm(r - paper)
            to_lid = np.linalg.norm(r - lid_lab) if lid_lab is not None else 1e9   # lid unknown: only the shadow counts
            shadow = shadow_ok and r[0] < paper[0] - 10 and np.hypot(r[1] - 128, r[2] - 128) < np.hypot(paper[1] - 128, paper[2] - 128)
            # a mixture of lid and paper (the edge blends into the lid): lies on the line paper-lid
            d = (lid_lab - paper) if lid_lab is not None else np.zeros(3, np.float32); nd = float(d @ d)
            tt = float((r - paper) @ d) / nd if nd > 1 else 0.0
            blend = nd > 100 and tt > .12 and np.linalg.norm(r - (paper + tt * d)) < 10
            # only what clearly differs from the paper next to it (a grey sleeve on a grey lid stays whole)
            if to_paper > 8 and ((k < m and (to_lid < to_paper or blend)) or shadow):
                k += 1
            else:
                break
        return k
    coloured = lid_lab is not None and float(np.hypot(lid_lab[1] - 128, lid_lab[2] - 128)) >= 8.0
    def side(view):                                        # view: rows from the edge inwards x along the side x Lab
        k = cut(view.mean(1))
        if coloured:
            # Fact, only on a coloured sheet: paper and background clearly differ there. If the edge lies lower on one
            # piece of the side (the sleeve lay slightly differently in two part scans: Urban Solitude backs, a grey
            # strip of background inside the cut), the worst of 8 pieces counts. Not on the white lid: there print
            # along the edge resembles lid or shadow and this cost TA and Fake 0.5-2 mm (13 Nov).
            for part in np.array_split(np.arange(view.shape[1]), 8):
                if len(part) > 20:
                    k = max(k, cut(view[:, part].mean(1), shadow_ok=False))   # only real background colour, at most max_mm
        else:
            # On the white lid only where the paper of that piece differs strongly from the lid (dark print: Fire
            # insert, a white line of lid along part of the side). Light print along the edge stays whole.
            for part in np.array_split(np.arange(view.shape[1]), 8):
                if len(part) > 20:
                    k = max(k, cut(view[:, part].mean(1), shadow_ok=False, far=FAR_FROM_LID))
        return k
    if cd:
        lab = cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2LAB).astype(np.float32)
        t = side(lab); bt = side(lab[::-1])
        l = side(lab.transpose(1, 0, 2)); r = side(lab.transpose(1, 0, 2)[::-1])
    else:
        # A cut decision only reads the first few mm from each side. A whole
        # float32 Lab image of a 1200 dpi gatefold takes several GiB.
        depth = max(b, m_shadow)
        bgr_edges = (img[:depth], img[:-depth-1:-1],
                     img[:, :depth].transpose(1, 0, 2), img[:, :-depth-1:-1].transpose(1, 0, 2))
        t, bt, l, r = (side(cv2.cvtColor(edge[:, :, :3], cv2.COLOR_BGR2LAB).astype(np.float32))
                       for edge in bgr_edges)
    if cd:
        # Fact (CD): along the edge of a card lies a narrow piece (at most CD_EDGE_MAX_MM) that deviates from the
        # paper right next to it: lid shining through, the shadow of the edge, the last mixed rows on a slanted cut.
        # That is not print. Per side, and per eighth of that side (the line is often only on a piece, also in a
        # corner), it is cut away up to where the paper is stable. A wide white border does not deviate from what is
        # next to it (it stays equal at the end of the edge) and remains.
        views = {'t': lab, 'b': lab[::-1], 'l': lab.transpose(1, 0, 2), 'r': lab.transpose(1, 0, 2)[::-1]}
        kmax = max(2, int(CD_EDGE_MAX_MM * px_mm)); seg = max(3, int(CD_EDGE_SEG_MM * px_mm)); padc = max(1, int(CD_EDGE_PAD_MM * px_mm))
        def plateau_k(rows, tol=CD_EDGE_TOL):
            if len(rows) < kmax + seg + 1:
                return 0
            ref = np.median(rows[kmax:kmax + seg], 0)               # the paper right after the narrow edge piece
            d = np.linalg.norm(rows[:kmax] - ref, axis=1)
            bad = np.where(d > tol)[0]
            return int(bad.max()) + 1 + padc if bad.size else 0
        win = max(20, int(CD_EDGE_WIN_MM * px_mm))
        def edge_k(view, tol=CD_EDGE_TOL):
            v = view[:kmax + seg + 2]                       # only the rows from the edge that matter
            k = plateau_k(v.mean(1), tol)
            # sliding pieces of CD_EDGE_WIN_MM along the side (half overlap): a line that only runs along the last few
            # mm near a corner disappears in the median of a larger piece (Pretending back and Together Alone front,
            # top edge near the corner)
            for c0 in range(0, max(1, v.shape[1] - win // 2), max(1, win // 2)):
                part = v[:, c0:c0 + win]
                if part.shape[1] >= win // 2:
                    k = max(k, plateau_k(part.mean(1), tol))
            return k
        t, bt, l, r = max(t, edge_k(views['t'])), max(bt, edge_k(views['b'])), max(l, edge_k(views['l'])), max(r, edge_k(views['r']))
        # If the edge of the card is slanted to the cut on one side (a few tenths of a mm over the length), the dark
        # edge line itself ends up at the edge after the first round (Pretending back, Together Alone front: top edge
        # near a corner). A second and third round on what remains removes that line (only a line much darker than the
        # paper, otherwise the cut stays as it is: Feet front keeps its white border); a round without a deviation
        # does nothing.
        for _ in range(2):
            lc = lab[t:lab.shape[0] - bt, l:lab.shape[1] - r]
            vc = {'t': lc, 'b': lc[::-1], 'l': lc.transpose(1, 0, 2), 'r': lc.transpose(1, 0, 2)[::-1]}
            ek = {k_: edge_k(v_, CD_EDGE_STRONG) for k_, v_ in vc.items()}      # only a real dark line, no small difference any more
            if not any(ek.values()):
                break
            t, bt, l, r = t + ek['t'], bt + ek['b'], l + ek['l'], r + ek['r']
    h, w = img.shape[:2]
    return img[t:h - bt, l:w - r], (t, r, bt, l)


def loose_sheet_size(small, sa):
    """A separate sheet of another size than the standard insert (an A4 card, a text strip). Fact: the sheet stands
    out against the lid of the scanner (colour along the edge of the image) as one shape that almost fills its
    bounding rectangle, and that is free of the edge of the scan on all four sides (the whole sheet is on it).
    Returns (long side, short side) in mm, or None."""
    h, w = small.shape[:2]
    b = max(3, int(.02 * min(h, w)))
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    edge = np.concatenate([lab[:b].reshape(-1, 3), lab[-b:].reshape(-1, 3), lab[:, :b].reshape(-1, 3), lab[:, -b:].reshape(-1, 3)])
    lid = np.median(edge, 0)
    diff = np.linalg.norm(lab - lid, axis=2)
    mask = ((diff > 18) & sa).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, lab_, st, _ = cv2.connectedComponentsWithStats(mask)
    if n < 2:
        return None
    i = 1 + int(np.argmax(st[1:, 4]))
    x, y, ww, hh, area = st[i]
    margin = 2 * WORK_PX_MM
    if x < margin or y < margin or x + ww > w - margin or y + hh > h - margin:
        return None                                        # touches the edge of the scan: not the whole sheet
    cnt = max(cv2.findContours((lab_ == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
    (_, _), (rw, rh), _ = cv2.minAreaRect(cnt)
    if rw * rh <= 0 or cv2.contourArea(cv2.convexHull(cnt)) / (rw * rh) < .93 or min(rw, rh) < 40 * WORK_PX_MM:
        return None
    return max(rw, rh) / WORK_PX_MM, min(rw, rh) / WORK_PX_MM


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('image'); p.add_argument('part', choices=sorted(PART_SHAPE))
    p.add_argument('--format', choices=sorted(SHAPES), default=None, help='vinyl or cd (default: cd for cd parts, else vinyl)')
    p.add_argument('--overlay', help='write a preview with the found shape')
    p.add_argument('--out', help='write the crop at full resolution')
    p.add_argument('--cut-circle', default='', help='record/CD: cut exactly this circle "X,Y,R" (full-resolution px), measured on another merge of the same record (option A: the edge from the scans with a sheet on top)')
    p.add_argument('--pixels', help='same canvas, other tones (seam levelling): edges are found on IMAGE, the pixels come from here')
    p.add_argument('--vinyl-label-spindle', type=float, nargs=4, metavar=('X','Y','R','COVERAGE'),
                   help='confirmed raw label spindle registered to the original stitched canvas')
    a = p.parse_args()
    meta = json.load(open(a.image + '.scans.json'))
    dpi = meta['dpi']
    if not dpi:
        sys.exit('unknown dpi: the size facts cannot be used')
    full_bgr, full_alpha = load(a.image)
    F = dpi / ANALYSIS_DPI if dpi > ANALYSIS_DPI * 1.05 else 1.0     # full resolution : working resolution
    if F > 1.0:
        bgr = cv2.resize(full_bgr, None, fx=1 / F, fy=1 / F, interpolation=cv2.INTER_AREA)
        alpha = cv2.resize(full_alpha.astype(np.uint8), (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        dpi = dpi / F
    else:
        bgr, alpha = full_bgr, full_alpha
    px_mm = dpi / 25.4
    s = WORK_PX_MM / px_mm
    small = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    sa = cv2.resize(alpha.astype(np.uint8), (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    shade = shading_widths(bgr, alpha, meta, 1 / F, px_mm)        # per scan edge: how wide the edge shadow is (mm)
    print('scan edge shading (mm):', [[round(v, 2) for v in row] for row in shade])
    border = scan_border_mask(meta, sa.shape, s / F, None, shade, WORK_PX_MM)   # strip along each scan edge
    fmt = a.format or ('cd' if a.part.startswith('cd') else 'vinyl')
    spec = SHAPES[fmt].get(a.part) or SHAPES['cd' if fmt.startswith('cd') else 'vinyl'].get(a.part) or SHAPES['vinyl'][a.part]
    shape = 'disc' if spec[0] == 'disc' else 'sleeve'
    if shape == 'disc':
        lo, hi = spec[1][0] * WORK_PX_MM, spec[1][1] * WORK_PX_MM; hole_mm = spec[2]
    else:
        (wlo, whi), (hlo, hhi), square = spec[1], spec[2], spec[3]
        xs_ = range(int(wlo * WORK_PX_MM), int(whi * WORK_PX_MM) + 1); ys_ = range(int(hlo * WORK_PX_MM), int(hhi * WORK_PX_MM) + 1)
        if square:
            sizes = [(S, S) for S in xs_]
        else:                                              # rectangle: both orientations
            sizes = [(x, y) for x in xs_[::2] for y in ys_[::2]] + [(y, x) for x in xs_[::2] for y in ys_[::2]]
    result = {'part': a.part, 'shape': shape}
    if shape == 'disc':
        (score, cx, cy, r, scanned), sectors = find_disc(small, sa, border, lo, hi)
        seen = [x for x in sectors if x is not None]
        unseen = [k * 10 for k, x in enumerate(sectors) if x is not None and x < SEEN]
        result.update({'centre_mm': [cx / WORK_PX_MM, cy / WORK_PX_MM], 'diameter_mm': 2 * r / WORK_PX_MM,
                       'ring_cover': score, 'sectors_seen': sum(x >= SEEN for x in seen), 'sectors_scanned': len(seen),
                       'weak_degrees': unseen})
        result['verdict'] = 'GOOD' if seen and not unseen else 'DOUBT'
        if unseen:
            # without a reason this did not count as doubt in the route: now it does
            thing = 'disc' if fmt.startswith('cd') else 'record'
            result.setdefault('why', []).append(f'the edge of the {thing} could not be seen at {len(unseen)} of {len(seen)} places around it '
                                                f'(at {", ".join(str(d) for d in unseen[:6])}{"…" if len(unseen) > 6 else ""} degrees); the circle is measured on the rest')
    else:
        eh, ev, valid, _, _ = edge_maps(small, sa, border)
        small_lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32); small_lab[:, :, 0] *= 100 / 255
        coarse = find_rect(eh, ev, valid, sizes, np.arange(-3, 3.01, 0.25), outer_wins=(fmt == 'vinyl' and not square), lab0=small_lab)
        if coarse is None and fmt == 'vinyl' and a.part.startswith('insert'):
            # No sheet of the standard size, but a separate sheet that is completely on the scan (A4 card with Set
            # This Thing On Fire, text strips with Hotel New York 2022): its own size, edges searched precisely
            got = loose_sheet_size(small, sa)
            if got:
                L_, S_ = got
                (wlo, whi), (hlo, hhi) = (L_ - 4, L_ + 4), (S_ - 4, S_ + 4)
                xs2 = range(int(wlo * WORK_PX_MM), int(whi * WORK_PX_MM) + 1); ys2 = range(int(hlo * WORK_PX_MM), int(hhi * WORK_PX_MM) + 1)
                sizes2 = [(x, y) for x in xs2 for y in ys2] + [(y, x) for x in xs2 for y in ys2]
                coarse = find_rect(eh, ev, valid, sizes2, np.arange(-3, 3.01, 0.25), outer_wins=True, lab0=small_lab)
                if coarse is not None:
                    result['loose_sheet_mm'] = [round(L_, 1), round(S_, 1)]
        if coarse is None:
            msg = f'no {a.part} of the expected size ({wlo}-{whi} x {hlo}-{hhi} mm, {fmt}) fits in this scan'
            # Say so if the scans together are simply too small (US white booklet 291 mm: one scan of 216 x 297 mm).
            # Then a piece is missing; scan again in parts that overlap.
            cov = sorted((small.shape[1] / WORK_PX_MM, small.shape[0] / WORK_PX_MM))
            if cov[0] < min(wlo, hlo) or cov[1] < max(wlo, hlo):
                msg += (f': the scans together cover only {cov[0]:.0f} x {cov[1]:.0f} mm, so part of it is missing; '
                        f'scan it again in overlapping parts (the glass is smaller than this sheet)')
            print('final verdict: FAILED', msg)
            if a.out:
                json.dump({'verdict': 'FAILED', 'why': [msg]}, open(a.out + '.facts.json', 'w'))
            return
        _, ang, x0, y0, S0x, S0y = coarse
        landscape = S0x >= S0y
        xr = ((wlo, whi) if landscape or square else (hlo, hhi)); yr = ((hlo, hhi) if landscape or square else (wlo, whi))
        xr = (xr[0] * WORK_PX_MM, xr[1] * WORK_PX_MM); yr = (yr[0] * WORK_PX_MM, yr[1] * WORK_PX_MM)
        c = (eh.shape[1] / 2, eh.shape[0] / 2)
        R = cv2.getRotationMatrix2D(c, ang, 1.0)
        rot = lambda m: cv2.warpAffine(m.astype(np.uint8), R, (m.shape[1], m.shape[0]), flags=cv2.INTER_NEAREST) > 0
        reh, rev, rva = rot(eh), rot(ev), rot(valid)
        x0, y0, Sx, Sy = refine_sides(reh, rev, rva, x0, y0, S0x, S0y, xr, yr, int(3 * WORK_PX_MM))
        sides = side_cover(reh, rev, rva, x0, y0, Sx, Sy)
        weak = [k for k, v in sides.items() if v['cover'] < SEEN]
        result.update({'angle': ang, 'box_mm': [x0 / WORK_PX_MM, y0 / WORK_PX_MM, Sx / WORK_PX_MM, Sy / WORK_PX_MM],
                       'sides': sides, 'weak_sides': weak})
        result['verdict'] = 'GOOD' if not weak else 'DOUBT'
        if weak:
            # without a reason this did not count as doubt in the route (which looks at the reasons): now it does,
            # with what to do
            result.setdefault('why', []).append(
                f"the {' and '.join(weak)} edge{'s' if len(weak) > 1 else ''} could not be seen along most of "
                f"{'their' if len(weak) > 1 else 'its'} length; placed by the size of this part (before turning upright)")
    print(json.dumps(result, indent=1))
    if a.out:
        k = 1 / s                                          # working scale -> full resolution
        if shape == 'disc':
            X, Y, rr, dev = precise_circle(bgr, alpha, cx * k, cy * k, r * k, 3 * px_mm, ROUND_MM * px_mm, inner=(fmt.startswith('cd')), outermost=(fmt.startswith('cd')))   # CD: the outermost step is the edge against the lid
            off = [d for d in dev if d is not None and abs(d) > ROUND_MM * px_mm]
            result['precise_diameter_mm'] = round(2 * rr / px_mm, 2)
            r_outer = rr
            # owner's choice (8 Nov): do not show the rounded edge. Fact: where the flat vinyl ends can be measured
            # per direction (first step from inside); cut there. Fact: the rounded edge is equally wide all around, so
            # the same centre as the outer edge. Fact: a record has a rounded edge, a CD a transparent unprinted edge;
            # in both cases cut where the flat, printed part ends.
            if fmt.startswith('cd'):
                # CD: the transparent edge from outside to inside; print (ring text) lies inside it. The transparent
                # edge is a dark band of about 1-1.5 mm; from the print outwards the first step.
                _, _, ri, _ = precise_circle(bgr, alpha, X, Y, rr - 1.0 * px_mm, 0.9 * px_mm, ROUND_MM * px_mm, inner=True, fixed_centre=True, outermost=False, median=True)
            if not fmt.startswith('cd'):
                rr -= VINYL_RIM_MM * px_mm                 # record: fixed distance to the measured outer circle (see VINYL_RIM_MM)
            elif rr - 2.2 * DISC_EDGE_MM * px_mm < ri < rr:
                rr = ri - RIM_CUT_MM * px_mm
            else:
                rr -= DISC_EDGE_MM * px_mm
            if fmt.startswith('cd'):
                # Fact (CD on a coloured sheet): the print ends where the neutral white or black becomes the colour of
                # the sheet. If there is still neutral print outside the cut, the cut is too small (the innermost step
                # was the edge of the ring text) and/or the centre is off (What Have You Done: 2 mm too small, centre
                # 0.7 mm off, up to 1.6 mm of text gone). The cut then follows the end of that print. A white or grey
                # sheet (chroma < 8): change nothing, the transparent edge cannot be distinguished there.
                labimg = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
                def lab_at(xx, yy):
                    xi, yi = int(round(xx)), int(round(yy))
                    return labimg[yi, xi] if 0 <= xi < labimg.shape[1] and 0 <= yi < labimg.shape[0] else None
                ring = [lab_at(X + q * math.cos(t_), Y + q * math.sin(t_)) for t_ in np.linspace(0, 2 * math.pi, 72, endpoint=False)
                        for q in (rr + 3.0 * px_mm, rr + 3.6 * px_mm)]
                ring = [v for v in ring if v is not None]
                if len(ring) >= 40:
                    sheet = np.median(np.array(ring), 0); sheet_chroma = float(np.hypot(sheet[1] - 128, sheet[2] - 128))
                    if sheet_chroma >= CD_SHEET_CHROMA:
                        def print_like(v):                     # neutral (white, black, grey): much less colour than the sheet
                            return v is not None and float(np.hypot(v[1] - 128, v[2] - 128)) < 0.5 * sheet_chroma
                        edge_pts, ext = [], []
                        for t_ in np.linspace(0, 2 * math.pi, 72, endpoint=False):
                            q = rr - 0.5 * px_mm
                            while q < rr + CD_EXTEND_MAX_MM * px_mm and print_like(lab_at(X + (q + 0.1 * px_mm) * math.cos(t_), Y + (q + 0.1 * px_mm) * math.sin(t_))):
                                q += 0.1 * px_mm
                            edge_pts.append((X + q * math.cos(t_), Y + q * math.sin(t_))); ext.append((q - rr) / px_mm)
                        if np.median(ext) > 0.3:
                            Q = np.array(edge_pts); use = np.ones(len(Q), bool)
                            for _ in range(5):
                                A_ = np.c_[Q[use], np.ones(use.sum())]; D_, E_, F_ = np.linalg.lstsq(A_, -(Q[use] ** 2).sum(1), rcond=None)[0]
                                ncx, ncy = -D_ / 2, -E_ / 2; nr = math.sqrt(max(D_ * D_ / 4 + E_ * E_ / 4 - F_, 0))
                                res_ = np.abs(np.hypot(Q[:, 0] - ncx, Q[:, 1] - ncy) - nr); nu = res_ <= 0.4 * px_mm
                                if nu.sum() < 20 or (nu == use).all():
                                    break
                                use = nu
                            if use.sum() >= 40:
                                print(f'cd print edge followed: centre moved {math.hypot(ncx - X, ncy - Y) / px_mm:.2f} mm, diameter {2 * rr / px_mm:.2f} -> {2 * (nr - CD_PRINT_PAD_MM * px_mm) / px_mm:.2f} mm')
                                X, Y, rr = ncx, ncy, nr - CD_PRINT_PAD_MM * px_mm
                                result['print_edge_followed_mm'] = round(float(np.median(ext)), 2)
                                off = []                                    # the cut now follows the print: the directions that deviated from the first circle are solved
            if not fmt.startswith('cd'):
                # the edge sometimes runs on past the first step: colour of the background in the edge, or a gradual
                # change from shadow or gloss to the flat vinyl
                flat = rim_end(bgr, alpha, X, Y, r_outer, px_mm)
                if FLAT_START:
                    f2 = flat_start(bgr, alpha, X, Y, r_outer, px_mm)
                    if f2 is not None and (flat is None or f2 > flat):
                        flat = f2
                # Sleeve 0.5.57, fact: after this cut VINYL_INSET_MM is removed all around a record side
                # (scan_facts_route), so the image ends VINYL_RIM_MM + VINYL_INSET_MM (2.75 mm) inside the outer edge.
                # A measured edge that stays within that is already outside it; counting it anyway made side A and B
                # of one record unequal (Together Alone 2022 yellow with light correction: A edge 1.06 mm, B nothing
                # found: 294.8 / 295.5 mm).
                if flat is not None:
                    result['rim_measured_mm'] = round(flat, 2)
                if (flat is not None and flat <= 2.5 and r_outer - (flat + 0.1) * px_mm < rr
                        and flat + 0.1 > VINYL_RIM_MM + VINYL_INSET_MM):
                    rr = r_outer - (flat + 0.1) * px_mm
                    result['rim_mm'] = round(flat, 2)
            if a.cut_circle:
                # Option A (translucent vinyl): the edge was measured on the scans with a sheet on the record (where
                # it can be seen); here, on the scans with the white lid (the real colour), exactly that cut
                cxf, cyf, crf = (float(v) for v in a.cut_circle.split(','))
                X, Y, rr = cxf / F, cyf / F, crf / F; r_outer = rr
                result['cut_from'] = 'the scans with a sheet on top (option A)'
                off = []                                   # the edge was measured on the other scans; do not judge it again here
            result['cut_circle_px'] = [round(X * F, 2), round(Y * F, 2), round(rr * F, 2)]
            result['cut_diameter_mm'] = round(2 * rr / px_mm, 2)
            result['precise_dev_mm'] = round(max([abs(d) for d in dev if d is not None] or [0]) / px_mm, 2)
            # only points inside the circle can fall in the cut; points outside always fall outside it
            result['precise_inward_mm'] = round(max([-d for d in dev if d is not None and d < 0] or [0]) / px_mm, 2)
            result['directions_measured'] = sum(d is not None for d in dev)
            measured = [d for d in dev if d is not None]
            result['directions_on_circle'] = len(measured) - len(off)
            if off:
                result['loose_points'] = ', '.join(f'{k * 5}deg {d / px_mm:+.1f}mm' for k, d in enumerate(dev) if d is not None and abs(d) > ROUND_MM * px_mm)
            if not measured:
                result['verdict'] = 'DOUBT'
                result.setdefault('why', []).append('the edge of the record could not be measured anywhere (does the scan resolution match the real size?)')
            elif len(off) > (1 - ON_CIRCLE) * len(measured):
                result['verdict'] = 'DOUBT'
                result.setdefault('why', []).append(f'{len(off)} directions more than {ROUND_MM} mm off the circle: ' + ', '.join(f'{k * 5}deg {d / px_mm:+.1f}mm' for k, d in enumerate(dev) if d is not None and abs(d) > ROUND_MM * px_mm))
            print('precise disc:', result['precise_diameter_mm'], 'mm measured, cut at', result['cut_diameter_mm'], 'mm (flat part);', result['directions_on_circle'], 'of', result['directions_measured'], 'directions on the circle; loose:', result.get('loose_points', '-'), '; verdict', result['verdict'], result.get('why', ''))
            x0f, y0f = int(round(X - rr)), int(round(Y - rr)); n = int(round(2 * rr))
            crop = np.zeros((n, n, 4), np.uint8)
            src = np.dstack([bgr, alpha.astype(np.uint8) * 255])
            sx0, sy0 = max(0, x0f), max(0, y0f); sx1, sy1 = min(src.shape[1], x0f + n), min(src.shape[0], y0f + n)
            crop[sy0 - y0f:sy1 - y0f, sx0 - x0f:sx1 - x0f] = src[sy0:sy1, sx0:sx1]
            ring = soft_disc(n, rr)   # soft edge of one pixel
            crop[:, :, 3] = np.minimum(crop[:, :, 3], ring)
            inside = ring > 0
            cov = np.ones_like(inside); cov[inside] = crop[:, :, 3][inside] > 0
            missing_part(result, cov, px_mm)
            label_measurement = a.vinyl_label_spindle if fmt == 'vinyl' else None
            label_spindle = registered_label_spindle(label_measurement,(X*F,Y*F),px_mm*F)
            if label_measurement is not None and label_spindle is None:
                label_spindle = corroborate_offset_spindle(label_measurement, (X*F,Y*F), px_mm,
                                                           crop[:,:,:3], (x0f,y0f), F)
            if label_spindle is not None:
                x, y, radius, confidence = label_spindle
                cut_label_spindle(crop,x/F-x0f,y/F-y0f,radius/F)
                diameter = round(2*radius/(px_mm*F),2)
                result['hole_diameter_mm'] = diameter
                result['hole_offset_mm'] = [round((x/F-X)/px_mm,2),round((y/F-Y)/px_mm,2)]
                result['hole_edge_seen'] = round(confidence,3)
                result['vinyl_label_spindle'] = {'diameter_mm':diameter,'coverage':round(confidence,3)}
                print(f'centre hole: {diameter:.2f} mm, registered from the measured raw label scan')
            else:
                if label_measurement is not None:
                    result.setdefault('why', []).append('centre hole: the raw label measurement does not line up with the record')
                hx, hy, hcov = find_hole(crop[:, :, :3], hole_mm / 2 * px_mm, 1.2 * px_mm)   # fact: the hole is (almost) in the centre
                # Fact: the hole is round. In 72 directions from the centre of the hole the outermost clear step (where
                # the disc starts, also past a light inner wall), a circle through it (stray points do not count), and cut
                # out that circle.
                def fit_hole(outer):
                    Pq = hole_outline(crop[:, :, :3], hx, hy, hole_mm / 2 * px_mm, outermost=outer, top=(1.7 if fmt.startswith('cd') else 2.2)).astype(np.float64)
                    use = np.ones(len(Pq), bool); cx_, cy_, r_ = hx, hy, 0.0
                    for _ in range(6):
                        A_ = np.c_[Pq[use], np.ones(use.sum())]; D_, E_, F_ = np.linalg.lstsq(A_, -(Pq[use] ** 2).sum(1), rcond=None)[0]
                        cx_, cy_ = -D_ / 2, -E_ / 2; r_ = math.sqrt(max(D_ * D_ / 4 + E_ * E_ / 4 - F_, 0))
                        res = np.abs(np.hypot(Pq[:, 0] - cx_, Pq[:, 1] - cy_) - r_)
                        new_use = res <= max(.4 * px_mm, np.median(res) * 2.5)
                        if new_use.sum() < 12 or (new_use == use).all():
                            break
                        use = new_use
                    dist = np.hypot(Pq[use, 0] - cx_, Pq[use, 1] - cy_)
                    # remove the whole hole: up to the outside of the measured edge (90th percentile), not the mean
                    return cx_, cy_, float(np.percentile(dist, 90)) if len(dist) else r_, int(use.sum())
                # fact: through the hole (and a transparent hub or a larger label hole) you see the lid
                top = (1.62 if fmt.startswith('cd') else 2.1) * hole_mm / 2 * px_mm; low = 0.8 * hole_mm / 2 * px_mm
                hcx = hcy = hr = None; hr_measured_ok = False
                for outer in ((True, False) if fmt.startswith('cd') else (False, True)):
                    c_ = fit_hole(outer)
                    if low < c_[2] < top and c_[3] >= 24:
                        hcx, hcy, hr = c_[0], c_[1], c_[2]; hr_measured_ok = True; break
                if hr is None:
                    hcx, hcy, hr = hx, hy, hole_mm / 2 * px_mm
                    result.setdefault('why', []).append('centre hole: edge not clearly measured; cut at the standard size')
                hr = max(hr, hole_mm / 2 * px_mm)               # fact: the hole is never smaller than the standard (7.24 mm / CD 15 mm)
                # Fact: the hole is in the centre of the disc (a record or CD is ground round and drilled). A measured
                # hole more than HOLE_CENTRE_MM from the centre is not the hole but the edge of the hub or a shadow (Feet
                # On The Ground cd: 1.06 mm left; the hub is white because the lid shines through, so the real edge cannot
                # be seen): then the standard size. The hole itself always goes in the centre.
                off_c = math.hypot(hcx - n / 2, hcy - n / 2)
                # Is the measured edge really an edge? On a white hub (Feet) it is an arbitrary circle without difference
                # inside and outside; with a transparent hub on a coloured sheet (What Have You Done, purple) it is the
                # edge of the print, with a clear difference.
                def ring_edge(cx_, cy_, r_):
                    th = np.linspace(0, 2 * math.pi, 72, endpoint=False); dd = max(2.0, 0.3 * px_mm)
                    def at(rr):
                        xs_ = (cx_ + rr * np.cos(th)).astype(int); ys_ = (cy_ + rr * np.sin(th)).astype(int)
                        ok_ = (xs_ >= 0) & (xs_ < crop.shape[1]) & (ys_ >= 0) & (ys_ < crop.shape[0])
                        return crop[ys_[ok_], xs_[ok_], :3].astype(np.float32).mean(0) if ok_.any() else np.zeros(3, np.float32)
                    return float(np.linalg.norm(at(r_ + dd) - at(r_ - dd)))
                if (not fmt.startswith('cd')
                        and supported_standard_hole(crop[:,:,:3],hx,hy,hole_mm/2*px_mm,hr,px_mm,hcov)):
                    result['rejected_hole_diameter_mm']=round(2*hr/px_mm,2)
                    result['hole_inner_edge_preferred']=True
                    hcx,hcy,hr=hx,hy,hole_mm/2*px_mm
                    off_c=math.hypot(hcx-n/2,hcy-n/2)
                    print('centre hole: the measured standard spindle edge is inside a separate printed ring; preserving the intervening label')
                real_edge = hr_measured_ok and ring_edge(hcx, hcy, hr) > HOLE_EDGE_MIN
                if fmt.startswith('cd') and off_c > HOLE_CENTRE_MM * px_mm and not real_edge:
                    hr = hole_mm / 2 * px_mm
                    result['hole_moved_mm'] = round(off_c / px_mm, 2)      # no doubt: the hole is right now (centre, standard size)
                    print(f'centre hole: the measured edge lay {off_c / px_mm:.2f} mm off the centre of the disc; the hole is always in the middle: cut at the standard size')
                if fmt.startswith('cd') and not real_edge:
                    hcx = hcy = n / 2
                outline = np.float32([[hcx + hr * math.cos(t), hcy + hr * math.sin(t)] for t in np.linspace(0, 2 * math.pi, 180, endpoint=False)])
                hole = np.zeros((n, n), np.uint8)
                cv2.circle(hole, (int(round(hcx * 16)), int(round(hcy * 16))), int(round((hr + .1 * px_mm) * 16)), 255, -1, cv2.LINE_AA, 4)
                hole_small = hole.copy()
                result['hole_diameter_mm'] = round(2 * math.sqrt(hole.sum() / 255 / math.pi) / px_mm, 2)
                crop[:, :, 3][hole > 0] = 0
                result['hole_offset_mm'] = [round((hx - n / 2) / px_mm, 2), round((hy - n / 2) / px_mm, 2)]
                result['hole_edge_seen'] = round(hcov, 2)
                print('centre hole: offset', result['hole_offset_mm'], 'mm from the disc centre; measured', result['hole_diameter_mm'], 'mm; edge seen', result['hole_edge_seen'])
                if hcov < SEEN:
                    result['verdict'] = 'DOUBT'
                    result.setdefault('why', []).append('centre hole not clearly visible')
            print('final verdict:', result['verdict'], result.get('why', ''))
            if F > 1.0:
                # cut out the same record and hole at full resolution
                Xf, Yf, rf = X * F, Y * F, rr * F
                x0g, y0g = int(round(Xf - rf)), int(round(Yf - rf)); n2 = int(round(2 * rf))
                big = np.zeros((n2, n2, 4), np.uint8)
                src = np.dstack([full_bgr, full_alpha.astype(np.uint8) * 255])
                sx0, sy0 = max(0, x0g), max(0, y0g); sx1, sy1 = min(src.shape[1], x0g + n2), min(src.shape[0], y0g + n2)
                big[sy0 - y0g:sy1 - y0g, sx0 - x0g:sx1 - x0g] = src[sy0:sy1, sx0:sx1]
                ring2 = soft_disc(n2, rf)
                big[:, :, 3] = np.minimum(big[:, :, 3], ring2)
                if label_spindle is not None:
                    cut_label_spindle(big,x-x0g,y-y0g,radius)
                else:
                    # same hole, scaled up to full resolution (soft edge)
                    Mh = np.float32([[F, 0, x0f * F - x0g], [0, F, y0f * F - y0g]])
                    hole2 = cv2.warpAffine(hole_small, Mh, (n2, n2), flags=cv2.INTER_LINEAR)
                    big[:, :, 3] = np.minimum(big[:, :, 3], 255 - hole2)
                crop = big
        else:
            H, W = bgr.shape[:2]
            # fact: the edge of a scan is not a sleeve edge, also not in precise measuring
            near_scan_edge = scan_border_mask(meta, (H, W), 1 / F, None, shade, px_mm)
            usable = (alpha & ~near_scan_edge).astype(np.uint8)
            def rotated(angle):
                Rm = cv2.getRotationMatrix2D((W / 2, H / 2), angle, 1.0)
                return (cv2.warpAffine(bgr, Rm, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE),
                        cv2.warpAffine(usable, Rm, (W, H), flags=cv2.INTER_NEAREST) > 0)
            # Fact: the edges of a sleeve are straight and square. Fine-tune the angle until the measured edges are
            # straight in the image (coarse search: steps of 0.25 degree).
            box0 = (x0 * k, y0 * k, (x0 + Sx) * k, (y0 + Sy) * k)
            tries = {}
            def tilt_at(angle):
                if angle not in tries:
                    f2, a2 = rotated(angle)
                    tries[angle] = abs(precise_edges(f2, a2, *box0, 3 * px_mm, segments=True)[0])
                return tries[angle]
            step = 0.2
            while step >= 0.0125:                     # finer and finer around the best angle
                ang = min((ang - step, ang, ang + step), key=tilt_at)
                if ang not in (min(tries, key=tries.get),):
                    ang = min(tries, key=tries.get)
                step /= 2
            ang = min(tries, key=tries.get)
            full, fa = rotated(ang)
            best_try = (tries[ang],)
            result['angle'] = round(ang, 3)
            print(f'angle refined on the edges: {ang:+.3f} degrees (remaining tilt {math.degrees(math.atan(best_try[0])):.3f})')
            L, T, Rr, B = precise_edges(full, fa, x0 * k, y0 * k, (x0 + Sx) * k, (y0 + Sy) * k, 3 * px_mm)
            if square:
                # fact: a sleeve is square. From the clear edges per side choose the combination whose width and
                # height are most equal (if equal: the innermost). Fact (CD): a CD card has no cardboard edge or
                # shadow like a record sleeve; everything inside the outermost straight edge is print. So take the
                # outermost edge there (also a weak one: white card on white lid); for vinyl the innermost (shadow
                # falls outside the paper).
                outer = fmt.startswith('cd')
                cl, ct, cr, cb = precise_edges(full, fa, x0 * k, y0 * k, (x0 + Sx) * k, (y0 + Sy) * k, (4 if outer else 3) * px_mm, candidates=True, faint=outer)
                best_c = None
                if outer:
                    # Fact: the scan edge is not a card edge: candidates within 1 mm of the image edge do not count.
                    # Then per side the outermost real edge (no preference for square: a card may deviate 1-2 mm; that
                    # preference pulled a side to the scan edge).
                    Hf, Wf = full.shape[:2]; e1 = 1.0 * px_mm
                    gq = cv2.cvtColor(full, cv2.COLOR_BGR2GRAY).astype(np.float32); okq = fa.astype(np.float32)
                    X0, Y0, X1, Y1 = x0 * k, y0 * k, (x0 + Sx) * k, (y0 + Sy) * k
                    whole = lambda v, hor: edge_coverage(gq, okq, hor, v, *((X0, X1) if hor else (Y0, Y1)), px_mm) >= .7
                    cl2 = [v for v in cl if v > e1 and whole(v, False)]; ct2 = [v for v in ct if v > e1 and whole(v, True)]
                    cr2 = [v for v in cr if v < Wf - e1 and whole(v, False)]; cb2 = [v for v in cb if v < Hf - e1 and whole(v, True)]
                    if cl2 and ct2 and cr2 and cb2:
                        l_, t_, r_, b_ = min(cl2), min(ct2), max(cr2), max(cb2)
                        w_, h_ = r_ - l_, b_ - t_
                        if wlo * px_mm <= w_ <= max(whi, 131) * px_mm and hlo * px_mm <= h_ <= max(hhi, 131) * px_mm:
                            best_c = ((0, 0), (l_, t_, r_, b_))
                for l_ in ([] if best_c else cl):
                    for r_ in cr:
                        for t_ in ct:
                            for b_ in cb:
                                w_, h_ = r_ - l_, b_ - t_
                                # CD: any CD card (booklet 117-123, card/sleeve up to 131) is allowed; which one it is
                                # follows from the size
                                wmax, hmax = (max(whi, 131), max(hhi, 131)) if outer else (whi, hhi)
                                if not (wlo * px_mm <= w_ <= wmax * px_mm and hlo * px_mm <= h_ <= hmax * px_mm):
                                    continue
                                key = (0 if abs(w_ - h_) <= 1.0 * px_mm else abs(w_ - h_), -(w_ + h_) if outer else w_ + h_)   # square to within 1 mm; then outermost (CD) / innermost (vinyl)
                                if best_c is None or key < best_c[0]:
                                    best_c = (key, (l_, t_, r_, b_))
                if best_c:
                    L, T, Rr, B = best_c[1]
            result['precise_mm'] = [round(v / px_mm, 1) for v in (L, T, Rr - L, B - T)]
            print('precise box (mm):', result['precise_mm'])
            wmm, hmm = result['precise_mm'][2:]
            # (square is no longer required: front and back are compared with each other in the bridge)
            print('verdict:', result['verdict'], result.get('why', ''))
            crop = full[int(round(T)):int(round(B)), int(round(L)):int(round(Rr))]
            # colour of the lid: a strip of 1-3 mm outside the part, scanned pixels only
            o1, o2 = 2, int(5 * px_mm)
            ring = np.zeros(full.shape[:2], bool)
            ring[max(0, int(T) - o2):int(B) + o2, max(0, int(L) - o2):int(Rr) + o2] = True
            ring[max(0, int(T) - o1):int(B) + o1, max(0, int(L) - o1):int(Rr) + o1] = False
            Rk = cv2.getRotationMatrix2D((W / 2, H / 2), ang, 1.0)
            ring &= cv2.warpAffine(alpha.astype(np.uint8), Rk, (W, H), flags=cv2.INTER_NEAREST) > 0   # scanned (also close to the scan edge)
            ring[:2] = ring[-2:] = False; ring[:, :2] = ring[:, -2:] = False
            lid_lab = np.median(cv2.cvtColor(full, cv2.COLOR_BGR2LAB)[ring].astype(np.float32), 0) if ring.sum() > 100 else None
            print('lid colour (Lab):', None if lid_lab is None else [round(float(x)) for x in lid_lab], 'from', int(ring.sum()), 'px')
            Rm0 = cv2.getRotationMatrix2D((W / 2, H / 2), ang, 1.0)
            fa_real = cv2.warpAffine(alpha.astype(np.uint8), Rm0, (W, H), flags=cv2.INTER_NEAREST) > 0
            covered = fa_real[int(round(T)):int(round(B)), int(round(L)):int(round(Rr))]
            if fmt != 'vinyl':
                missing_part(result, covered, px_mm)
            print('final verdict:', result['verdict'], result.get('why', ''))
            if F > 1.0:
                # same angle and box at full resolution
                Hf, Wf = full_bgr.shape[:2]
                Rm = cv2.getRotationMatrix2D((Wf / 2, Hf / 2), ang, 1.0)
                big = cv2.warpAffine(full_bgr, Rm, (Wf, Hf), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
                crop = big[int(round(T * F)):int(round(B * F)), int(round(L * F)):int(round(Rr * F))]
                big = None
            if a.overlay:
                m = int(5 * px_mm); ym = int((T + B) / 2); xm = int((L + Rr) / 2); z = int(15 * px_mm)
                def mark(tile, at):
                    tile = np.ascontiguousarray(tile).copy(); cv2.line(tile, (at, 0), (at, tile.shape[0]), (0, 0, 255), 1); return tile
                try:
                    left = mark(full[ym - z:ym + z, int(L) - m:int(L) + m], m); right = mark(full[ym - z:ym + z, int(Rr) - m:int(Rr) + m], m)
                    top = mark(cv2.rotate(full[int(T) - m:int(T) + m, xm - z:xm + z], cv2.ROTATE_90_CLOCKWISE), m)
                    bot = mark(cv2.rotate(full[int(B) - m:int(B) + m, xm - z:xm + z], cv2.ROTATE_90_CLOCKWISE), m)
                    cv2.imwrite(a.overlay.replace('.jpg', '_edges.jpg'), cv2.resize(np.hstack([left, right, top, bot]), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))
                except cv2.error:
                    pass                                   # only a helper image; edge too close to the image edge
        if shape != 'disc':
            # fact: pixels that were not scanned (transparent in the source) do not belong to the part
            Hf, Wf = full_bgr.shape[:2]
            if F > 1.0:
                Rmf = cv2.getRotationMatrix2D((Wf / 2, Hf / 2), ang, 1.0)
                acrop = cv2.warpAffine(full_alpha.astype(np.uint8), Rmf, (Wf, Hf), flags=cv2.INTER_NEAREST)[int(round(T * F)):int(round(B * F)), int(round(L * F)):int(round(Rr * F))] > 0
            else:
                acrop = covered
            if not a.pixels and F > 1.0:
                # The native cut and coverage have been rendered. Do not retain
                # the original wide scan while measuring its fringe or encoding.
                full_bgr = full_alpha = None
            def gone(v): return v < .995
            m_ = int(1.0 * px_mm * F); h_, w_ = acrop.shape[:2]
            t0 = next((k for k in range(m_) if not gone(acrop[k].mean())), m_)
            b0 = next((k for k in range(m_) if not gone(acrop[h_ - 1 - k].mean())), m_)
            l0 = next((k for k in range(m_) if not gone(acrop[:, k].mean())), m_)
            r0 = next((k for k in range(m_) if not gone(acrop[:, w_ - 1 - k].mean())), m_)
            crop = crop[t0:crop.shape[0] - b0, l0:crop.shape[1] - r0]
            # CD: no cardboard edge; only a hairline (about 0.3 mm) may go, a white border stays
            crop, trimmed = trim_edge_lines(crop, px_mm * F, lid_lab, *((0.3, 0.3) if fmt.startswith('cd') else ()), cd=fmt.startswith('cd'))
            trimmed = tuple(x + y for x, y in zip(trimmed, (t0, r0, b0, l0)))
            if fmt == 'vinyl':
                mt, mr, mb, ml = trimmed
                h, w = acrop.shape
                exported = acrop[mt:h-mb, ml:w-mr]
                if a.part in ('front', 'back') and not exported.all():
                    dt, dr, db, dl = trim_unscanned_fringe(exported, round(.3 * px_mm * F))
                    if dt or dr or db or dl:
                        eh, ew = exported.shape
                        exported = exported[dt:eh-db, dl:ew-dr]
                        crop = crop[dt:eh-db, dl:ew-dr]
                        trimmed = tuple(a + b for a, b in zip(trimmed, (dt, dr, db, dl)))
                        result['unscanned_fringe_trimmed_px'] = [dt, dr, db, dl]
                missing_part(result, exported, px_mm * F)
            # Exact raw-to-export geometry for checks after orientation and
            # optional source replacement. Do not infer it from rounded mm.
            geometry = cv2.getRotationMatrix2D((Wf / 2, Hf / 2), ang, 1.0)
            geometry[:, 2] -= [int(round(L * F)) + trimmed[3],
                               int(round(T * F)) + trimmed[0]]
            result['raw_to_crop_px'] = geometry.tolist()
            if any(trimmed):
                result['edge_lines_trimmed_px'] = trimmed
                print('edge lines trimmed (top, right, bottom, left px):', trimmed)
        if a.pixels:
            crop = swap_pixels(a.pixels, full_bgr.shape, crop, shape, result,
                               disc=(locals().get('x0g'), locals().get('y0g'), locals().get('n2')) if F > 1.0 else (locals().get('x0f'), locals().get('y0f'), locals().get('n')),
                               rect=None if shape == 'disc' else (ang, T * F, B * F, L * F, Rr * F, locals().get('trimmed', (0, 0, 0, 0)) if shape != 'disc' else None))
        if shape == 'disc' and crop.ndim == 3 and crop.shape[2] == 4:
            # What is transparent outside the circle and in the hole holds no scan: carry no colour of the lid or the
            # sheet along (a purple sheet made the hole and the corners look purple in a program that does not show
            # transparency).
            crop[crop[:, :, 3] == 0, :3] = 255
        if fmt == 'vinyl' and a.part in ('insert', 'sidea', 'sideb', 'sidec', 'sided'):
            if shape != 'disc' or crop.shape[2] == 4:
                report_vinyl_edge_tone(result, crop, px_mm * F, shape == 'disc')
        cv2.imwrite(a.out, crop)
        result['dpi'] = round(dpi * F, 2)
        json.dump(result, open(a.out + '.facts.json', 'w'), indent=1)
    if a.overlay:
        view = small.copy()
        if shape == 'disc':
            cv2.circle(view, (int(cx), int(cy)), int(round(r)), (0, 0, 255), 2)
            for k, x in enumerate(sectors):
                if x is None:
                    continue
                ang_ = np.radians(k * 10 + 5)
                col = (0, 200, 0) if x >= SEEN else (0, 140, 255)
                cv2.circle(view, (int(cx + (r + 8) * np.cos(ang_)), int(cy + (r + 8) * np.sin(ang_))), 4, col, -1)
        else:
            Ri = cv2.invertAffineTransform(R)
            cor = np.float32([[x0, y0], [x0 + Sx, y0], [x0 + Sx, y0 + Sy], [x0, y0 + Sy]]) @ Ri[:, :2].T + Ri[:, 2]
            names = ['top', 'right', 'bottom', 'left']
            for i in range(4):
                col = (0, 200, 0) if sides[names[i]]['cover'] >= SEEN else (0, 140, 255)
                cv2.line(view, tuple(np.round(cor[i]).astype(int)), tuple(np.round(cor[(i + 1) % 4]).astype(int)), col, 2)
        view[~sa] = (view[~sa] * .4).astype(np.uint8)
        view[border] = (0, 0, 160)
        cv2.imwrite(a.overlay, view)


if __name__ == '__main__':
    main()
