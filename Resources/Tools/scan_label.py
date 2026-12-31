"""Extract a label from an explicitly identified original label scan."""
import argparse
import json

import cv2
import numpy as np
from PIL import Image

import scan_dpi
from scan_facts import find_hole, hole_outline, registered_label_spindle
from scan_stitch import open_srgb


def fit_circle(points):
    x, y = points.T
    d, e, f = np.linalg.lstsq(np.c_[x, y, np.ones(len(x))], -(x*x + y*y), rcond=None)[0]
    return -d/2, -e/2, np.sqrt(max(0, (d*d + e*e)/4 - f))


def sorting_saturation(image):
    """Suppress unstable hue evidence near black in the circle search only."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    # S is chroma divided by V. In near-black grooves a single noisy
    # channel can therefore create hundreds of thousands of false edges.
    # Limit gain to 4x and retain normal saturation for brighter colours.
    weight = np.minimum(hsv[:, :, 2].astype(np.uint16), 64)
    return ((hsv[:, :, 1] * weight + 32) // 64).astype(np.uint8)


def label_boundary(image, px_mm, *, vinyl=False, sorting=False):
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    p = px_mm
    result = label_circle_from_channel(image, grey, p)
    if result is None and vinyl:
        # A dark label and coloured vinyl can have nearly the same luminance.
        # Use saturation only to propose the circle. The same native colour
        # boundary and distributed coverage must still confirm it.
        saturation = sorting_saturation(image) if sorting else cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 1]
        result = label_circle_from_channel(image, saturation, p)
    return result


def label_circle_from_channel(image, channel, p):
    guesses = cv2.HoughCircles(cv2.GaussianBlur(channel, (5, 5), 1), cv2.HOUGH_GRADIENT,
                              1.1, 14*p, param1=85, param2=30,
                              minRadius=round(33*p), maxRadius=round(62*p))
    if guesses is None:
        return None
    theta = np.arange(360, dtype=np.float32)[:, None] * (2*np.pi/360)
    best = None
    h, w = channel.shape
    for cx, cy, r in guesses[0]:
        reach = 2*p
        if min(cx, cy, w-1-cx, h-1-cy) < r + reach:
            continue
        radius = r + np.linspace(-reach, reach, 31)[None, :]
        u = (cx + np.cos(theta)*radius).astype(np.float32)
        v = (cy + np.sin(theta)*radius).astype(np.float32)
        samples = cv2.remap(image, u, v, cv2.INTER_LINEAR).astype(np.float32)
        smooth = cv2.blur(samples, (3, 5))
        delta = np.linalg.norm(smooth[:, 4:] - smooth[:, :-4], axis=2)
        at = delta.argmax(axis=1)
        response = delta[np.arange(360), at]
        x = u[np.arange(360), at+2]
        y = v[np.arange(360), at+2]
        points = np.c_[x, y]
        valid = response >= 14
        if valid.sum() < 190:
            continue
        for _ in range(4):
            xx, yy, rr = fit_circle(points[valid])
            new = (response >= 14) & (np.abs(np.hypot(x-xx, y-yy)-rr) <= .4*p)
            if new.sum() < 190 or np.array_equal(valid, new):
                break
            valid = new
        coverage = valid.reshape(12, 30).mean(axis=1)
        if coverage.min() < .25:
            continue
        strength = float(np.median(response[valid]))
        score = float(valid.mean())*min(strength, 55)
        if best is None or score > best[0]:
            best = (score, xx, yy, rr, float(valid.mean()))
    return best


def outer_material_boundary(image, cx, cy, radius, px_mm):
    """A print line returns to paper; a physical edge changes the material."""
    angles = np.linspace(0, 2*np.pi, 360, endpoint=False)[:, None]
    reach = min(radius + 8*px_mm, min(cx, cy, image.shape[1]-1-cx, image.shape[0]-1-cy))
    distances = np.arange(radius - .5*px_mm, reach, max(.5, .12*px_mm))
    if len(distances) < 25:
        return radius
    x = (cx + np.cos(angles)*distances).astype(np.float32)
    y = (cy + np.sin(angles)*distances).astype(np.float32)
    samples = cv2.remap(image, x, y, cv2.INTER_LINEAR).astype(np.float32)
    span = max(3, round(.85*px_mm / (distances[1]-distances[0])))
    best = (0., radius)
    passing, loose = [], []
    for i in range(span, len(distances)-2*span):
        if distances[i] < radius + .6*px_mm:
            continue
        inside = np.median(samples[:, i-span:i], axis=1)
        outside = np.median(samples[:, i:i+span], axis=1)
        beyond = np.median(samples[:, i+span:i+2*span], axis=1)
        change = np.linalg.norm(outside-inside, axis=1)
        stable = np.linalg.norm(beyond-outside, axis=1)
        confirmed = (change >= 18) & (stable <= .65*change)
        coverage = confirmed.reshape(12,30).mean(axis=1)
        if confirmed.mean() < .72 or np.count_nonzero(coverage >= .4) < 10:
            if (confirmed.mean() >= .45 and np.count_nonzero(coverage >= .4) >= 6
                    and 97 <= 2 * distances[i] / px_mm <= 103):
                loose.append((float(np.median(change[confirmed]) * confirmed.mean()), float(distances[i]), i))
            continue
        score = float(np.median(change[confirmed]) * confirmed.mean())
        passing.append((score, float(distances[i])))
        if score > best[0]:
            best = score, float(distances[i])
    # A 12" label is about 100 mm (measured 99.2-99.8). A printed band inside the label (GF magenta A: edge text on
    # another hue, 93.5 mm) can be stronger than the real edge (100.2 mm). If the chosen edge is below 97 mm and there
    # is also a confirmed material edge between 97 and 103 mm, that is the edge of the label.
    if 2 * best[1] / px_mm < 97:
        outer = [c for c in passing if 97 <= 2 * c[1] / px_mm <= 103]
        if outer:
            best = max(outer)
        elif loose:
            # Clear vinyl (TA clear A: 93 -> 100 mm): beyond the real edge the vinyl is busy, so the edge does not
            # reach the strict coverage. Counts only if the band up to that edge is clearly other material than what
            # lies outside it (so still label, not a strip of vinyl before a ring in the vinyl).
            score, dist, i = max(loose)
            first = int(np.searchsorted(distances, radius + .6*px_mm)); last = i - span
            band = np.median(samples[:, first:last].reshape(-1, 3), axis=0) if last > first else None
            beyond_ = np.median(samples[:, i + span:i + 3*span].reshape(-1, 3), axis=0) if i + 3*span <= samples.shape[1] else None
            if band is not None and beyond_ is not None and np.linalg.norm(band - beyond_) >= 60:
                best = score, dist
    if 2 * best[1] / px_mm < 97:
        # White label on white/light vinyl (Trails of Fails 2022, Deena & Jim white: label L* 216, vinyl 239): the
        # material edge is weak (difference < 18) and the chosen edge is a printed ring (92 mm). Fact: between 97 and
        # 103 mm there is a lasting transition all around (same requirements, threshold 8) and the band up to there is
        # still label (looks like what is inside the ring, not like what is outside). (The scan can end just after the
        # label edge: Trails of Fails Scan 13 reaches 50.7 mm; repeat the edge of the scan there.)
        distances = np.arange(radius - .5*px_mm, 53.5 * px_mm, max(.5, .12*px_mm))
        x = (cx + np.cos(angles)*distances).astype(np.float32); y = (cy + np.sin(angles)*distances).astype(np.float32)
        samples = cv2.remap(image, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        lo_i = int(np.searchsorted(distances, 48.5 * px_mm)); hi_i = int(np.searchsorted(distances, 51.5 * px_mm))
        weak = []
        for i in range(max(span, lo_i), min(len(distances) - 2*span, hi_i)):
            inside = np.median(samples[:, i-span:i], axis=1); outside = np.median(samples[:, i:i+span], axis=1)
            beyond = np.median(samples[:, i+span:i+2*span], axis=1)
            change = np.linalg.norm(outside-inside, axis=1); stable = np.linalg.norm(beyond-outside, axis=1)
            confirmed = (change >= 8) & (stable <= .65*change)
            if confirmed.mean() >= .7 and np.count_nonzero(confirmed.reshape(12, 30).mean(axis=1) >= .4) >= 10:
                weak.append((float(np.median(change[confirmed]) * confirmed.mean()), float(distances[i]), i))
        if weak:
            score, dist, i = max(weak)
            ring_in = np.median(samples[:, :max(1, span)].reshape(-1, 3), axis=0)          # just inside the printed ring
            first = int(np.searchsorted(distances, radius + 1.0*px_mm))
            band = np.median(samples[:, first:max(first + 1, i - span)].reshape(-1, 3), axis=0)
            out_ = np.median(samples[:, i + span:i + 2*span].reshape(-1, 3), axis=0)
            if np.linalg.norm(band - out_) > 1.2 * np.linalg.norm(band - ring_in) or np.linalg.norm(band - out_) >= 12:
                best = score, dist
    return best[1]


def median_edge(image, cx, cy, px_mm, lo=45., hi=53.):
    """Label edge as the place between lo and hi mm where the median colour per radius (720 directions) jumps most.
    The median ignores print that runs across the edge (Trails of Fails 2022 side B: one photo across record and
    label, the label only has a slightly different hue). Returns the radius in px, or None if the jump is too
    small."""
    ang = np.linspace(0, 2*np.pi, 720, endpoint=False)[:, None]
    rr = np.arange(lo, hi, .25)[None, :] * px_mm
    x = (cx + np.cos(ang) * rr).astype(np.float32); y = (cy + np.sin(ang) * rr).astype(np.float32)
    lab = cv2.cvtColor(cv2.GaussianBlur(image, (0, 0), max(1., .3 * px_mm)), cv2.COLOR_BGR2LAB).astype(np.float32)
    smp = cv2.remap(lab, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    med = np.median(smp, axis=0)                                   # per radius
    k = 4                                                           # 1 mm
    step = np.array([np.linalg.norm(med[i + k] - med[i - k]) for i in range(k, len(med) - k)])
    if not len(step):
        return None
    i = int(np.argmax(step))
    if step[i] < 5:
        return None
    return float(rr[0, i + k] - .25 * px_mm)


def hole_in_scan(image, px_mm):
    """The centre hole (6.5-8.5 mm round) anywhere on a scan: candidates with Hough, the strongest according to
    find_hole. Returns (x, y) in px or None."""
    f = 4.0 / px_mm
    g = cv2.medianBlur(cv2.cvtColor(cv2.resize(image, None, fx=f, fy=f, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY), 5)
    c = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, dp=1, minDist=40, param1=80, param2=15, minRadius=12, maxRadius=17)
    best = None
    for x, y, _ in (c[0][:12] if c is not None else []):
        X, Y = x / f, y / f; k = int(10 * px_mm)
        x0, y0 = int(max(0, X - k)), int(max(0, Y - k))
        sub = image[y0:int(Y + k), x0:int(X + k)]
        if sub.shape[0] < k or sub.shape[1] < k:
            continue
        hx, hy, st = find_hole(sub, 3.6 * px_mm, 3 * px_mm)
        if best is None or st > best[0]:
            best = (st, x0 + hx, y0 + hy)
    return best[1:] if best and best[0] >= .5 else None


def exposed_opening(image, circle, px_mm):
    """Refit a shadow-biased bore only where the white backing protrudes.

    Measure the sharp light-to-wall transition, rejecting the soft shadow
    across the opening. Require both sides of the bore to constrain the fit.
    """
    hx, hy, r = circle
    if px_mm < 10 or min(hx, hy, image.shape[1]-hx, image.shape[0]-hy) < r+.9*px_mm:
        return None
    a = np.arange(360)*np.pi/180
    rays = np.column_stack((np.cos(a), np.sin(a)))
    offsets = np.arange(-30, 31)*.025*px_mm
    xy = [hx, hy]+rays[:,None,:]*(r+offsets)[None,:,None]
    values = cv2.remap(image, *xy.astype(np.float32).transpose(2,0,1), cv2.INTER_LINEAR).mean(axis=2)
    # A bright connected crescent continuing out of the hole, on dark material.
    leak = (values[:,30:34].min(axis=1)>155) & (np.median(values[:,-7:],axis=1)<100)
    if not .045 <= leak.mean() <= .38 or np.median(values[:,0])<130:
        return None
    score = values[:,:-5]-values[:,5:]
    j = score.argmax(axis=1)
    visible = (score.max(axis=1)>43) & (values[:,0]>108) & (j>3) & (j<51)
    shift = offsets[j]+.0625*px_mm
    pts = np.array([hx,hy])+rays*(r+shift[:,None])
    keep = visible
    for tolerance in (.24,.16,.12,.10):
        if keep.sum()<125:
            return None
        x,y,radius = fit_circle(pts[keep])
        error = np.hypot(*(pts-[x,y]).T)-radius
        keep = visible & (abs(error)<tolerance*px_mm)
    if (keep.sum()<125 or max(np.diff(np.r_[np.flatnonzero(keep),np.flatnonzero(keep)+360]))>165
            or not .07*px_mm < radius-r < .38*px_mm
            or np.hypot(x-hx,y-hy)>.35*px_mm or radius>4.1*px_mm
            or np.mean(keep[leak])<.7):
        return None
    test = np.float32([x,y]+rays*(radius+.06*px_mm))
    after = cv2.remap(image,test[:,0:1],test[:,1:2],cv2.INTER_LINEAR).mean(axis=(1,2))
    if (after>155).sum()>.25*leak.sum():
        return None
    return x,y,radius


def confirmed_spindle(image, circle, points, px_mm, strength):
    """Check that the cut circle has a real, well-distributed edge on the raw label."""
    hx, hy, radius = circle
    if strength < .5 or len(points) < 48 or not 6.4 <= 2*radius/px_mm <= 8.4:
        return None
    if (min(hx,hy,image.shape[1]-1-hx,image.shape[0]-1-hy) < radius+.3*px_mm):
        return None
    angles = 2*np.pi*(np.arange(len(points))+.5)/len(points)
    radii = np.array([radius-.30*px_mm,radius+.30*px_mm])[:,None]
    x = np.float32(hx+np.cos(angles)*radii)
    y = np.float32(hy+np.sin(angles)*radii)
    inner, outer = cv2.remap(image,x,y,cv2.INTER_LINEAR).astype(np.float32)
    contrast = np.linalg.norm(inner-outer,axis=1)
    residual = np.abs(np.hypot(points[:,0]-hx,points[:,1]-hy)-radius)
    supported = (residual <= .29*px_mm) & (contrast >= 17.)
    coverage = float(supported.mean())
    if coverage < .72 or min(sector.mean() for sector in np.array_split(supported,4)) < .5:
        return None
    return coverage


def spindle_arc(image, center, px_mm):
    """Measure the visible bright-to-dark arc without filling in a torn rim."""
    hx, hy = center
    half = int(np.ceil(5.1*px_mm))
    left, top = int(hx)-half, int(hy)-half
    if min(left, top) < 0 or left+2*half+1 > image.shape[1] or top+2*half+1 > image.shape[0]:
        return None
    tile = image[top:top+2*half+1, left:left+2*half+1]
    gray = cv2.GaussianBlur(cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1)
    hx, hy = hx-left, hy-top
    angles = np.arange(360)*np.pi/180
    radii = np.arange(2.7*px_mm, 4.7*px_mm, .5)
    x = np.float32(hx+np.cos(angles[:,None])*radii)
    y = np.float32(hy+np.sin(angles[:,None])*radii)
    sample = cv2.remap(gray, x, y, cv2.INTER_LINEAR)
    span = max(2, round(.10*px_mm*2))
    contrast = sample[:, :-2*span] - sample[:, 2*span:]
    peak = contrast.argmax(axis=1)
    rows = np.arange(len(angles))
    valid = contrast[rows, peak] >= 15
    points = np.column_stack((x[rows, peak+span], y[rows, peak+span]))
    usable = np.flatnonzero(valid)
    if len(usable) < .63*len(angles):
        return None

    triples = np.random.default_rng(42).choice(usable, size=(1000, 3))
    best = None
    for triple in triples:
        if len(set(triple//45)) < 3:
            continue
        cx, cy, radius = fit_circle(points[triple])
        if not 3.2*px_mm <= radius <= 4.2*px_mm or np.hypot(cx-hx, cy-hy) > .6*px_mm:
            continue
        supported = valid & (np.abs(np.hypot(points[:,0]-cx, points[:,1]-cy)-radius) <= .15*px_mm)
        if best is None or supported.sum() > best.sum():
            best = supported
    if best is None:
        return None
    for _ in range(3):
        if best.mean() < .63:
            return None
        cx, cy, radius = fit_circle(points[best])
        best = valid & (np.abs(np.hypot(points[:,0]-cx, points[:,1]-cy)-radius) <= .15*px_mm)
    if best.mean() < .63 or sum(part.mean() >= .5 for part in np.array_split(best,12)) < 7:
        return None
    return {'circle':[float(cx+left), float(cy+top), float(radius)],
            'points':(points[best]+[left,top]).tolist()}


def persistent_material_boundary(image, cx, cy, radius, px_mm):
    # Keep already-confirmed masks exactly unchanged. If the first persistent
    # colour departure follows printing, try the measured edge near its robust
    # geometric consensus, with the same coverage and residual requirements.
    result = _persistent_material_boundary(image, cx, cy, radius, px_mm)
    if result is None:
        result = _persistent_material_boundary(image, cx, cy, radius, px_mm, refine=True)
    return result


def _texture_edge(image, cx, cy, radius, px_mm, n=720):
    """Second, independent fact for the paper edge: where the fine texture changes.

    Paper is smooth along the circumference; pressed grooves and vinyl are not (or
    the other way round). Per direction: texture level well inside the label and
    well outside it, the edge is the first radius from where the texture stays at
    the outside level over 0.8 mm. Only directions with a clear texture contrast
    (one level at least twice the other) give a radius; the rest stay NaN.
    """
    p = float(px_mm); up = 4
    off = np.arange(-3*p, 4*p, .5)
    ang = np.linspace(0, 2*np.pi, n*up, endpoint=False)[:, None]
    x = (cx+np.cos(ang)*(radius+off)[None]).astype(np.float32)
    y = (cy+np.sin(ang)*(radius+off)[None]).astype(np.float32)
    valid = ((x >= 1) & (y >= 1) & (x < image.shape[1]-2) & (y < image.shape[0]-2)).reshape(n, up, -1).all(1)
    gray = cv2.cvtColor(cv2.remap(image, x, y, cv2.INTER_LINEAR), cv2.COLOR_BGR2GRAY).astype(np.float32)
    texture = cv2.blur(np.abs(np.roll(gray, -1, axis=0)-gray), (max(3, int(.3*p/.5)), 4)).reshape(n, up, -1).mean(1)
    span = max(3, int(.8*p/.5)); edge = np.full(n, np.nan)
    for k in range(n):
        inner = texture[k, valid[k] & (off < -1.5*p)]; outer = texture[k, valid[k] & (off > 2*p)]
        if len(inner) < 3 or len(outer) < 3:
            continue
        a, b = float(np.median(inner)), float(np.median(outer))
        if max(a, b) < 2*min(a, b) or max(a, b) - min(a, b) < 1:
            continue
        outside_like = np.abs(texture[k]-b) < np.abs(texture[k]-a)
        for i in range(len(off)-span):
            if valid[k, i] and np.all(outside_like[i:i+span] | ~valid[k, i:i+span]):
                edge[k] = radius+off[i]; break
    return edge


def _persistent_material_boundary(image, cx, cy, radius, px_mm, refine=False):
    """Locate a lasting departure from local paper, not a line returning to it.

    Search relative to the detected ring; never assume a particular LP-label
    diameter. Require evidence beyond the change and a coherent closed ellipse.
    Used only by the explicit enlargement retouch; ordinary cuts stay unchanged.
    """
    p = float(px_mm); step = max(.5, .05*p)
    angles = np.linspace(0, 2*np.pi, 720, endpoint=False)[:, None]
    distances = radius + np.arange(-2*p, 8*p, step)
    x = (cx+np.cos(angles)*distances[None]).astype(np.float32)
    y = (cy+np.sin(angles)*distances[None]).astype(np.float32)
    valid = (x >= 1) & (y >= 1) & (x < image.shape[1]-2) & (y < image.shape[0]-2)
    samples = cv2.remap(image, x, y, cv2.INTER_LINEAR).astype(np.float32)
    samples = cv2.GaussianBlur(samples, (0, 0), max(1., .12*p/step), .6)
    inside = distances < radius-1.1*p
    paper = np.median(samples[:, inside], axis=1)
    noise = np.median(np.linalg.norm(samples[:, inside]-paper[:, None], axis=2), axis=1)
    threshold = np.maximum(8., 3*noise)
    unlike = (np.linalg.norm(samples-paper[:, None], axis=2) > threshold[:, None]) & valid
    span = max(3, int(round(.8*p/step)))
    counts = np.pad(np.cumsum(unlike.astype(np.int32), axis=1), ((0,0),(1,0)))
    ok = np.zeros(unlike.shape, bool)
    tail_unlike = np.cumsum(unlike[:, ::-1].astype(np.int32), axis=1)[:, ::-1]
    tail_valid = np.cumsum(valid[:, ::-1].astype(np.int32), axis=1)[:, ::-1]
    stop = unlike.shape[1]-2*span
    for i in range(stop):
        # Ink rings return to paper; a material change persists over BOTH bands.
        ok[:, i] = ((counts[:,i+span]-counts[:,i]) >= .95*span) & ((counts[:,i+2*span]-counts[:,i+span]) >= .95*span)
        ok[:, i] &= valid[:, i:i+2*span].all(1)
        # Even a broad printed band returns to paper farther out.
        ok[:, i] &= tail_unlike[:, i] >= .95*np.maximum(tail_valid[:, i], 1)
    supported = ok.any(1)
    if supported.mean() < .8:
        return None
    # Sleeve 0.5.50: in the refined attempt a second, independent fact (the structure edge) may confirm a direction
    # where colour could not: label and vinyl of almost the same colour (Paradise And Back Again 2022 orange, separate
    # label scans: colour 78% of the circumference). Only if that structure edge is within 0.35 mm of the colour
    # ellipse; the ellipse itself comes from colour points only. Successful measurements do not change: this only
    # opens gates that closed before.
    texture = _texture_edge(image, cx, cy, radius, p) if refine else None
    def texture_near(limit):
        tx, ty = cx+np.cos(angles[:, 0])*texture, cy+np.sin(angles[:, 0])*texture
        th = np.deg2rad(deg); ddx, ddy = tx-ex, ty-ey
        res = np.abs(np.hypot((ddx*np.cos(th)+ddy*np.sin(th))/(da/2), (-ddx*np.sin(th)+ddy*np.cos(th))/(db/2))-1)*min(da,db)/2
        return np.isfinite(texture) & (np.nan_to_num(res, nan=1e9) < limit)
    index = ok.argmax(1)
    points = np.c_[x[np.arange(720),index],y[np.arange(720),index]].astype(np.float32)
    keep = supported.copy()
    for _ in range(5):
        (ex,ey),(da,db),deg = cv2.fitEllipse(points[keep])
        theta = np.deg2rad(deg); d = points-[ex,ey]
        error = np.abs(np.hypot((d[:,0]*np.cos(theta)+d[:,1]*np.sin(theta))/(da/2),
                               (-d[:,0]*np.sin(theta)+d[:,1]*np.cos(theta))/(db/2))-1)*min(da,db)/2
        # Refined attempt: the edge is measured again after this, within 0.7 mm of this consensus; the same 80%
        # requirement at 0.35 mm never let it start (Queen For A Day 2021, separate label scans: 77-78% because of
        # light paper fibre and a shadow line along the edge). All requirements of the repeated measurement still
        # apply.
        new = supported & (error < (2*.35*p if refine else .35*p))
        if (new | texture_near(.35*p) if refine else new).mean() < .8:
            return None
        if np.array_equal(new,keep):
            break
        keep = new
    if refine:
        # The first persistent departure can be ink close to the paper edge.
        # Locate an actual colour step beside the consensus ellipse instead.
        # A candidate must still remain unlike the inner material throughout
        # the measured outside, so a printed ring returning to paper is refused.
        jump = max(1, round(.10*p/step))
        gradient = np.zeros(samples.shape[:2], np.float32)
        gradient[:, jump:-jump] = np.linalg.norm(samples[:, 2*jump:]-samples[:, :-2*jump], axis=2)
        # A real boundary moves towards the observed outside material. An ink stroke ending inside paper can remain
        # unlike the inner printed colour, but moves away from that outside material and must not seed the mask. Take
        # the outside colour only from points inside the scan: beyond the image remap fills with black. With a tightly
        # cropped label scan (Queen 2021: 29-43% of the directions) 'towards the outside colour' then pointed the
        # wrong way (black label -> white vinyl moves away from black) and a real edge was refused.
        far = valid & (distances[None, :] >= radius + 1.5*p)
        outside = np.array([np.median(samples[k, far[k]][-span:], axis=0) if far[k].sum() >= 3
                            else np.median(samples[k, -span:], axis=0) for k in range(len(samples))], np.float32)
        approach = np.zeros(samples.shape[:2], np.float32)
        approach[:, jump:-jump] = (np.linalg.norm(samples[:, :-2*jump]-outside[:, None], axis=2)
                                  - np.linalg.norm(samples[:, 2*jump:]-outside[:, None], axis=2))
        persistent = np.zeros_like(ok)
        for shift in range(jump+1):
            persistent[:, :ok.shape[1]-shift] |= ok[:, shift:]
        ids = np.arange(len(angles))
        for _ in range(5):
            theta = np.deg2rad(deg)
            dx, dy = x-ex, y-ey
            residual = np.abs(np.hypot((dx*np.cos(theta)+dy*np.sin(theta))/(da/2),
                                      (-dx*np.sin(theta)+dy*np.cos(theta))/(db/2))-1)*min(da,db)/2
            candidates = persistent & (residual <= 2*.35*p) & (gradient >= 14) & (approach >= 8)
            index = np.where(candidates, gradient, -1).argmax(1)
            available = candidates.any(1)
            if (available | texture_near(2*.35*p)).mean() < .8:     # same gate as the colour search: 0.7 mm
                return None
            points = np.c_[x[ids,index], y[ids,index]].astype(np.float32)
            (ex,ey),(da,db),deg = cv2.fitEllipse(points[available])
            theta = np.deg2rad(deg); diff = points-[ex,ey]
            error = np.abs(np.hypot((diff[:,0]*np.cos(theta)+diff[:,1]*np.sin(theta))/(da/2),
                                   (-diff[:,0]*np.sin(theta)+diff[:,1]*np.cos(theta))/(db/2))-1)*min(da,db)/2
            keep = available & (error < .35*p)
        if keep.mean() < .8:
            keep = keep | texture_near(.35*p)
        if keep.mean() < .8:
            return None
    sectors = keep.reshape(12,60).mean(1)
    if refine and keep.mean() >= .90 and sectors.min() < .5:
        # A stronger outer shadow can win argmax. Test a second, persistent
        # edge at the independently fitted ellipse without moving the fit.
        dx, dy = x-ex, y-ey
        err = np.abs(np.hypot((dx*np.cos(theta)+dy*np.sin(theta))/(da/2),
                             (-dx*np.sin(theta)+dy*np.cos(theta))/(db/2))-1)*min(da,db)/2
        alternate = (candidates & (err < .25*p) & (gradient >= 20)).any(1)
        keep = keep | texture_near(.35*p) | alternate
        sectors = keep.reshape(12,60).mean(1)
    if sectors.min() < .5 or max(da,db)/min(da,db) > 1.03:
        return None
    return float(ex),float(ey),float((da+db)/4),float(keep.mean())


def midpoint_edge_check(image, lx, ly, da, db, q, px_mm):
    """Second, independent measurement of the paper edge. The edge per direction as the middle of the transition
    (first point from inside that is closer to the vinyl than to the label), not as the strongest gradient. Fact
    (Together Alone gold B 0010, Graduated Fool silver B 0015): on opaque metallic vinyl the edge shows another
    feature per direction (light paper fibre, blurred edge, thin shadow line); the strongest gradient jumps between
    them by up to 0.3 mm and the ellipse reached only 74-79% of the directions, while the edge is visible all
    around. Returns (coverage, (x, y, da, db)) or None."""
    r = (da + db) / 4
    angles = np.linspace(0, 2*np.pi, 720, endpoint=False)[:, None]
    off = np.arange(-1.25*px_mm, 1.25*px_mm, .5)
    x = (lx + np.cos(angles)*(r + off[None, :])).astype(np.float32)
    y = (ly + np.sin(angles)*(r + off[None, :])).astype(np.float32)
    colours = cv2.blur(cv2.remap(image, x, y, cv2.INTER_LINEAR).astype(np.float32), (5, 3))
    n = len(off)
    inner = np.median(colours[:, :n//4], axis=1); outer = np.median(colours[:, 3*n//4:], axis=1)
    closer = np.linalg.norm(colours - outer[:, None], axis=2) < np.linalg.norm(colours - inner[:, None], axis=2)
    j = closer.argmax(axis=1); ids = np.arange(len(j))
    ok = (np.linalg.norm(outer - inner, axis=1) >= 25) & closer.any(axis=1)
    if ok.sum() < 360:
        return None
    border = np.c_[x[ids, j], y[ids, j]].astype(np.float32); keep = ok
    for _ in range(3):
        (mx, my), (ma, mb), angle = cv2.fitEllipse(border[keep])
        t = np.deg2rad(angle); d = border - [mx, my]
        dist = np.hypot((d[:, 0]*np.cos(t)+d[:, 1]*np.sin(t))/(ma/2), (-d[:, 0]*np.sin(t)+d[:, 1]*np.cos(t))/(mb/2))
        new = ok & (np.abs(dist-1)*min(ma, mb)/2 <= .18*px_mm)
        if new.sum() < 360 or np.array_equal(new, keep):
            break
        keep = new
    return float(keep.mean()), (mx, my, ma, mb)


def printed_edge_inside_shadow(image, ellipse, px_mm):
    """Use the end of the printed texture if a cast shadow extends past the paper rim."""
    lx, ly, da, db, q = ellipse
    support = np.linspace(0, 2*np.pi, 720, endpoint=False)
    dx, dy = np.cos(support), np.sin(support)
    radius = 1 / np.hypot((dx*np.cos(q)+dy*np.sin(q))/(da/2),
                          (-dx*np.sin(q)+dy*np.cos(q))/(db/2))
    offsets = np.arange(-.9*px_mm, .65*px_mm, .5)
    if len(offsets) < 30:
        return None
    x = (lx + dx[:, None] * (radius[:, None] + offsets)).astype(np.float32)
    y = (ly + dy[:, None] * (radius[:, None] + offsets)).astype(np.float32)
    if x.min() < 3 or y.min() < 3 or x.max() >= image.shape[1]-3 or y.max() >= image.shape[0]-3:
        return None
    left, top = int(x.min())-3, int(y.min())-3
    right, bottom = int(np.ceil(x.max()))+4, int(np.ceil(y.max()))+4
    gray = cv2.cvtColor(image[top:bottom, left:right], cv2.COLOR_BGR2GRAY).astype(np.float32)
    x -= left
    y -= top
    texture = np.abs(gray - cv2.GaussianBlur(gray, (0, 0), 1.3))
    sampled = cv2.remap(texture, x, y, cv2.INTER_LINEAR)
    sampled = cv2.blur(np.pad(sampled, ((4, 4), (0, 0)), mode='wrap'), (5, 9))[4:-4]
    inner = sampled[:, offsets < -.35*px_mm].mean(axis=1)
    outer = np.median(sampled[:, offsets > .35*px_mm], axis=1)
    smooth = sampled <= outer[:, None] + .42*(inner[:, None]-outer[:, None])
    stays_smooth = cv2.blur(smooth.astype(np.float32), (9, 1)) > .89
    index = (stays_smooth & (offsets > -.65*px_mm)[None, :]).argmax(axis=1)
    valid = (inner >= 4) & (outer <= .42*inner) & (index > 0) & (index < len(offsets)-12)
    # Soft but consistent print on a smooth disc can lack the absolute
    # contrast of dark ink. Require stronger angular support in that case.
    low_contrast = valid.mean() < .75 or min(sec.mean() for sec in np.array_split(valid, 8)) < .30
    if low_contrast:
        valid = (inner >= 2.) & (outer <= .42*inner) & (index > 0) & (index < len(offsets)-12)
        if valid.mean() < .88 or min(sec.mean() for sec in np.array_split(valid, 8)) < .65:
            return None
    angles = np.arange(len(support))
    points = np.c_[x[angles, index]+left, y[angles, index]+top]
    for _ in range(3):
        if np.count_nonzero(valid) < .75*len(support) or min(sector.mean() for sector in np.array_split(valid, 8)) < .30:
            return None
        (cx, cy), (a, b), degrees = cv2.fitEllipse(points[valid])
        angle = np.deg2rad(degrees)
        u, v = (points - [cx, cy]).T
        dist = np.hypot((u*np.cos(angle)+v*np.sin(angle))/(a/2), (-u*np.sin(angle)+v*np.cos(angle))/(b/2))
        valid &= np.abs(dist-1)*min(a, b)/2 <= .12*px_mm
    if valid.mean() < .75 or max(a, b)/min(a, b) > 1.03:
        return None
    # There must also be a darker strip just outside the textured paper that returns to the vinyl tone.
    tones = cv2.remap(gray, x, y, cv2.INTER_LINEAR)
    rim = np.median(tones[:, np.abs(offsets) <= .075*px_mm], axis=1)
    vinyl = np.median(tones[:, offsets > .40*px_mm], axis=1)
    shadow = valid & (offsets[index] < -.17*px_mm) & (vinyl-rim >= 8)
    if low_contrast and (valid.mean() < .85 or shadow.mean() < .10):
        return None
    if shadow.mean() < .05 or np.hypot(cx-lx, cy-ly) > .5*px_mm or abs(a+b-da-db) > .7*px_mm:
        return None
    if low_contrast:
        # Locate the dark trough relative to the end of print texture.
        # Fit only a coherent crescent. Keep the opposite rim tangent.
        direction = np.array([dx[shadow].mean(), dy[shadow].mean()])
        strength = np.linalg.norm(direction)
        steps = np.arange(-round(.8*px_mm), 1)
        idx = index[shadow, None] + steps
        if strength < .8 or idx.min() < 0:
            return None
        profile = np.median(tones[angles[shadow, None], idx], axis=0)
        trough = int(profile.argmin())
        if trough < 2 or profile[0]-profile[trough] < 10 or profile[-1]-profile[trough] < 5:
            return None
        inset = min(-.5 * steps[trough] + .04*px_mm, .23*px_mm)
        cx, cy = np.array([cx, cy]) - direction * (.5 * inset / strength)
        a, b = a - inset, b - inset
    return cx, cy, a, b, angle


def dark_paper_support(image, ellipse, px_mm):
    """Confirm an existing ellipse from a sustained dark paper-to-vinyl step."""
    x,y,a,b,q = ellipse
    if not (5 <= px_mm <= 78 and 97 <= min(a,b)/px_mm and
            max(a,b)/px_mm <= 103 and abs(a-b) <= .65*px_mm):
        return 0.
    # Pool adjacent rays to suppress isolated fibres. Check both materials
    # well away from the boundary, then locate the last crossing independently.
    t = np.arange(3600)*np.pi/1800
    u = (a*np.cos(t)*np.cos(q)-b*np.sin(t)*np.sin(q))/2
    v = (a*np.cos(t)*np.sin(q)+b*np.sin(t)*np.cos(q))/2
    offsets = np.linspace(-1.35,1.35,65)
    factor = 1 + offsets[None,:]*px_mm/np.hypot(u,v)[:,None]
    xx,yy = x+u[:,None]*factor,y+v[:,None]*factor
    if min(xx.min(),yy.min(),image.shape[1]-1-xx.max(),image.shape[0]-1-yy.max()) < 1:
        return 0.
    strip = cv2.remap(image,np.float32(xx),np.float32(yy),cv2.INTER_LINEAR)
    values = np.median(cv2.cvtColor(strip,cv2.COLOR_BGR2GRAY).reshape(360,10,-1),axis=1)
    inner = np.median(values[:,4:19],axis=1)
    outer = np.median(values[:,-17:-4],axis=1)
    paper = values > ((inner+outer)/2)[:,None]
    shift = offsets[64-np.argmax(paper[:,::-1],axis=1)]
    ok = ((outer < 36) & (inner-outer >= 7) & (abs(shift) <= .24)
          & (paper[:,4:19].mean(axis=1) > .8) & (paper[:,-17:-4].mean(axis=1) < .2))
    if (ok.mean() < .8 or ok.reshape(12,30).mean(axis=1).min() < .5
            or abs(np.median(shift[ok])) > .10):
        return 0.
    return float(ok.mean())


def extract(path, dpi, material_only=False, *, registered_spindle=None, trim_paper_shadow=False, vinyl=False, sorting=False):
    with open_srgb(path) as a:
        im = cv2.cvtColor(np.asarray(a), cv2.COLOR_RGB2BGR)
    preview_scale = min(1., 1800/max(im.shape[:2]))
    px_mm = dpi/25.4
    preview = cv2.resize(im, None, fx=preview_scale, fy=preview_scale, interpolation=cv2.INTER_AREA)
    result = label_boundary(preview, px_mm*preview_scale, vinyl=vinyl, sorting=sorting)
    if result is None:
        result = closeup_label(preview, px_mm*preview_scale)   # separate label scan (Fake It 2021, Scan 9)
    if result is None:
        # Label in the centre of a stitched side (STTOF 2025 side B, black label on red vinyl): the label circle
        # (80-106 mm) with Hough, its centre within 15 mm of the centre of the image
        alt = closeup_label(preview, px_mm*preview_scale, any_size=True)
        ph, pw = preview.shape[:2]
        if alt is not None and np.hypot(alt[1] - pw/2, alt[2] - ph/2) <= 15*px_mm*preview_scale:
            result = alt
    elif 2*result[3]/(px_mm*preview_scale) < 85:
        # An LP label is 80-106 mm; a smaller circle is a ring in the print (Fake It 2021, Scan 11: 71 mm, the label
        # cut off at the bottom). Then take the label circle itself (80-106 mm) if there is one.
        alt = closeup_label(preview, px_mm*preview_scale, any_size=True)
        if alt is not None:
            result = alt
    if result is None:
        return None, {'verdict': 'DOUBT', 'why': ['the printed label edge could not be measured around the scan']}
    _, cx, cy, r, coverage = result
    cx, cy, r = (v/preview_scale for v in (cx, cy, r))
    # The label lies around the centre hole. If there is no hole in the centre of the circle that was found, but there
    # is one elsewhere on the scan, the circle was something else (a round piece of print: Trails of Fails 2022 side
    # B, 94 mm between branches). Then measure the label around the hole.
    k_ = int(6 * px_mm)
    sub_ = im[int(max(0, cy - k_)):int(cy + k_), int(max(0, cx - k_)):int(cx + k_)]
    st_ = find_hole(sub_, 3.6*px_mm, 1.7*px_mm)[2] if sub_.size else 0
    hole_moved = False
    if st_ < .3 or 2 * r / px_mm < 97:                     # no hole in the centre, or no LP label size
        hole_ = hole_in_scan(im, px_mm)
        if hole_ is not None and np.hypot(hole_[0] - cx, hole_[1] - cy) > 3 * px_mm:
            e_ = median_edge(im, hole_[0], hole_[1], px_mm)
            if e_ is not None and 97 <= 2 * e_ / px_mm <= 103:
                cx, cy, r = hole_[0], hole_[1], e_
                hole_moved = True
    detected_radius = r
    if not hole_moved:
        r = outer_material_boundary(im, cx, cy, r, px_mm)
    if 2 * r / px_mm < 97:
        e_ = median_edge(im, cx, cy, px_mm)                  # last chance: the median hue per radius
        if e_ is not None and 97 <= 2 * e_ / px_mm <= 103:
            r = e_
    if material_only:
        material = persistent_material_boundary(im, cx, cy, r, px_mm)
        if material is None and abs(r-detected_radius) > .5*px_mm:
            material = persistent_material_boundary(im, cx, cy, detected_radius, px_mm)
        if material is None:
            return None, {'verdict': 'DOUBT', 'why': ['native paper boundary not independently confirmed outside the print ring']}
        cx, cy, r, coverage = material
        detected_radius = min(detected_radius, r-.01*px_mm)
    left, top, right, bottom = (int(np.floor(cx-r)), int(np.floor(cy-r)),
                                int(np.ceil(cx+r+1)), int(np.ceil(cy+r+1)))
    crop = im[top:bottom, left:right].copy()
    centre_radius = 3.6*px_mm
    hx, hy, strength = find_hole(crop, centre_radius, 1.7*px_mm)
    hole_seed = (hx + left, hy + top)
    hole_note = None
    given = transparent_hole(path, left, top, crop.shape, px_mm)
    if given is not None:
        # The hole is already cut out in the source (label taken from the stitched side, Hotel New York 2022): use
        # that hole, do not search again (the finder ended up a few mm off)
        hx, hy, given_r = given; strength = 1.0
        centre_radius = max(centre_radius, given_r + .5)          # the whole cut-out hole (no white rim)
        points = np.zeros((0, 2))
    elif strength < .3:
        # Hole cannot be measured (transparent vinyl behind the hole, Fake It 2021 Scan 9-10): the standard hole (7.2
        # mm) in the centre of the label, with doubt, as for the sides
        hx, hy = crop.shape[1] / 2, crop.shape[0] / 2
        hole_note = 'centre hole: edge not clearly measured; cut at the standard size in the centre of the label'
        points = np.zeros((0, 2))
    if given is None and strength >= .3:
        # Keep the visible flap on an irregular hole: fit the supported opening,
        # rejecting points which depart from its circular portion.
        points = hole_outline(crop, hx, hy, centre_radius, top=1.3)
    circle = (hx, hy, centre_radius)
    for _ in range(4 if len(points) else 0):
        x, y, r0 = circle
        dist = np.abs(np.hypot(points[:, 0]-x, points[:, 1]-y)-r0)
        mask = dist < .32*px_mm
        if mask.sum() < len(points)*.5:
            break
        circle = fit_circle(points[mask])
    hx, hy, hole = circle
    spindle_coverage = confirmed_spindle(crop,circle,points,px_mm,strength) if vinyl and given is None else None
    if spindle_coverage is not None and not material_only:
        refined = exposed_opening(crop, circle, px_mm)
        if refined is not None:
            hx, hy, hole = refined
    if given is None and spindle_coverage is None and registered_spindle is not None:
        measured = registered_label_spindle(registered_spindle, (cx, cy), px_mm)
        if measured is not None:
            sx, sy, hole, spindle_coverage = measured
            hx, hy = sx-left, sy-top
            hole_note = None
    arc = None
    if vinyl and given is None and spindle_coverage is None:
        if strength >= .5:
            arc = spindle_arc(im, hole_seed, px_mm)
        if arc is None and coverage >= .8 and np.hypot(hole_seed[0]-cx, hole_seed[1]-cy) >= .25*px_mm:
            arc = spindle_arc(im, (cx,cy), px_mm)
    # Re-measure the edge on the original pixels. Scanner stretch can make
    # a circle a slight ellipse; a preview-sized circle can include a light fringe.
    angles = np.linspace(0, 2*np.pi, 720, endpoint=False)[:, None]
    reach = (1.25 if r > detected_radius else .65) * px_mm
    radii = r + np.arange(-reach, reach, .5)[None, :]
    x = (cx + np.cos(angles)*radii).astype(np.float32)
    y = (cy + np.sin(angles)*radii).astype(np.float32)
    colours = cv2.remap(im, x, y, cv2.INTER_LINEAR).astype(np.float32)
    blurred = cv2.blur(colours, (5, 3))
    gradient = np.linalg.norm(blurred[:, 5:] - blurred[:, :-5], axis=2)
    j = gradient.argmax(axis=1)
    ids = np.arange(len(j))
    border = np.c_[x[ids, j+2], y[ids, j+2]].astype(np.float32)
    keep = gradient[ids, j] >= 14
    if keep.sum() >= 360:
        for _ in range(3):
            (lx, ly), (da, db), angle = cv2.fitEllipse(border[keep])
            q = np.deg2rad(angle)
            diff = border - [lx, ly]
            dist = np.hypot((diff[:, 0]*np.cos(q)+diff[:, 1]*np.sin(q))/(da/2),
                            (-diff[:, 0]*np.sin(q)+diff[:, 1]*np.cos(q))/(db/2))
            fitted = (gradient[ids, j] >= 14) & (np.abs(dist-1)*min(da, db)/2 <= .18*px_mm)
            if fitted.sum() < 360 or np.array_equal(fitted, keep):
                break
            keep = fitted
    else:
        (lx, ly), (da, db), q = (cx, cy), (2*r, 2*r), 0.
    if r > detected_radius and keep.sum() >= 360:
        # The edge lies outside the first (printed) ring; how well the edge can be seen all around is measured on the
        # real edge (part of the 720 directions on the fitted ellipse), not on that first ring.
        coverage = float(keep.mean())
    confirmed_by = None
    if material_only and coverage < .8 and keep.sum() >= 360:
        # edge not all around at the strongest gradient: a second measurement (middle of the transition) must see it
        # all around and give the same ellipse (diameter to 0.2 mm, centre to 0.15 mm). The shape stays that of the
        # first measurement.
        second = midpoint_edge_check(im, lx, ly, da, db, q, px_mm)
        if second is not None:
            cov2, (mx, my, ma, mb) = second
            if (cov2 >= .8 and abs((ma+mb)-(da+db))/2 <= .2*px_mm and np.hypot(mx-lx, my-ly) <= .15*px_mm):
                coverage = cov2; confirmed_by = f'midpoint of the transition ({cov2:.2f} of the directions; gradient edge {float(keep.mean()):.2f})'
    if r > detected_radius:
        # Use the full bounds of the refined ellipse. An initial circle can
        # cut off pixels before the native-resolution mask is even applied.
        old_left, old_top = left, top
        ex = np.hypot(da/2*np.cos(q), db/2*np.sin(q))
        ey = np.hypot(da/2*np.sin(q), db/2*np.cos(q))
        left, right = max(0, int(np.floor(lx-ex-1))), min(im.shape[1], int(np.ceil(lx+ex+2)))
        top, bottom = max(0, int(np.floor(ly-ey-1))), min(im.shape[0], int(np.ceil(ly+ey+2)))
        crop = im[top:bottom, left:right].copy()
        hx += old_left-left
        hy += old_top-top
    yy, xx = np.ogrid[:crop.shape[0], :crop.shape[1]]
    dx, dy = xx-(lx-left), yy-(ly-top)
    edge = np.hypot((dx*np.cos(q)+dy*np.sin(q))/(da/2),
                    (-dx*np.sin(q)+dy*np.cos(q))/(db/2))
    outer = np.clip((1-edge)*min(da, db)/2 - .65, 0, 1)
    shadow_removed = False
    if trim_paper_shadow and given is None and coverage >= .8:
        paper = printed_edge_inside_shadow(im, (lx, ly, da, db, q), px_mm)
        if paper is not None:
            cx, cy, a, b, angle = paper
            ux, uy = xx-(cx-left), yy-(cy-top)
            paper_edge = np.hypot((ux*np.cos(angle)+uy*np.sin(angle))/(a/2),
                                  (-ux*np.sin(angle)+uy*np.cos(angle))/(b/2))
            # Use antialiasing at the new edge and never add pixels outside the original cut.
            paper_alpha = np.clip((1-paper_edge)*min(a, b)/2 - .65, 0, 1)
            shadow_removed = bool(np.any(paper_alpha < outer))
            outer = np.minimum(outer, paper_alpha)
    if trim_paper_shadow and given is None and not material_only and coverage < .8:
        # A weak local gradient can jump between fibres, ink and a narrow shadow.
        # Keep the existing ellipse only when the independently measured
        # material transition agrees in centre and size around the label.
        material = persistent_material_boundary(im, lx, ly, (da+db)/4, px_mm)
        if material is not None:
            mx, my, mr, measured_coverage = material
            if (np.hypot(mx-lx, my-ly) <= .15*px_mm
                    and abs(2*mr-(da+db)/2) <= .20*px_mm
                    and abs(da-db) <= .60*px_mm):
                coverage = measured_coverage
                confirmed_by = f'persistent paper-to-vinyl transition ({coverage:.0%} of the directions)'
    if vinyl and trim_paper_shadow and not material_only and coverage < .8:
        support = dark_paper_support(im, (lx,ly,da,db,q), px_mm)
        if support >= .8:
            coverage = support
            confirmed_by = f'dark paper boundary confirmed in {support:.0%} of directions'
    inside = np.clip(np.hypot(xx-hx, yy-hy)-hole + .5, 0, 1)
    alpha = np.rint(255*np.minimum(outer, inside)).astype(np.uint8)
    out = np.dstack((crop, alpha))
    out[alpha == 0, :3] = 255
    return out, {'verdict': 'GOOD' if coverage >= .8 and not hole_note else 'DOUBT',
                 'why': ([] if coverage >= .8 else ['the printed label edge is weak in some directions']) + ([hole_note] if hole_note else []),
                 'edge_coverage': round(coverage, 3), 'diameter_mm': round((da+db)/2/px_mm, 2),
                 **({'edge_confirmed_by': confirmed_by} if confirmed_by else {}),
                 **({'paper_shadow_trimmed': True} if shadow_removed else {}),
                 **({'source_spindle': [float(hx+left),float(hy+top),float(hole),spindle_coverage]}
                    if spindle_coverage is not None else {}),
                 **({'spindle_arc': arc} if arc is not None else {}),
                 'hole_mm': round(2*hole/px_mm, 2),
                 'source_bounds': [left, top, left+crop.shape[1], top+crop.shape[0]],
                 'source_label_ellipse': [float(lx), float(ly), float(da), float(db), float(q)]}


def exported_spindle_diameter(path, dpi):
    """Measure the enclosed opening in the final PNG's alpha at native scale."""
    reach = round(6.5*dpi/25.4)
    Image.MAX_IMAGE_PIXELS = None
    with Image.open(path) as image:
        if 'A' not in image.getbands() or min(image.size) <= 2*reach:
            return None
        x, y = image.width//2, image.height//2
        alpha = np.asarray(image.crop((x-reach,y-reach,x+reach+1,y+reach+1)).getchannel('A'))
    _, shapes, stats, _ = cv2.connectedComponentsWithStats(np.uint8(alpha < 128), connectivity=8)
    center = shapes[reach,reach]
    if not center:
        return None
    left, top, width, height, area = stats[center]
    if min(left,top) == 0 or max(left+width,top+height) >= len(alpha):
        return None
    return float(2*np.sqrt(area/np.pi)*25.4/dpi)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('scan')
    p.add_argument('--out', required=True)
    args = p.parse_args()
    dpi = scan_dpi.read(args.scan)
    result = {'verdict': 'DOUBT', 'why': ['label scan has no reliable dpi']}
    if dpi:
        crop, result = extract(args.scan, dpi)
        if crop is not None:
            Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGRA2RGBA)).save(args.out, dpi=(dpi, dpi))
    print(json.dumps(result))


def closeup_label(image, px_mm, any_size=False):
    """Label on a separate label scan (the image itself at most 140 mm). Fallback if label_boundary finds nothing
    (FBOW 2023 red, Scan 18: black label on red vinyl): a circle of 80-106 mm (Hough, at 4 px/mm, in grey and in
    saturation), its centre inside the image. Returns (score, x, y, r, coverage) in pixels of image, or None."""
    h, w = image.shape[:2]
    if not px_mm or (max(h, w) / px_mm > 140 and not any_size):
        return None
    f = 4.0 / px_mm
    im = cv2.resize(image, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    g = cv2.medianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), 5)
    sat = cv2.medianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2HSV)[:, :, 1], 5)
    for img_, p2 in ((g, 40), (sat, 40), (g, 30)):
        c = cv2.HoughCircles(img_, cv2.HOUGH_GRADIENT, dp=1, minDist=50, param1=80, param2=p2, minRadius=160, maxRadius=212)
        if c is not None:
            x, y, r = (float(v) / f for v in c[0][0])
            if 0 < x < w and 0 < y < h:
                return 50.0, x, y, r, .9
    return None


def transparent_hole(path, left, top, shape, px_mm, *, alpha_threshold=1):
    """A hole already cut out in the source (alpha 0, about 5-9 mm round, within 15 mm of the centre of the crop).
    Returns the centre in crop pixels, or None."""
    try:
        with Image.open(path) as im:
            if im.mode not in ('RGBA', 'LA'):
                return None
            a = np.asarray(im.getchannel('A'))
    except Exception:
        return None
    sub = a[max(0, top):top + shape[0], max(0, left):left + shape[1]]
    h, w = sub.shape
    zone = int(15 * px_mm)
    cy, cx = h // 2, w // 2
    win = (sub[max(0, cy - zone):cy + zone, max(0, cx - zone):cx + zone] < alpha_threshold).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(win)
    best = None
    for i in range(1, n):
        d = 2 * np.sqrt(st[i][4] / np.pi) / px_mm
        if 5 <= d <= 9 and (best is None or st[i][4] > st[best][4]):
            best = i
    if best is None:
        return None
    return cen[best][0] + max(0, cx - zone), cen[best][1] + max(0, cy - zone), np.sqrt(st[best][4] / np.pi)


def complete_label_scan(path):
    """Recognize a full label with a broad, independently scanned surround."""
    dpi = scan_dpi.read(path)
    if not dpi:
        return False
    with Image.open(path) as image:
        width = image.width
        image.thumbnail((1600, 1600))
        scale = image.width / width
        preview = cv2.cvtColor(np.asarray(image.convert('RGB')), cv2.COLOR_RGB2BGR)
    result = label_boundary(preview, dpi / 25.4 * scale)
    if result is None:
        result = closeup_label(preview, dpi / 25.4 * scale)      # separate label scan (at most 140 mm)
    if result is None:
        return False
    _, x, y, radius, coverage = result
    margin = min(x, y, preview.shape[1]-x, preview.shape[0]-y) - radius
    # A separate label scan (the scan itself at most 140 mm) is cropped to the label; there 1.5 mm of vinyl all around
    # is enough (FBOW 2009: 3-9 mm; FBOW 2023 red: 2 mm). A record scan that happens to show the whole label keeps the
    # 12 mm requirement.
    need = 1.5 if max(preview.shape[:2]) / (dpi / 25.4 * scale) <= 140 else 12
    return (coverage >= .85 and margin >= need * dpi / 25.4 * scale
            and .25 < x/preview.shape[1] < .75 and .25 < y/preview.shape[0] < .75)


if __name__ == '__main__':
    main()
