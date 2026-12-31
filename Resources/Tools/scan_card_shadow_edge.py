"""Trim a confirmed scanner shadow at the edge of a flat cardboard back."""

import cv2 as cv
import numpy as np

from kartonnen_single import textured_shadow_boundary
from scan_loose_maxi_geometry import robust_line
from scan_paper_border import SIDES
from scan_paper_face import aligned_edge


def shadow_transition(band, ppm):
    texture = textured_shadow_boundary(band, ppm)
    if texture is None:
        return None
    gray = cv.cvtColor(band, cv.COLOR_BGR2GRAY)
    px = lambda mm: max(1, round(mm * ppm))
    columns = np.arange(gray.shape[1])
    raster = np.polyval(texture[0], columns)
    stations = columns[px(2.8):-px(2.8):px(1.7)]
    if len(stations) < 20:
        return None
    readings = []
    for column in stations:
        center = round(raster[column])
        profile = np.median(gray[:, column-px(.70):column+px(.70)], axis=1)
        shadow = np.median(profile[center-px(.43):center-px(.20)])
        paper = np.median(profile[center+px(.30):center+px(.53)])
        if paper-shadow < 50:
            readings.append(np.nan)
            continue
        rows = np.arange(center-px(.24), center+px(.31))
        sustained = rows[:, None]+np.arange(px(.10)+1)
        light = (profile[sustained] >= shadow+.56*(paper-shadow)).all(axis=1)
        readings.append(rows[light.argmax()] if light.any() else np.nan)

    values = np.asarray(readings)
    present = np.isfinite(values)
    if present.mean() < .90 or min(part.mean() for part in np.array_split(present, 8)) < .74:
        return None
    fit = robust_line(stations[present], values[present], ppm)
    line = np.polyval(fit, columns)
    if (np.max(abs(line-raster)) > .16*ppm
            or np.quantile(abs(values[present]-line[stations[present]]), .90) > .085*ppm):
        return None
    return line


def ink_at_cut(band, boundary, under_trim, ppm):
    """Reject dark connected strokes spanning the new cut into printed paper."""
    gray = cv.cvtColor(band, cv.COLOR_BGR2GRAY)
    gray = cv.GaussianBlur(gray, (0, 0), max(.8, .045*ppm))
    span = max(3, round(1.7*ppm) | 1)
    background = cv.morphologyEx(gray, cv.MORPH_CLOSE, np.ones((1, span), np.uint8))
    depth = np.arange(len(gray))[:, None]-boundary
    strokes = (background.astype(np.int16)-gray >= 27) & (depth >= -.13*ppm) & (depth <= .75*ppm)
    count, labels = cv.connectedComponents(np.uint8(strokes))
    close = np.bincount(labels[(depth < .03*ppm) & under_trim], minlength=count)
    inside = np.bincount(labels[depth >= .14*ppm], minlength=count)
    return bool(np.any((close[1:] >= 2) & (inside[1:] >= max(4, round(.009*ppm**2)))))


def trim_card_shadow(path, scans, dpi, audit, *, excluded=()):
    from scan_paper_border_review import assessment, observations, save

    ppm = float(dpi or 0.)/25.4
    scans = tuple(dict.fromkeys(scans))
    if not 10 <= ppm <= 78 or len(scans) != 1:
        return audit
    image = cv.imread(str(path), cv.IMREAD_UNCHANGED)
    if image is None or image.ndim != 3 or image.shape[2] != 4 or image.dtype != np.uint8:
        return audit
    edges, source = observations(image, scans, ppm, revision=True, border_mm=4.2)
    if source is None:
        return audit
    for turn in (1, 3):
        side = SIDES[turn]
        if side in excluded:
            continue
        registered = aligned_edge(source, edges[turn], turn, ppm, max_drift_mm=.68)
        if registered is None:
            continue
        strip, zero, old_line = registered
        start = zero-round(1.86*ppm)
        band = strip[start:zero+round(1.18*ppm)]
        boundary = shadow_transition(band, ppm)
        if boundary is None:
            continue
        offset = boundary-(zero-start)
        if offset.max() > .55*ppm or offset.min() < -.60*ppm:
            continue
        # A longer margin can leave a faint line. Prefer that over cutting
        # into independently visible ink near the end of the edge.
        for clearance in (.085, .17):
            delta = offset-clearance*ppm
            if not ink_at_cut(band, boundary-clearance*ppm, delta > 0, ppm):
                break
        else:
            continue
        if np.mean(delta > .085*ppm) < .12:
            continue
        fixed = image.copy()
        alpha = np.rot90(fixed[:, :, 3], turn)
        line = old_line+delta
        limit = np.uint8(np.rint(255*np.clip(np.arange(len(alpha))[:, None]-line+.5, 0, 1)))
        np.minimum(alpha, limit, out=alpha)
        if np.array_equal(fixed[:, :, 3], image[:, :, 3]):
            continue
        checked, _ = observations(fixed, scans, ppm)
        if checked is None:
            continue
        after = assessment(checked, ppm, excluded)
        known = {(item['side'], item['kind']) for item in audit.get('findings', [])}
        if any((item['side'], item['kind']) not in known and not item.get('within_tolerance')
               for item in after['findings']):
            continue
        save(path, fixed, False)
        repair = dict(side=side, maximum_trim_mm=round(float(delta.max())/ppm, 3))
        return dict(audit, card_shadow_repair=repair)
    return audit
