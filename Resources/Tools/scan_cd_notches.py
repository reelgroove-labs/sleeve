"""Measure both die-cut shoulders of a maxi single on the scanned paper."""

import cv2 as cv
import numpy as np


def edge_samples(band, outside, ppm):
    """Sample the first sustained step between the lid and the print."""
    step = max(1, round(.10 * ppm))
    x = np.arange(0, band.shape[1], step)
    lab = cv.cvtColor(band[:, :, :3], cv.COLOR_BGR2LAB).astype(np.float32)
    lab = cv.GaussianBlur(lab, (0, 0), sigmaX=max(1., .18 * ppm), sigmaY=max(.75, .045 * ppm))[:, x]
    ref = np.median(lab[:max(3, round(.55 * ppm))], axis=0)
    distance = np.linalg.norm(lab - ref, axis=2)
    radius = max(2, round(.14 * ppm))
    blend = max(3, round(.32 * ppm))
    rows = np.arange(blend + 1, len(lab) - 2 * blend - 1)
    jump = np.linalg.norm(lab[rows + radius] - lab[rows - radius], axis=2)
    before = np.maximum(distance[rows - blend], distance[rows - blend // 2])
    after = np.minimum(distance[rows + blend], distance[rows + 2 * blend])
    plausible = (jump >= 8) & (before <= 14) & (after >= 16) & (after - before >= 10)
    # Take the strongest local transition while it is still close to the lid.
    strength = np.where(plausible, jump - .5 * before, -np.inf)
    best = strength.argmax(axis=0)
    index = np.arange(len(x))
    seen = plausible[best, index]
    return x[seen], rows[best[seen]] - outside


def line_fit(x, y):
    """Return a nearly horizontal edge supported along the strip."""
    if len(x) < 6:
        return None
    line = np.polyfit(x, y, 1)
    for _ in range(3):
        error = y - np.polyval(line, x)
        keep = abs(error - np.median(error)) < .24
        if keep.sum() < max(6, .60 * len(x)):
            return None
        line = np.polyfit(x[keep], y[keep], 1)
    if abs(line[0]) > .024:
        return None
    return line


def bevel_fit(x, y, depth):
    """Find a straight outer bevel even if one end blends into the lid."""
    i, j = np.triu_indices(len(x), 1)
    span = x[j] - x[i]
    keep = span >= 2.3
    i, j, span = i[keep], j[keep], span[keep]
    slope = (y[j] - y[i]) / span
    intercept = y[i] - slope * x[i]
    plausible = (slope >= -.60) & (slope <= -.10)
    slope, intercept = slope[plausible], intercept[plausible]
    if not len(slope):
        return None
    error = abs(y - (slope[:, None] * x + intercept[:, None]))
    supported = error < .15
    supported = supported[supported.sum(axis=1).argmax()]
    if (supported.sum() < max(12, .5 * len(x)) or np.ptp(x[supported]) < 2.5
            or x[supported].min() > 3.5):
        return None
    bevel = np.polyfit(x[supported], y[supported], 1)
    if 1 <= (depth - bevel[1]) / bevel[0] <= 9:
        return bevel
    return None


def rounded_front_join(cut, xm, measured, good, ppm, flap, shoulder, main,
                       cross_start, cross_end):
    """Fit compact, tangent-continuous joins only where rounded paper is resolved."""
    along = np.arange(len(cut))/ppm
    before, after = flap, shoulder
    fixed = np.maximum(0., cut)
    result = fixed.copy()
    ramp = cross_end-cross_start
    for which, cross in enumerate((cross_start, cross_end)):
        if which:
            before, after = shoulder, main
        delta = after[0]-before[0]
        if abs(delta) < .15:
            continue
        close = abs(xm-cross) < min(.58, .38*ramp)
        seen = good & close
        if seen.sum() < max(8,.85*close.sum()) or np.diff(xm[seen]).max() > .19:
            continue
        raw_x = xm[seen]
        raw_fit = np.where(raw_x < cross, np.polyval(before,raw_x), np.polyval(after,raw_x))
        residual = measured[seen]-raw_fit
        center = abs(raw_x-cross) < .33
        if (center.sum() < 5
                or np.count_nonzero(residual[center]*np.sign(delta)*ppm > .55) < 2):
            continue
        # The compact quadratic joins both straight pieces with their actual
        # heights and slopes. Its derivative changes monotonically between them.
        widths = np.arange(1, round(min(1.05,.51*ramp)*ppm)+1)/ppm
        def fillet(x, pivot, slopes, widths):
            return slopes*np.maximum(0., widths[:,None]-abs(x-pivot))**2/(4*widths[:,None])
        raw_arcs = fillet(raw_x, cross, delta, widths)
        errors = np.mean(abs(raw_arcs[:,center]-residual[center]),axis=1)
        idx = int(errors.argmin())
        if ((np.mean(abs(residual[center]))-errors[idx])*ppm < .13
                or abs(delta)*widths[idx]*ppm/4 < .85):
            continue
        # Preserve the physical turning radius under the inset. A concave
        # shoulder widens and a convex shoulder tightens under an inward cut.
        # Fit the offset radius to the scan, with the established frame depth
        # fixed on the main panel.
        cols = np.arange(max(0,round((cross-1.6)*ppm)),
                         min(len(cut),round((cross+1.6)*ppm)+1))
        src = (xm >= along[cols[0]]-.6)&(xm <= along[cols[-1]]+.6)
        have = good&src
        if (have.sum() < max(7, .90*src.sum()) or np.diff(xm[have]).max() > .22):
            continue
        radius = .5*ppm
        steps = np.arange(-int(radius),int(radius)+1)
        points = np.arange(cols[0]+steps[0], cols[-1]+steps[-1]+1)
        edge = np.interp(points/ppm, xm[have], measured[have])*ppm
        edge = cv.GaussianBlur(edge[None], (0,0), max(.8,.07*ppm))[0]
        arc = np.sqrt(radius**2 - steps**2)
        target = (np.lib.stride_tricks.sliding_window_view(edge, len(steps))+arc).max(axis=1)/ppm
        line1 = before.copy()
        line2 = after.copy()
        line1[1] += .5*np.hypot(1.,line1[0])
        line2[1] += .5*np.hypot(1.,line2[0])
        if which and np.polyval(line2,cross)<0:
            # The existing rectangle can already be farther inside than
            # 0.5 mm. Keep it exactly and meet its horizontal tangent.
            excess = np.maximum(0, -np.polyval(line2,along[cols]))
            reach = min(.9,.4*ramp)
            u = np.clip((along[cols]-cross+reach)/(2*reach),0,1)
            target += excess * u*u*(3-2*u)
            line2 = np.array([0.,0.])
        pivot=(line2[1]-line1[1])/(line1[0]-line2[0])
        local=abs(along[cols]-pivot)<min(1.0,.48*ramp)
        if local.sum() < 7 or abs(pivot-cross)>1.6:
            continue
        target=np.maximum(0.,target)
        choices=fillet(along[cols], pivot, line2[0]-line1[0], widths)
        scores=np.mean(abs(fixed[cols][local]+choices[:,local]-target[local]),axis=1)
        best=int(scores.argmin())
        if (np.mean(abs(fixed[cols][local]-target[local]))-scores[best])*ppm < .08:
            continue
        adjusted=fillet(along,pivot,line2[0]-line1[0],widths[best:best+1])[0]
        result += adjusted
    return np.maximum(0.,result)


def inset_resolved_front(band, outside, ppm, predicted, length, ramp):
    """Repair demonstrably exposed paper edges on a dark, continuous maxi flap."""
    gray = cv.cvtColor(band[:, :, :3], cv.COLOR_BGR2GRAY).astype(np.float32)
    smooth = cv.GaussianBlur(gray, (0, 0), sigmaX=max(.8, .045 * ppm),
                             sigmaY=max(.65, .036 * ppm))
    columns = np.arange(0, len(predicted), max(1, round(.09 * ppm)))
    center = np.rint(predicted[columns]*ppm + outside).astype(int)
    offsets = np.arange(-round(1.5*ppm), round(1.65*ppm)+1)
    rows = center[:, None] + offsets
    if rows.min() < 0 or rows.max() >= len(smooth):
        return None
    profiles = smooth[rows, columns[:, None]]
    backing = np.median(smooth[:max(3, round(.5*ppm)), columns], axis=0)
    paper = np.median(profiles[:, (offsets > .45*ppm) & (offsets < 1.4*ppm)], axis=1)
    contrast = backing - paper
    good = (backing > 185) & (contrast >= 65)
    locations = []
    hold = max(2, round(.17*ppm))
    ix = np.arange(len(columns))
    # Midcontrast distinguishes dark paper from its progressively lighter shadow.
    # Require two additional crossings to resolve the same narrow transition.
    for fraction in (.35, .50, .68):
        level = backing - fraction*contrast
        below = profiles <= level[:, None]
        runs = np.lib.stride_tricks.sliding_window_view(below, hold, axis=1).all(axis=2)
        first = np.argmax(runs, axis=1)
        good &= runs.any(axis=1) & (first > 0)
        before = profiles[ix, np.maximum(0, first-1)]
        after = profiles[ix, first]
        locations.append(rows[ix, first] - 1 + (before-level)/np.maximum(.05, before-after) - outside)
    measured = locations[1] / ppm
    good &= ((locations[2]-locations[0] <= .30*ppm) &
             (abs(measured-predicted[columns]) <= .7))
    x = columns/ppm
    spans = ((x > 8) & (x < length-ramp-.5),
             (x > length-.84*ramp) & (x < length-.16*ramp),
             (x > length+2) & (x < length+12))
    lines = []
    margin = (np.maximum(0., np.rint((predicted[columns]+.25)*ppm))/ppm - measured)
    margin /= np.hypot(1., np.gradient(predicted)[columns]*ppm)
    needs_repair = False
    for i, span in enumerate(spans):
        seen = span & good
        if seen.sum() < max(7, .72 * span.sum()):
            return None
        fit_x, fit_y = x[seen], measured[seen]
        line = np.polyfit(fit_x, fit_y, 1)
        reliable = abs(fit_y-np.polyval(line, fit_x)) < .16
        if (reliable.sum() < .83*len(fit_x) or
                np.ptp(fit_x[reliable]) < .75*np.ptp(x[span])):
            return None
        line = np.polyfit(fit_x[reliable], fit_y[reliable], 1)
        if i == 1:
            if not -2.7 <= line[0] < -.15:
                return None
        elif abs(line[0]) > .024:
            return None
        lines.append(line)
        if i != 2 and np.quantile(margin[seen], .7) < .14:
            needs_repair = True
    if not needs_repair:
        return None
    flap, shoulder, main = lines
    cross_start = (shoulder[1]-flap[1])/(flap[0]-shoulder[0])
    cross_end = (main[1]-shoulder[1])/(shoulder[0]-main[0])
    if (abs(cross_start-(length-ramp)) > .8 or abs(cross_end-length) > .8
            or cross_end <= cross_start):
        return None
    along = np.arange(len(predicted))/ppm
    def inset(line):
        return np.polyval(line, along) + .5*np.hypot(1., line[0])
    cut = np.maximum(inset(main), np.minimum(inset(flap), inset(shoulder)))
    expected_bevel = predicted[0] - predicted[round(8*ppm)]
    if expected_bevel > .30:
        raised = measured - np.polyval(flap, x)
        tip = good & (x < 9) & (raised > .20)
        bevel = bevel_fit(x[tip], raised[tip], 0.)
        if bevel is None:
            return None
        cut = np.maximum(cut, inset(bevel+flap))
    cut = rounded_front_join(cut, x, measured, good, ppm, flap, shoulder, main, cross_start, cross_end)
    result = np.maximum(0, np.rint(cut*ppm)).astype(int)
    # This local repair rejoins the existing straight frame. A cut still
    # noticeably inside the frame when the notch ends needs a wider crop fit.
    join = round((length+2.2)*ppm)
    if np.max(result[join-1:join+round(4*ppm)]) > 1:
        return None
    return result


def shoulder_profile(band, outside, ppm, front, opposing_depth=None, *, measured_spans=None):
    """Fit the recessed edge, sloped shoulder and adjacent straight edge."""
    x, observed = edge_samples(band, outside, ppm)
    x = x / ppm
    y = observed / ppm
    max_end = 48 if front else 24
    main_span = (x > max_end + 1) & (x < max_end + 20)
    if main_span.sum() < 45:
        return None
    main = line_fit(x[main_span], y[main_span])
    if main is None:
        return None
    delta = y - np.polyval(main, x)
    outer_plane = (x >= (8 if front else .09)) & (x <= (23 if front else .66))
    if not front and outer_plane.sum() < 5:
        # If the outer tip is blank, look for a short flat run before the
        # slope. A run on the slope itself cannot establish the depth.
        for start in x[(x > .6) & (x < 4)]:
            local = (x >= start) & (x <= start + .60)
            if local.sum() >= 6 and np.median(delta[local]) >= .8 and np.ptp(delta[local]) < .16:
                outer_plane = local
                break
    if outer_plane.sum() >= (44 if front else 5):
        depth = np.median(delta[outer_plane])
        if not .8 <= depth <= 4.7 or np.quantile(abs(delta[outer_plane] - depth), .70) > .27:
            return None
    elif opposing_depth is not None and not front:
        # A short blank tip can hide the plateau. For this case the
        # opposite notch supplies its depth, and the slope still has
        # to be measured on this edge.
        depth = opposing_depth
    else:
        return None

    # Across the shoulder choose the location and run of the sloped
    # edge by maximizing agreement with the measured native pixels.
    near = x <= max_end + 1
    end, rise = np.meshgrid(np.arange(19 if front else 1.5, max_end, .17), np.arange(.85, 6, .17))
    end, rise = end.ravel(), rise.ravel()
    expected = depth * np.clip((end[:, None] - x[near]) / rise[:, None], 0, 1)
    disagreement = abs(delta[near] - expected)
    penalty = np.minimum(disagreement, .75).mean(axis=1)
    winning = int(np.argmin(penalty))
    length, ramp = end[winning], rise[winning]
    fit = expected[winning]
    slope_points = (fit > .15 * depth) & (fit < .85 * depth) & (disagreement[winning] < .28)
    if slope_points.sum() < 4 or np.ptp(x[near][slope_points]) < .29 * ramp:
        return None
    plateau = (x[near] >= (8 if front else .28)) & (x[near] < length - ramp)
    if plateau.any():
        if (disagreement[winning][plateau] < .28).mean() < .70:
            return None
    elif opposing_depth is None or slope_points.sum() < 8:
        return None

    columns = np.arange(band.shape[1]) / ppm
    predicted = np.polyval(main, columns) + depth * np.clip((length - columns) / ramp, 0, 1)
    # Some dies bevel the outer corner. Retain the bevel only when
    # measurements support it. Shorten it to the measured span.
    if front:
        tip = (x < 9) & (delta > depth + .20)
        bevel = bevel_fit(x[tip], delta[tip], depth)
        if bevel is not None:
            outer_edge = np.polyval(main, columns) + np.polyval(bevel, columns)
            predicted = np.maximum(outer_edge, predicted)
    # Measure the insert's clearance perpendicular to its diagonal, so
    # an oblique cut does not retain the narrow strip of cast shadow.
    margin = .25 if front else .30 * np.hypot(1, np.gradient(predicted) * ppm)
    line = np.maximum(0, np.rint((predicted + margin) * ppm)).astype(int)
    if front:
        resolved = inset_resolved_front(band, outside, ppm, predicted, length, ramp)
        if resolved is not None:
            line = resolved
            # A confirmed round join may end past the straight model. Extend
            # its measured footprint only as far as the pixels of the new cut.
            end = round((length+.30)*ppm)
            tail = line[end:end+round(1.9*ppm)]
            if measured_spans is not None and len(tail) and tail[0] and tail[-1] == 0:
                measured_spans.append(end + int(np.flatnonzero(tail)[-1]) + 1)
    return line, length, depth


def measured_notches(full, bounds, legacy, ppm, *, front):
    """Replace a suspect corner outline only when the two shoulders agree."""
    left, top, right, bottom = bounds
    transposed = legacy.shape[0] > legacy.shape[1]
    if transposed:
        full = full.transpose(1, 0, 2)
        left, top, right, bottom = top, left, bottom, right
        legacy = legacy.T
    width, height = (right - left) / ppm, (bottom - top) / ppm
    width_range = (147, 176) if front else (117, 139)
    if not (width_range[0] <= width <= width_range[1] and 113 <= height <= 130):
        return None
    reach = round((70 if front else 47) * ppm)
    pad = min(round(4.5 * ppm), top, full.shape[0] - bottom)
    depth = round(6.7 * ppm)
    if pad < 2.5 * ppm or legacy.shape != (bottom - top, right - left):
        return None
    for end in (False, True):
        start, stop = (right - reach, right) if end else (left, left + reach)
        upper = full[top - pad:top + depth, start:stop]
        lower = full[bottom - depth:bottom + pad, start:stop][::-1]
        bands = (upper[:, ::-1], lower[:, ::-1]) if end else (upper, lower)
        measured_spans = []
        fits = [shoulder_profile(band, pad, ppm, front, measured_spans=measured_spans) for band in bands]
        if fits.count(None) == 1 and not front:
            index = fits.index(None)
            fits[index] = shoulder_profile(bands[index], pad, ppm, front, fits[1 - index][2])
        if any(fit is None for fit in fits):
            continue
        if abs(fits[0][1] - fits[1][1]) > 4 or abs(fits[0][2] - fits[1][2]) > .9:
            continue
        span = round((max(fit[1] for fit in fits) + .30) * ppm)
        span = min(reach, max([span] + measured_spans))
        old = legacy[:, start - left:stop - left]
        old = old[:, ::-1] if end else old
        # Restore the print where the old mask extends down a crease
        # or into the halftone. Keep it where the fit sees no material change.
        row = np.arange(depth)[:, None]
        proposed = [(row < p[0][:span]) for p in fits]
        existing = (old[:depth, :span], old[:-depth-1:-1, :span])
        changes = [np.count_nonzero(have != wanted, axis=0)
                   for have, wanted in zip(existing, proposed)]
        consequential = any(np.count_nonzero(d > .22 * ppm) >= .7 * ppm or d.max() > .85 * ppm
                            for d in changes)
        if not consequential:
            return None
        corrected = legacy.copy()
        swath = corrected[:, start - left:stop - left]
        swath = swath[:, ::-1] if end else swath
        swath[:depth, :span], swath[:-depth-1:-1, :span] = proposed
        return corrected.T if transposed else corrected
    return None
