"""Use coloured scanner backing to confirm an irregular opening in several scans."""
import cv2 as cv
import numpy as np


def measured_contour(tiles, dpi):
    px_mm = dpi / 25.4
    cy, cx = (np.array(tiles[0].shape[:2]) - 1) / 2
    yy, xx = np.ogrid[:tiles[0].shape[0], :tiles[0].shape[1]]
    depth = np.hypot(xx-cx, yy-cy) / px_mm
    angles = np.deg2rad(np.arange(360))
    radius = np.arange(2., 4.7, .025)
    map_x = np.float32(cx + np.cos(angles[:, None]) * radius * px_mm)
    map_y = np.float32(cy + np.sin(angles[:, None]) * radius * px_mm)
    profiles = []
    for tile in tiles:
        inside = np.median(tile[depth < 1.6, 1:], axis=0)
        outside = np.median(tile[(depth > 4.65) & (depth < 5.), 1:], axis=0)
        direction = inside - outside
        if np.linalg.norm(direction) < 15:
            continue
        field = (tile[:, :, 1:].astype(np.float32) - outside) @ direction / (direction @ direction)
        sampled = cv.remap(cv.GaussianBlur(field.astype(np.float32), (0, 0), 1.2),
                           map_x, map_y, cv.INTER_LINEAR)
        gradient = sampled[:, :-10] - sampled[:, 10:]
        peak = gradient.argmax(axis=1)
        profiles.append(np.where(gradient.max(axis=1) > .22, radius[peak+5], np.nan))
    if len(profiles) < 4:
        return None
    profiles = np.stack(profiles)
    around = np.arange(len(angles))

    def consensus(sample, minimum):
        counts = np.isfinite(sample).sum(axis=0)
        median = np.nanmedian(np.where(counts[None, :] > 0, sample, 0), axis=0)
        present = np.sum(np.abs(sample-median) <= .17, axis=0) >= minimum
        return median, present

    edge, supported = consensus(profiles, 3)
    if supported.mean() < .90:
        return None
    for index in range(len(profiles)):
        subset, valid = consensus(np.delete(profiles, index, axis=0), 2)
        common = supported & valid
        if common.mean() < .84 or np.quantile(np.abs(subset[common]-edge[common]), .90) > .14:
            return None
    # Keep agreeing measurements from two views at the local paper tears.
    # Interpolation only bridges the remaining short gaps.
    _, weaker = consensus(profiles, 2)
    known = around[supported | weaker]
    if np.max(np.diff(np.r_[known, known[0]+len(around)])) > 8:
        return None
    edge = np.interp(around, known, edge[known], period=len(around))
    edge = np.median(np.stack([np.roll(edge, n) for n in (-2,-1,0,1,2)]), axis=0)
    contour = np.float32(px_mm*np.column_stack((edge*np.cos(angles), edge*np.sin(angles))))
    moment = cv.moments(contour)
    if not moment['m00']:
        return None
    x, y = (moment['m10']/moment['m00'], moment['m01']/moment['m00'])
    equivalent_radius = np.sqrt(moment['m00']/np.pi)
    if not 3.2 <= equivalent_radius/px_mm <= 4.2:
        return None
    return (x, y, equivalent_radius, float(supported.mean())), contour


def circular_bore(tiles, dpi):
    """Fit the exposed spindle wall and leave paper intrusions out of the fit."""
    measured = measured_contour(tiles, dpi)
    if measured is None:
        return None
    _, points = measured
    pm = dpi / 25.4
    from scan_label import fit_circle
    rng = np.random.default_rng(42)
    best = None
    for sample in rng.integers(0, len(points), (650, 3)):
        if len(set(sample//45)) < 3:
            continue
        x,y,r = fit_circle(points[sample])
        if not (3.25*pm <= r <= 4.2*pm and np.hypot(x,y) <= .8*pm):
            continue
        delta = np.hypot(points[:,0]-x, points[:,1]-y)-r
        if np.mean(delta > .16*pm) > .10:
            continue
        support = np.abs(delta) < .14*pm
        if best is None or sum(support) > sum(best):
            best = support
    if best is None:
        return None
    for _ in range(3):
        x,y,r = fit_circle(points[best])
        delta = np.hypot(points[:,0]-x, points[:,1]-y)-r
        best = np.abs(delta) < .14*pm
    count = sum(np.mean(chunk) >= .5 for chunk in np.array_split(best, 12))
    if best.mean() < .72 or count < 8 or np.mean(delta > .16*pm) > .10:
        return None
    return x/pm, y/pm, r/pm, float(best.mean())
