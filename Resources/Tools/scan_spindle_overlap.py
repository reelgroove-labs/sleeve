"""Confirm circular openings by comparing registered raw scans."""
import cv2 as cv
import numpy as np


def measure(tiles, dpi):
    px_mm = dpi / 25.4
    step = np.deg2rad(2)
    angles = np.arange(0, 2 * np.pi, step)
    radius = np.arange(3.0, 4.4, .025)
    offsets = np.arange(-.50, .51, .10)
    cosine, sine = np.cos(angles)[:, None], np.sin(angles)[:, None]
    samples = [cv.GaussianBlur(tile.astype(np.float32), (0, 0), 1.) for tile in tiles]
    span = 4
    best = None
    for dx in offsets:
        for dy in offsets:
            cx = (tiles[0].shape[1] - 1) / 2 + dx * px_mm
            cy = (tiles[0].shape[0] - 1) / 2 + dy * px_mm
            xs = np.float32(cx + cosine * radius * px_mm)
            ys = np.float32(cy + sine * radius * px_mm)
            polar = np.array([cv.remap(tile, xs, ys, cv.INTER_LINEAR) for tile in samples])
            gradients = np.linalg.norm(polar[:, :, span:] - polar[:, :, :-span], axis=-1)
            smoothed = np.stack([cv.dilate(grad, np.ones((1, 5), np.uint8)) for grad in gradients])
            support = (smoothed >= 13).sum(axis=0)
            two = np.mean(support >= 2, axis=0)
            three = np.mean(support >= 3, axis=0)
            strength = np.mean(np.minimum(smoothed, 36), axis=(0, 1)) / 36
            score = two + three + .25 * strength
            index = score.argmax()
            if best is None or score[index] > best[0]:
                per_scan = np.mean(smoothed[:, :, index] >= 13, axis=1)
                best = (score[index], dx, dy, radius[index + span // 2], two[index],
                        three[index], per_scan)
    return best


def confirmed_opening(tiles, dpi):
    if len(tiles) < 4:
        return None
    _, x, y, radius, two, three, per_scan = measure(tiles, dpi)
    if (two < .85 or three < .72 or np.hypot(x, y) > .35
            or np.count_nonzero(per_scan >= .45) < 3 or not 3.25 <= radius <= 4.15):
        return None
    for i in range(len(tiles)):
        _, sub_x, sub_y, sub_radius, *_ = measure(tiles[:i] + tiles[i+1:], dpi)
        if abs(sub_radius - radius) > .075 or np.hypot(sub_x-x, sub_y-y) > .18:
            return None
    return x, y, radius, two


def corroborate_visible_rim(tiles, dpi, diameter):
    """Last resort for a bright opening partly obscured by the bore wall.

    Validate the native fit on the sharpest scan. Refit only its centre using
    the exposed arcs, then require independent rim support around the circle.
    Keep the old fallback when a shadow or a printed ring is ambiguous.
    """
    if len(tiles) < 4 or not diameter or not 6.4 <= diameter <= 8.4 or dpi < 300:
        return None
    if len({tile.tobytes() for tile in tiles}) < 4:
        return None
    pm = dpi / 25.4
    origin = (np.array(tiles[0].shape[:2][::-1]) - 1) / 2
    angles = np.arange(180) * np.pi / 90
    rays = np.column_stack((np.cos(angles), np.sin(angles)))
    offsets = np.arange(-22, 23) * .025 * pm
    radius = diameter * pm / 2
    samples = [cv.GaussianBlur(tile[:, :, 0].astype(np.float32), (0, 0), .045 * pm) for tile in tiles]
    centre = origin.copy()
    for iteration in range(6):
        xy = centre + rays[:, None, :] * (radius + offsets)[None, :, None]
        maps = xy.astype(np.float32).transpose(2, 0, 1)
        values = np.stack([cv.remap(a, *maps, cv.INTER_LINEAR) for a in samples])
        gradient = values[:, :, :-6] - values[:, :, 6:]
        indices = np.abs(gradient).argmax(axis=2)
        peaks = np.take_along_axis(gradient, indices[..., None], axis=2)[:, :, 0]
        shift = offsets[indices + 3]
        valid = (abs(peaks) > 22) & (abs(shift) <= (.46 if iteration < 2 else .25) * pm)
        exposed = (peaks > 32) & (values[:, :, 0] > 110) & valid
        scans, bins = np.where(exposed)
        if exposed.any(axis=0).mean() < .45:
            return None
        correction = np.linalg.lstsq(rays[bins], shift[scans, bins], rcond=None)[0]
        centre += correction
        if np.linalg.norm(centre - origin) > .45 * pm:
            return None
    coverage = float(np.mean(valid.sum(axis=0) >= 2))
    if (coverage < .75 or valid.any(axis=0).mean() < .9 or np.linalg.norm(correction) > .025 * pm
            or exposed.any(axis=0).mean() < .55 or abs(np.median(shift[exposed])) > .05 * pm):
        return None
    # A missing sector must be due to a changing view through the hole.
    if np.mean(exposed.any(axis=0) & ~exposed.all(axis=0)) < .12:
        return None
    agreeing = [i for i, mask in enumerate(exposed)
                if mask.mean() >= .25 and abs(np.median(shift[i, mask])) <= .08 * pm]
    if 0 not in agreeing or len(agreeing) < 3 or len(agreeing) * 2 <= len(tiles):
        return None
    x, y = (centre - origin) / pm
    return x, y, diameter / 2, coverage
