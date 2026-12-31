"""Reopen a narrow, measured strip inside a booklet's existing PNG canvas."""
import cv2 as cv
import numpy as np

from scan_booklet_edges import scanner_paper_edge
from scan_booklet_material import aligned_band, tile_key
from scan_booklet_native import matched_handoffs, native_donor
from scan_booklet_raster import raster_entries
from scan_paper_border import SIDES, backing_palette
from scan_vinyl_overlap import edge_mappings


def margin_mask(view, ppm):
    """Only accept a shallow straight antialiased edge with solid paper behind it."""
    limit = int(np.ceil(.20 * ppm))
    alpha = view[:limit + round(ppm), :, 3]
    if (len(alpha) < limit + round(ppm) or np.any(alpha[limit:] != 255)
            or np.any(alpha[1:] < alpha[:-1])
            or np.any(((alpha > 0) & (alpha < 255)).sum(axis=0) > 1)):
        return None
    depth = np.sum(1. - alpha[:limit] / 255., axis=0)
    if depth.max() > .20 * ppm or np.ptp(depth) < 1:
        return None
    x = np.arange(len(depth))
    line = np.polyval(np.polyfit(x, depth, 1), x)
    if np.max(abs(line - depth)) > .10:
        return None
    # Leave both original corners untouched, including their antialiasing.
    distance = np.minimum(x, len(x) - 1 - x)
    fraction = np.clip((distance - round(ppm)) / round(.75 * ppm), 0., 1.)
    rows = np.arange(int(np.ceil(depth.max())))[:, None]
    target = np.rint(255 * np.clip(rows + 1. - depth * (1. - fraction), 0., 1.)).astype(np.uint8)
    return (alpha >= 128).argmax(axis=0), np.maximum(alpha[:len(rows)], target)


def paper_support(band, covered, palette, zero, ppm):
    """Look for a calibrated exterior and a colour change before the canvas."""
    lab = cv.cvtColor(band, cv.COLOR_BGR2LAB).astype(np.float32)
    x = np.arange(band.shape[1])
    start = covered.argmax(axis=0)
    rows = start + np.arange(round(.3 * ppm))[:, None]
    exterior = lab[np.minimum(rows, len(band) - 1), x]
    base = np.median(exterior, axis=0)
    calibrated = np.zeros(len(x), bool)
    for colour in palette:
        calibrated |= np.linalg.norm(base[:, 1:] - colour[1:], axis=1) <= 5.
    calibrated &= (base[:, 0] > 110) & (np.linalg.norm(base[:, 1:] - 128., axis=1) >= 12.)
    calibrated &= (start <= zero - .70 * ppm) & covered[zero - round(.70 * ppm):].all(axis=0)
    calibrated &= np.median(np.linalg.norm(exterior - base, axis=2), axis=0) <= 14.
    local = lab[zero - round(.25 * ppm):zero + 1, :, 1:]
    departure = np.linalg.norm(local - base[:, 1:], axis=2)
    outside = (departure[:-1] >= 8.).sum(axis=0) >= max(2, round(.08 * ppm))
    backing = (departure.max(axis=0) <= 7.) & (abs(lab[zero, :, 0] - base[:, 0]) <= 18.)
    return calibrated & outside, calibrated & backing


def recover_mask(image, scans, frames, side, ppm):
    """Propose a same-size candidate. The caller must remeasure it before saving."""
    if (image is None or image.ndim != 3 or image.shape[2] != 4 or image.dtype != np.uint8
            or not 10 <= ppm <= 78 or not frames or side not in SIDES
            or min(image.shape[:2]) < 8 * ppm or len(set(scans)) < 2):
        return None
    turn = SIDES.index(side)
    view = np.rot90(image, turn)
    outline = margin_mask(view, ppm)
    if outline is None:
        return None
    cuts, target = outline
    old = view[:len(target)]
    gain = (target.astype(np.float32) - old[:, :, 3]) / 255.
    active = gain.any(axis=0)
    mapping = edge_mappings(*image.shape[:2])[turn]
    zero, inside = round(3.55 * ppm), round(1.05 * ppm)
    x = np.arange(len(cuts))
    rows = np.arange(zero + inside)[:, None] + cuts
    candidates, faces, ink = [], [], []
    for path in dict.fromkeys(scans):
        frame = frames.get(tile_key(path, scans))
        if frame is None:
            return None
        try:
            source = np.linalg.inv(frame) @ mapping
        except (ValueError, np.linalg.LinAlgError):
            return None
        if not np.isfinite(source).all():
            return None
        raw = cv.imread(str(path), cv.IMREAD_COLOR | cv.IMREAD_IGNORE_ORIENTATION)
        if raw is None:
            return None
        sample = aligned_band(raw, source, zero, inside + len(target), len(x))
        palette = backing_palette(raw)
        del raw
        if sample is None:
            continue
        band, covered = sample
        paper, backing = paper_support(band, covered, palette, zero, ppm)
        if np.any(active & backing):
            return None
        # Match exposure to the existing visible pixels, never to hidden RGB.
        aligned = band[rows, x], covered[rows, x]
        raster = raster_entries(*aligned, zero, ppm, verify_exterior=True)
        donor = native_donor(aligned, view, cuts, zero, ppm, None, raster)
        if donor is None:
            continue
        _, shift, score, valid = donor[:4]
        valid &= paper
        if not (active & valid).any():
            continue
        strip = np.clip(band[zero:zero + len(target)].astype(np.float32) + shift, 0., 255.)
        for previous, error in candidates:
            # Two equally good matches inside the page must not show different
            # artwork in the strip that would be revealed.
            close = valid & (score <= 3.) & (error <= 3.)
            if np.any(close & (gain > 0) & (abs(strip - previous).mean(axis=2) > 18.)):
                return None
        columns, trace = raster
        printed = np.zeros(len(x), bool)
        printed[columns] = trace + cuts[columns] <= -.10 * ppm
        ink.append(printed)
        candidates.append((strip, np.where(valid, score, np.inf)))
        faces.append(scanner_paper_edge(band, covered, palette, x, zero, ppm))
    if not candidates or not active.any():
        return None
    best = matched_handoffs(candidates, gain)
    if best is None:
        return None
    for i in np.flatnonzero(active[1:] & active[:-1] & (best[1:] != best[:-1])):
        if any(not np.isfinite(candidates[k][1][i:i + 2]).all() for k in best[i:i + 2]):
            return None
    # Do not extrapolate a line through an unobserved fold or a second sheet.
    face = np.stack(faces)[best, x]
    printed = np.stack(ink)[best, x]
    if np.count_nonzero(active & printed & (cuts > 0)) * max(1, round(.16 * ppm)) < ppm:
        return None
    supported = np.flatnonzero(active & (face <= -.07 * ppm))
    changed = np.flatnonzero(active)
    conflict = np.flatnonzero(np.diff(np.r_[False, active & (face >= 0), False]))
    if (len(supported) < .88 * len(changed)
            or np.diff(np.r_[changed[0], supported, changed[-1]]).max() > 4 * ppm
            or np.any(conflict[1::2] - conflict[::2] >= .32 * ppm)):
        return None
    # Pixels with partial alpha keep their original RGB. Their colour must
    # agree with the selected TIFF before increasing their opacity.
    partial = (old[:, :, 3] > 0) & (gain > 0)
    error = np.zeros(len(x), np.float32)
    for i, (strip, _) in enumerate(candidates):
        use = partial & (best == i)
        error[np.nonzero(use)[1]] = abs(strip[use] - old[:, :, :3][use]).mean(axis=1)
    if cv.blur(error[None], (round(.5 * ppm) | 1, 1)).max() > 30.:
        return None
    fixed = image.copy()
    result = np.rot90(fixed, turn)[:len(target)]
    fresh = (old[:, :, 3] == 0) & (target > 0)
    for i, (strip, _) in enumerate(candidates):
        use = fresh & (best == i)
        result[:, :, :3][use] = np.rint(strip[use]).astype(np.uint8)
    result[:, :, 3] = target
    return fixed
