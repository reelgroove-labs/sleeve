"""Recheck straight vinyl jacket cuts on the original, uncropped scan tiles."""

import cv2 as cv
import numpy as np

from scan_vinyl_face import face_profiles
from scan_vinyl_overlap import edge_mappings, native_strip


def median_between(profile, coordinates, first, last):
    return np.median(profile[(coordinates >= first) & (coordinates <= last)], axis=0)


def print_entry(band, valid, rows, columns, ppm):
    """Measure sustained halftone detail after a smooth, light scanner backing."""
    gray = cv.cvtColor(band, cv.COLOR_BGR2GRAY).astype(np.float32)
    fine = abs(gray - cv.GaussianBlur(gray, (0, 0), max(.8, .065 * ppm)))
    texture = cv.GaussianBlur(fine, (0, 0), max(1., .48 * ppm), sigmaY=max(.6, .08 * ppm))[:, columns]
    light = cv.GaussianBlur(gray, (0, 0), max(1., .48 * ppm), sigmaY=max(.6, .08 * ppm))[:, columns]
    empty = median_between(texture, rows, -2.35, -1.85)
    ink = median_between(texture, rows, .95, 1.65)
    backing = median_between(light, rows, -2.35, -1.85)
    paper = median_between(light, rows, .95, 1.65)
    plausible = valid[columns] & (ink >= 4.) & (empty <= .24 * ink) & (backing >= 192) & (backing - paper >= 18)
    printed = texture >= empty + .56 * (ink - empty)
    printed = cv.erode(np.uint8(printed), np.ones((max(3, round(.34 * ppm)), 1), np.uint8)) > 0
    printed &= ((rows >= -1.55) & (rows <= .75))[:, None]
    start = np.argmax(printed, axis=0)
    return np.where(plausible & printed.any(axis=0), rows[start], np.nan)


def opposing_panel(band, valid, rows, columns, ppm):
    """Find a differently coloured overlapping panel running into a corner."""
    lab = cv.cvtColor(band, cv.COLOR_BGR2LAB).astype(np.float32)
    lab = cv.GaussianBlur(lab, (0, 0), max(1., .21 * ppm), sigmaY=max(.6, .046 * ppm))[:, columns]
    outside = median_between(lab, rows, -.65, -.13)
    inside = median_between(lab, rows, 1.05, 1.8)
    hue = outside[:, 1:] - inside[:, 1:]
    strength = np.linalg.norm(hue, axis=1)
    # A second printed face has a different hue on each side of its edge.
    # Neutral backing, white paper fibres and simple lighting are separate.
    plausible = (valid[columns] & (strength >= 17.) & (abs(hue[:, 0]) >= 8.)
                 & (np.linalg.norm(outside[:, 1:] - 128., axis=1) >= 8.)
                 & (np.linalg.norm(inside[:, 1:] - 128., axis=1) >= 13.))
    fraction = np.sum((lab[:, :, 1:] - inside[:, 1:]) * hue, axis=2) / np.maximum(strength**2, 1.)
    resembles = fraction >= .56
    search = (rows >= -.14) & (rows <= .83)
    retained = resembles[search]
    exit_row = np.argmax(~retained, axis=0)
    still_outside = np.all(resembles[(rows >= -.45) & (rows <= .025)], axis=0)
    depths = np.where(plausible & still_outside & (~retained).any(axis=0), rows[search][exit_row], np.nan)
    return depths


def recover_print(entries, columns, length):
    """Allow a slight outward move where a whole half has consistent evidence."""
    if not entries:
        return (0., 0.)
    present = np.isfinite(entries)
    covered = present.any(axis=0)
    offsets = np.full(len(columns), np.nan)
    offsets[covered] = np.nanmax(np.asarray(entries)[:, covered], axis=0)
    shifts = []
    for distances in (columns, length - 1 - columns):
        half = (distances >= .018 * length) & (distances <= .47 * length)
        end = distances <= .13 * length
        if covered[half].mean() < .66 or covered[end].mean() < .58:
            shifts.append(0.)
            continue
        # A blurred next panel or other source with a deeper transition
        # bounds what it is safe to recover on this side.
        sample = offsets[half & covered]
        near_end = offsets[end & covered]
        limit = max(np.quantile(sample, .86), np.quantile(near_end, .86))
        shifts.append(float(np.clip(limit + .25, -.25, 0.)) if limit < -.36 else 0.)
    return shifts


def corner_inset(entries, distances, ppm):
    if not entries:
        return 0.
    observed = np.asarray(entries)
    # The affected run must touch the actual corner and extend beyond
    # single pixels. A background-coloured speck alone cannot move a side.
    station = (distances >= .25 * ppm) & (distances <= 3.9 * ppm)
    if station.sum() < 5:
        return 0.
    local = observed[:, station]
    positions = distances[station]
    reading = []
    for tile in local:
        found = np.flatnonzero(tile > .095)
        for run in np.split(found, np.flatnonzero(np.diff(found) > 1) + 1):
            if len(run) and positions[run].min() <= .85 * ppm and np.ptp(positions[run]) >= 1.18 * ppm:
                reading.extend(tile[run])
    return float(np.clip(np.quantile(reading, .86) + .14, .22, .74)) if reading else 0.


def printed_face_entries(band, valid, outside, columns, ppm):
    """Keep distinct transitions into the print close to the fitted side."""
    profiles, offsets = face_profiles(band, valid, outside, ppm, columns)
    normal = offsets / ppm
    expected = (normal >= -1.15) & (normal <= .44)
    scores = profiles[expected]
    normal = normal[expected]
    best = scores.argmax(axis=0)
    strength = scores[best, np.arange(len(columns))]
    depth = normal[best]
    separate = np.abs(normal[:, None] - depth) >= .40
    competing = np.max(np.where(separate, scores, 0.), axis=0)
    return np.where((strength >= 19.) & (competing < .81 * strength), depth, np.nan)


def unpinched_side(entries, stations, length, inset, ppm):
    """Pivot the straight cut about the protected corner using measured paper."""
    if not entries:
        return 0.
    observation = np.asarray(entries)
    present = np.isfinite(observation).any(axis=0)
    if not present.any():
        return 0.
    boundary = np.full(len(stations), np.nan)
    # Keep the more conservative clearance if two tiles cover the spot.
    boundary[present] = np.nanmax(observation[:, present], axis=0)
    along = stations / (length - 1)
    shoulder = present & (stations >= .8 * ppm) & (stations < 7. * ppm)
    if shoulder.sum() < 7 or stations[shoulder].min() > 2.4*ppm or stations[shoulder].max() < 4.5*ppm:
        return 0.
    # The protected corner remains at its independently measured inset.
    # Cap the rotation using each stretch of the side, including the other
    # corner, rather than averaging one generous reading across the jacket.
    limits = []
    for near, far in ((.8*ppm, 7.*ppm), (.02*length, .20*length),
                      (.20*length, .42*length), (.42*length, .65*length),
                      (.65*length, .86*length)):
        region = (stations >= near) & (stations < far)
        usable = region & present
        if usable.sum() < 5 or (near >= .02*length and usable.sum() < .55 * region.sum()):
            return 0.
        original = inset * along[usable]
        clearance = (original - boundary[usable] - .28) / (1. - along[usable])
        limits.append(np.quantile(clearance, .15))
    recovery = min(.40, *limits)
    return -float(recovery) if recovery >= .12 else 0.


def source_margin_corrections(corners, scans, meta, ppm):
    """Return bounded changes to the endpoints of straight sides, in pixels."""
    sides = np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)
    width, height = np.rint((sides[:2] + sides[2:]) / 2 + 1).astype(int)
    lengths = (width, height, width, height)
    target = np.float32(((0, 0), (width-1, 0), (width-1, height-1), (0, height-1)))
    inverse = cv.getPerspectiveTransform(target, corners)
    outside = round(2.5 * ppm)
    depth = round(2.2 * ppm)
    rows = np.arange(-outside, depth) / ppm
    centers = [np.arange(round(2.1 * ppm), n - round(2.1 * ppm), max(1, round(2.1 * ppm))) for n in lengths]
    corner_samples = np.arange(round(.25 * ppm), round(5 * ppm), max(1, round(.29 * ppm)))
    near_ends = [np.unique(np.r_[corner_samples, n - 1 - corner_samples]) for n in lengths]
    face_stations = [np.unique(np.r_[mid, ends]) for mid, ends in zip(centers, near_ends)]
    print_edges = [[] for _ in lengths]
    overlap_edges = [[] for _ in lengths]
    face_edges = [[] for _ in lengths]
    for tile in meta['scans']:
        raw = cv.imread(str(scans[tile['scan']]), cv.IMREAD_COLOR | cv.IMREAD_IGNORE_ORIENTATION)
        if raw is None:
            continue
        h, w = raw.shape[:2]
        source_corners = np.float32(((0, 0), (w, 0), (w, h), (0, h)))
        to_source = cv.getPerspectiveTransform(np.float32(tile['corners']), source_corners) @ inverse
        for side, (rotation, length) in enumerate(zip(edge_mappings(height, width), lengths)):
            strip = native_strip(raw, to_source @ rotation, depth, length, outside)
            if strip is None:
                continue
            band, valid = strip
            print_edges[side].append(print_entry(band, valid, rows, centers[side], ppm))
            overlap_edges[side].append(opposing_panel(band, valid, rows, near_ends[side], ppm))
            face_edges[side].append(printed_face_entries(band, valid, outside, face_stations[side], ppm))
    shifts = []
    for side, (length, stations, measured, ends, overlap) in enumerate(zip(lengths, centers, print_edges, near_ends, overlap_edges)):
        first = corner_inset(overlap, ends, ppm)
        last = corner_inset(overlap, length - 1 - ends, ppm)
        if first or last:
            if first and not last:
                last = unpinched_side(face_edges[side], length - 1 - face_stations[side], length, first, ppm)
            elif last and not first:
                first = unpinched_side(face_edges[side], face_stations[side], length, last, ppm)
            shifts.append([first * ppm, last * ppm])
        else:
            shifts.append(np.asarray(recover_print(measured, stations, length)) * ppm)
    return np.asarray(shifts)
