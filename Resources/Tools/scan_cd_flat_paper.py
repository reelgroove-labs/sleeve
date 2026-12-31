"""Measure four straight CD-paper edges through pale backing and cast shadows."""

import cv2 as cv
import numpy as np

from jewelcase_uitsnijden import rectangle
from kartonnen_single import contains_coloured_print
from scan_paper_border import SIDES


def edge_profiles(band, coverage, center, ppm, *, outside_mm=.68):
    """Find persistent paper texture after smooth backing in separate short strips."""
    px = lambda mm: max(1, round(mm * ppm))
    width = band.shape[1]
    half = px(1.3)
    stations = np.linspace(.055 * width, .945 * width, 26).astype(int)
    # A tangential second difference ignores a gradual scanner shadow.
    detail = np.abs(np.diff(band.astype(np.float32), n=2, axis=1)).mean(axis=2)
    rows = np.arange(center - px(1.65), center + px(.85) + 1)
    near, far, later = px(.065), px(.33), px(.56)
    before_rows = rows[:, None] + np.arange(-far, -near)
    after_rows = rows[:, None] + np.arange(near, far)
    far_rows = rows[:, None] + np.arange(far, later + 1)
    outside_rows = rows[:, None] + np.arange(-px(outside_mm), -near)
    profiles = []
    for x in stations:
        left, right = x - half, x + half
        roughness = np.quantile(detail[:, left:right], .68, axis=1)
        roughness = cv.GaussianBlur(roughness[:, None], (1, 5), .95)[:, 0]
        before = np.median(roughness[before_rows], axis=1)
        after = np.median(roughness[after_rows], axis=1)
        outside = np.quantile(roughness[outside_rows], .80, axis=1)
        persistent = np.median(roughness[far_rows], axis=1)
        missing = np.r_[0, np.cumsum(coverage[:, left:right].mean(axis=1) < .98)]
        present = missing[rows + later + 1] == missing[rows - px(outside_mm)]
        rise = after - before
        strength = rise + .30 * np.gradient(roughness)[rows]
        plausible = (present & (before < 3.) & (after >= 1.15)
                     & (rise >= .55) & (after >= 1.60 * before)
                     & (after >= 1.35 * outside) & (strength >= .67)
                     & (persistent >= np.maximum(1., np.maximum(before + .38, after * .62))))
        profiles.append((x, rows[plausible] - center, strength[plausible]))
    return profiles


def distributed(points, width, total):
    """Require evidence over most of the side, without a long unobserved gap."""
    return (3 * len(points) >= 2 * total and np.ptp(points) >= .75 * width
            and np.max(np.diff(points)) <= .24 * width)


def edge_line(band, coverage, center, ppm):
    profiles = edge_profiles(band, coverage, center, ppm)
    points = []
    width = band.shape[1]
    for x, offsets, strength in profiles:
        if len(offsets):
            first = offsets <= offsets[0] + .25 * ppm
            points.append((x, offsets[np.argmax(np.where(first, strength, -1.))]))
    if len(points) < 18:
        return None

    x, y = np.asarray(points, dtype=np.float64).T
    i, j = np.triu_indices(len(x), 1)
    wide = x[j] - x[i] >= .32 * width
    i, j = i[wide], j[wide]
    slopes = (y[j] - y[i]) / (x[j] - x[i])
    offsets = y[i] - slopes * x[i]
    fits = np.flatnonzero(abs(slopes) < .017)
    if not len(fits):
        return None
    distance = abs(slopes[fits, None] * x + offsets[fits, None] - y)
    inliers = distance <= .16 * ppm
    best = int(inliers.sum(axis=1).argmax())
    selected = inliers[best]
    if selected.sum() < 17 or np.ptp(x[selected]) < .60 * width:
        return None
    line = np.polyfit(x[selected], y[selected], 1)

    # Revisit the individual observations against the long measured line.
    # This rejects a short light streak in the backing or a later strip of ink.
    repeats = []
    for x, offsets, strength in profiles:
        nearby = abs(offsets - np.polyval(line, x)) <= .18 * ppm
        if nearby.any():
            repeats.append((x, offsets[np.argmax(np.where(nearby, strength, -1.))]))
    if not distributed([x for x, _ in repeats], width, len(profiles)):
        return None
    x, y = np.asarray(repeats, dtype=np.float64).T
    return np.polyfit(x, y, 1), len(x)


def side_frames(width, height):
    """Map the top, right, bottom and left edges to the top of a strip."""
    return (
        ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
        ((0, 1, 0), (-1, 0, width - 1), (0, 0, 1)),
        ((-1, 0, width - 1), (0, -1, height - 1), (0, 0, 1)),
        ((0, -1, height - 1), (1, 0, 0), (0, 0, 1)),
    )


def confirm_edge(band, coverage, center, ppm):
    # The edge is now located. Verify immediately beside the cut so a
    # separate shadow or second sheet farther out cannot mask its texture.
    profiles = edge_profiles(band, coverage, center, ppm, outside_mm=.40)
    stations = [x for x, offsets, _ in profiles if np.any((offsets >= -.30 * ppm) & (offsets <= .14 * ppm))]
    if distributed(stations, band.shape[1], len(profiles)):
        return len(stations)
    return 0


def source_supported_cut(source_path, frame, outlines, size, ppm):
    """Rebuild a materially wrong square CD cut only with four confirmed source edges."""
    aligned, covered, pad = outlines
    width, height = size
    sides = (width, height, width, height)
    frames = side_frames(width, height)
    inset = .10 * ppm
    lines = []
    for turn, length in enumerate(sides):
        area = np.rot90(aligned, turn)[:2 * pad + 1, pad:pad + length]
        available = np.rot90(covered, turn)[:2 * pad + 1, pad:pad + length]
        measured = edge_line(area, available, pad, ppm)
        if measured is None:
            return None
        line, _ = measured
        if (np.max(np.polyval(line, (0, length - 1))) > .12 * ppm
                and contains_coloured_print(area, (0., pad), line + (0., pad + inset), ppm)):
            return None
        lines.append(line)

    # Leave ordinary small insets alone. A displaced square can also have a
    # narrower loss on one side and a strip of backing on the opposite side.
    shifts = [np.polyval(line, np.linspace(.12, .88, 17) * length)
              for line, length in zip(lines, sides)]
    substantial_loss = any(np.count_nonzero(values < -.52 * ppm) >= 5 for values in shifts)
    displaced = any(np.count_nonzero(values < -.41 * ppm) >= 9
                    and np.count_nonzero(shifts[(side + 2) % 4] > .22 * ppm) >= 9
                    for side, values in enumerate(shifts))
    if not substantial_loss and not displaced:
        return None
    if np.ptp([line[0] for line in lines]) > .012:
        return None

    perimeter = []
    for line, length, rotate in zip(lines, sides, frames):
        a, b = np.polyval(line, (0, length - 1)) + inset
        straight = np.float64([[0, a, 1], [length - 1, b, 1]])
        first, last = (np.linalg.inv(rotate) @ straight.T).T
        perimeter.append(np.cross(first, last))
    vertices = [np.cross(previous, current)
                for previous, current in zip(perimeter[-1:] + perimeter[:-1], perimeter)]
    corners = np.float32([point[:2] / point[2] for point in vertices])
    base = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    if not cv.isContourConvex(corners) or np.max(np.abs(corners - base)) > 1.65 * ppm:
        return None

    raw = cv.imread(str(source_path), cv.IMREAD_UNCHANGED | cv.IMREAD_IGNORE_ORIENTATION)
    if raw is None or raw.dtype != np.uint8 or raw.ndim != 3 or raw.shape[2] not in (3, 4):
        return None
    native = cv.perspectiveTransform(corners[None], np.linalg.inv(frame))[0]
    if np.min(native) < 2 or np.any(native > np.array(raw.shape[1::-1]) - 3):
        return None
    w, h, target = rectangle(native)
    w, h = int(w), int(h)
    if not all(115 <= value / ppm <= 128 for value in (w, h)):
        return None
    warp = cv.getPerspectiveTransform(native, target)
    opacity = raw[:, :, 3] if raw.shape[2] == 4 else None
    if opacity is not None and opacity.min() != 255:
        supported = cv.warpPerspective(opacity, warp, (w, h), flags=cv.INTER_NEAREST)
        if np.any(supported < 255):
            return None
    raw = np.ascontiguousarray(raw[:, :, :3])

    # Confirm the four source transitions again at the actual new PNG edges.
    # Use narrow native strips so the check does not allocate another full scan.
    covered = np.full(raw.shape[:2], 255, np.uint8) if opacity is None else opacity
    position = np.float64([[1, 0, 0], [0, 1, pad], [0, 0, 1]])
    checked = {}
    for side, length, rotation in zip(SIDES, (w, h, w, h), side_frames(w, h)):
        matrix = position @ rotation @ warp
        band = cv.warpPerspective(raw, matrix, (length, 2 * pad + 1), flags=cv.INTER_CUBIC)
        valid = cv.warpPerspective(covered, matrix, (length, 2 * pad + 1), flags=cv.INTER_NEAREST) == 255
        samples = confirm_edge(band, valid, pad, ppm)
        if not samples:
            return None
        checked[side] = samples
    result = cv.warpPerspective(raw, warp, (w, h), flags=cv.INTER_CUBIC)
    return result, dict(status='verified', source_samples=checked, findings=[], unmeasured=[],
                        side_lengths=dict(zip(SIDES, (w, h, w, h))),
                        repaired=True, method='cd_paper_texture',
                        size_mm=[round(v / ppm, 1) for v in (w, h)])
