"""Check abrupt changes of the saved maxi-paper outline against the original scans."""
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image

from scan_final_check import quarter_turn_matrix
from scan_review_tiles import features


def probes(alpha, ppm):
    """Scan all four outlines. A raster staircase along a diagonal is not a step between ledges."""
    samples = []
    support = max(4, round(.5 * ppm))
    for quarter, side in enumerate(('top', 'right', 'bottom', 'left')):
        rotated = np.rot90(alpha, quarter)
        band = rotated[:max(8, round(7 * ppm))] > 127
        if band.shape[1] < 2 * support + 1:
            continue
        present = np.any(band, axis=0)
        depths = np.argmax(band, axis=0)
        depths[~present] = -1
        to_output = quarter_turn_matrix(rotated.shape, 90 * quarter)
        sites = {}
        for x in np.flatnonzero(abs(np.diff(depths)) >= 2) + 1:
            if x < support or x + support > len(depths):
                continue
            left, right = depths[x-support:x], depths[x:x+support]
            if min(left.min(), right.min()) < 0 or max(np.ptp(left), np.ptp(right)) > 1:
                continue
            jump = float(np.median(right) - np.median(left))
            if abs(jump) >= 2:
                sites[int(x)] = jump
        # Controls give actual source coverage on smooth sides as well. They
        # are samples, not a certificate for every pixel of the perimeter.
        for x in np.rint(np.array([.15, .5, .85]) * (len(depths)-1)).astype(int):
            if depths[x] >= 0:
                sites.setdefault(int(x), 0.)
        for x, jump in sites.items():
            near = depths[max(0, x-1):x+2]
            origin = int(min(near[near >= 0]))
            here = to_output @ [x, origin, 1]
            samples.append(dict(side=side, point=here[:2].astype(int).tolist(),
                                x=x, depth=origin, jump=jump, rotate=quarter, matrix=to_output))
    return samples


def registered_plane(final_features, raw_features):
    """Rectification and stitching can change perspective. Match the retained artwork first."""
    a, da, scale_a = final_features
    b, db, scale_b = raw_features
    if da is None or db is None or len(db) < 2:
        return None
    good = [m for m, n in cv.BFMatcher().knnMatch(da, db, k=2) if m.distance < .72 * n.distance]
    if len(good) < 25:
        return None
    p = np.float32(a[[m.queryIdx for m in good]] * scale_a)
    q = np.float32(b[[m.trainIdx for m in good]] * scale_b)
    matrix, mask = cv.findHomography(p, q, cv.RANSAC, 4.)
    if matrix is None or mask is None or int(mask.sum()) < 25:
        return None
    return matrix


def source_patch(source, matrix, width, height):
    corners = np.float32([[[0, 0], [width-1, 0], [width-1, height-1], [0, height-1]]])
    points = cv.perspectiveTransform(corners, matrix)[0]
    if not np.isfinite(points).all() or np.any(points.min(axis=0) < 2) or np.any(points.max(axis=0) >= np.array(source.size)-2):
        return None
    # Reject poorly constrained homographies and degenerate mappings.
    lengths = np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)
    scale = lengths / [width-1, height-1, width-1, height-1]
    if min(scale) < .24 or max(scale) > 4.1 or max(scale) > min(scale) * 1.15:
        return None
    left, top = np.floor(points.min(axis=0)).astype(int) - 1
    right, bottom = np.ceil(points.max(axis=0)).astype(int) + 2
    region = source.crop((left, top, right, bottom))
    if 'A' in region.getbands() and region.getchannel('A').getextrema()[0] != 255:
        return None
    raw = np.asarray(region.convert('RGB'))
    offset = np.float64([[1, 0, -left], [0, 1, -top], [0, 0, 1]])
    return cv.warpPerspective(raw, offset @ matrix, (width, height),
                              flags=cv.WARP_INVERSE_MAP | cv.INTER_LINEAR)


def paper_transition(profile, ppm):
    """First sustained departure from a plain exterior, measured at two contrast levels."""
    outer = profile[:max(3, round(.4 * ppm))]
    distance = np.linalg.norm(profile - np.median(outer, axis=0), axis=1)
    noise = np.percentile(distance[:len(outer)], 90)
    if noise > 7:
        return None
    low = max(10., 4 * noise)
    hold = max(3, round(.3 * ppm))
    # The scanner may add a bright halo immediately before a darker sheet.
    # Measure contrast in the direction of the subsequently sustained paper
    # colour, so that the opposite side of that halo is not the measured edge.
    runs = np.flatnonzero(np.convolve((distance >= low).astype(int), np.ones(hold, int), 'valid') >= hold)
    if not len(runs):
        return None
    start = int(runs[0])
    backing = np.median(outer, axis=0)
    if start + 2*hold > len(profile):
        return None
    direction = np.median(profile[start+hold:start+3*hold], axis=0) - backing
    if not np.isfinite(direction).all() or np.linalg.norm(direction) < low * 1.5:
        return None
    projected = (profile-backing) @ (direction/np.linalg.norm(direction))
    levels = []
    for threshold in (low, low * 1.45):
        solid = (projected >= threshold).astype(np.int32)
        runs = np.flatnonzero(np.convolve(solid, np.ones(hold, np.int32), 'valid') >= hold)
        if not len(runs) or runs[0] <= len(outer):
            return None
        y = int(runs[0])
        levels.append(y - 1 + (threshold-projected[y-1]) / max(.01, projected[y]-projected[y-1]))
    if levels[1] - levels[0] > max(2, ppm * .12):
        return None
    return levels


def read_paper(patch, ppm):
    """Estimate the left/right limits at the join and their uncertainty independently."""
    width = patch.shape[1]
    block = width // 10
    center = width // 2
    points = []
    for i in range(-5, 5):
        x = center + i * block
        profile = np.median(patch[:, x:x+block], axis=1)
        edge = paper_transition(profile, ppm)
        if edge is None:
            return None
        points.append(edge)
    values = np.asarray(points)
    x = (np.arange(10) - 4.5) * block
    jumps, offsets, error = [], [], 0.
    for y in values.T:
        first, last = np.polyfit(x[:5], y[:5], 1), np.polyfit(x[5:], y[5:], 1)
        fit = np.r_[np.polyval(first, x[:5]), np.polyval(last, x[5:])]
        # Non-straight raw profiles, print texture and poorly resolved transitions
        # must not turn a genuine notch into a warning.
        if max(abs(first[0]), abs(last[0])) > .18:
            return None
        error = max(error, float(np.max(abs(y-fit))))
        jumps.append(last[1] - first[1])
        offsets.append((last[1] + first[1]) / 2)
    return float(np.mean(jumps)), max(error, float(np.ptp(jumps))), float(np.mean(offsets))


def observe(source, plane, final_gray, probe, ppm):
    """Align artwork immediately inside the two ledges before measuring the raw exterior."""
    x, depth = probe['x'], probe['depth']
    gray = np.rot90(final_gray, probe['rotate'])
    width = max(4, round(2 * ppm))
    slack = max(3, round(.8 * ppm))
    up = max(8, round(2 * ppm))
    inside = depth + int(abs(probe['jump'])) + max(3, round(1.5 * ppm))
    # A broader footprint helps separate the printed picture from repeated halftone dots.
    texture = 2 * width
    extent = max(16, 2 * round(2.5 * ppm))
    template = gray[inside:inside+extent, max(0, x-texture):x+texture]
    if template.shape != (extent, 2 * texture) or template.std() < 3:
        return None
    left, top = x - texture - slack, depth - up - slack
    translation = np.float64([[1, 0, left], [0, 1, top], [0, 0, 1]])
    patch = source_patch(source, plane @ probe['matrix'] @ translation,
                         2*(texture+slack), inside-top+extent+slack)
    if patch is None:
        return None
    search = cv.cvtColor(patch[inside-top-slack:], cv.COLOR_RGB2GRAY)
    corr = cv.matchTemplate(search, template, cv.TM_CCOEFF_NORMED)
    _, score, _, (dx, dy) = cv.minMaxLoc(corr)
    if score < .55 or min(dx, dy) == 0 or max(dx, dy) == 2*slack:
        return None
    # Repeating halftone dots can give several plausible local alignments. All
    # of them must reach the same conclusion about continuity. A diffuse or
    # unbounded set of matches does not prove a correspondence.
    local_max = cv.dilate(corr, np.ones((5, 5), np.uint8))
    peaks = np.argwhere((corr >= score-.045) & (corr == local_max))
    if len(peaks) > 12 or peaks.min() <= 0 or peaks.max() >= 2*slack:
        return None
    heights = up + int(abs(probe['jump'])) + max(6, round(1.1 * ppm))
    readings = []
    for dy, dx in peaks:
        edge_x = dx + texture - width
        edge = read_paper(patch[dy:dy+heights, edge_x:edge_x+2*width], ppm)
        if edge is None:
            return None
        jump, uncertainty, location = edge
        # A transition deep into printed artwork cannot stand in for the paper edge.
        if not -1.6*ppm < location-up < abs(probe['jump'])+.6*ppm:
            return None
        readings.append(edge)
    jump, uncertainty, location = max(readings, key=lambda e: abs(e[0])+e[1])
    return dict(raw_jump_px=round(jump, 2), uncertainty_px=round(uncertainty, 2),
                raw_edge_offset_px=round(location-up, 2), match=round(score, 3))


def audit_final_png(path, scans, dpi):
    """Read the actual exported PNG. Missing registration or weak paper evidence abstains."""
    with Image.open(path) as output:
        ppm = dpi / 25.4
        if 'A' not in output.getbands() or not .1 < ppm < 160:
            return {'status': 'unmeasured', 'reason': 'no alpha outline or usable resolution'}
        samples = probes(np.asarray(output.getchannel('A')), ppm)
        detector = cv.SIFT_create(nfeatures=4500)
        final_features = features(output, detector)
        final_gray = np.asarray(output.convert('L'))
    observations = [[] for _ in samples]
    for name in dict.fromkeys(scans):
        try:
            with Image.open(name) as source:
                plane = registered_plane(final_features, features(source, detector))
                if plane is None:
                    continue
                for sample, readings in zip(samples, observations):
                    reading = observe(source, plane, final_gray, sample, ppm)
                    if reading is not None:
                        readings.append(dict(scan=Path(name).name, **reading))
        except (OSError, ValueError, cv.error):
            continue
    findings, minor = [], []
    coverage = dict.fromkeys(('top', 'right', 'bottom', 'left'), 0)
    candidates = 0
    for sample, readings in zip(samples, observations):
        if readings:
            coverage[sample['side']] += 1
        jump = sample['jump']
        if not jump:
            continue
        candidates += 1
        if not readings:
            continue
        # Require a resolved *continuous* source boundary across the cut's
        # discontinuity. Conflicting original scans veto a finding.
        if all(abs(r['raw_jump_px']) + r['uncertainty_px'] <= .48 * abs(jump)
               and r['uncertainty_px'] <= max(1., .07 * ppm) for r in readings):
            # Subtract the largest possible source discontinuity before applying
            # the physical review tolerance. Small alpha/raster differences stay
            # visible in diagnostics without reopening an otherwise good cut.
            excess = abs(jump) - max(abs(r['raw_jump_px']) + r['uncertainty_px'] for r in readings)
            bucket = findings if excess >= max(2., .15*ppm) else minor
            bucket.append(dict(side=sample['side'], point_px=sample['point'], cut_jump_px=jump, sources=readings))
    status = 'contradicted' if findings else ('no_step' if candidates == 0 else 'unconfirmed')
    if minor and not findings and len(minor) == candidates:
        status = 'within_tolerance'
    if not any(coverage.values()):
        status = 'unmeasured'
    return dict(status=status, candidate_steps=candidates, source_samples=coverage, findings=findings, minor_steps=minor)


def record_audit(result, audit, keep):
    """Only reopen an automatic decision on measured contradictory evidence."""
    result['maxi_final_edge_audit'] = audit
    if audit['status'] != 'contradicted' or keep:
        return
    for finding in audit['findings']:
        x, y = finding['point_px']
        size = abs(finding['cut_jump_px'])
        result['why'].append(f"the final {finding['side']} edge steps {size:g} px at ({x}, {y}); "
                             "the matched raw paper edge continues across that point")
    if result['verdict'] == 'GOOD':
        result['verdict'] = 'DOUBT'
        if 'keep' not in result['choices']:
            result['choices'].append('keep')
