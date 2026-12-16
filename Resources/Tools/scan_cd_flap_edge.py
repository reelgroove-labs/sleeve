"""Source checks for breaks in a maxi-single paper cut."""
import cv2 as cv
import numpy as np


def edge_profiles(band, columns, half_width, ppm):
    """Measure the radial gradient after averaging away the halftone."""
    gray = cv.cvtColor(band[:, :, :3], cv.COLOR_BGR2GRAY)
    profiles = np.stack([np.median(gray[:, x-half_width:x+half_width+1], axis=1)
                         for x in columns], axis=1).astype(np.float32)
    return np.gradient(cv.GaussianBlur(profiles, (1, 0), sigmaX=max(.8, .045 * ppm)), axis=0)


def source_tracks_step(band, depths, center, jump, flank, ppm):
    """Check the local paper edge on each side of one proposed depth change."""
    columns = np.r_[np.arange(jump-flank, jump-1), np.arange(jump+1, jump+flank)]
    half_width = 1
    if len(columns) < 6 or columns[0] < half_width or columns[-1] >= len(depths)-half_width:
        return False
    start, stop = columns[0]-half_width, columns[-1]+half_width+1
    gradients = edge_profiles(band[:, start:stop], columns-start, half_width, ppm)
    expected = center + depths[columns]
    reach = np.arange(-round(1.0*ppm), -max(2, round(.14*ppm)) + 1)
    radial = np.rint(expected[None, :] + reach[:, None]).astype(int)
    valid = (radial > 0) & (radial < len(band)-1)
    profile = np.where(valid, gradients[radial.clip(0, len(band)-1), np.arange(len(columns))], 0)
    peaks = abs(profile).argmax(axis=0)
    positions = radial[peaks, np.arange(len(columns))]
    strength = profile[peaks, np.arange(len(columns))]
    before, after = columns < jump, columns > jump
    first, last = (np.median(positions[group]) for group in (before, after))
    a, b = (np.median(strength[group]) for group in (before, after))
    measured = last-first
    requested = depths[jump]-depths[jump-1]
    tolerance = max(1.05, .06*ppm)
    return (min(abs(a), abs(b)) >= .65 and np.sign(a) == np.sign(b)
            and max(abs(a), abs(b)) <= 2.2 * min(abs(a), abs(b))
            and np.sign(measured) == np.sign(requested)
            and abs(measured-requested) <= max(tolerance, .20 * abs(requested))
            and all(np.mean(abs(positions[group]-level) <= tolerance) >= .7
                    for group, level in ((before, first), (after, last))))


def restore_paper_bites(missing, source, bounds, ppm, *, uncertain=None):
    """Restore a bounded missing strip only if the scanned paper continues through it."""
    left, top, right, bottom = bounds
    margin = round(1.45 * ppm)
    inner = round(2.45 * ppm)
    if (ppm < 8 or missing.shape != (bottom-top, right-left)
            or min(left, top, source.shape[1]-right, source.shape[0]-bottom) < margin
            or min(bottom-top, right-left) <= inner):
        return missing
    strips = (
        source[top-margin:top+inner, left:right],
        source[top:bottom, right-inner:right+margin][:, ::-1].transpose(1, 0, 2),
        source[bottom-inner:bottom+margin, left:right][::-1, ::-1],
        source[top:bottom, left-margin:left+inner][::-1].transpose(1, 0, 2),
    )
    corrected = missing.copy()
    shoulder = max(4, round(.40 * ppm))
    minimum = max(5, round(.38 * ppm))
    for side, strip in enumerate(strips):
        turned = np.rot90(corrected, side)
        depths = (~turned).argmax(axis=0)
        jumps = np.flatnonzero(abs(np.diff(depths)) >= minimum) + 1
        for start, stop in zip(jumps, jumps[1:]):
            if (start < shoulder or stop + shoulder >= len(depths)
                    or not 2 <= stop-start <= round(.70 * ppm)
                    or depths[start] <= depths[start-1] or depths[stop-1] <= depths[stop]):
                continue
            before, after = depths[start-shoulder:start], depths[stop:stop+shoulder]
            level = int(round(np.median(np.r_[before, after])))
            if level > .17 * ppm or np.max(abs(np.r_[before, after]-level)) > 1:
                continue
            bite = depths[start:stop]
            if bite.max() > 2.3 * ppm or bite.min() < level + minimum:
                continue
            reach = min(shoulder, stop-start)
            tracks = [source_tracks_step(strip, depths, margin, jump, reach, ppm)
                      for jump in (start, stop)] if reach >= 4 else []
            if tracks and all(tracks):
                continue
            columns = np.r_[start-shoulder+2, start-3, np.arange(start, stop),
                            stop+2, stop+shoulder-3]
            gradient = edge_profiles(strip[:, start-shoulder:stop+shoulder],
                                     columns-(start-shoulder), 1, ppm)
            # Locate the outer step on both sides and inside the bite. A
            # white-on-white patch or a real nick with a broken outer edge
            # cannot supply that same strong transition across all samples.
            lower = margin-round(1.18 * ppm)
            upper = margin-max(2, round(.16 * ppm))
            search = gradient[lower:upper]
            rows = np.argmax(abs(search), axis=0)
            peaks = search[rows, np.arange(len(rows))]
            if (any(tracks) or np.min(abs(peaks)) < 5 or not np.all(np.sign(peaks) == np.sign(peaks[0]))
                    or np.ptp(rows) > max(2, .10 * ppm)):
                if uncertain is not None:
                    uncertain.append((side, int(start)))
                continue
            for col in range(start, stop):
                turned[level:depths[col], col] = False
    return corrected


def continuous_paper_edge(band, depths, center, start, stop, first, last, proposed, ppm, *, same_polarity=False):
    """Look for the same exterior transition on both sides and through the join."""
    half = max(2, round(.15 * ppm))
    flank_columns = np.unique(np.rint(np.linspace(start + half, stop - half, 17)).astype(int))
    if len(flank_columns) < 12:
        return False
    reach = max(3, round(.14 * ppm))
    middle = np.arange(first-reach, last+reach+1)
    columns = np.union1d(flank_columns, middle)
    interior = np.isin(columns, middle)
    spread = edge_profiles(band[:, start:stop+1], columns-start, half, ppm)
    spread[:, interior] = edge_profiles(band[:, start:stop+1], columns[interior]-start, 1, ppm)
    gradient = abs(spread)
    radius = max(1, round(.080 * ppm))
    peaks = (gradient >= .40) & (gradient == cv.dilate(
        gradient, np.ones((2*radius+1, 1), np.uint8)))
    lo = max(radius, int(center + depths[columns].min() - .98 * ppm))
    hi = min(len(band)-radius, int(center + depths[columns].max() - .26 * ppm))
    if hi <= lo:
        return False
    markers = (peaks & (spread > 0), peaks & (spread < 0)) if same_polarity else (peaks,)
    kernel = np.ones((2*radius+1, 1), np.uint8)
    nearby = [cv.dilate(marker.astype(np.uint8), kernel) for marker in markers]
    # Finding a near-horizontal marker on the light and dark print at the
    # same depth is stronger evidence than the largest gradient in either.
    x = columns - (start+stop)/2
    proposed_rows = center + proposed[columns-start]
    for slope in np.linspace(-.055, .055, 13):
        projected = (np.arange(lo, hi)[:, None] + np.rint(slope*x)).astype(int)
        if projected.min() < 0 or projected.max() >= len(band):
            continue
        clearance = proposed_rows - projected
        inside_paper = ((clearance >= .18*ppm) & (clearance <= 1.05*ppm)).all(axis=1)
        for near in nearby:
            supported = near[projected, np.arange(len(columns))].astype(bool)
            outer = supported[:, np.isin(columns, flank_columns)]
            thirds = np.array_split(outer, 3, axis=1)
            if np.any(np.logical_and.reduce([section.mean(axis=1) >= .64 for section in thirds])
                      & (outer.mean(axis=1) >= .76)
                      & (supported[:, interior].mean(axis=1) >= .74) & inside_paper):
                return True
    return False


def join_confirmed_flap_steps(depth, band, ppm, *, center=None, uncertain=None):
    """Remove detector discontinuities on a source-confirmed continuous flap."""
    middle = round(ppm) if center is None else center
    flank = max(6, round(.48*ppm))
    distance = round(1.7 * ppm)
    minimum = max(2, round(.074*ppm))
    maximum = max(minimum, round(.27*ppm))
    change = np.diff(depth)
    sites = np.flatnonzero((abs(change) >= minimum) & (abs(change) <= maximum)) + 1
    clusters = np.split(sites, np.flatnonzero(np.diff(sites) > round(1.05*ppm))+1)
    result = depth.astype(float)
    changed = False
    for cluster in clusters:
        if not len(cluster):
            continue
        first, last = cluster[0], cluster[-1]
        if last-first > 1.65*ppm or not distance <= first <= last < len(depth)-distance:
            continue
        left, right = depth[first-flank:first], depth[last:last+flank]
        if (min(left.min(), right.min()) < .50*ppm
                or max(np.ptp(left), np.ptp(right)) > 1.1):
            continue
        start, stop = first-distance, last+distance
        intervals = np.diff(np.r_[first-flank, cluster, last+flank])
        tracks = [source_tracks_step(band, depth, middle, jump, min(before, after, flank), ppm)
                  for jump, before, after in zip(cluster, intervals, intervals[1:])]
        if all(tracks):
            continue
        # Keep the existing shoulder margins. Before using the joining
        # line, verify its clearance against the measured source, including
        # at the deepest point of the suspected defect.
        a, b = depth[start], depth[stop]
        t = np.linspace(0, 1, stop-start+1)
        proposed = a + (b-a)*t*t*(3-2*t)
        if (any(tracks) or abs(a - np.median(left)) > 1.1 or abs(b - np.median(right)) > 1.1
                or not continuous_paper_edge(band, depth, middle, start, stop, first, last, proposed, ppm)):
            if uncertain is not None:
                uncertain.append(int(first))
            continue
        result[start:stop+1] = proposed
        changed = True
    return result if changed else depth


def source_has_pixel_step(band, depth, center, site, ppm):
    """Veto interpolation when neighbouring source profiles locate two distinct levels."""
    shoulder = max(6, round(.34*ppm))
    start, stop = site-shoulder, site+shoulder+1
    columns = np.r_[np.arange(start, site-1), np.arange(site+2, stop)]
    gradient = edge_profiles(band[:, start-1:stop+1], columns-start+1, 1, ppm)
    left, right = depth[site-1], depth[site]
    low = max(1, int(np.ceil(center + min(left, right) - 1.05 * ppm)))
    high = min(len(band)-1, int(np.floor(center + max(left, right) - .18 * ppm)) + 1)
    if high <= low:
        return False
    for polarity in (-1, 1):
        levels = []
        for flank in (columns < site, columns > site):
            profiles = polarity * gradient[:, flank]
            median = np.median(profiles, axis=1)
            center_values = median[low:high]
            maxima = (center_values >= .4) & (center_values >= median[low-1:high-1])
            maxima &= center_values >= median[low+1:high+1]
            reliable_levels = []
            for row in np.flatnonzero(maxima) + low:
                before, peak, after = profiles[row-1:row+2]
                curvature = 2*peak-before-after
                reliable = (peak >= .4) & (curvature > 0) & (abs(after-before) <= curvature)
                if reliable.mean() < .80:
                    continue
                offsets = .5 * (after[reliable]-before[reliable])/curvature[reliable]
                offset = np.median(offsets)
                if np.mean(abs(offsets-offset) <= .28) >= .80:
                    reliable_levels.append((row+offset, median[row]))
            levels.append(reliable_levels)
        if any(abs(last-first-(right-left)) <= .28 and max(a, b) <= 2.2 * min(a, b)
               for first, a in levels[0] for last, b in levels[1]):
            return True
    return False


def retain_fractional_flap_edge(depth, band, ppm):
    """Carry a continuous, source-confirmed edge between adjacent pixel levels."""
    delta = np.diff(depth)
    sites = np.flatnonzero((abs(delta) >= .88) & (abs(delta) <= 1.01)) + 1
    radius = max(12, round(ppm))
    refined = depth.astype(float)
    for site in sites:
        start, stop = site-radius, site+radius-1
        if start < 1 or stop >= len(depth)-1:
            continue
        left, right = depth[start:site], depth[site:stop+1]
        if min(left.min(), right.min()) < .50*ppm or max(np.ptp(left), np.ptp(right)) > .10:
            continue
        center = round(ppm)
        if source_has_pixel_step(band, depth, center, site, ppm):
            continue
        t = np.linspace(0, 1, stop-start+1)
        line = left[0] + (right[-1]-left[0])*t*t*(3-2*t)
        if continuous_paper_edge(band, depth, center, start, stop, site, site, line, ppm,
                                 same_polarity=True):
            refined[start:stop+1] = line
    return refined


def remove_confirmed_pixel_shelves(depth, band, ppm):
    """Keep the original levels unless the scan disproves a paired one-pixel step."""
    changes = np.diff(depth)
    sites = np.flatnonzero((abs(changes) >= .88) & (abs(changes) <= 1.01)) + 1
    result = depth.copy()
    flank = max(8, round(.58 * ppm))
    center = round(ppm)
    for first, last in zip(sites, sites[1:]):
        if not .40 * ppm <= last-first <= 1.25 * ppm:
            continue
        left, right = first-flank, last+flank
        if left < 3 or right+3 >= len(depth):
            continue
        spans = (depth[left:first], depth[first:last], depth[last:right+1])
        level = depth[left]
        if abs(depth[right]-level) > .10 or min(s.min() for s in spans) < .50 * ppm:
            continue
        if max(np.ptp(s) for s in spans) > .10 or any(
                source_has_pixel_step(band, depth, center, site, ppm) for site in (first, last)):
            continue
        line = np.linspace(level, depth[right], right-left+1)
        if continuous_paper_edge(band, depth, center, left, right, first, last, line, ppm,
                                 same_polarity=True):
            result[first:last] = level
    return result


def fractional_notch_matte(missing, source, bounds, ppm):
    """Keep fractional coverage on a locally confirmed side of a maxi cut."""
    from scan_maxi_final import read_paper

    left, top, right, bottom = bounds
    before, after = round(ppm), round(4*ppm)
    if missing.shape != (bottom-top, right-left) or min(missing.shape) <= after:
        return None
    height, width = source.shape[:2]
    border = (
        source[top-before:top+after, left:right] if top >= before else None,
        source[top:bottom, right-after:right+before] if right+before <= width else None,
        source[bottom-after:bottom+before, left:right][::-1, ::-1] if bottom+before <= height else None,
        source[top:bottom, left-before:left+after][::-1] if left >= before else None,
    )
    matte = None
    for side, strip in enumerate(border):
        if strip is None:
            continue
        if side == 1:
            strip = strip.transpose(1, 0, 2)[::-1]
        elif side == 3:
            strip = strip.transpose(1, 0, 2)
        if strip.dtype == np.uint16:
            strip = cv.convertScaleAbs(strip, alpha=1/257)
        edge = np.rot90(missing, side)
        depth = (~edge).argmax(axis=0)
        revised = retain_fractional_flap_edge(depth, strip, ppm)
        movements = np.flatnonzero(abs(np.diff(depth)) == 1) + 1
        sites = movements[revised[movements] != depth[movements]]
        if not len(sites):
            continue
        radius = max(12, round(ppm))
        window = round(2 * ppm)
        for site in sites:
            origin = before+min(depth[site-1], depth[site])-window
            if site < window or site+window >= len(depth) or origin < 0:
                continue
            patch = strip[origin:origin+round(3.1*ppm), site-window:site+window]
            evidence = read_paper(patch, ppm)
            if evidence is None or abs(evidence[0])+evidence[1] > .52:
                continue
            if matte is None:
                matte = np.uint8(~missing) * 255
            out = np.rot90(matte, side)
            for col in range(site-radius, site+radius):
                row = int(revised[col])
                if row < out.shape[0] and out[row, col] == (0 if row < depth[col] else 255):
                    out[row, col] = round(255 * (1 - (revised[col] - row)))
    return matte
