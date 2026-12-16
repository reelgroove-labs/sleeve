"""Snijd vierkante kartonnen cd-hoesjes uit scans, met behoud van scanoriëntatie."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np

from hoesje_uitsnijden import detect_outline, inset_edges, scan_dpi, trim_scan_fringe


def square_corners(outline):
    hull = cv.convexHull(outline.astype(np.float32))
    length = cv.arcLength(hull, True)
    for fraction in (.008, .015, .024):
        polygon = cv.approxPolyDP(hull, fraction*length, True).reshape(-1, 2)
        if len(polygon) == 4:
            break
    if len(polygon) != 4 or cv.contourArea(outline.astype(np.float32))/cv.contourArea(polygon) < .95:
        raise ValueError("Geen vier betrouwbare buitenhoeken gevonden")
    anchor = np.argmin(polygon.sum(axis=1))
    corners = np.roll(polygon, -anchor, axis=0)
    if corners[1, 0] < corners[-1, 0]:
        corners = corners[[0, 3, 2, 1]]
    sides = np.linalg.norm(np.roll(corners, -1, axis=0)-corners, axis=1)
    if min(sides)/max(sides) < .85:
        raise ValueError("De gevonden contour is onvoldoende vierkant")
    return corners


def trim_card_stock(image, dpi):
    """Remove a narrow exposed light paper core along a straight cut edge."""
    maximum = np.iinfo(image.dtype).max
    gray = cv.cvtColor(image, cv.COLOR_BGRA2GRAY).astype(np.float32)*(255/maximum)
    depth = max(6, round(.58*dpi/25.4))
    block = max(24, round(2*dpi/25.4))

    def measure(edge):
        positions = range(0, edge.shape[1]-block+1, block//2)
        candidates = []
        for x in positions:
            profile = np.median(edge[:2*depth,x:x+block], axis=1)
            smooth = cv.GaussianBlur(profile[:,None], (1,5), .8).ravel()
            inner = np.median(smooth[depth:2*depth])
            peak = int(np.argmax(smooth[:max(3, depth//2)]))
            contrast = smooth[peak]-inner
            fall = smooth[peak:-1]-smooth[peak+1:]
            crossing = np.flatnonzero(smooth[peak:depth] <= inner+max(5, .15*contrast))
            if contrast < 17 or len(crossing) == 0 or np.max(fall[:depth-peak]) < 3.2:
                candidates.append(0)
                continue
            end = int(peak+crossing[0])
            if end < 3 or end > depth or smooth[0] < inner+4:
                candidates.append(0)
                continue
            candidates.append(end)
        reliable = []
        for index in range(len(candidates)-3):
            run = candidates[index:index+4]
            if min(run) > 0 and max(run)-min(run) <= max(2, round(depth*.30)):
                reliable.extend(run)
        # A core line tracks a sizeable part of the cut. Ignore short runs
        # that could come from a light shape in the printed artwork.
        if len(reliable)//4 < max(4, round(.14*len(candidates))):
            return 0
        return min(depth, round(np.quantile(reliable,.9))+1)

    top = measure(gray)
    right = measure(gray.T[::-1])
    bottom = measure(gray[::-1])
    left = measure(gray.T)
    h, w = image.shape[:2]
    return image[top:h-bottom,left:w-right], (top,right,bottom,left)


def protect_print(image, dpi):
    """Recognize sustained dark print that already reaches the cut edge."""
    maximum = np.iinfo(image.dtype).max
    gray = cv.cvtColor(image, cv.COLOR_BGRA2GRAY).astype(np.float32)*(255/maximum)
    unit = max(3, round(.5*dpi/25.4))
    block = max(24, round(2*dpi/25.4))

    def ink_reaches_edge(edge):
        count = edge.shape[1]//block
        if not count or edge.shape[0] < 5*unit:
            return False
        tiles = edge[:5*unit, :count*block].reshape(5*unit, count, block)
        rows = np.median(tiles, axis=2)
        outer = np.median(rows[:max(2,unit//2)], axis=0)
        inner = np.median(rows[unit:2*unit], axis=0)
        deep = np.median(rows[3*unit:5*unit], axis=0)
        continuous = ((outer < 110) & (inner < 115) & (deep < 140)
                      & (np.abs(outer-inner) < 30))
        return float(continuous.mean()) >= .20

    return tuple(ink_reaches_edge(edge) for edge in (gray,gray.T[::-1],gray[::-1],gray.T))


def fit_card_edge(band, ppm):
    """Distinguish a continuous cast shadow from the face of the card."""
    from jewelcase_uitsnijden import fit_edge

    line, samples = fit_edge(band, ppm)
    half_block = max(2, round(1.3 * ppm))
    before = max(2, round(.35 * ppm))
    after = max(before + 4, round(1.65 * ppm))
    recovery = []
    for x, y in samples:
        column, edge = round(x), round(y)
        if edge < before or edge + after >= len(band):
            continue
        band_slice = band[edge-before:edge+after+1, column-half_block:column+half_block]
        profile = np.median(band_slice, axis=(1, 2)).astype(np.float32)
        profile = cv.GaussianBlur(profile[:, None], (1, 5), .85).ravel()
        peak = int(np.argmax(np.gradient(profile)[before+2:])) + before + 2
        floor = profile[before:peak].min()
        if (profile[:max(2, before//2)].mean() - floor >= 22
                and np.median(profile[peak:]) - floor >= 38
                and np.gradient(profile)[peak] >= 5):
            recovery.append((x, y + peak - before))

    minimum = max(8, .75 * len(samples))
    if len(recovery) < minimum:
        return line, samples
    points = np.asarray(recovery)
    offsets = points[:, 1] - np.polyval(line, points[:, 0])
    keep = np.abs(offsets - np.median(offsets)) <= .22 * ppm
    points = points[keep]
    if len(points) < minimum or np.ptp(points[:, 0]) < .55 * band.shape[1]:
        return line, samples
    return np.polyfit(points[:, 0], points[:, 1], 1), points


def glass_card_corners(scan, ppm):
    """Seed native edge measurements from a square card found on the glass."""
    from scan_cd import card_box_on_glass

    scale = min(1., 5.4/ppm)
    preview = cv.resize(scan, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
    if preview.dtype == np.uint16:
        preview = cv.convertScaleAbs(preview, alpha=255/65535)
    measured = card_box_on_glass(preview, scale*ppm)
    if measured is None:
        raise ValueError('Geen kaart op het scannerglas gevonden')
    long, short, (left, top, right, bottom), _, angle = measured
    if not (121 <= short <= long <= 134 and abs(angle) < 8):
        raise ValueError('Het gemeten formaat op het glas is geen kartonnen hoesje')
    cosine, sine = np.abs((np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))))
    width, height = np.linalg.solve([[cosine, sine], [sine, cosine]], [right-left, bottom-top])
    center = ((left+right)/2, (top+bottom)/2)
    offsets = np.float32([[-width, -height], [width, -height], [width, height], [-width, height]])/2
    inverse = cv.getRotationMatrix2D(center, -angle, 1.)
    return cv.transform((offsets+np.float32(center))[None], inverse)[0]/scale


def textured_shadow_boundary(band, ppm):
    """Find where smooth scanner shadow gives way to printed card texture."""
    gray = cv.cvtColor(band, cv.COLOR_BGR2GRAY).astype(np.float32)
    tone = cv.GaussianBlur(gray, (0, 0), .9)
    texture = np.abs(np.diff(gray, n=2, axis=1))
    block = max(6, round(4*ppm))
    guard = round(7*ppm)
    step = max(1, round(.18*ppm))
    reach = round(.85*ppm)
    starts = list(range(guard, gray.shape[1]-guard-block, block))
    rows = range(reach+max(3, step), len(gray)-3*step)
    samples = []
    for x in starts:
        value = np.median(tone[:, x:x+block], axis=1)
        roughness = np.median(texture[:, x:x+block-2], axis=1)
        guesses = []
        for y in rows:
            outer = np.median(roughness[y-2*step:y])
            inner = np.median(roughness[y+step:y+3*step])
            if inner < 2.8 or outer > 1.8 or inner < 2*outer+1:
                continue
            shadow = np.median(value[y-2*step:y])
            outside = np.median(value[max(0, y-reach-3*step):y-reach])
            if outside-shadow >= 23:
                guesses.append((inner-outer, y))
        if guesses:
            samples.append((x+block/2, max(guesses)[1]))
    if len(samples) < max(8, .53*len(starts)):
        return None
    points = np.asarray(samples)
    x, y = points.T
    i,j = np.triu_indices(len(x),1)
    far = x[j]-x[i] >= .30*gray.shape[1]
    fits = []
    for i,j in zip(i[far], j[far]):
        slope = (y[j]-y[i])/(x[j]-x[i])
        if abs(slope) > .025:
            continue
        offsets = y-slope*x
        keep = abs(offsets-offsets[i]) <= .20*ppm
        fits.append((keep.sum(), keep))
    if not fits:
        return None
    count, keep = max(fits,key=lambda entry: entry[0])
    if count < .53*len(starts) or np.ptp(x[keep]) < .64*gray.shape[1]:
        return None
    return np.polyfit(x[keep], y[keep], 1), points[keep]


def has_broad_card_shadow(crop, ppm):
    """Keep the original outline crop unless it contains measurable scanner shadow."""
    length = round(4.5*ppm)
    for side in range(4):
        band = np.rot90(crop, side)[:length]
        if band.dtype == np.uint16:
            band = cv.convertScaleAbs(band, alpha=255/65535)
        edge = textured_shadow_boundary(band, ppm)
        if edge is not None and np.polyval(edge[0], band.shape[1]/2) >= .9*ppm:
            return True
    return False


def contains_coloured_print(band, outer, inner, ppm):
    """Check that the proposed shadow removal does not cross coloured ink."""
    guard = max(1, round(.08*ppm))
    width = max(1, round(4*ppm))
    x = np.arange(band.shape[1])
    y = np.arange(band.shape[0])[:, None]
    between = (y > np.polyval(outer, x)+guard) & (y < np.polyval(inner, x)-guard)
    chroma = np.ptp(band, axis=2)
    if band.dtype == np.uint16:
        chroma = chroma.astype(np.float32) * (255/65535)
    ink = np.count_nonzero(between & (chroma >= 32), axis=0) >= max(2, round(.13*ppm))
    return np.any(np.convolve(ink, np.ones(width), 'valid') >= .75*width)


def pale_card_shadow(band, ppm, outer):
    """Measure a diffuse shadow that darkens from bare glass and lightens on pale card."""
    gray = cv.cvtColor(band, cv.COLOR_BGR2GRAY).astype(np.float32)
    width = band.shape[1]
    block = max(8, round(3 * ppm))
    step = max(2, round(.18 * ppm))
    stations = np.arange(2*block, width-2*block, block)
    points = []
    for x in stations:
        tile = gray[:, x-block//2:x+block//2]
        profile = np.median(tile, axis=1)
        roughness = np.median(abs(np.diff(tile, n=2, axis=1)), axis=1)
        start = round(np.polyval(outer, x))
        lo = start + round(.45 * ppm)
        hi = min(len(profile)-round(ppm), start+round(2.1*ppm))
        if start < step or lo >= hi:
            continue
        trough = lo + int(np.argmin(profile[lo:hi+1]))
        fall = profile[start-step:trough+1]
        face = np.median(profile[trough+round(.54*ppm):trough+round(.96*ppm)])
        if (len(fall) >= .6*ppm and np.median(fall[:step])-profile[trough] >= 29
                and np.mean(np.diff(fall) <= 1.5) >= .85
                and np.quantile(roughness[start:trough], .85) <= 1.7
                and face >= 172 and face-profile[trough] >= 35):
            points.append((x, trough))
    if len(points) < max(6, .65*len(stations)):
        return None
    points = np.asarray(points)
    x, y = points.T
    line = np.polyfit(x, y, 1)
    keep = abs(y-np.polyval(line, x)) <= .20*ppm
    if keep.sum() < .65*len(stations) or np.ptp(x[keep]) < .65*width:
        return None
    line = np.polyfit(x[keep], y[keep], 1)
    if abs(line[0]) > .035 or contains_coloured_print(band, outer, line, ppm):
        return None
    return line, points[keep]


def protect_card_lettering(band, ppm, regular, surface, margin):
    """Keep a repeated row of printed characters clear of the final inset."""
    gray = cv.cvtColor(band, cv.COLOR_BGR2GRAY)
    smooth = cv.GaussianBlur(gray, (0, 0), max(.65, .05*ppm))
    diameter = 2*max(2, round(.26*ppm))+1
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (diameter, diameter))
    ink = cv.morphologyEx(smooth, cv.MORPH_BLACKHAT, kernel) > 30
    _, _, stats, _ = cv.connectedComponentsWithStats(ink.astype(np.uint8))
    x, y, width, height, area = stats[1:].T
    center = x + width/2
    distance = y - np.polyval(surface[0], center)
    inset = margin * ppm
    cut = np.polyval(regular, center) + inset
    crossed = ((width >= .16*ppm) & (width <= 1.9*ppm) & (height >= .3*ppm)
               & (height <= 1.6*ppm) & (area >= .035*ppm**2)
               & (x > ppm) & (x+width < band.shape[1]-ppm)
               & (distance >= -1) & (y+2 < cut) & (y+height > cut+2))
    if crossed.sum() < 10:
        return None
    row = crossed & (abs(distance-np.median(distance[crossed])) < .4*ppm)
    if row.sum() < 10 or np.ptp(center[row]) < .4*band.shape[1]:
        return None
    # paper_geometry subsequently applies the common inset. Reduce it on
    # this side up to the measured surface, leaving a gap before the ink.
    available = max(0., distance[row].min()-max(2, .12*ppm))
    return surface[0] + (0., min(0., available-inset)), surface[1]


def fit_glass_card_edge(band, ppm, *, margin=.5, lettering_sides=None):
    from scan_cd_sheet import quiet_paper_edge

    if lettering_sides is not None:
        lettering_sides.append(False)
    shadow = textured_shadow_boundary(band, ppm)
    try:
        regular = fit_card_edge(band, ppm)
    except ValueError:
        try:
            regular = quiet_paper_edge(band, ppm)
        except ValueError:
            if shadow is None:
                raise
            return shadow
        if shadow is None:
            pale = pale_card_shadow(band, ppm, regular[0])
            return pale if pale is not None else regular
    if shadow is None:
        return regular
    separation = np.polyval(shadow[0]-regular[0], band.shape[1]/2)
    if separation < -.28*ppm:
        lettering = protect_card_lettering(band, ppm, regular[0], shadow, margin)
        if lettering is not None:
            if lettering_sides is not None:
                lettering_sides[-1] = True
            return lettering
    if separation > .18*ppm and not contains_coloured_print(band, regular[0], shadow[0], ppm):
        return shadow
    return regular


def terminal_ink_extent(tile, cut, ppm, limit):
    """Measure a letter crossing the end of a confirmed line and its adjoining letters."""
    gray = cv.cvtColor(tile, cv.COLOR_BGR2GRAY)
    if gray.dtype == np.uint16:
        gray = cv.convertScaleAbs(gray, alpha=255/65535)
    gray = cv.GaussianBlur(gray, (0, 0), max(.6, .04*ppm))
    # A vertical closing isolates letter strokes from a parallel, uninterrupted
    # paper edge. The canonical tile runs outward across that edge from left to right.
    kernel = np.ones((max(5, 2*round(.73*ppm)+1), 1), np.uint8)
    ink = cv.morphologyEx(gray, cv.MORPH_BLACKHAT, kernel) > 25
    _, _, stats, _ = cv.connectedComponentsWithStats(ink.astype(np.uint8))
    x, y, w, h, area = stats[1:].T
    # The tile starts half a millimetre outside the recovered line.
    good = ((y >= .60*ppm) & (y+h <= 2.45*ppm) & (h >= .4*ppm) & (h <= 1.65*ppm)
            & (w >= .08*ppm) & (w <= 1.65*ppm) & (area >= .035*ppm**2))
    crosses = good & (x <= cut-.12*ppm) & (x+w >= cut+.12*ppm) & (x+w <= cut+limit)
    if not np.any(crosses):
        return 0
    right = (x+w)[crosses].max()
    level = np.median((y+h/2)[crosses])
    following = good & (x >= right-1) & (x <= right+.32*ppm) & (abs(y+h/2-level) <= .34*ppm)
    if np.any(following):
        right = max(right, (x+w)[following].max())
    return min(limit, max(0, int(right)-cut+1))


def include_lettering_ends(scan, matrix, size, lettering_sides, ppm, margin):
    """Check both ends of a restored credit line against the original pixels."""
    width, height = size
    corners = np.float32([[0, 0], [width-1, 0], [width-1, height-1], [0, height-1]])
    inverse = np.linalg.inv(matrix)
    extra = [0, 0, 0, 0]
    cut = round(2*ppm)
    limit = round(min(.85, margin+.22)*ppm)
    for side in np.flatnonzero(lettering_sides):
        start, end = corners[side], corners[(side+1) % 4]
        along = (end-start)/np.linalg.norm(end-start)
        inside = np.array([-along[1], along[0]])
        for corner, outward, neighbor in ((start, -along, (side-1) % 4), (end, along, (side+1) % 4)):
            origin = corner - cut*outward - round(.5*ppm)*inside
            local = np.eye(3)
            local[:2] = np.column_stack((outward, inside, origin))
            tile = cv.warpPerspective(scan, inverse @ local, (cut+limit+round(.6*ppm), round(3.2*ppm)),
                                      flags=cv.WARP_INVERSE_MAP | cv.INTER_CUBIC)
            extra[neighbor] = max(extra[neighbor], terminal_ink_extent(tile, cut, ppm, limit))
    top, right, bottom, left = extra
    matrix = np.float64([[1, 0, left], [0, 1, top], [0, 0, 1]]) @ matrix
    return matrix, (width+left+right, height+top+bottom), extra


def edge_shadow_inset(edge, ppm):
    """Measure a sustained shadow in a grayscale band, with the edge first."""
    depth = max(10, round(1.1 * ppm))
    block = max(16, round(3 * ppm))
    measurements = []
    for x in range(block, edge.shape[1] - 2*block, block):
        profile = np.median(edge[:depth, x:x+block], axis=1)
        plateau = np.median(profile[round(.65*depth):round(.96*depth)])
        monotone = np.mean(np.diff(profile[:max(4, round(.5*depth))]) >= -2) > .70
        if plateau >= 115 and plateau - profile[0] >= 45 and monotone:
            clean = np.flatnonzero(profile >= plateau-15)
            if len(clean):
                measurements.append(int(clean[0]))
    if len(measurements) < max(8, round(.22 * edge.shape[1] / block)):
        return 0
    low, high = np.percentile(measurements, (10, 90))
    inset = round(float(np.quantile(measurements, .80)))
    return inset if high-low <= .25*ppm and 0 < inset <= .60*ppm else 0


def residual_shadow_inset(image, dpi):
    """Measure a narrow, sustained shadow on each side inside the card crop."""
    tone = cv.cvtColor(image, cv.COLOR_BGR2GRAY).astype(np.float32)
    tone *= 255 / np.iinfo(image.dtype).max
    return tuple(edge_shadow_inset(np.rot90(tone, side), dpi / 25.4) for side in range(4))


def scanner_shadow_beyond_cut(scan, matrix, size, edge, ppm):
    """Verify a dark strip against the bare glass beyond the proposed cut."""
    square = np.float32([[0, 0], [size-1, 0], [size-1, size-1], [0, size-1]])
    start, end = square[edge], square[(edge+1) % 4]
    along = (end-start)/(size-1)
    outward = np.array([along[1], -along[0]])
    local = np.eye(3)
    local[:2] = np.column_stack((along, outward, start))
    strip = cv.warpPerspective(scan, np.linalg.inv(matrix) @ local, (size, round(2*ppm)+1),
                               flags=cv.WARP_INVERSE_MAP | cv.INTER_LINEAR)
    gray = cv.cvtColor(strip, cv.COLOR_BGR2GRAY).astype(np.float32) * (255/np.iinfo(scan.dtype).max)
    block = max(8, round(3*ppm))
    samples = []
    for x in range(block, size-2*block, block):
        profile = np.median(gray[:, x:x+block], axis=1)
        dark = np.median(profile[:max(1, round(.25*ppm))])
        midway = profile[round(.65*ppm)]
        glass = profile[round(1.5*ppm):]
        # A sustained gradient to quiet glass distinguishes a cast shadow
        # from a black printed border ending abruptly at the paper edge.
        samples.append(midway-dark >= 25 and np.median(glass)-midway >= 20
                       and np.ptp(glass) < 14 and np.median(glass) > 160)
    return len(samples) >= 8 and np.mean(samples) >= .65


def crop_card(scan, dpi, margin, *, notes=None):
    """Measure the paper at full resolution and apply the inset once."""
    from jewelcase_uitsnijden import paper_geometry

    kept_lettering = [False]*4
    ends = [0]*4
    try:
        matrix, (width, height), _ = paper_geometry(scan, dpi, margin, edge_fit=fit_card_edge)
        if min(width, height) / max(width, height) < .95:
            raise ValueError("De gemeten papierranden vormen geen vierkant hoesje")
    except ValueError:
        ppm = dpi/25.4
        try:
            original = crop_card_from_outline(scan, dpi, margin)
        except ValueError:
            original = None
        if original is not None and not has_broad_card_shadow(original[0], ppm):
            return original
        try:
            coarse = glass_card_corners(scan, ppm)
            lettering_sides = []

            def measure_side(band, scale):
                return fit_glass_card_edge(band, scale, margin=margin, lettering_sides=lettering_sides)

            matrix, size, _ = paper_geometry(scan, dpi, margin, edge_fit=measure_side, coarse=coarse)
            if any(lettering_sides):
                matrix, size, ends = include_lettering_ends(scan, matrix, size, lettering_sides, ppm, margin)
                kept_lettering = [row or extra > 0 for row, extra in zip(lettering_sides, ends)]
            width, height = size
            if min(width, height) / max(width, height) < .95 or not all(121 <= side/ppm <= 132 for side in (width, height)):
                raise ValueError("De gemeten papierranden vormen geen vierkant hoesje")
            rectangle = np.float32([[[0, 0], [width-1, 0], [width-1, height-1], [0, height-1]]])
            corners = cv.perspectiveTransform(rectangle, np.linalg.inv(matrix))[0]
            if np.any(corners < 2) or np.any(corners >= np.array(scan.shape[1::-1])-2):
                raise ValueError("Het gemeten hoesje loopt buiten de scan")
        except ValueError:
            if original is None:
                raise
            return original

    side = min(width, height)
    # Equalize the axes in the warp without cutting an additional strip.
    square_scale = np.diag(((side - 1) / (width - 1), (side - 1) / (height - 1), 1.))
    matrix = square_scale @ matrix
    cut = cv.warpPerspective(scan, matrix, (side, side), flags=cv.INTER_CUBIC)
    shadow = residual_shadow_inset(cut, dpi) if margin else (0, 0, 0, 0)
    if notes is not None:
        for edge, (terminal, inset) in enumerate(zip(ends, shadow)):
            if terminal and inset and scanner_shadow_beyond_cut(scan, matrix, side, edge, dpi/25.4):
                name = ('top', 'right', 'bottom', 'left')[edge]
                notes.append(f'the scanner shadow meets the end of a printed line at the {name} edge '
                             'in scan orientation; the cut preserves the last letters')
    top, right, bottom, left = (0 if keep else amount for keep, amount in zip(kept_lettering, shadow))
    if any((top, right, bottom, left)):
        end = side - 1
        tight = np.float32([[left, top], [end-right, top],
                            [end-right, end-bottom], [left, end-bottom]])
        square = np.float32([[0, 0], [end, 0], [end, end], [0, end]])
        matrix = cv.getPerspectiveTransform(tight, square) @ matrix
        cut = cv.warpPerspective(scan, matrix, (side, side), flags=cv.INTER_CUBIC)
    source_height, source_width = scan.shape[:2]
    scale = min(1, 1600 / max(source_height, source_width))
    check = cv.resize(scan, (round(source_width * scale), round(source_height * scale)),
                      interpolation=cv.INTER_AREA)
    maximum = np.iinfo(scan.dtype).max
    check = np.rint(check.astype(np.float32) * (255 / maximum)).astype(np.uint8)
    box = np.float32([[[0, 0], [side - 1, 0], [side - 1, side - 1], [0, side - 1]]])
    corners = cv.perspectiveTransform(box, np.linalg.inv(matrix))[0]
    corners *= (check.shape[1] / source_width, check.shape[0] / source_height)
    cv.polylines(check, [np.rint(corners).astype(np.int32)], True, (65, 220, 35), 2, cv.LINE_AA)
    return cut, check, (top, right, bottom, left), tuple(kept_lettering)


def crop_card_from_outline(scan, dpi, margin):
    height, width = scan.shape[:2]
    maximum = np.iinfo(scan.dtype).max
    scale = min(1, 1600/max(height,width))
    preview = cv.resize(scan, (round(width*scale),round(height*scale)), interpolation=cv.INTER_AREA)
    preview = np.rint(preview.astype(np.float32)*(255/maximum)).astype(np.uint8)
    outline = detect_outline(preview)
    corners = square_corners(outline)
    points = corners * np.float32((width/preview.shape[1], height/preview.shape[0]))
    side = round(np.linalg.norm(np.roll(points,-1,axis=0)-points,axis=1).mean())
    pixels = round(margin*dpi/25.4)
    if 2*pixels >= side:
        raise ValueError("Snijmarge is te groot voor de hoes")
    target = np.float32([[0,0],[side-1,0],[side-1,side-1],[0,side-1]])
    transform = cv.getPerspectiveTransform(points, target)
    cut = cv.warpPerspective(scan, transform, (side,side))
    rgba = cv.cvtColor(cut, cv.COLOR_BGR2BGRA)
    rgba = inset_edges(rgba, pixels)
    corrections = (0,0,0,0)
    protected = (False,False,False,False)
    if pixels:
        _, fringe = trim_scan_fringe(rgba, dpi)
        _, stock = trim_card_stock(rgba, dpi)
        protected = protect_print(rgba, dpi)
        corrections = tuple(0 if keep else max(a,b) for a,b,keep in zip(fringe,stock,protected))
        top,right,bottom,left = corrections
        h,w = rgba.shape[:2]
        rgba = rgba[top:h-bottom,left:w-right]
    # The original card is square. The independently selected edge crops
    # can differ slightly; equalize the axes without further cutting a side.
    height,width = rgba.shape[:2]
    side = min(height,width)
    result = cv.resize(rgba[:,:,:3], (side,side), interpolation=cv.INTER_AREA) if height != width else rgba[:,:,:3].copy()
    check = preview.copy()
    cv.polylines(check, [np.rint(corners).astype(np.int32)], True, (65,220,35), 2, cv.LINE_AA)
    return result, check, corrections, protected


def lifted_corner_depth(band, boundary, ppm):
    """Find where a perpendicular card edge starts in an otherwise blank band."""
    light = cv.cvtColor(band, cv.COLOR_RGB2GRAY).astype(np.float32)
    reach = round(.9*ppm)
    step = max(2, round(.18*ppm))
    strip = light[:, boundary-reach:boundary+reach+1]
    across = np.max(abs(strip[:, step:]-strip[:, :-step]), axis=1)
    smooth = cv.GaussianBlur(across[:, None], (1, 0), sigmaX=.8, sigmaY=max(1., .10*ppm))[:, 0]
    run = round(.85*ppm)
    for y in range(round(2.4*ppm), len(smooth)-2*run):
        if (smooth[y] >= 5 and np.mean(smooth[y:y+run] >= 5) >= .85
                and np.median(smooth[y:y+2*run]) >= 9):
            if np.quantile(smooth[:y-step], .90) <= 4.0:
                return y
            break
    return None


def white_backing_line(band, span, pad, ppm):
    """Require both physical corners and the same paper transition between them."""
    corners = [lifted_corner_depth(band, x, ppm) for x in (pad, pad+span-1)]
    if None in corners or abs(corners[0]-corners[1]) > 2.5*ppm:
        return None
    samples = np.linspace(.05, .95, 25)
    line = np.interp(samples, (0, 1), corners)
    reach = round(.17*ppm)
    near = round(.40*ppm)
    far = round(.95*ppm)
    agreed = []
    for where, height in zip(samples, line):
        x, y = round(pad+where*(span-1)), round(height)
        earlier = band[y-far:y-near, x-reach:x+reach]
        inside = band[y+near:y+far, x-reach:x+reach]
        blank = np.median(earlier, axis=(0, 1))
        paper = np.median(inside, axis=(0, 1))
        agreed.append(blank.min() >= 224 and np.ptp(blank) <= 17
                      and (np.ptp(paper)-np.ptp(blank) >= 9 or blank.mean()-paper.mean() >= 12))
    if (np.mean(agreed) < .80 or min(group.mean() for group in np.array_split(agreed, 3)) < .65):
        return None
    return corners


def remove_white_backing(image, path, dpi):
    """Recover a missed straight edge only when the original shows both corners."""
    from PIL import Image
    from scan_final_check import quarter_turn_matrix
    from scan_maxi_final import registered_plane, source_patch
    from scan_review_tiles import features

    ppm = dpi/25.4
    if len(image.shape) != 3 or image.shape[2] != 3 or not 8 <= ppm <= 75:
        return image, None
    pad = round(2.1*ppm)
    depth = round(8.65*ppm)
    scale = 255/np.iinfo(image.dtype).max
    preview = cv.cvtColor(cv.convertScaleAbs(image, alpha=scale), cv.COLOR_BGR2RGB)
    candidates = []
    for turn in range(4):
        view = np.rot90(preview, turn)
        # A several-mm blank bright band is the symptom. Narrow normal
        # margins, printed edges and clean, close cuts skip source matching.
        outside = view[:round(2.2*ppm)]
        if np.mean((outside.min(axis=2) >= 220) & (np.ptp(outside, axis=2) <= 18)) >= .96:
            candidates.append((turn, view.shape[:2]))
    if len(candidates) != 1:
        return image, None
    turn, (height, width) = candidates[0]
    detector = cv.SIFT_create(nfeatures=4500)
    frame = quarter_turn_matrix((height, width), 90*turn)
    offset = np.float64([[1, 0, -pad], [0, 1, 0], [0, 0, 1]])
    with Image.open(path) as raw:
        plane = registered_plane(features(Image.fromarray(preview), detector), features(raw, detector))
        if plane is None:
            return image, None
        band = source_patch(raw, plane @ frame @ offset, width+2*pad, depth)
    if band is None:
        return image, None
    edge = white_backing_line(band, width, pad, ppm)
    if edge is None:
        return image, None
    first, last = np.add(edge, .5*ppm)
    end = width-1
    bottom = height-1
    new_height = round(height - (first+last)/2)
    if new_height/ppm < 113:
        return image, None
    # Keep the other three edges at their existing intersections. Rectify
    # only the missed edge and keep the resulting measured aspect ratio.
    old = np.float32([[0, first], [end, last], [end, bottom], [0, bottom]])
    new = np.float32([[0, 0], [end, 0], [end, new_height-1], [0, new_height-1]])
    transform = cv.getPerspectiveTransform(old, new)
    cut = cv.warpPerspective(np.rot90(image, turn), transform, (width, new_height), flags=cv.INTER_CUBIC)
    return np.rot90(cut, -turn), {'side': ('top', 'right', 'bottom', 'left')[turn],
                                  'inset_mm': [round(float(x/ppm), 2) for x in (first,last)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uitvoer", required=True, type=Path)
    parser.add_argument("--marge-mm", default=.5, type=float, help="Snijmarge naar binnen in mm")
    parser.add_argument("--dpi", type=float, help="Overschrijf de dpi uit de bronscan")
    parser.add_argument("scans", nargs="+", type=Path)
    args = parser.parse_args()
    if not np.isfinite(args.marge_mm) or args.marge_mm < 0:
        parser.error("--marge-mm moet nul of positief zijn")
    if args.dpi is not None and (not np.isfinite(args.dpi) or args.dpi <= 0):
        parser.error("--dpi moet positief zijn")
    args.uitvoer.mkdir(parents=True, exist_ok=True)
    failed = False
    for path in args.scans:
        try:
            scan = cv.imread(str(path), cv.IMREAD_UNCHANGED)
            if scan is None or scan.ndim != 3 or scan.shape[2] != 3:
                raise ValueError("Een RGB-scan is vereist")
            dpi = args.dpi if args.dpi is not None else (scan_dpi(path) if args.marge_mm else 1)
            cut, check, corrections, protected = crop_card(scan, dpi, args.marge_mm)
            for suffix, image in (("karton",cut),("controle",check)):
                if not cv.imwrite(str(args.uitvoer/f"{path.stem}-{suffix}.png"), image):
                    raise ValueError("PNG kon niet worden opgeslagen")
            print(f"{path.name}: {cut.shape[1]} × {cut.shape[0]} px, extra boven/rechts/onder/links {corrections} px; drukwerk tot rand {protected}")
        except (ValueError, cv.error) as error:
            failed = True
            print(f"{path.name}: {error}")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
