"""Protect printing and distinguish the adjoining leaf at open maxi-CD paper edges."""
import cv2
import numpy as np


def paper_ridge(band, ppm, front, *, window=None):
    """Fit the raised, pale paper edge seen at separated stations along the leaf."""
    height, width = band.shape[:2]
    center = width // 2
    rows = np.linspace(.05 * (height - 1), .95 * (height - 1), 61).round().astype(int)
    pad = max(1, round(.25 * ppm))
    profiles = np.float32([np.median(band[y-pad:y+pad+1], axis=0) for y in rows])
    profiles = cv2.GaussianBlur(profiles, (0, 1), sigmaX=max(.6, .12 * ppm))
    gray = profiles.mean(axis=2)
    flank = max(2, round(.60 * ppm))
    limits = (-6.3, -.55) if front else (-2, 3.2)
    if window is None:
        window = (center + round(limits[0] * ppm), center + round(limits[1] * ppm))
    xx = np.arange(*window)
    crest = gray[:, xx]
    exterior, interior = gray[:, xx-flank], gray[:, xx+flank]
    strength = crest - np.maximum(exterior, interior)
    peaks = cv2.dilate(strength, np.ones((1, max(3, round(.35 * ppm))), np.uint8))
    supported = (crest >= 235) & (strength >= 2.) & (strength == peaks)
    if front:
        # The scanner lid outside the flap is pale and nearly neutral.
        supported &= (exterior >= 223) & (np.ptp(profiles[:, xx-flank], axis=2) < 10)
    else:
        supported &= (gray[:, xx+2*flank] >= 215) & (np.ptp(profiles[:, xx+2*flank], axis=2) < 24)
    if np.count_nonzero(supported.any(axis=1)) < .72 * len(rows):
        return None

    # Vote once per station. The crease and the outer flap can be tilted
    # relative to the reference artwork; straight print lines can coexist nearby.
    tolerance = max(2, round(.18 * ppm))
    votes = cv2.dilate(supported.astype(np.uint8), np.ones((1, 2*tolerance+1), np.uint8))
    stations = np.arange(len(rows))[:, None]
    support_by_position = np.zeros(len(xx), dtype=int)
    best_count = 0
    best_line = None
    for drift in np.linspace(-.03 * height, .03 * height, 85):
        dx = np.rint((rows / (height-1) - .5) * drift).astype(int)
        indices = np.arange(len(xx)) + dx[:, None]
        valid = (indices >= 0) & (indices < len(xx))
        counts = (valid & (votes[stations, indices.clip(0, len(xx)-1)] > 0)).sum(axis=0)
        np.maximum(support_by_position, counts, out=support_by_position)
        peak = int(counts.argmax())
        if counts[peak] > best_count:
            best_count = counts[peak]
            best_line = xx[peak] + dx
    if best_count < .72 * len(rows):
        return None
    distinct = abs(xx - np.median(best_line)) > .90 * ppm
    if np.any(support_by_position[distinct] >= .93 * best_count):
        return None  # Two distinct ridges explain the scan equally well.

    observations = []
    for i, row in enumerate(rows):
        points = xx[supported[i] & (abs(xx-best_line[i]) <= tolerance)]
        if len(points):
            observations.append((row, points[np.argmin(abs(points-best_line[i]))]))
    y, x = np.asarray(observations).T
    line = np.polyfit(y, x, 1)
    agree = abs(x - np.polyval(line, y)) <= tolerance
    if agree.sum() < .67 * len(rows) or np.ptp(y[agree]) < .79 * height:
        return None
    return np.polyfit(y[agree], x[agree], 1)


def flap_print_clearance(band, edge, ppm):
    """Allow space for confirmed ink in the paper between the physical edge and the current cut."""
    height, width = band.shape[:2]
    distance = np.arange(width)[None, :] - edge[:, None]
    dark = cv2.cvtColor(band, cv2.COLOR_BGR2GRAY) < 150
    dark &= (distance >= .06 * ppm) & (np.arange(width)[None, :] < width//2 - .04*ppm)
    guard = round(.04 * height)
    dark[:guard] = dark[-guard:] = False
    radius = max(2, round(.10 * ppm))
    dark = cv2.morphologyEx(dark.astype(np.uint8), cv2.MORPH_OPEN, np.ones((radius, radius), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(dark)
    marks = np.flatnonzero((stats[1:, cv2.CC_STAT_AREA] >= .10 * ppm**2)
                           & (stats[1:, cv2.CC_STAT_HEIGHT] >= .65 * ppm)
                           & (stats[1:, cv2.CC_STAT_WIDTH] >= .12 * ppm)) + 1
    if not len(marks):
        return None
    ink_distance = np.quantile(distance[np.isin(labels, marks)], .001)
    return np.clip(ink_distance - .22 * ppm, .06 * ppm, .5 * ppm)


def adjoining_print(band, edge, ppm):
    """Check that the current insert cut still includes ink from the adjoining leaf."""
    height, width = band.shape[:2]
    center = width // 2
    rows = np.linspace(.05*(height-1), .95*(height-1), 41).astype(int)
    radius = max(1, round(.13 * ppm))
    printed = []
    for y in rows:
        x = round(edge[y])
        if x - center < .22 * ppm:
            continue
        inside = x + round(.6 * ppm)
        patch = band[y-radius:y+radius+1]
        adjacent = np.median(patch[:, center:center+max(2, round(.12*ppm))], axis=(0, 1))
        face = np.median(patch[:, inside:inside+max(2, round(.35*ppm))], axis=(0, 1))
        if np.linalg.norm(adjacent-face) >= 10:
            printed.append(y)
    return len(printed) >= .17 * len(rows) and np.ptp(printed) >= .25 * height


def left_edge_band(scan, matrix, height, ppm):
    """Sample source pixels around the proposed left edge."""
    pad = round(8 * ppm)
    to_band = np.float64([[1, 0, pad], [0, 1, 0], [0, 0, 1]]) @ matrix
    band = cv2.warpPerspective(scan, to_band, (2*pad+1, height), flags=cv2.INTER_LINEAR)
    if band.dtype != np.uint8:
        band = np.rint(band.astype(np.float32) * (255/np.iinfo(band.dtype).max)).astype(np.uint8)
    return band


def clipped_colour_field(band, edge, ppm):
    """Check for a coloured print field continuing across an overcut pale flap."""
    height, width = band.shape[:2]
    centre = width // 2
    # Require room to restore the normal paper margin at both ends.
    if np.min(centre - edge) < ppm:
        return False
    rows = np.linspace(.05 * height, .95 * height, 61).astype(int)
    reach = max(2, round(.15 * ppm))
    hits = []
    for y in rows:
        profile = np.median(band[y-reach:y+reach+1], axis=0)
        start = int(np.ceil(edge[y] + .5 * ppm))
        outside = profile[max(start, centre-2*reach):centre]
        inside = profile[centre:centre+2*reach]
        # Continuous colour on both sides of the cut distinguishes printed
        # material from the pale paper ridge and isolated scanner spots.
        colour = np.median(inside, axis=0)
        if (np.ptp(colour) > 30 and len(outside) == 2*reach and
                np.mean(np.linalg.norm(outside - colour, axis=1) < 30) >= .5):
            hits.append(y)
    return len(hits) >= .17 * len(rows) and np.ptp(hits) >= .25 * height


def replacement_cut(band, edge, ppm, front):
    if front:
        margin = flap_print_clearance(band, edge, ppm)
        if margin is None and clipped_colour_field(band, edge, ppm):
            margin = .5 * ppm
        if margin is None:
            return None
    else:
        if not adjoining_print(band, edge, ppm):
            return None
        margin = .5 * ppm
    return edge[[0, -1]] - band.shape[1] // 2 + margin


def measure_left_edge(scan, matrix, height, ppm, front):
    """Return a supported replacement cut, in the coordinates of the proposed crop."""
    if ppm < 4:
        return None
    band = left_edge_band(scan, matrix, height, ppm)
    line = paper_ridge(band, ppm, front)
    if line is None:
        return None
    return replacement_cut(band, np.polyval(line, np.arange(height)), ppm, front)


def audit_open_leaf(scan, matrix, alpha, ppm, front):
    """Measure contradictions at the exported left edge without changing the image."""
    height = alpha.shape[0]
    # The notch belongs to the ends. This check is for the central straight
    # edge only, and abstains if the actual mask has a different boundary.
    middle = alpha[round(.12 * height):round(.88 * height), 0]
    if not len(middle) or not np.all(middle == np.iinfo(alpha.dtype).max):
        return {'status': 'unmeasured', 'reason': 'left output boundary is not a continuous opaque edge'}
    if ppm < 4:
        return {'status': 'unmeasured', 'side': 'left', 'reason': 'scan resolution is too low'}
    band = left_edge_band(scan, matrix, height, ppm)
    line = paper_ridge(band, ppm, front)
    if line is None:
        return {'status': 'unmeasured', 'side': 'left', 'reason': 'no reliable paper edge in the search band'}
    edge = np.polyval(line, np.arange(height))
    cut = replacement_cut(band, edge, ppm, front)
    if cut is None:
        margin_mm = (band.shape[1] // 2 - edge[[0, -1]]) / ppm
        # A reliable ridge at the expected margin is positive geometric
        # evidence even when no misplaced printing supports a replacement cut.
        if np.max(np.abs(margin_mm - .5)) < .20:
            return {'status': 'confirmed', 'side': 'left',
                    'measured_margin_mm': [round(float(value), 3) for value in margin_mm]}
        return {'status': 'unmeasured', 'side': 'left',
                'reason': 'the source does not confirm the expected margin or support a replacement cut'}
    offsets = [round(float(value / ppm), 3) for value in cut]
    if abs(np.mean(cut)) < .20 * ppm:
        if np.max(np.abs(cut)) < .20 * ppm:
            return {'status': 'confirmed', 'side': 'left', 'proposed_offset_mm': offsets}
        return {'status': 'unmeasured', 'side': 'left',
                'reason': 'measured offsets do not agree along this edge',
                'proposed_offset_mm': offsets}
    reason = 'flap_print_outside_cut' if front else 'adjoining_print_inside_cut'
    return {'status': 'contradiction', 'side': 'left', 'reason': reason,
            'proposed_offset_mm': offsets}


def recover_open_leaf(scan, matrix, size, ppm, front):
    """Re-measure the left edge only when original pixels contradict the proposed cut."""
    width, height = size
    cut = measure_left_edge(scan, matrix, height, ppm, front)
    if cut is None:
        return matrix, size
    top, bottom = cut
    new_width = round(width - (top + bottom) / 2)
    corners = np.float32([[top, 0], [width-1, 0], [width-1, height-1], [bottom, height-1]])
    target = np.float32([[0, 0], [new_width-1, 0], [new_width-1, height-1], [0, height-1]])
    return cv2.getPerspectiveTransform(corners, target) @ matrix, (new_width, height)


def worn_fold_width(band, ppm):
    """Measure an irregular light rub on dark print where the adjacent leaf begins."""
    height, width = band.shape[:2]
    center = width // 2
    offset = np.arange(width)-center
    if ppm < 4 or center < 2*ppm:
        return 0
    gray = cv2.cvtColor(band, cv2.COLOR_BGR2GRAY).astype(np.float32)
    rows = np.linspace(.03*height, .97*height, 81).astype(int)
    radius = max(1, round(.30*ppm))
    profiles = np.stack([np.median(gray[y-radius:y+radius+1], axis=0) for y in rows])
    profiles = cv2.GaussianBlur(profiles, (0, 1), sigmaX=max(.5, .04*ppm))
    search = np.flatnonzero((offset >= .25*ppm) & (offset <= .87*ppm))
    if len(search) < 3:
        return 0
    fold = search[np.argmax(np.gradient(profiles[:, search], axis=1), axis=1)]
    station = np.arange(len(rows))
    paper = profiles[station, fold+round(.45*ppm)]
    rail = profiles[station, fold-round(.15*ppm)]
    ink = np.median(profiles[:, (offset >= -1.6*ppm) & (offset <= -.85*ppm)], axis=1)
    reliable = (ink < 115) & (paper > 198) & (paper-rail > 100) & (rail < 120) & (abs(rail-ink) < 50)
    if (reliable.mean() < .68 or np.ptp(rows[reliable]) < .75*height
            or np.quantile(abs(fold[reliable]-np.median(fold[reliable])), .9) > .15*ppm):
        return 0

    first = center-round(.72*ppm)
    starts = []
    observed_rows = []
    for i in np.flatnonzero(reliable):
        # The rub brightens the dark surface, then turns dark again before
        # the physical transition onto the light adjoining leaf.
        profile = profiles[i]
        last = fold[i]-round(.14*ppm)
        peak = first + int(np.argmax(profile[first:last+1]))
        if profile[peak]-max(rail[i], ink[i]) < 26:
            continue
        start = peak
        threshold = ink[i] + max(8, .17*(profile[peak]-ink[i]))
        while start > first and profile[start-1] > threshold:
            start -= 1
        if first < start < center and peak-start >= .07*ppm:
            starts.append(center-start)
            observed_rows.append(rows[i])
    if len(starts) < .53*len(rows) or np.ptp(observed_rows) < .70*height:
        return 0
    lo, hi = np.quantile(starts, (.10, .95))
    if hi-lo < .15*ppm:
        return 0  # A straight printed rule has a consistent starting position.
    return round(hi+.07*ppm)


def confirms_worn_fold_trim(band, origin, ppm, trim):
    """Independently verify that the final cut matches removal of a worn fold.

    The registered band runs outward. Probe at the original crop edge;
    the same physical rub must end at the final edge after remeasurement.
    This proof never moves the final cut.
    """
    half = round(3 * ppm)
    center = origin + trim
    if not 0 < trim <= .95 * ppm or center < half or center + half >= band.shape[1]:
        return False
    measured = worn_fold_width(band[:, center-half:center+half+1], ppm)
    return measured > 0 and abs(measured - trim) <= max(1, round(.10 * ppm))


def panel_fold(band, origin, ppm):
    """Fit a narrow crease between two paper faces, in a rectified raw scan."""
    height, width = band.shape[:2]
    reach = round(3 * ppm)
    flank = max(2, round(.24 * ppm))
    lip = max(1, round(.09 * ppm))
    if height < 30 * ppm or origin < reach + 4*flank or width - origin <= reach + 4*flank:
        return None

    blocks = np.array_split(band, 39, axis=0)[1:-1]
    profiles = np.stack([np.median(block, axis=0) for block in blocks]).astype(np.float32)
    light = cv2.cvtColor(np.rint(profiles).astype(np.uint8), cv2.COLOR_RGB2LAB)[:, :, 0]
    light = cv2.GaussianBlur(light.astype(np.float32), (0, 1), sigmaX=max(.60, .04 * ppm))
    positions = np.arange(origin - reach, origin + reach + 1)
    outside = np.minimum(light[:, positions - flank], light[:, positions - 2*flank])
    inside = np.minimum(light[:, positions + flank], light[:, positions + 2*flank])
    lip_depth = np.minimum(outside, inside) - light[:, positions]
    trough = (light[:, positions] <= light[:, positions-lip]) & (light[:, positions] <= light[:, positions+lip])
    # Paper bent into a crease can darken on one lip and brighten on
    # the other. The positive lip also rejects plain printed dark rules.
    shoulder = np.maximum(
        light[:, positions - flank] - light[:, positions - 3*flank],
        light[:, positions + flank] - light[:, positions + 3*flank])
    candidates = trough & ((lip_depth >= 7) | ((lip_depth >= 3) & (shoulder >= 8)))
    kernel = np.ones((1, 2*lip+1), np.uint8)
    votes = cv2.dilate(candidates.astype(np.uint8), kernel)
    y = (np.arange(1, 38) + .5) * (height / 39.)
    station = np.arange(len(y))
    slopes = np.linspace(-2.2*ppm, 2.2*ppm, 65)
    indices = np.rint(np.arange(len(positions))[None, :, None] +
                      slopes[:, None, None] * (y / height - .5)).astype(int)
    valid = (indices >= 0) & (indices < len(positions))
    counts = (votes[station, indices.clip(0, len(positions)-1)] & valid).sum(axis=2)
    s, p = np.unravel_index(counts.argmax(), counts.shape)
    if counts[s, p] < .60 * len(y):
        return None
    # Similar parallel ridges leave the physical crease ambiguous.
    if np.any(counts[:, abs(positions - positions[p]) > .50*ppm] >= .92 * counts[s,p]):
        return None

    neighbors = abs(np.arange(len(positions))[None, :] - indices[s, p, :, None]) <= lip
    best = np.where(neighbors & candidates, lip_depth, -np.inf).argmax(axis=1)
    measured = (neighbors & candidates).any(axis=1)
    line = np.polyfit(y[measured], positions[best[measured]], 1)
    measured &= abs(positions[best] - np.polyval(line, y)) <= max(1.2, .11*ppm)
    if min(third.mean() for third in np.array_split(measured, 3)) < .41:
        return None
    if np.mean(shoulder[station[measured], best[measured]] >= 3) < .32:
        return None
    line = np.polyfit(y[measured], positions[best[measured]], 1)

    # A uniform scanner backing plus a cast shadow can also make a trough.
    # Require changing paper colour on each face along the candidate.
    x = np.rint(np.polyval(line, y[measured])).astype(int)
    for direction in (-1, 1):
        samples = profiles[station[measured, None], x[:, None] + direction*np.arange(2*flank, 4*flank)]
        colour = np.median(samples, axis=1)
        if np.max(np.ptp(np.percentile(colour, (15, 85), axis=0), axis=0)) < 22:
            return None
    return np.polyval(line, (0, height-1)) - origin


def confirm_inset_panel_fold(band, origin, ppm):
    """Confirm an existing inset using agreement between colour and print texture."""
    height, width = band.shape[:2]
    reach = round(2.6 * ppm)
    flank = round(.37 * ppm)
    strip = max(2, round(.18 * ppm))
    if height < 30*ppm or min(origin, width-1-origin) < reach+flank+strip:
        return None

    colour = cv2.GaussianBlur(band.astype(np.float32), (0, 0), .068*ppm)
    colour_edge = np.linalg.norm(cv2.Sobel(colour, -1, 1, 0) / 8, axis=2)
    light = cv2.cvtColor(band, cv2.COLOR_RGB2GRAY).astype(np.float32)
    along = np.abs(cv2.Sobel(light, -1, 0, 1) / 8)
    texture = cv2.GaussianBlur(along, (0, 0), .097*ppm)
    texture_edge = np.abs(cv2.Sobel(texture, -1, 1, 0) / 8)
    positions = np.arange(origin-reach, origin+reach+1)
    blocks = np.array_split(np.arange(height), 37)
    y = np.array([block.mean() for block in blocks])
    stations = np.arange(len(y))
    observations = []
    for field in (colour_edge, texture_edge):
        profiles = np.stack([np.mean(field[block, positions[0]:positions[-1]+1], axis=0)
                             for block in blocks])
        maxima = profiles.argmax(axis=1)
        observations.append((positions[maxima], profiles[stations, maxima]))
    (colour_x, colour_strength), (texture_x, texture_strength) = observations
    tolerance = .20*ppm
    paired = .5*(colour_x+texture_x)
    supported = ((abs(colour_x-texture_x) <= tolerance) &
                 (colour_strength >= 2.) & (texture_strength >= .22))
    if supported.mean() < .72:
        return None
    line = np.polyfit(y[supported], paired[supported], 1)
    fitted = np.polyval(line, y)
    supported &= (abs(fitted-colour_x) <= tolerance) & (abs(fitted-texture_x) <= tolerance)
    if min(third.mean() for third in np.array_split(supported, 3)) < .72:
        return None
    sites = np.flatnonzero(supported)
    if sites[0] > 2 or sites[-1] < len(y)-3:
        return None

    # A printed dark rule can create two peaks but sits on a single print
    # field. Check for relief at the line and distinct continuing texture
    # on both faces, well beyond the width of the ridge.
    smooth = cv2.GaussianBlur(light, (0, 0), .045*ppm, .075*ppm)
    texture_changes, relief, faces = [], [], ([], [])
    for i in sites:
        block = blocks[i]
        x = round(fitted[i])
        left = slice(x-flank-strip, x-flank)
        right = slice(x+flank, x+flank+strip)
        left_texture, right_texture = (np.median(texture[block, span]) for span in (left, right))
        texture_changes.append(abs(left_texture-right_texture) / max(1., left_texture+right_texture))
        low = min(np.median(light[block, span]) for span in (left, right))
        trough = np.quantile(smooth[block, x-strip:x+strip+1].min(axis=1), .4)
        relief.append(low-trough)
        for colours, span in zip(faces, (left, right)):
            colours.append(np.median(band[block, span], axis=(0, 1)))
    if np.median(texture_changes) < .24 or np.median(relief) < 3.:
        return None
    if any(np.max(np.ptp(np.percentile(face, (10, 90), axis=0), axis=0)) < 18 for face in faces):
        return None
    line = np.polyfit(y[supported], paired[supported], 1)
    ends = np.polyval(line, (0, height-1)) - origin
    # This second method may keep a plausible existing inset. Only the
    # primary crease measurement is allowed to change the exported pixels.
    if np.any((ends < -.70*ppm) | (ends > -.30*ppm)):
        return None
    return ends
