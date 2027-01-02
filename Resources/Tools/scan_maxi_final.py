"""Check steps and local recesses in the saved maxi outline against the original scans."""
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image

from scan_final_check import quarter_turn_matrix
from scan_review_tiles import features, registration


def recesses(depths, ppm):
    """Find a short dip between level shoulders, including dips made of 1 px steps."""
    # Opening the depth profile leaves a monotone ramp or a long ledge alone.
    # This is only a way to locate probes, never a replacement alpha mask.
    radius = max(3, round(5 * ppm))
    line = depths[None].astype(np.float32)
    base = cv.morphologyEx(line, cv.MORPH_OPEN, np.ones((1, 2 * radius + 1), np.uint8),
                           borderType=cv.BORDER_REPLICATE)[0]
    spans = np.flatnonzero(np.diff(np.r_[False, depths - base > 1, False]))
    flank = max(2, round(.35 * ppm))
    for start, end in spans.reshape(-1, 2):
        if end - start < max(4, .35 * ppm):
            continue
        x = int((start + end) // 2)
        width = int(end - x) + 2 * flank
        if x < width or x + width > len(depths):
            continue
        span = depths[x-width:x+width]
        shoulders = np.r_[span[:flank], span[-flank:]]
        if span.min() < 0 or np.ptp(shoulders) > 1:
            continue
        origin = int(np.median(shoulders))
        height = int(span.max()) - origin
        if height >= max(3, .26 * ppm):
            yield x, origin, height, span - origin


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
        for x, origin, height, profile in recesses(depths, ppm):
            here = to_output @ [x, origin + height, 1]
            samples.append(dict(side=side, point=here[:2].astype(int).tolist(),
                                x=x, depth=origin, jump=height, rotate=quarter, matrix=to_output,
                                recess=profile))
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


def shadow_inset(patch, zero, ppm):
    """Measure a dark strip between the backing and a straight light paper face."""
    light = cv.cvtColor(patch, cv.COLOR_RGB2GRAY).astype(np.float32)
    along = np.array_split(light, 24, axis=1)
    profiles = np.stack([np.median(block, axis=1) for block in along], axis=1)
    near = max(1, round(.10*ppm))
    far = max(near+1, round(.32*ppm))
    candidates = zero + np.arange(near, round(.85*ppm)+1)
    columns = np.arange(len(along))
    contrast = profiles[candidates+near]-profiles[candidates-near]
    best = candidates[np.argmax(contrast, axis=0)]
    paper = profiles[best+far, columns]
    shadow = np.min(profiles[zero-near:zero+near+1], axis=0)
    backing = np.median(profiles[:max(2, round(.36*ppm))], axis=0)
    outside = np.arange(near, zero+near)
    fall = profiles[outside-near]-profiles[outside+near]
    fall = np.max(np.where(outside[:, None] < best-2*near, fall, 0), axis=0)
    rise = contrast.max(axis=0)
    # A cast shadow fades toward the backing. A dark printed rule tends
    # to have two sharp transitions and is not enough to justify a trim.
    supported = ((paper >= 184) & (paper-shadow >= 40) & (backing-shadow >= 27)
                 & (rise >= 31) & (fall <= .55*rise) & (paper >= backing-14))
    if (supported.mean() < .83
            or min(group.mean() for group in np.array_split(supported, 3)) < .75):
        return 0
    edge = best[supported]-zero
    if np.ptp(np.percentile(edge, [5, 95])) > max(2, .14*ppm):
        return 0
    # Crop one parallel strip. A second edge, missing ink clearance, or an
    # uneven shadow does not get converted into a new contour.
    cut = round(float(np.median(edge))+.5*ppm)
    first_paper = round(float(np.min(edge)))+near
    paper_band = light[zero+first_paper:zero+cut+near]
    if not paper_band.size or np.any(np.quantile(paper_band, .02, axis=0) < 157):
        return 0
    return cut


def coloured_backing_shadow_inset(patch, zero, ppm):
    """Confirm a soft shadow from coloured backing into lighter printed paper."""
    px = lambda mm: max(1, round(mm * ppm))
    rgb = np.stack([np.median(segment, axis=1) for segment in np.array_split(patch, 24, axis=1)], axis=1)
    profiles = rgb.mean(axis=2)
    backing = np.median(rgb[:px(.55)], axis=0)
    paper = np.median(profiles[zero + px(1.45):], axis=0)
    shadow = profiles[zero - px(.55):zero + px(.12)]
    trough = shadow.min(axis=0)
    trough_pos = shadow.argmin(axis=0) - px(.55)
    depths = np.arange(0, px(1.30) + 1)
    recovery = profiles[zero + depths[:, None] + np.arange(px(.22)), :]
    recovered = (recovery >= (paper - 10)[None, None, :]).all(axis=1)
    reach = np.where(recovered.any(axis=0), depths[recovered.argmax(axis=0)], -1)
    outside_shadow = ((backing.max(axis=1) - backing.min(axis=1) >= 13)
                      & (backing.mean(axis=1) - trough >= 38) & (trough_pos < 0))
    if outside_shadow.mean() < .90 or np.mean(paper >= 180) < .65:
        return 0
    rise_band = profiles[zero:zero + px(1.30) + 1]
    strength = paper - trough
    lower = np.argmax(rise_band >= trough + .25 * strength, axis=0)
    upper = np.argmax(rise_band >= trough + .75 * strength, axis=0)
    supported = (outside_shadow & (paper >= 80) & (paper - profiles[zero] >= 34)
                 & (upper - lower >= px(.16))
                 & (reach >= px(.30)) & (reach <= px(1.20)))
    if supported.mean() < .70 or min(np.mean(group) for group in np.array_split(supported, 3)) < .50:
        return 0
    recovered_depth = reach[supported]
    if np.ptp(np.percentile(recovered_depth, [10, 90])) > px(.48):
        return 0
    return round(float(np.percentile(recovered_depth, 80)))


def trim_confirmed_shadows(image, scan, dpi, *, coloured_backing=False):
    """Keep the original frame unless the native scan proves a retained shadow."""
    ppm = dpi/25.4
    if image.ndim != 3 or image.shape[2] not in (3, 4) or not 8 <= ppm <= 75:
        return image, []
    scale = 255/np.iinfo(image.dtype).max
    reach = round(2.4*ppm)
    candidates = []
    for turn in range(4):
        view = np.rot90(image, turn)
        # Preserve any existing notch or rounded end. A clipped rectangular
        # edge can be shifted in parallel without changing its shape.
        if view.shape[2] == 4 and np.any(view[:reach, :, 3] < np.iinfo(view.dtype).max):
            continue
        start, stop = round(.04*view.shape[1]), round(.96*view.shape[1])
        edge = view[:reach, start:stop, :3].mean(axis=2)*scale
        near = max(1, round(.11*ppm))
        dark = np.median(edge[:near], axis=0)
        pale = np.median(edge[round(1.45*ppm):], axis=0)
        required_coverage = .75 if coloured_backing else .78
        if np.mean((pale >= 181) & (pale-dark >= 32)) >= required_coverage:
            candidates.append((turn, view.shape[:2], start, stop))
    if not candidates:
        return image, []
    rgb = cv.cvtColor(cv.convertScaleAbs(image, alpha=scale), cv.COLOR_BGR2RGB
                      if image.shape[2] == 3 else cv.COLOR_BGRA2RGB)
    detector = cv.SIFT_create(nfeatures=4500)
    with Image.open(scan) as source:
        plane = registered_plane(features(Image.fromarray(rgb), detector), features(source, detector))
        if plane is None:
            return image, []
        amounts = [0]*4
        for turn, shape, start, stop in candidates:
            matrix = quarter_turn_matrix(shape, 90*turn)
            shift = np.float64([[1, 0, start], [0, 1, -reach], [0, 0, 1]])
            patch = source_patch(source, plane @ matrix @ shift, stop-start, 2*reach+1)
            if patch is not None:
                amounts[turn] = shadow_inset(patch, reach, ppm)
                if not amounts[turn] and coloured_backing:
                    amounts[turn] = coloured_backing_shadow_inset(patch, reach, ppm)
    top, right, bottom, left = amounts
    if not any(amounts):
        return image, []
    notes = [dict(side=side, kind='source_shadow', source=Path(scan).name, trim_px=n)
             for side, n in zip(('top', 'right', 'bottom', 'left'), amounts) if n]
    return image[top:image.shape[0]-bottom, left:image.shape[1]-right], notes


def paper_transition(profile, ppm, *, minimum_contrast=10.):
    """First sustained departure from a plain exterior, measured at two contrast levels."""
    outer = profile[:max(3, round(.4 * ppm))]
    distance = np.linalg.norm(profile - np.median(outer, axis=0), axis=1)
    noise = np.percentile(distance[:len(outer)], 90)
    if noise > 7:
        return None
    low = max(minimum_contrast, 4 * noise)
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


def read_recess(patch, ppm, saved, up):
    """Distinguish a real die cut from lost paper across the full width of a dip."""
    # Each strip is much narrower than a step sample. Suppress scanner grain
    # in the measurement only, requiring a distinct, sustained transition.
    patch = cv.GaussianBlur(patch, (0, 0), .10 * ppm)
    bins = max(7, len(saved) // max(2, round(.17 * ppm)))
    raw, cut = [], []
    for section in np.array_split(np.arange(len(saved)), bins):
        edge = paper_transition(np.median(patch[:, section], axis=1), ppm, minimum_contrast=20.)
        if edge is None:
            return None
        raw.append(edge)
        cut.append(np.median(saved[section]))
    # Both contrast levels and the two shoulders must agree. Compare the
    # shapes independently of a small uniform inset from the physical edge.
    raw = np.asarray(raw) - up
    offset = np.median(raw[[0, -1]])
    if not -1.6 * ppm < offset < .20 * ppm:
        return None
    error = np.max(abs(raw - offset - np.asarray(cut)[:, None]))
    matches = error <= max(1.5, .15 * ppm)
    # A paper fibre or a narrow scanner halo can vary slightly along a
    # straight edge. Subtract the entire observed variation from the loss.
    variation = float(np.max(abs(raw - offset)))
    flat = variation <= min(.20 * ppm, .25 * max(cut))
    loss = max(cut) - variation - max(0., offset) if flat and not matches else 0.
    return bool(matches), float(loss)


def observe(source, plane, final_gray, probe, ppm):
    """Align artwork immediately inside the two ledges before measuring the raw exterior."""
    x, depth = probe['x'], probe['depth']
    gray = np.rot90(final_gray, probe['rotate'])
    width = len(probe['recess']) // 2 if 'recess' in probe else max(4, round(2 * ppm))
    slack = max(3, round(.8 * ppm))
    up = max(8, round(2 * ppm))
    inside = depth + int(abs(probe['jump'])) + max(3, round(1.5 * ppm))
    # A broader footprint helps separate the printed picture from repeated halftone dots.
    texture = max(2 * width, 2 * round(2 * ppm))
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
        exterior = patch[dy:dy+heights, edge_x:edge_x+2*width]
        if 'recess' in probe:
            dip = read_recess(exterior, ppm, probe['recess'], up)
            if dip is None:
                return None
            readings.append(dip)
            continue
        edge = read_paper(exterior, ppm)
        if edge is None:
            return None
        jump, uncertainty, location = edge
        # A transition deep into printed artwork cannot stand in for the paper edge.
        if not -1.6*ppm < location-up < abs(probe['jump'])+.6*ppm:
            return None
        readings.append(edge)
    if 'recess' in probe:
        return dict(matches=all(r[0] for r in readings), loss_px=round(min(r[1] for r in readings), 2),
                    match=round(score, 3))
    jump, uncertainty, location = max(readings, key=lambda e: abs(e[0])+e[1])
    return dict(raw_jump_px=round(jump, 2), uncertainty_px=round(uncertainty, 2),
                raw_edge_offset_px=round(location-up, 2), match=round(score, 3))


def foldout_missing_paper(source, plane, alpha, ppm):
    """Check all four saved alpha edges against independently registered raw pixels."""
    from scan_cd_sheet import foldout_outline
    scale = min(1., 15 / ppm)
    small_ppm = scale * ppm
    width, height = max(2, round(source.width * scale)), max(2, round(source.height * scale))
    thumb = np.asarray(source.convert('RGB').resize((width, height), Image.Resampling.BOX))
    measured = foldout_outline(cv.cvtColor(thumb, cv.COLOR_RGB2BGR), small_ppm)
    if measured is None:
        return None
    face = cv.resize(alpha, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA) > 127
    physical = np.zeros(thumb.shape[:2], np.uint8)
    cv.drawContours(physical, [measured[1]], -1, 1, cv.FILLED)
    raw_scale = np.diag([width/source.width, height/source.height, 1.])
    transform = raw_scale @ plane @ np.diag([1/scale, 1/scale, 1.])
    expected = cv.warpPerspective(physical, transform, face.shape[::-1],
                                  flags=cv.WARP_INVERSE_MAP | cv.INTER_NEAREST)
    # The export insets the measured edge; allow 1 mm for that inset,
    # matching and rasterisation. Look for an area, not isolated pixels.
    inside = cv.distanceTransform(expected, cv.DIST_L2, 5) > small_ppm
    removed = cv.distanceTransform((~face).astype(np.uint8), cv.DIST_L2, 5)
    missing = (inside & (removed > .75*small_ppm)).astype(np.uint8)
    regions = cv.findContours(missing, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]
    findings = []
    for region in regions:
        if cv.contourArea(region) < small_ppm**2:
            continue
        x, y, w, h = cv.boundingRect(region)
        patch = missing[y:y+h, x:x+w].astype(bool)
        depth = float(removed[y:y+h, x:x+w][patch].max()/small_ppm)
        margin = (y, face.shape[1]-x-w, face.shape[0]-y-h, x)
        side = ('top', 'right', 'bottom', 'left')[int(np.argmin(margin))]
        findings.append(dict(side=side, depth_mm=round(depth, 2)))
    return findings


def audit_separate_panel(output, scans, dpi, part):
    """Measure the raw sheet again and verify the saved alpha outline in that plane."""
    from scan_loose_maxi import scanned_panel

    def unmeasured(reason):
        return dict(status='unmeasured', separate_panel=True, reason=reason)

    names = tuple(dict.fromkeys(scans))
    if len(names) != 1:
        return unmeasured('the separate panel needs one original scan')
    source = cv.imread(str(names[0]), cv.IMREAD_UNCHANGED)
    measured = scanned_panel(source, dpi)
    if measured is None or measured[0] != part:
        return unmeasured('the raw paper outline could not be measured again')
    reference = Image.fromarray(cv.cvtColor(measured[1], cv.COLOR_BGRA2RGBA))
    detector = cv.SIFT_create(nfeatures=4500)
    saved_features = features(output, detector)
    raw_features = features(reference, detector)
    match = registration(saved_features, raw_features)
    if match is None:
        return unmeasured('the saved image could not be aligned to the measured raw paper')
    matrix, hull = match
    preview_size = np.asarray(output.size) / saved_features[2]
    if cv.contourArea(hull) < .10 * np.prod(preview_size):
        return unmeasured('matched artwork did not span enough of the saved image')
    transform = np.diag(raw_features[2]) @ matrix @ np.diag([*(1/saved_features[2]), 1.])
    scale = np.linalg.svd(transform[:, :2], compute_uv=False)
    if scale.min() < .97 or scale.max() > 1.03:
        return unmeasured('the saved image scale does not match the measured raw paper')

    ppm = dpi/25.4
    pad = max(4, round(1.5*ppm))
    transform[:, 2] += pad
    expected = np.pad(np.asarray(reference.getchannel('A')) > 127, pad)
    actual = cv.warpAffine(np.asarray(output.getchannel('A')), transform, expected.shape[::-1],
                           flags=cv.INTER_LINEAR) > 127
    coverage, offsets, differences = {}, {}, []
    tolerance = max(2, round(.18*ppm))
    span = max(4, round(.55*ppm))
    # Apply tolerance in both axes. A subpixel alignment error near a corner
    # can otherwise look like a deep cut along an entire perpendicular ray.
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2*tolerance+1,)*2)
    outline = expected.astype(np.uint8)
    inside = cv.erode(outline, kernel)
    outside = cv.dilate(outline, kernel)
    for turn, side in enumerate(('top', 'right', 'bottom', 'left')):
        raw_side = np.rot90(expected, turn)
        saved = np.rot90(actual, turn)
        # A strip removed at the right creates empty columns when viewed from
        # above. Its depth belongs to the right edge, not the top and bottom.
        measured_columns = raw_side.any(axis=0) & saved.any(axis=0)
        if not measured_columns.any():
            return unmeasured(f'no overlapping paper along the {side} edge')
        raw_depth = raw_side.argmax(axis=0)
        depth = saved.argmax(axis=0)
        delta = depth - raw_depth
        coverage[side] = int(measured_columns.sum())
        offsets[side] = round(float(np.median(delta[measured_columns])), 2)
        for kind, limit, direction in (('missing_paper', inside, 1), ('retained_backing', outside, -1)):
            edge = np.rot90(limit, turn)
            exceed = measured_columns & edge.any(axis=0) & (direction*(depth-edge.argmax(axis=0)) > 0)
            starts = np.flatnonzero(np.diff(exceed, prepend=False, append=False))
            for left, right in zip(starts[::2], starts[1::2]):
                if right - left >= span:
                    differences.append(dict(side=side, kind=kind, span_px=int(right-left),
                                            offset_px=int(np.median(direction*delta[left:right]))))
    return dict(status='contradicted' if differences else 'verified', separate_panel=True,
                source_samples=coverage, median_offset_px=offsets, outline_differences=differences)


def audit_final_png(path, scans, dpi, *, check_foldout=False, separate_part=None):
    """Read the actual exported PNG. Missing registration or weak paper evidence abstains."""
    with Image.open(path) as output:
        ppm = dpi / 25.4
        if 'A' not in output.getbands() or not .1 < ppm < 160:
            audit = {'status': 'unmeasured', 'reason': 'no alpha outline or usable resolution'}
            if check_foldout:
                audit['foldout_measured'] = False
            if separate_part:
                audit['separate_panel'] = True
            return audit
        if separate_part:
            return audit_separate_panel(output, scans, dpi, separate_part)
        alpha = np.asarray(output.getchannel('A'))
        samples = probes(alpha, ppm)
        detector = cv.SIFT_create(nfeatures=4500)
        final_features = features(output, detector)
        final_gray = np.asarray(output.convert('L'))
    observations = [[] for _ in samples]
    missing_paper = []
    foldout_measured = False
    for name in dict.fromkeys(scans):
        try:
            with Image.open(name) as source:
                plane = registered_plane(final_features, features(source, detector))
                if plane is None:
                    continue
                if check_foldout:
                    measured = foldout_missing_paper(source, plane, alpha, ppm)
                    if measured is not None:
                        foldout_measured = True
                        missing_paper.extend(measured)
                for sample, readings in zip(samples, observations):
                    reading = observe(source, plane, final_gray, sample, ppm)
                    if reading is not None:
                        readings.append(dict(scan=Path(name).name, **reading))
        except (OSError, ValueError, cv.error):
            continue
    findings, minor = [], []
    coverage = dict.fromkeys(('top', 'right', 'bottom', 'left'), 0)
    candidates = 0
    recess_count = confirmed = 0
    for sample, readings in zip(samples, observations):
        if readings:
            coverage[sample['side']] += 1
        jump = sample['jump']
        if not jump:
            continue
        if 'recess' in sample:
            recess_count += 1
            if readings and all(r['matches'] for r in readings):
                confirmed += 1
            elif readings:
                loss = min(r['loss_px'] for r in readings)
                if loss >= max(2., .20 * ppm):
                    missing_paper.append(dict(side=sample['side'], point_px=sample['point'],
                                              depth_mm=round(loss / ppm, 2), sources=readings))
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
    status = 'contradicted' if findings else ('no_step' if candidates + recess_count == 0 else 'unconfirmed')
    if (minor or confirmed) and len(minor) == candidates and confirmed == recess_count:
        status = 'within_tolerance'
    if not any(coverage.values()):
        status = 'unmeasured'
    audit = dict(status=status, candidate_steps=candidates, source_samples=coverage, findings=findings, minor_steps=minor)
    if recess_count:
        audit.update(candidate_recesses=recess_count, confirmed_recesses=confirmed)
    if check_foldout:
        audit['foldout_measured'] = foldout_measured
    if missing_paper:
        audit.update(status='contradicted', missing_paper=missing_paper)
    return audit


def record_audit(result, audit, keep):
    """Only reopen an automatic decision on measured contradictory evidence."""
    result['maxi_final_edge_audit'] = audit
    if keep:
        return
    if audit.get('separate_panel') and audit['status'] == 'unmeasured':
        result['why'].append(f"the saved paper outline could not be verified against the raw scan: {audit['reason']}")
    elif audit.get('foldout_measured') is False:
        result['why'].append('the saved folded cover outline could not be verified against the raw scan')
    elif audit['status'] != 'contradicted':
        return
    for missing in audit.get('missing_paper', []):
        result['why'].append(f"the final {missing['side']} cut removes {missing['depth_mm']:g} mm "
                             "of paper inside a straight edge measured in the raw scan")
    for side, kind in sorted({(note['side'], note['kind']) for note in audit.get('outline_differences', [])}):
        difference = 'cuts into the paper' if kind == 'missing_paper' else 'retains material beyond the paper edge'
        result['why'].append(f'the final {side} cut {difference} compared with the raw scan')
    for finding in audit.get('findings', []):
        x, y = finding['point_px']
        size = abs(finding['cut_jump_px'])
        result['why'].append(f"the final {finding['side']} edge steps {size:g} px at ({x}, {y}); "
                             "the matched raw paper edge continues across that point")
    if result['verdict'] == 'GOOD':
        result['verdict'] = 'DOUBT'
        if 'keep' not in result['choices']:
            result['choices'].append('keep')


def print_crossings(image, path, dpi):
    """Locate strong artwork that continues across a proposed rectangular cut."""
    ppm = dpi/25.4
    if not 6 <= ppm <= 75:
        return []
    maximum = np.iinfo(image.dtype).max
    rgb = cv.cvtColor(cv.convertScaleAbs(image, alpha=255/maximum), cv.COLOR_BGR2RGB)
    detector = cv.SIFT_create(nfeatures=4500)
    final = features(Image.fromarray(rgb), detector)
    hits = []
    with Image.open(path) as source:
        short, long = sorted(dimension/ppm for dimension in source.size)
        if short > 150 or long > 180:
            return []
        plane = registered_plane(final, features(source, detector))
        if plane is None:
            return []
        reach = round(2.4*ppm)
        for turn, name in enumerate(('top','right','bottom','left')):
            view = np.rot90(image, turn)
            height, width = view.shape[:2]
            margin = round(.10*width)
            orient = quarter_turn_matrix((height, width), 90*turn)
            shift = np.float64([[1, 0, margin], [0, 1, -reach], [0, 0, 1]])
            raw = source_patch(source, plane @ orient @ shift, width-2*margin, 2*reach+1)
            if raw is None:
                continue
            # Read small tiles independently along each side. Halftone and
            # linework need to extend into both bands, across the cut.
            tiles = np.array_split(raw, 18, axis=1)
            crossings = []
            for i, patch in enumerate(tiles):
                lab = cv.cvtColor(patch, cv.COLOR_RGB2LAB).astype(np.float32)
                gray = lab[:, :, 0]
                soft = cv.GaussianBlur(lab, (0, 0), max(.7, .07*ppm))
                transition = np.linalg.norm(np.diff(soft, axis=0), axis=2)
                center = max(2, round(.18*ppm))
                across_cut = np.mean(transition[reach-center:reach+center], axis=1)
                # A continuous step would indicate an actual edge or a fold.
                if across_cut.max() > 5.0:
                    continue
                ink = np.abs(gray-cv.GaussianBlur(gray, (0, 0), max(.9, .083*ppm)))
                outer, inner = ink[:reach-center], ink[reach+center:]
                energy = [float(np.percentile(band, 80)) for band in (outer, inner)]
                if min(energy) >= 1.8 and max(energy) <= 3.2*min(energy):
                    crossings.append(i)
            if len(crossings) >= 5 and (crossings[-1]-crossings[0]) >= 7:
                hits.append(name)
    return hits


def audit_saved_cut(path, scans, dpi):
    """Read-only check after the last repair, independent of the original fitted mask."""
    from scan_paper_border_review import verify_and_repair
    from scan_paper_face_confirmation import confirm_reported_paper_edges

    report = verify_and_repair(path, scans, dpi, allow_repair=False, printed_face='cd-maxi')
    report = confirm_reported_paper_edges(path, scans, dpi, report, maxi=True)
    evidence = dict(method='registered_final_png', paper=report,
                    source_samples=report.get('source_samples', {}))
    # A low-contrast edge may have no gradient samples. Accept the second
    # measurement only if it covers the complete sampled length of that edge.
    def supported(side):
        if evidence['source_samples'].get(side, 0) > 0:
            return True
        length = report.get('side_lengths', {}).get(side, 0)
        for section in report.get('confirmed_sections', ()):
            if section['side'] != side or section.get('coverage', 0) < .99:
                continue
            start, end = section['span_px']
            if length > 0 and start <= .01*length and end >= .99*length:
                return True
        return False

    if report['status'] != 'verified' or not all(map(supported, ('top','right','bottom','left'))):
        return dict(evidence, status=report['status'] if report['status']!='verified' else 'unmeasured',
                    reason='the TIFF does not confirm all four edges after repair.')
    # Also look for short steps and local recesses that broad side profiles could miss.
    with Image.open(path) as output:
        if 'A' not in output.getbands():
            # A rectangular RGB export has no transparent cut-outs.
            return dict(evidence, status='verified', steps=dict(status='rectangular'))
        candidates = [s for s in probes(np.asarray(output.getchannel('A')), dpi/25.4) if s['jump']]
    if not candidates:
        return dict(evidence, status='verified', steps=dict(status='no_step', candidate_steps=0))
    steps = audit_final_png(path, scans, dpi)
    evidence['steps'] = steps
    if steps['status'] == 'contradicted':
        return dict(evidence, status='contradicted', reason='the scan contradicts the saved edge.')
    if steps['status'] != 'within_tolerance':
        return dict(evidence, status='unmeasured', reason='a step in the saved outline could not be verified.')
    return dict(evidence, status='verified')
