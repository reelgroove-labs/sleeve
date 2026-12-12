#!/usr/bin/env python3
"""Opened CD card on coloured paper (CD only; vinyl does not use this).

A maxi single is a folded card: front and tracklist panel are attached. When closed, the flap of the front sticks
out behind the tracklist panel. Opened on coloured paper the tracklist panel is free, with the notches visible; the
front may run off the glass (owner, 3 Dec, Everything and Hail). Facts:
1. the paper: one plain, coloured area along the edge of the glass scan (the lid itself has no colour);
2. the fold: where the Discogs sleeve photo ends on this scan, at the straight transition in the print there;
3. the edge: the border between card and paper, measured across the outline. The shadow on the paper is not part of
the card.
Without coloured paper or without a fold: None, and everything stays as it was. (Claude, 3 Dec 2026)"""
import os, sys
import cv2, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
CHROMA_MIN = 8.0       # OpenCV Lab: paper has colour, the lid does not
RING_MIN = .25         # part of the scan edge that the paper covers
LEAF_MM = ((115, 142), (112, 130))   # size of one CD panel
FOLD_MM = 1.5          # how far from the edge of the sleeve photo the fold is searched
CREASE_MM = 4.0        # without a step in the print: how far from that edge the crease of the fold is searched
CREASE_WIDTH_MM = .34  # the crease is a dark line narrower than this on each side (R U Kiddin' Me: 2 mm from the photo edge)


def matching_front(small, photos, scale, ppm):
    """Find a maxi front whose right edge meets a separately matched panel."""
    from scan_discogs import matches

    panels = {}
    for count, index, matrix, coverage in matches(small, photos, with_coverage=True):
        if count < 50 or coverage < .08 or np.hypot(*matrix[0, :2]) <= .05:
            continue
        h, w = photos[index].shape[:2]
        corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        panels[index] = cv2.transform(corners[None], cv2.invertAffineTransform(matrix))[0] / scale
    front = panels.pop(0, None)
    if front is None:
        return None
    width, height = np.linalg.norm(np.diff(front[:3], axis=0), axis=1) / ppm
    if not (149 <= width <= 173 and 114 <= height <= 129):
        return None
    fold = front[[1, 2]]
    dx, dy = fold[1] - fold[0]
    for panel in panels.values():
        x, y = panel.mean(axis=0) - fold[0]
        if dx * y - dy * x >= 0:
            continue  # another image of the right-hand panel must lie beyond the fold
        for i in range(4):
            edge = panel[[i, (i + 1) % 4]]
            if min(np.linalg.norm(edge - fold, axis=1).max(),
                   np.linalg.norm(edge[::-1] - fold, axis=1).max()) <= 2.5 * ppm:
                return front
    return None


def cover_corners(matrix, photo):
    """Project the upright reference onto the scanner glass."""
    h, w = photo.shape[:2]
    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    return cv2.transform(corners[None], cv2.invertAffineTransform(matrix))[0]


def panel_extent(corners, shape, ppm):
    """Locate the glass boundary in the direction in which the card opens."""
    axis = corners[1] - corners[0]
    width = np.linalg.norm(axis) / ppm
    height = np.linalg.norm(corners[2] - corners[1]) / ppm
    axis /= np.linalg.norm(axis)
    normal = np.float32((-axis[1], axis[0]))
    extent = []
    for end in (corners[1] + 8 * ppm * normal, corners[2] - 8 * ppm * normal):
        for direction in (-1, 1):
            delta = direction * axis
            boundary = np.where(delta > 0, np.array(shape[1::-1]) - 1, 0)
            distances = np.divide(boundary - end, delta, out=np.full(2, np.inf), where=abs(delta) > .001)
            extent.append(float(min(distances) / ppm))
    return width, height, min(extent[::2]), min(extent[1::2])


def open_maxi_part(corners, shape, ppm):
    """Which leaf is complete when a folded CD card is larger than the glass?"""
    width, height, before, after = panel_extent(corners, shape, ppm)
    if not (123 <= width <= 173 and 113 <= height <= 130):
        return None
    if before >= max(150, width + 1) and 25 <= after < 145:
        return 'front'
    if 29 <= before <= width - 3 and after >= 123:
        return 'insert'
    return None


def open_maxi_reference(corners, ppm, paper_height):
    """Use the paper height when the picture is shorter or taller than the measured card."""
    direction = corners[2] - corners[1]
    height = np.linalg.norm(direction) / ppm
    missing = paper_height - height
    if 106 <= height <= 136 and not 113 <= height <= 130 and 114 <= paper_height <= 128 and abs(missing) <= 13:
        corners = corners.copy()
        offset = direction * (missing / (2 * height))
        corners[:2] -= offset
        corners[2:] += offset
    return corners


def reverse_spread(paths):
    """Confirm two complementary scans of the back of an unfolded card."""
    import tempfile
    from scan_cd import card_box_on_glass
    import scan_slots as slots

    with tempfile.TemporaryDirectory() as work:
        images = [slots.small(path, work) for path in paths]
    if any(image is None for image in images):
        return False
    first, second = [slots.features(image) for image in images]
    count, shift, angle = slots.link(second, first)
    transform = slots.LINKS.pop((id(second), id(first)), None)
    if transform is None or count < 80 or not 20 <= shift <= 100 or angle > 5:
        return False
    boxes = [card_box_on_glass(image, slots.PXMM) for image in images]
    if any(box is None or not 110 <= box[1] <= 133 for box in boxes):
        return False
    axis = int(images[0].shape[0] > images[0].shape[1])
    limits = []
    for image, box in zip(images, boxes):
        length = image.shape[1 - axis]
        start, end = box[2][axis], box[2][axis + 2]
        clearance = np.array([start, length - 1 - end]) / slots.PXMM
        if not (clearance.min() <= 3 < clearance.max()):
            return False
        limits.append(int(clearance.argmin()))
    if limits[0] == limits[1]:
        return False
    left, top, right, bottom = boxes[1][2]
    projected = cv2.transform(np.float32([[[left, top], [right, top], [right, bottom], [left, bottom]]]),
                              transform)[0, :, axis]
    begin = min(boxes[0][2][axis], projected.min())
    end = max(boxes[0][2][axis + 2], projected.max())
    return 258 <= (end - begin) / slots.PXMM <= 313


def measure_pale_spread_edge(edge, contrast, measured, reliable, left, right, body, pad, ppm):
    """Trace a faint paper lip through a pale patch, calibrated against print on both sides."""
    from scan_cd_maxi_edge import paper_ridge

    wing = round(10 * ppm)
    start, stop = max(body, left - wing), min(len(measured) - body, right + wing + 1)
    flank = max(3, round(3 * ppm))
    if left - start < flank or stop - right - 1 < flank:
        return False
    # The scanner can show a narrow light ridge even when the background
    # and paper match. Locate it independently of deeper, darker artwork.
    radius = round(1.6 * ppm)
    band = edge[:, start:stop].transpose(1, 0, 2)
    line = paper_ridge(band, ppm, True, window=(pad - radius, pad + radius + 1))
    if line is None:
        return False
    xs = np.arange(start, stop)
    ridge = np.polyval(line, xs - start)
    rows = measured[xs].astype(int)
    step = max(1, round(.20 * ppm))
    rise = contrast[np.minimum(rows + step, len(edge) - 1), xs] - contrast[np.maximum(rows - step, 0), xs]
    offsets = measured[xs] - ridge
    clear = reliable[xs] & (rise >= 12) & (np.abs(offsets) <= .45 * ppm)
    anchors = []
    for side in (slice(0, flank), slice(-flank, None)):
        samples = offsets[side][clear[side]]
        if len(samples) < .7 * flank:
            return False
        anchors.append(np.median(samples))
    if abs(anchors[0] - anchors[1]) > .20 * ppm:
        return False
    # Join the actual measurements at the ends. Near the pale patch an
    # apparently reliable contrast crossing can lie on the print.
    fitted = ridge + np.interp(xs, [start, stop - 1], anchors)
    replace = ~reliable[xs] | (np.abs(measured[xs] - fitted) > .15 * ppm)
    measured[xs[replace]] = fitted[replace]
    reliable[xs[replace]] = True
    return True


def reverse_spread_recess(edge, pad, ppm, *, corner_width=None):
    """Trace the continuous paper edge through an unfolded corner."""
    lab = cv2.cvtColor(np.ascontiguousarray(edge), cv2.COLOR_BGR2LAB).astype(np.float32)
    smooth = cv2.GaussianBlur(lab, (0, 0), .20 * ppm, sigmaY=.08 * ppm)
    lid = np.median(smooth[:pad // 2], axis=0)
    contrast = np.linalg.norm(smooth - lid, axis=2)
    # A paper edge separates a clean interval on the glass from a sustained
    # change below it. A few dark dust pixels above it are not a second edge.
    changed = contrast >= 11
    run = max(3, round(.85 * ppm))
    sustained = np.lib.stride_tricks.sliding_window_view(changed, run, axis=0).all(axis=2)
    reliable = sustained.any(axis=0)
    x = np.arange(edge.shape[1])
    measured = sustained.argmax(axis=0).astype(np.float32)
    if corner_width is not None:
        # A pale patch can hide the edge while darker print farther inside
        # gives a false crossing. The straight body must stay near the
        # independently fitted rectangular crop.
        body = (x >= corner_width) & (x < len(x) - corner_width)
        reliable &= ~body | (abs(measured - pad) <= 1.2 * ppm)
    points = np.r_[-1, x[reliable], len(x)]
    gaps = np.diff(points) - 1
    for i in np.flatnonzero(gaps > 1.5 * ppm):
        left, right = points[i:i+2]
        if (corner_width is None or left < corner_width or right >= len(x) - corner_width
                or gaps[i] > 28 * ppm):
            raise ValueError('The recess of the unfolded card has no continuous paper edge')
        if reliable[left+1:right].all():
            continue
        if measure_pale_spread_edge(edge, contrast, measured, reliable, left, right, corner_width, pad, ppm):
            continue
        # Compare stretches of paper on both sides of the gap. A station
        # at the edge of the pale patch can still land on the print.
        look = round(6 * ppm)
        before = slice(max(corner_width, left - look + 1), left + 1)
        after = slice(right, min(len(x) - corner_width, right + look))
        anchors = []
        for interval in (before, after):
            valid = reliable[interval]
            if np.count_nonzero(valid) < 2 * ppm:
                raise ValueError('The pale paper edge has too few measurements beside it')
            values = measured[interval][valid]
            if np.ptp(np.percentile(values, [10, 90])) > .30 * ppm:
                raise ValueError('The paper edge beside the pale patch is ambiguous')
            anchor = np.median(values)
            anchors.append(anchor)
            reliable[interval] &= abs(measured[interval] - anchor) <= .5 * ppm
        if abs(anchors[0] - anchors[1]) > .7 * ppm:
            raise ValueError('The measured paper edges disagree across the pale patch')
    if reliable.mean() < .90 or np.max(np.diff(np.r_[-1, x[reliable], len(x)]) - 1) > 28 * ppm:
        raise ValueError('The recess of the unfolded card has no continuous paper edge')
    profile = np.interp(x, x[reliable], measured[reliable]).astype(np.float32)
    half = max(2, round(1.20 * ppm))
    neighbours = np.lib.stride_tricks.sliding_window_view(np.pad(profile, half, mode='edge'), 2 * half + 1)
    profile = np.median(neighbours, axis=1)
    if corner_width is not None:
        # A longer median on the straight body rejects short excursions
        # onto pale print. Blend it in past the measured corner shoulders.
        half = round(4 * ppm)
        body_neighbours = np.lib.stride_tricks.sliding_window_view(
            np.pad(profile, half, mode='edge'), 2 * half + 1)
        body_profile = np.median(body_neighbours, axis=1)
        distance = np.minimum(x, len(x) - 1 - x) - corner_width
        weight = np.clip(distance / half, 0, 1)
        profile = (profile + weight * (body_profile - profile)).astype(np.float32)
    profile = cv2.GaussianBlur(profile[None], (0, 0), .25 * ppm)[0]
    return np.maximum(0, profile - pad + .50 * ppm)


def crop_reverse_spread(path, dpi):
    """Measure the four edges of the merged paper, keeping its end recesses."""
    from jewelcase_uitsnijden import paper_geometry
    from scan_cd import card_box_on_glass

    scan = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if scan is None or scan.ndim != 3 or scan.shape[2] != 4 or scan.dtype != np.uint8 or not dpi:
        raise ValueError('The merged paper could not be opened')
    ppm = dpi / 25.4
    paper = scan[:, :, :3].copy()
    paper[scan[:, :, 3] < 240] = 246
    scale = min(1., 1700 / max(paper.shape[:2]))
    preview = cv2.resize(paper, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    model = card_box_on_glass(preview, ppm * scale)
    if model is None:
        raise ValueError('The outline of the merged paper could not be measured')
    length, short, (x0, y0, x1, y1), _, angle = model
    if not (258 <= length <= 313 and 112 <= short <= 132):
        raise ValueError('The measured outline is outside the size of an unfolded CD card')
    dimensions = (short, length) if y1 - y0 > x1 - x0 else (length, short)
    corners = cv2.boxPoints((((x0 + x1) / 2, (y0 + y1) / 2), tuple(v * ppm * scale for v in dimensions), angle))
    corners = np.roll(corners, -int(np.argmin(corners.sum(axis=1))), axis=0)
    if corners[1, 0] < corners[-1, 0]:
        corners = corners[[0, 3, 2, 1]]
    coarse = corners / scale
    try:
        matrix, (width, height), _ = paper_geometry(paper, dpi, .5, coarse=coarse)
    except ValueError:
        matrix, (width, height), _ = paper_geometry(paper, dpi, .5, coarse=coarse, edge_fit=quiet_paper_edge)
    size_mm = sorted((width / ppm, height / ppm))
    if abs(size_mm[0] - short) > 3 or abs(size_mm[1] - length) > 3:
        raise ValueError('The four fine edge measurements disagree with the paper outline')
    crop = cv2.warpPerspective(scan, matrix, (width, height), flags=cv2.INTER_CUBIC)

    # The long sides can have recesses near the ends. Measure them on a
    # preview of the same warp to avoid buffering the full image again.
    edge_scale = min(1., 10 / ppm)
    edge_ppm = ppm * edge_scale
    pad = round(4 * edge_ppm)
    edge_width, edge_height = round(width * edge_scale), round(height * edge_scale)
    edge_matrix = np.array([[edge_scale, 0, pad], [0, edge_scale, pad], [0, 0, 1]]) @ matrix
    view = cv2.warpPerspective(paper, edge_matrix, (edge_width + 2 * pad, edge_height + 2 * pad))
    portrait = height > width
    if portrait:
        view = cv2.transpose(view)
    alpha = crop[:, :, 3].T if portrait else crop[:, :, 3]
    for band, matte in ((view, alpha), (view[::-1], alpha[::-1])):
        limit = round(42 * edge_ppm)
        edge = band[:3 * pad, pad:-pad]
        left = reverse_spread_recess(edge[:, :limit], pad, edge_ppm)
        right = reverse_spread_recess(edge[:, -limit:], pad, edge_ppm)
        # A recess that reaches the end of the corner probe needs a
        # continuous profile across the side, without a splice at 42 mm.
        if max(left[-1], right[0]) / edge_scale >= 1:
            profiles = [(matte, reverse_spread_recess(edge, pad, edge_ppm, corner_width=limit))]
        else:
            native_size = round(limit / edge_scale)
            profiles = [(matte[:, :native_size], left), (matte[:, -native_size:], right)]
        for region, depth in profiles:
            positions = np.arange(region.shape[1]) * edge_scale
            native = np.interp(positions, np.arange(len(depth)), depth) / edge_scale
            for col in np.flatnonzero(native >= 1):
                region[:round(native[col]), col] = 0
    return crop


def sticker_case_format(long_mm, short_mm):
    """A full glass scan or a scan trimmed around a closed CD case."""
    return short_mm >= 180 or (130 <= long_mm <= 181 and 115 <= short_mm <= 150)


def sticker_circle(image, ppm):
    """Locate a round sticker, with the blue channel for white paper on warm artwork."""
    from scan_sticker import find_circle

    for view in (image, cv2.cvtColor(image[:, :, 0], cv2.COLOR_GRAY2BGR)):
        circle = find_circle(view)
        if circle is not None and circle[0] >= .72 and 27 <= 2 * circle[3] / ppm <= 63:
            return circle
    return None


def round_sticker_on_cover(small, corners, photo, ppm):
    """Confirm a small closed circle on a case scan, absent from the reference artwork."""
    width, height = np.rint(np.linalg.norm(np.diff(corners[:3], axis=0), axis=1)).astype(int)
    if not (110 <= width / ppm <= 176 and 108 <= height / ppm <= 135
            and np.all(corners >= 0) and np.all(corners < small.shape[1::-1])):
        return None
    transform = cv2.getAffineTransform(corners[:3], np.float32([[0, 0], [width, 0], [width, height]]))
    circle = sticker_circle(cv2.warpAffine(small, transform, (width, height)), ppm)
    if circle is None:
        return None
    support, x, y, radius = circle
    if min(x, y, width - x, height - y) < radius:
        return None
    other = sticker_circle(cv2.resize(photo, (width, height), interpolation=cv2.INTER_AREA), ppm)
    if other is not None and np.linalg.norm(np.asarray(other[1:]) - (x, y, radius)) <= 2 * ppm:
        return None
    centre = cv2.transform(np.float32([[[x, y]]]), cv2.invertAffineTransform(transform))[0, 0]
    return (support, *centre, radius)


def sticker_ellipse_distance(x, y, ellipse):
    """Normalized distance to the edge of a measured ellipse."""
    (cx, cy), (width, height), tilt = ellipse
    theta = np.deg2rad(tilt)
    c, s = np.cos(theta), np.sin(theta)
    dx, dy = x - cx, y - cy
    return np.hypot((c * dx + s * dy) / (width / 2), (-s * dx + c * dy) / (height / 2))


def refine_sticker_edge(scan, x, y, radius, ppm):
    """Measure the real edge at scan resolution and keep the crop inside it."""
    search = max(4, round(1.2 * ppm))
    half = max(2, round(.21 * ppm))
    extent = radius + search + half + 4
    left, top = int(np.floor(x - extent)), int(np.floor(y - extent))
    right, bottom = int(np.ceil(x + extent)), int(np.ceil(y + extent))
    if left < 0 or top < 0 or right > scan.shape[1] or bottom > scan.shape[0]:
        return None
    source = scan[top:bottom, left:right]
    x, y = x - left, y - top
    angles = np.linspace(0, 2 * np.pi, 1440, endpoint=False)
    dx, dy = np.cos(angles), np.sin(angles)
    distances = radius + np.arange(-search - half - 1, search + half + 2)
    xs = (x + dx[:, None] * distances).astype(np.float32)
    ys = (y + dy[:, None] * distances).astype(np.float32)
    lab = cv2.cvtColor(source, cv2.COLOR_BGR2LAB).astype(np.float32)
    polar = cv2.remap(lab, xs, ys, cv2.INTER_LINEAR)
    polar = cv2.GaussianBlur(np.concatenate((polar[-6:], polar, polar[:6])), (5, 9), 1, 1.8)[6:-6]
    strengths = np.linalg.norm(polar[:, 2 * half:] - polar[:, :-2 * half], axis=2)
    xs, ys = xs[:, half:-half], ys[:, half:-half]
    rows = np.arange(len(angles))

    def candidates(score):
        index = score.argmax(axis=1)
        points = np.column_stack((xs[rows, index], ys[rows, index]))
        measured = (score[rows, index] > 8) & (index > 0) & (index < score.shape[1] - 1)
        return points, measured

    points, seen = candidates(strengths)
    if seen.mean() < .72:
        return None
    ellipse = None
    for _ in range(3):
        ellipse = cv2.fitEllipseDirect(points[seen])
        short = min(ellipse[1]) / 2
        residual = (sticker_ellipse_distance(*points.T, ellipse) - 1) * short
        tolerance = max(.105 * ppm, 2.7 * np.median(np.abs(residual[seen])))
        seen &= np.abs(residual) < tolerance
        if seen.mean() < .70:
            return None

    # Ignore stronger case detail farther out when a nearby transition
    # follows the fitted edge all the way around.
    short = min(ellipse[1]) / 2
    near = abs(sticker_ellipse_distance(xs, ys, ellipse) - 1) * short <= .30 * ppm
    points, seen = candidates(np.where(near, strengths, 0))
    if seen.mean() < .75:
        return None
    ellipse = cv2.fitEllipseDirect(points[seen])
    short, long = sorted(ellipse[1])
    if not (.94 <= short / long and abs((short + long) / 4 - radius) < .7 * ppm):
        return None
    residual = (sticker_ellipse_distance(*points.T, ellipse) - 1) * (short / 2)
    seen &= abs(residual) <= .15 * ppm
    if seen.mean() < .75 or np.count_nonzero(seen.reshape(12, -1).mean(axis=1) >= .45) < 11:
        return None

    inset = .10 * ppm - min(0, np.quantile(residual[seen], .10))
    yy, xx = np.mgrid[:source.shape[0], :source.shape[1]].astype(np.float32)
    signed = (1 - sticker_ellipse_distance(xx, yy, ellipse)) * (short / 2)
    alpha = np.rint(np.clip(signed - inset + .5, 0, 1) * 255).astype(np.uint8)
    iy, ix = np.nonzero(alpha)
    ys = slice(iy.min(), iy.max() + 1)
    xs = slice(ix.min(), ix.max() + 1)
    crop = np.dstack((source[ys, xs], alpha[ys, xs]))
    return crop, float(seen.mean()), (short + long) / (4 * ppm)


def crop_round_sticker(path, cover, dpi):
    """Use a cover match to find the sticker, then measure its rim on the source pixels."""
    from scan_discogs import matches

    scan = cv2.imread(path, cv2.IMREAD_COLOR)
    if scan is None or not sticker_case_format(*sorted((p * 25.4 / dpi for p in scan.shape[:2]), reverse=True)):
        return None
    scale = min(1.0, 1600 / max(scan.shape[:2]))
    small = cv2.resize(scan, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ppm = dpi * scale / 25.4
    hits = matches(small, [cover])
    if not hits or hits[0][0] < 60:
        return None
    circle = round_sticker_on_cover(small, cover_corners(hits[0][2], cover), cover, ppm)
    if circle is None:
        return None
    _, x, y, radius = circle
    crop = refine_sticker_edge(scan, x / scale, y / scale, radius / scale, dpi / 25.4)
    if crop is None:
        raise ValueError('the sticker was located on the cover, but its edge could not be measured')
    return crop


def sticker_schedule_turn(image):
    """Use a column of dated lines to confirm a sticker's direction and fine angle."""
    from datetime import date
    import re
    from scan_disc_baseline import fast_vision_rows, straight_ink_angle

    date_line = re.compile(r'^\s*(\d{1,2})[./-](\d{1,2})[./-](\d{4}|\d{2})\s+([^\W\d_].*)')
    grey = cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2GRAY)
    visible = image[:, :, 3] >= 240
    paper = np.median(grey[visible])
    grey[~visible] = round(paper)
    candidates = []
    rotations = (None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_COUNTERCLOCKWISE)
    for quarter, turn in enumerate(rotations):
        view = cv2.rotate(grey, turn) if turn is not None else grey
        h, w = view.shape
        rows = fast_vision_rows(view, timeout=4)
        if rows is None:
            return None
        ink = 255 - view if paper < 128 else view
        angles = {}
        for row in rows:
            try:
                _, text, quad = row.split('\t')
                match = date_line.match(text)
                if match is None or sum(c.isalpha() for c in match[4]) < 3:
                    continue
                day, month, year = (int(s) for s in match.groups()[:3])
                when = date(year + 2000 if year < 100 else year, month, day)
                points = [tuple(map(float, s.split(','))) for s in quad.split(';')]
                xs, ys = zip(*points)
                if len(xs) != 4 or not all(0 <= v <= 1 for v in (*xs, *ys)):
                    continue
            except ValueError:
                continue
            box = (round(min(xs) * w), round((1 - max(ys)) * h),
                   round(max(xs) * w), round((1 - min(ys)) * h))
            angle = straight_ink_angle(ink, box, .005)
            if angle is not None:
                angles[when] = angle, text
        if len(angles) < 3:
            continue
        mid = np.median([angle for angle, _ in angles.values()])
        agreed = [(angle, text) for angle, text in angles.values() if abs(angle - mid) <= .55]
        if len(agreed) >= max(3, .75 * len(angles)):
            rotation = (90 * quarter - np.median([angle for angle, _ in agreed])) % 360
            candidates.append((round(float(rotation), 2) % 360, [text for _, text in agreed]))
    return candidates[0] if len(candidates) == 1 else None


def quiet_paper_edge(band, ppm, *, try_normal=True):
    """Find a long, low-contrast edge of white or lightly printed stock on a scanner lid."""
    from jewelcase_uitsnijden import fit_edge

    if try_normal:
        try:
            return fit_edge(band, ppm)
        except ValueError:
            pass
    chunks = np.array_split(band[:, round(7 * ppm):-round(7 * ppm)], 15, axis=1)
    profiles = np.stack([np.median(part, axis=1) for part in chunks]).astype(np.float32)
    smooth = cv2.GaussianBlur(profiles.transpose(1, 0, 2), (1, 0), sigmaX=.8, sigmaY=.8)
    gradient = np.linalg.norm(np.gradient(smooth, axis=0), axis=2)
    radius = max(1, round(.16 * ppm))
    peaks = cv2.dilate(gradient, np.ones((2 * radius + 1, 1), np.uint8))
    # A faint contrast change must recur on several separated parts of the same straight edge.
    step = (band.shape[1] - 2 * round(7 * ppm)) / 15
    for threshold, min_patches, limit_mm in ((2.2, 7, None), (.50, 9, .85)):
        support = (gradient >= threshold) & (gradient == peaks)
        coverage = cv2.dilate(support.astype(np.uint8), np.ones((2 * radius + 1, 1), np.uint8))
        support_count = coverage.sum(axis=1)
        positions = np.flatnonzero(support_count >= min_patches)
        positions = positions[(positions > 2 * radius) & (positions < len(band) - 2 * radius)]
        if limit_mm is not None:
            # Faint edges need tighter position and stronger agreement. Some
            # white-on-white scanners show the shoulder of the paper only.
            positions = positions[abs(positions - len(band) / 2) <= limit_mm * ppm]
        for position in positions:
            if support_count[position] < support_count[position:position + radius + 1].max():
                continue
            rows, columns = np.nonzero(support[position - radius:position + radius + 1])
            if len(np.unique(columns)) < min_patches or np.ptp(columns) < 8:
                continue
            points = np.column_stack((round(7 * ppm) + step * (columns + .5), rows + position - radius))
            return np.polyfit(*points.T, 1), points
    raise ValueError('The outside edge is only visible on part of the scan')


def fit_insert_fold(band, ppm):
    """Distinguish a dark adjoining leaf from the light face across the fold."""
    line, samples = quiet_paper_edge(band, ppm)
    width = band.shape[1]
    near = max(1, round(.09*ppm))
    strip = max(2, round(.25*ppm))
    forward = round(1.08*ppm)
    xx = np.linspace(.08*width, .92*width, 81).astype(int)
    points = []
    for x in xx:
        center = round(np.polyval(line, x))
        yy = np.arange(max(3*near, center+round(.30*ppm)),
                       min(len(band)-3*near, center+forward)+1)
        if not len(yy):
            continue
        tone = np.median(band[:, x-strip:x+strip+1], axis=(1, 2))
        rise = tone[yy+near]-tone[yy-near]
        y = yy[rise.argmax()]
        # A light gutter followed by a printed rule is already on the
        # insert, so a second dark-to-light transition cannot replace it.
        gap = tone[max(0,center-1):y-2*near]
        gutter = max(2, round(.09*ppm))
        if gap.size >= gutter and np.convolve(gap, np.ones(gutter)/gutter, 'valid').max() >= 165:
            continue
        if rise.max() >= 55 and tone[y-3*near:y-near].mean() < 115 and tone[y+near:y+3*near].mean() > 175:
            points.append((x, y))
    if len(points) < .78*len(xx):
        return line, samples
    points = np.float64(points)
    fold = np.polyfit(*points.T, 1)
    keep = abs(points[:, 1]-np.polyval(fold, points[:, 0])) <= .12*ppm
    if keep.sum() < .75*len(xx) or np.ptp(points[keep, 0]) < .66*width:
        return line, samples
    fold = np.polyfit(*points[keep].T, 1)
    if abs(fold[0]-line[0])*width > .6*ppm:
        return line, samples
    return fold, points[keep]


def printed_flap_edge(band, ppm, detected, *, inset=0):
    """Prefer a continuous paper edge outside ink crossing the proposed cut."""
    slope, offset = detected
    along = np.arange(band.shape[1])
    line = np.rint(slope * along + offset + inset * ppm).astype(int)
    sample = max(2, round(.18 * ppm))
    line = line.clip(2 * sample, len(band) - 2 * sample - 1)
    gray = cv2.cvtColor(band, cv2.COLOR_BGR2GRAY)
    dark = (gray[line - sample, along] < 145) & (gray[line + sample, along] < 145)
    if dark.mean() < .015:
        return detected

    guard = round(7 * ppm)
    patches = np.array_split(band[:, guard:-guard], 15, axis=1)
    profiles = np.stack([np.median(part, axis=1) for part in patches], axis=1).astype(np.float32)
    smooth = cv2.GaussianBlur(profiles, (1, 0), .8)
    change = np.linalg.norm(np.gradient(smooth, axis=0), axis=2)
    radius = max(2, round(.25 * ppm))
    kernel = np.ones((2 * radius + 1, 1), np.uint8)
    peaks = (change >= .65) & (change == cv2.dilate(change, kernel))
    support = cv2.dilate(peaks.astype(np.uint8), kernel).sum(axis=1)
    middle = slope * band.shape[1] / 2 + offset
    positions = np.flatnonzero((support >= 11) & (support == cv2.dilate(
        support.astype(np.float32)[:, None], kernel)[:, 0]))
    for pos in positions:
        if not (2 * radius < pos and (.6 if inset else 1.5) * ppm <= middle - pos <= 9 * ppm):
            continue
        if np.median(smooth[pos-radius:pos+radius+1]) < 215:
            continue
        rows, columns = np.nonzero(peaks[pos-radius:pos+radius+1])
        step = (band.shape[1] - 2 * guard) / 15
        points = np.column_stack((guard + step * (columns + .5), pos - radius + rows))
        if len(np.unique(columns)) >= 11:
            return np.polyfit(*points.T, 1)
    return detected


def fit_flap_edge(band, ppm):
    line, samples = quiet_paper_edge(band, ppm)
    return printed_flap_edge(band, ppm, line, inset=.5), samples


def open_maxi_corners(small, photo, ppm, part, paper_height=0):
    """Find an open leaf on a reduced scan, then pass the four edges to the native cropper."""
    from scan_discogs import matches

    matched = matches(small, [photo], with_coverage=True)
    if not matched or matched[0][0] < 50 or matched[0][3] < .07:
        return None
    reference = open_maxi_reference(cover_corners(matched[0][2], photo), ppm, paper_height)
    width, height, before, after = panel_extent(reference, small.shape, ppm)
    if open_maxi_part(reference, small.shape, ppm) != part:
        return None

    pm = 12.
    fold, top = round(180 * pm), round(8 * pm)
    bottom = round(top + height * pm)
    transform = cv2.getAffineTransform(reference[:3], np.float32(
        [[fold - width * pm, top], [fold, top], [fold, bottom]]))
    view = cv2.warpAffine(small, transform, (fold + round(150 * pm), bottom + top),
                          borderMode=cv2.BORDER_REPLICATE)
    # The edge search is confined to the physical size of the leaf and the visible glass.
    is_front = part == 'front'
    if is_front:
        low = fold - round(min(174, before - 1.5) * pm)
        high = fold - round(max(148, width - 2) * pm)
    else:
        low = fold + round(117 * pm)
        high = fold + round(min(143, after - 1.5) * pm)
    if high - low < 3 * pm:
        return None
    band = view[top:bottom, low:high].transpose(1, 0, 2)
    if not is_front:
        band = band[::-1]
    (slope, intercept), _ = quiet_paper_edge(band, pm)
    if is_front:
        slope, intercept = printed_flap_edge(band, pm, (slope, intercept))
    edge = lambda y: (low + slope * y + intercept if is_front
                      else high - 1 - (slope * y + intercept))

    # Use the physical print-to-fold transition close to the match. The
    # orientation from the reference is kept in the final quadrilateral.
    search = round(3 * pm)
    profile = cv2.cvtColor(view[top:bottom, fold-search:fold+search], cv2.COLOR_BGR2GRAY)
    profile = np.median(profile, axis=0)
    gradient = abs(np.gradient(cv2.GaussianBlur(profile[:, None], (1, 0), .8)[:, 0]))
    central = slice(search - round(2 * pm), search + round(2 * pm) + 1)
    peaks = gradient[central]
    if peaks.max() < .5:
        return None
    crease = fold - round(2 * pm) + int(np.argmax(peaks))
    if is_front:
        left, right = int(round(edge(height * pm / 2))), crease
    else:
        left, right = crease, int(round(edge(height * pm / 2)))
    if right <= left:
        return None

    def horizontal(y, reverse=False):
        pad = round(6 * pm)
        strip = view[y-pad:y+pad+1, left:right]
        if reverse:
            strip = strip[::-1]
        (m, b), _ = quiet_paper_edge(strip, pm)
        shift = -1 if reverse else 1
        return lambda x: y + shift * (m * (x - left) + b - pad)

    upper, lower = horizontal(top), horizontal(bottom, True)
    left_top, left_bottom = (edge(0), edge(bottom - top)) if is_front else (crease, crease)
    right_top, right_bottom = (crease, crease) if is_front else (edge(0), edge(bottom - top))
    corners = np.float32([[left_top, upper(left_top)], [right_top, upper(right_top)],
                          [right_bottom, lower(right_bottom)], [left_bottom, lower(left_bottom)]])
    return cv2.transform(corners[None], cv2.invertAffineTransform(transform))[0]


def measured_notch_shoulder(depth, profile, ppm, band):
    """Refit a stepped diagonal from the scan pixels of the shoulder."""
    end = len(profile)
    level = float(np.median(profile[:end//3]))
    xs = np.flatnonzero((profile >= .23*level) & (profile <= .85*level)
                        & (np.arange(end) >= max(end//2, end-round(5*ppm))))
    if len(xs) < .9*ppm or np.ptp(xs) < 1.1*ppm:
        return None
    samples = profile[xs[0]:xs[-1]+1]
    plateaus = np.diff(np.r_[0, np.flatnonzero(np.diff(samples))+1, len(samples)])
    if plateaus.max() < .30*ppm:
        return None

    center = round(ppm)
    reach = round(.42*ppm)
    first, last = xs[0]-1, xs[-1]+2
    local = cv2.GaussianBlur(band[:, first:last].astype(np.float32), (0, 0), max(.8, .053*ppm))
    strength = np.linalg.norm(np.gradient(local, axis=0), axis=2)
    aim = np.rint(center+depth[xs]-.2*ppm).astype(int)
    window = aim[:, None]+np.arange(-reach, reach+1)
    if window.min() < 1 or window.max() >= len(band)-1:
        return None
    strengths = strength[window, (xs-first)[:, None]]
    peaks = strengths.argmax(axis=1)
    ys = window[np.arange(len(xs)), peaks]-center
    strong = strengths.max(axis=1) >= 1.4
    if strong.sum() < .75*len(xs):
        return None
    xs, ys = xs[strong], ys[strong]
    slope, offset = np.polyfit(xs, ys, 1)
    keep = np.abs(ys-(slope*xs+offset)) <= .19*ppm
    if keep.sum() < .76*len(xs) or np.ptp(xs[keep]) < .8*np.ptp(xs):
        return None
    slope, offset = np.polyfit(xs[keep], ys[keep], 1)
    if not -1.65 <= slope <= -.22:
        return None

    peak = round(level+.30*ppm)
    line = offset+.50*ppm+slope*np.arange(len(depth))
    end_of_shoulder = int(np.ceil(-(offset+.50*ppm)/slope))
    if not end-ppm < end_of_shoulder < end+2*ppm:
        return None
    start = max(end//2, int(np.floor((peak-offset-.50*ppm)/slope)))
    if not end-5*ppm <= start < xs[-1]:
        return None
    return np.r_[np.rint(profile[:start]+.30*ppm),
                 np.rint(np.clip(line[start:], 0, peak))].astype(int)


def notch_depths(depth, ppm, *, min_length=8, band=None):
    """Keep the continuous step at the flap end, excluding transitions in the print."""
    side = depth[:round(.35 * len(depth))]
    ends = np.flatnonzero(side == 0)
    if not len(ends) or not min_length * ppm <= ends[0] <= 40 * ppm:
        raise ValueError('The flap notch does not have a continuous paper edge')
    end = int(ends[0])
    start_depth = side[:end // 3]
    level = np.median(start_depth)
    if np.quantile(abs(start_depth - level), .90) <= .3 * ppm:
        profile = np.minimum(side[:end], level + .10 * ppm)
    else:
        # Rounded outside corners are deeper than the straight run between
        # them and the sloped end of the notch.
        straight = side[round(.18 * end):round(.85 * end)]
        level = np.quantile(straight, .30)
        agreeing = np.flatnonzero(abs(straight - level) <= .34 * ppm)
        if (len(agreeing) < .36 * len(straight) or level < .55 * ppm
                or np.ptp(agreeing) < .31 * len(straight)):
            raise ValueError('The flap notch does not have a consistent depth')
        profile = np.minimum(side[:end], level + .12 * ppm)
        corner = min(round(5 * ppm), end)
        profile[:corner] = side[:corner]
    if band is not None:
        measured = measured_notch_shoulder(depth, profile, ppm, band)
        if measured is not None:
            return measured
    # lid_outline already places its edge 0.2 mm inside the paper.
    inner = np.rint(profile + .30 * ppm).astype(int)
    # Continue a sloping shoulder to the straight crop edge. The inset
    # leaves a residual depth where the detected shoulder meets that edge.
    approach = min(round(1.2 * ppm), end // 3)
    if approach >= 2:
        fall = np.median(profile[-approach:-approach // 2]) - np.median(profile[-approach // 2:])
        if fall >= .15 * ppm:
            slope = fall / (approach / 2)
            tail = np.maximum(0, inner[-1] - slope * np.arange(1, len(depth) - end + 1))
            joined = np.r_[inner, np.rint(tail).astype(int)]
            # Keep the measured silhouette covered while removing short
            # plateaus on the detected diagonal.
            shoulder_start = max(end // 2, end - round(4 * ppm))
            run = joined[shoulder_start:]
            ramp = min(1.5, max(1., slope)) * np.arange(len(run))
            toward_end = np.maximum.accumulate(run + ramp) - ramp
            toward_start = np.maximum.accumulate((run - ramp)[::-1])[::-1] + ramp
            joined[shoulder_start:] = np.rint(np.maximum(toward_end, toward_start)).astype(int)
            return joined
    return np.pad(inner, (0, len(depth) - end))


def crop_open_maxi(path, photos, dpi, part, *, geometry=None):
    """Use matching photos to locate the fold and measure the paper on the scan itself."""
    if not dpi or not photos:
        return None
    from jewelcase_uitsnijden import paper_geometry
    from scan_cd_facts import lid_outline

    scan = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    ppm = dpi / 25.4
    if (scan is None or scan.ndim != 3 or scan.shape[2] != 3
            or scan.dtype not in (np.uint8, np.uint16)
            or min(scan.shape[:2]) < 115 * ppm or max(scan.shape[:2]) < 180 * ppm):
        return None
    maximum = np.iinfo(scan.dtype).max
    scale = min(1.0, 1600 / max(scan.shape[:2]))
    small = cv2.resize(scan, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    small = np.rint(small.astype(np.float32) * (255 / maximum)).astype(np.uint8)
    paired = matching_front(small, photos, scale, ppm) if part == 'front' and len(photos) > 1 else None
    if paired is not None:
        corners = paired
    else:
        mm = ppm * scale
        from scan_cd import card_on_glass
        card = card_on_glass(small, mm)
        long, short = sorted((n / ppm for n in scan.shape[:2]), reverse=True)
        if card is None and not (180 <= long <= 300 and 115 <= short <= 150):
            return None
        if card is not None and not (180 <= max(card) <= 291 and 112 <= min(card) <= 130):
            return None
        # A cropped scan of an open card can miss its overall silhouette.
        # Measure the individual leaf when the cover and fold locate it.
        coarse = open_maxi_corners(small, photos[0], mm, part, min(card) if card else 0)
        if coarse is None:
            return None
        corners = coarse / scale
    pad = round(4 * ppm)
    bounds = np.array(scan.shape[1::-1])
    clearance = round(1.0 * ppm)
    if np.any(corners < clearance) or np.any(corners > bounds - clearance):
        return None
    if paired is not None:
        matrix, (w, h), _ = paper_geometry(scan, dpi, .5, coarse=corners, flap_edge_fit=fit_flap_edge,
                                           preview_border=cv2.BORDER_REPLICATE)
    else:
        matrix, (w, h), _ = paper_geometry(scan, dpi, .5, edge_fit=quiet_paper_edge,
                                           coarse=corners, fold_side=3 if part == 'insert' else None,
                                           fold_edge_fit=fit_insert_fold,
                                           flap_edge_fit=fit_flap_edge if part == 'front' else None,
                                           preview_border=cv2.BORDER_REPLICATE)
    from scan_cd_maxi_edge import recover_open_leaf, worn_fold_width
    matrix, (w, h) = recover_open_leaf(scan, matrix, (w, h), ppm, part == 'front')
    min_w, max_w = (149, 173) if part == 'front' else (122, 138)
    if not (min_w <= w / ppm <= max_w and 114 <= h / ppm <= 129):
        return None
    # A trimmed scan may lack some of the surroundings used by the edge
    # detector. Every pixel of the actual crop must still lie on the source.
    output_corners = np.float32([[[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]]])
    source_corners = cv2.perspectiveTransform(output_corners, np.linalg.inv(matrix))
    if np.any(source_corners < 2) or np.any(source_corners > bounds - 3):
        return None
    if geometry is not None:
        unpadded = matrix.copy()
    matrix[:2] += pad * matrix[2]
    padded = cv2.warpPerspective(scan, matrix, (w + 2 * pad, h + 2 * pad), flags=cv2.INTER_CUBIC,
                                 borderMode=cv2.BORDER_REPLICATE)
    for_edges = np.rint(padded.astype(np.float32) * (255 / maximum)).astype(np.uint8) if maximum > 255 else padded
    edges = lid_outline(for_edges, pad, pad, pad + w, pad + h, ppm)
    if edges is None:
        return None
    if part == 'insert':
        # An insert's two recesses can be shorter than the ones on the
        # outside flap. Both ends still have to agree.
        outer = round(ppm)
        inner = round(4*ppm)
        top_band = for_edges[pad-outer:pad+inner, pad:pad+w][:, ::-1]
        bottom_band = for_edges[pad+h+outer:pad+h-inner:-1, pad:pad+w][:, ::-1]
        top = notch_depths(edges['t'][::-1], ppm, min_length=5, band=top_band)[::-1]
        bottom = notch_depths(edges['b'][::-1], ppm, min_length=5, band=bottom_band)[::-1]
    else:
        top, bottom = (notch_depths(edges[side], ppm) for side in ('t', 'b'))
    if abs(np.count_nonzero(top) - np.count_nonzero(bottom)) > 2 * ppm:
        return None
    rows = np.arange(h)[:, None]
    alpha = ((rows >= top) & (rows < h - bottom)).astype(scan.dtype) * maximum
    if part == 'front':
        reach = round(3 * ppm)
        fold = pad + w - 1
        right_trim = worn_fold_width(for_edges[pad:pad+h, fold-reach:fold+reach+1], ppm)
        w -= right_trim
    if geometry is not None:
        geometry.update(matrix=unpadded, size=(w, h))
    return np.dstack((padded[pad:pad+h, pad:pad+w], alpha[:, :w]))


def sheet_colour(small):
    """Lab colour of the coloured paper along the scan edge, or None."""
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    b = max(4, int(.03 * min(lab.shape[:2])))
    ring = np.concatenate([lab[b:2 * b].reshape(-1, 3), lab[-2 * b:-b].reshape(-1, 3), lab[:, b:2 * b].reshape(-1, 3), lab[:, -2 * b:-b].reshape(-1, 3)])
    col = ring[np.hypot(ring[:, 1] - 128, ring[:, 2] - 128) >= CHROMA_MIN]
    if len(col) < RING_MIN * len(ring):
        return None
    c = np.median(col, 0)
    same = np.abs(ring - c).max(1) < 12
    return c if same.sum() >= RING_MIN * len(ring) else None


def fit(x, y, deg=1):
    """Curve (degree deg) through most points; (coefficients, median deviation)."""
    x, y = np.asarray(x, float), np.asarray(y, float); k = np.isfinite(y)
    for _ in range(8):
        c = np.polyfit(x[k], y[k], deg); r = np.abs(y - np.polyval(c, x)); lim = max(1.0, 2.5 * np.nanmedian(r[k]))
        k = np.isfinite(y) & (np.nan_to_num(r, nan=1e9) < lim)
    return c, float(np.median(r[k]))


def loop(v, sig):
    """Gauss along a closed line."""
    n = int(4 * sig) + 1; g = np.exp(-.5 * (np.arange(-n, n + 1) / sig) ** 2); g /= g.sum()
    return np.convolve(np.r_[v[-n:], v, v[:n]], g, 'valid')


def cover_fold(small, f, photos):
    """(number of quarter turns anticlockwise, fold line (a, b) y = a x + b on the rotated scan), or None. Fact: the
    sleeve photo runs off the scan on one side; the side opposite is the fold."""
    import scan_discogs as D, scan_slots as V
    h, w = small.shape[:2]
    for k, n, M in D.matches(small, photos):
        if k < 40 or not V.real(M):
            continue
        ch, cw = photos[n].shape[:2]
        q = (cv2.invertAffineTransform(M) @ np.float32([[0, 0, 1], [cw, 0, 1], [cw, ch, 1], [0, ch, 1]]).T).T
        for side in range(4):                              # which side of the scan the photo passes
            # rotate the points so that this side is at the bottom
            p, (pw, ph) = q.copy(), (w, h)
            for _ in range(side):
                p = np.stack([p[:, 1], pw - p[:, 0]], 1); pw, ph = ph, pw
            low = p[np.argsort(p[:, 1])]
            if low[2:, 1].min() > ph + .02 * ph and (low[:2, 1] > .1 * ph).all() and (low[:2, 1] < .95 * ph).all():
                e = low[:2][np.argsort(low[:2, 0])] / f
                a = (e[1, 1] - e[0, 1]) / (e[1, 0] - e[0, 0])
                if abs(a) < .1:
                    return side, (a, e[0, 1] - a * e[0, 0]), (e[0, 0], e[1, 0])
    return None


def outline(lab, ct, bg, fa, fb):
    """Smooth outline of the card (n x 2): straight sides as one line, small corners and notches as measured."""
    p = np.stack([loop(ct[:, 0].astype(float), 4), loop(ct[:, 1].astype(float), 4)], 1)
    q = np.r_[p, p[:1]]; s = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
    u = np.arange(0, int(s[-1])).astype(float)
    p = np.stack([np.interp(u, s, q[:, 0]), np.interp(u, s, q[:, 1])], 1); n = len(p)
    t = np.roll(p, -5, 0) - np.roll(p, 5, 0); t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-6)
    nr = np.stack([t[:, 1], -t[:, 0]], 1)
    if cv2.contourArea((p + 3 * nr).astype(np.float32)) < cv2.contourArea(p.astype(np.float32)):
        nr = -nr                                           # points outwards
    off = np.arange(-20, 12.01, .5)
    X, Y = (p[:, :1] + nr[:, :1] * off).astype(np.float32), (p[:, 1:] + nr[:, 1:] * off).astype(np.float32)
    P = np.vstack([cv2.remap(lab, X[i:i + 8000], Y[i:i + 8000], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) for i in range(0, n, 8000)])
    P = cv2.blur(np.vstack([P[-6:], P, P[:6]]), (1, 7))[6:-6]             # average along the edge: removes halftone and fibres
    ins = np.median(P[:, :14], 1)                          # the card itself, 13-20 px inwards
    hit = np.linalg.norm(P - ins[:, None], axis=2) > .4 * np.linalg.norm(bg - ins, axis=1)[:, None]
    hit[:, :14] = False
    d = np.where(hit.any(1), off[np.argmax(hit, 1)], np.nan)
    # a change right where the search starts is the print changing inside the card, not the edge (R U Kiddin' Me
    # insert: dark print up to the left side, there half the points 13 px inwards): no measurement there
    d[d <= off[14]] = np.nan
    e = p + nr * np.nan_to_num(d)[:, None]
    ok = np.isfinite(d)
    fold = np.abs(p[:, 1] - (fa * p[:, 0] + fb)) < 8
    e[fold] = p[fold]; e[fold, 1] = fa * e[fold, 0] + fb; ok |= fold
    # corners: where the direction turns more than 20 degrees over 2 x 60 px (an edge of a few px is not a corner)
    k = 60
    q = np.stack([loop(e[:, 0], 6), loop(e[:, 1], 6)], 1)
    v1, v2 = q - np.roll(q, k, 0), np.roll(q, -k, 0) - q
    turn = np.degrees(np.abs(np.arctan2(v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0], (v1 * v2).sum(1))))
    bend = turn > 20
    st = int(np.argmax(bend)); roll = lambda z: np.roll(z, -st, 0)         # start in a corner
    e, ok, bend, fold = roll(e), roll(ok), roll(bend), roll(fold)
    cuts = np.flatnonzero(np.diff(np.r_[1, bend.astype(int), 1]))
    runs = [(a, b) for a, b in zip(cuts[::2], cuts[1::2])]                 # straight pieces
    long_ = [(a, b) for a, b in runs if b - a > 150]
    if len(long_) < 4:
        return None
    sides = []
    for a, b in long_:
        z, g = e[a:b], ok[a:b]
        c0 = z[0]; ax = z[-1] - z[0]; L = np.hypot(*ax); ax = ax / L; ay = np.array([-ax[1], ax[0]])
        x, y = (z - c0) @ ax, (z - c0) @ ay
        y = np.where(g, y, np.nan)
        c, res = fit(x, y, 1 if fold[a:b].mean() > .5 or b - a < 600 else 2)
        sides.append((a, b, c0, ax, ay, c, L, res))
    out = []
    for i, (a, b, c0, ax, ay, c, L, res) in enumerate(sides):
        xs = np.arange(0, L + 1, 4.0)
        out.append(c0 + xs[:, None] * ax + np.polyval(c, xs)[:, None] * ay)
        a2, b2, c2, ax2, ay2, d2, L2, _ = sides[(i + 1) % len(sides)]
        gap = (a2 - b) % n
        if gap < 2.6 * k:                                  # one normal corner: extend both sides to where they cross
            g1 = np.polyval(np.polyder(c), L); d1 = ax + g1 * ay; p1 = out[-1][-1]
            g2 = np.polyval(np.polyder(d2), 0.0); e2 = ax2 + g2 * ay2; p2 = c2 + np.polyval(d2, 0.0) * ay2
            A = np.array([d1, -e2]).T
            if abs(np.linalg.det(A)) > .3:
                out.append((p1 + np.linalg.solve(A, p2 - p1)[0] * d1)[None])
                continue
        # notch (die-cut): one straight slanted line between two parallel sides, with small rounded corners. The line
        # comes from the middle of the slanted side; the rounding is the one that fits the measured edge best.
        idx = (b - 20 + np.arange(gap + 40)) % n; z = e[idx][ok[idx]]
        l1 = (out[-1][-1], ax + np.polyval(np.polyder(c), L) * ay); l2 = (c2 + np.polyval(d2, 0.0) * ay2, ax2 + np.polyval(np.polyder(d2), 0.0) * ay2)
        if abs(float(l1[1] @ l2[1])) / (np.hypot(*l1[1]) * np.hypot(*l2[1])) < .5:
            got = corner_notch(z, l1, l2, out)
            if got is None:
                return None
            out += got
            continue
        h1 = np.abs((z - l1[0]) @ ay); h2 = np.abs((z - l2[0]) @ ay)
        mid = z[(h1 > .25 * (h1 + h2)) & (h2 > .25 * (h1 + h2))]
        if len(mid) < 15:
            return None
        u_ = np.linalg.svd(mid - mid.mean(0), full_matrices=False)[2][0]; c_ = np.median(mid, 0)
        cross = lambda l: l[0] + np.linalg.solve(np.array([l[1], -u_]).T, c_ - l[0])[0] * l[1]
        q1, q2 = cross(l1), cross(l2)
        un = (q2 - q1) / np.hypot(*(q2 - q1)); w = np.linspace(0, 1, 9)[:, None]
        n1, n2 = l1[1] / np.hypot(*l1[1]), l2[1] / np.hypot(*l2[1])
        arc = lambda q_, i_, o_, r_: (1 - w) ** 2 * (q_ - r_ * i_) + 2 * w * (1 - w) * q_ + w ** 2 * (q_ + r_ * o_)
        def miss(r_, q_, i_, o_):
            return np.linalg.norm(arc(q_, i_, o_, r_)[:, None] - z[None], axis=2).min(1).mean()
        # both small corners come from the same die; the inner one (at the short, narrow side) is protected and so not
        # dented
        r_ = min(range(2, 25), key=lambda v: miss(v, q1, n1, un) if L < L2 else miss(v, q2, un, n2))
        while len(out[-1]) > 1 and (out[-1][-1] - (q1 - r_ * n1)) @ n1 > 0:
            out[-1] = out[-1][:-1]
        out += [arc(q1, n1, un, r_), arc(q2, un, n2, r_)]
    return np.vstack(out), [round(s_[7], 2) for s_ in sides], sides


def corner_notch(z, l1, l2, out):
    """Fact (owner, 5 Dec, R U Kiddin' Me maxi insert): a notch can sit in a square corner. From one side a slanted cut
    goes inwards, then a short piece runs parallel to that side (about 5 mm: shorter than a measured straight side),
    then the square corner to the other side. On the outline that is either side 1 - notch - corner - side 2 or side 1
    - corner - notch - side 2. z: the measured edge between both sides; l1, l2: (point, direction) of both sides.
    Returns the pieces of the outline (the end of side 1 in out is trimmed), or None."""
    t1 = l1[1] / np.hypot(*l1[1]); t2 = l2[1] / np.hypot(*l2[1])
    p1 = np.array([-t1[1], t1[0]]); p1 = p1 if t2 @ p1 > 0 else -p1      # inwards from side 1: where side 2 goes
    p2 = np.array([-t2[1], t2[0]]); p2 = p2 if -t1 @ p2 > 0 else -p2     # inwards from side 2: where side 1 comes from
    d1, d2 = (z - l1[0]) @ p1, (z - l2[0]) @ p2
    on1, on2 = np.abs(d1) < 3, np.abs(d2) < 3
    if not on1.any() or not on2.any():
        return None
    first = d2[on1].min() > d1[on2].min()                  # the notch at side 1: its line runs on far from side 2

    def cross(p, t, q, u):
        A = np.array([t, -u]).T
        if abs(np.linalg.det(A)) < .05:
            return None
        return p + np.linalg.solve(A, q - p)[0] * t
    lp, lt, lp_, dn, do = (l1[0], t1, p1, d1, d2) if first else (l2[0], t2, p2, d2, d1)
    cand = do > 3                                          # not on the other side's line
    if cand.sum() < 15 or dn[cand].max() < 3:
        return None
    D = float(np.median(dn[cand][dn[cand] > .8 * dn[cand].max()]))      # depth: the short parallel piece
    mid = z[cand & (dn > .25 * D) & (dn < .75 * D)]
    if len(mid) < 15:
        return None
    u_ = np.linalg.svd(mid - mid.mean(0), full_matrices=False)[2][0]; c_ = np.median(mid, 0)
    qa = cross(lp, lt, c_, u_); qb = cross(lp + D * lp_, lt, c_, u_)    # on the side, on the short piece
    k_ = cross(lp + D * lp_, lt, l2[0], t2) if first else cross(lp + D * lp_, lt, l1[0], t1)
    if qa is None or qb is None or k_ is None:
        return None
    w = np.linspace(0, 1, 9)[:, None]
    arc = lambda q_, i_, o_, r_: (1 - w) ** 2 * (q_ - r_ * i_) + 2 * w * (1 - w) * q_ + w ** 2 * (q_ + r_ * o_)
    if first:                                              # side 1 - qa - qb - corner - side 2
        un = (qb - qa) / max(np.hypot(*(qb - qa)), 1e-6); bends = ((qa, t1, un), (qb, un, t1))
    else:                                                  # side 1 - corner - qb - qa - side 2
        un = (qa - qb) / max(np.hypot(*(qa - qb)), 1e-6); bends = ((qb, t2, un), (qa, un, t2))
    miss = lambda r_: sum(np.linalg.norm(arc(q_, i_, o_, r_)[:, None] - z[None], axis=2).min(1).mean() for q_, i_, o_ in bends)
    r_ = min(range(2, 25), key=miss)
    end = bends[0][0] - r_ * t1 if first else k_
    while len(out[-1]) > 1 and (out[-1][-1] - end) @ t1 > 0:
        out[-1] = out[-1][:-1]
    pieces = [arc(q_, i_, o_, r_) for q_, i_, o_ in bends]
    return pieces + [k_[None]] if first else [k_[None]] + pieces


def print_tilt(img, alpha, pm):
    """How many degrees (anticlockwise) the print still has to turn to be level; 0.0 if that is not certain. Fact: on
    a level image text lines coincide in rows and letter stems in columns. Both must give the same angle.
    (Everything: the card is not cut square; straightened on its sides, the text was 0.2 degrees off.)"""
    g = cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2GRAY).astype(np.float32); k = int(2.5 * pm)
    g = np.abs(g - cv2.GaussianBlur(g, (0, 0), .6 * pm)) * cv2.erode((alpha > 250).astype(np.uint8), np.ones((k, k), np.uint8))
    h, w = g.shape; c = (w / 2, h / 2)
    def sharp(t, ax):
        return float((np.diff(cv2.warpAffine(g, cv2.getRotationMatrix2D(c, float(t), 1), (w, h)).sum(ax)) ** 2).sum())
    best = []
    for ax in (0, 1):
        ts = np.arange(-.8, .801, .1); v = [sharp(t, ax) for t in ts]; i = int(np.argmax(v))
        if i in (0, len(ts) - 1) or v[i] < 1.5 * np.median(v):
            return 0.0
        best.append(float(max(np.arange(ts[i] - .1, ts[i] + .101, .02), key=lambda t: sharp(t, ax))))
    return round(sum(best) / 2, 3) if abs(best[0] - best[1]) <= .12 else 0.0


def paper_in_dents(out, al, bg, pm, fold):
    """A small dent in the edge: there the coloured paper lies inside the straight line. Paper colour attached to the
    outside (at most 0.5 mm deep) becomes transparent. The card itself is the colour 0.6-1.2 mm inwards; the busier
    it is (halftone), the clearer the paper colour must be. There is no paper along the fold (line through two
    points)."""
    inside = cv2.distanceTransform(np.pad((al > 0).astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    lab = cv2.GaussianBlur(cv2.cvtColor(out, cv2.COLOR_BGR2LAB).astype(np.float32), (0, 0), 1.0)
    core = ((inside >= .6 * pm) & (inside < 1.2 * pm)).astype(np.float32); kz = (int(3 * pm), int(3 * pm))
    n = np.maximum(cv2.blur(core, kz), 1e-4); mean = lambda z: cv2.blur(z * core, kz) / n
    card = np.dstack([mean(lab[:, :, i]) for i in (1, 2)]); full = bg[1:] - card
    tint = ((lab[:, :, 1:] - card) * full).sum(2) / np.maximum((full ** 2).sum(2), 1)      # 0 = card, 1 = paper; shadow does not count
    need = np.clip(5 * np.sqrt(np.maximum(mean(tint ** 2), 0)), .15, .8)
    (x0, y0), (x1, y1) = fold; yy, xx = np.mgrid[:al.shape[0], :al.shape[1]]
    far = np.abs((x1 - x0) * (yy - y0) - (y1 - y0) * (xx - x0)) / np.hypot(x1 - x0, y1 - y0) > pm
    cl = mean(lab[:, :, 0]); sure = np.abs(lab[:, :, 0] - cl) > 12      # only a tint, as light as the card, is not paper
    tint = ((inside > 0) & (inside < .5 * pm) & (tint > need) & far).astype(np.uint8)
    # a real dent is at least 3 px deep over a length of 12 px; elsewhere the edge stays a straight line
    k, l, st, _ = cv2.connectedComponentsWithStats((tint & sure & (inside >= 3)).astype(np.uint8))
    core = np.isin(l, [i for i in range(1, k) if max(st[i, 2], st[i, 3]) >= 12]).astype(np.uint8)
    take = (tint > 0) & (cv2.dilate(core, np.ones((31, 31), np.uint8)) > 0)
    k, l = cv2.connectedComponents(take.astype(np.uint8), connectivity=4)
    take &= np.isin(l, np.unique(l[take & (inside < 1.5)]))        # only what is attached to the outside
    al = al.copy(); al[take] = 0
    return al, int(take.sum())


def panel(path, photos, dpi):
    """{'img': straightened BGRA, 'mm': (long, short)} of the free panel of an opened card, or None."""
    if not dpi or not photos:
        return None
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        return None
    pm = dpi / 25.4; f = min(1.0, 1600 / max(img.shape[:2]))
    if min(img.shape[:2]) < 115 * pm or max(img.shape[:2]) < 180 * pm:
        return None                                        # no room for an open CD card
    small = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    bg = sheet_colour(small)
    got = cover_fold(small, f, photos) if bg is not None else None
    if got is None:
        return None
    side, (a, b), (x0, x1) = got
    if side:
        img = np.ascontiguousarray(np.rot90(img, side))
    H, W = img.shape[:2]
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.5)
    r = int(FOLD_MM * pm); fx, fy = [], []
    for x in range(int(max(x0, 0)) + 3 * r, int(min(x1, W)) - 3 * r, 4):
        y = int(a * x + b)
        if y - r < 0 or y + r >= H:
            continue
        col = g[y - r:y + r + 1, x - 6:x + 7].mean(1); dd = np.abs(col[4:] - col[:-4]); j = int(dd.argmax())
        if dd[j] > 25:
            fx.append(x); fy.append(y - r + j + 2)
    if len(fx) < 100:
        # Fact (owner, 5 Dec, R U Kiddin' Me maxi): the photo can run on over the fold. Then the print has no step
        # there and the photo ends about 2 mm from the fold; the fold is the crease: a thin dark line across the card.
        rc, s_ = int(CREASE_MM * pm), max(2, int(round(CREASE_WIDTH_MM * pm)))
        fx, fy = [], []
        for x in range(int(max(x0, 0)) + 3 * r, int(min(x1, W)) - 3 * r, 4):
            y = int(a * x + b)
            if y - rc - s_ < 0 or y + rc + s_ >= H:
                continue
            col = g[y - rc - s_:y + rc + s_ + 1, x - 6:x + 7].mean(1)
            dip = (col[:-2 * s_] + col[2 * s_:]) / 2 - col[s_:-s_]; j = int(dip.argmax())
            if dip[j] > 25:
                fx.append(x); fy.append(y - rc + j)
    if len(fx) < 100:
        return None
    (a, b), res = fit(fx, fy)
    if res > 1.5:
        return None                                        # no straight fold
    b -= 1.0
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    bl = cv2.GaussianBlur(lab, (0, 0), 1.5)
    # deviation from the paper: mainly the hue; shadow on the paper is darker paper
    m = (np.sqrt(.15 * (bl[..., 0] - bg[0]) ** 2 + (bl[..., 1] - bg[1]) ** 2 + (bl[..., 2] - bg[2]) ** 2) > 9).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    m[np.arange(H)[:, None] > a * np.arange(W)[None] + b] = 0
    n, l, st, _ = cv2.connectedComponentsWithStats(m)
    xm = int((max(x0, 0) + min(x1, W)) / 2); ids = l[int(a * xm + b) - 40:int(a * xm + b) - 5, xm - 400:xm + 400]
    ids = ids[ids > 0]
    if not ids.size:
        return None
    k = int(np.bincount(ids).argmax())
    if st[k, 0] <= 2 or st[k, 1] <= 2 or st[k, 0] + st[k, 2] >= W - 2:
        return None                                        # the panel runs off the glass or off the paper
    c = cv2.morphologyEx((l == k).astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    ct = max(cv2.findContours(c, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)[:, 0]
    o = outline(lab, ct, bg, a, b)
    if o is None:
        return None
    poly, dev, sides = o
    # straighten on the two long sides next to the fold
    up = sorted((s_ for s_ in sides if abs(s_[3][1]) > .9), key=lambda s_: -s_[6])[:2]
    ang = float(np.mean([np.degrees(np.arctan(s_[3][0] / s_[3][1])) for s_ in up]))
    def place(deg):
        M = cv2.getRotationMatrix2D((W / 2, H / 2), deg, 1.0); P = poly @ M[:, :2].T + M[:, 2]
        x_, y_ = np.floor(P.min(0)) - 2; X_, Y_ = np.ceil(P.max(0)) + 2
        M[:, 2] -= (x_, y_)
        return M, P - (x_, y_), int(X_ - x_), int(Y_ - y_)
    M, P, w, h = place(-ang)
    al = np.zeros((h, w), np.uint8); cv2.fillPoly(al, [np.round(P).astype(np.int32)], 255)
    tilt = print_tilt(cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), al, pm)
    M, P, w, h = place(-ang + tilt)
    out = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    al = np.zeros((h * 4, w * 4), np.uint8); cv2.fillPoly(al, [np.round((P * 4 + 2)).astype(np.int32)], 255)
    al = cv2.erode(al, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))       # 1 px inwards: take no colour of the paper along
    al = cv2.resize(al, (w, h), interpolation=cv2.INTER_AREA)
    al = np.where(al >= 128, 255, 0).astype(np.uint8)
    al, dents = paper_in_dents(out, al, bg, pm, [M @ (x, a * x + b, 1.0) for x in (0.0, float(W))])
    ys, xs = np.nonzero(al)
    out = np.dstack([out, al])[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    mm = sorted((out.shape[0] / pm, out.shape[1] / pm), reverse=True)
    if not (LEAF_MM[0][0] <= mm[0] <= LEAF_MM[0][1] and LEAF_MM[1][0] <= mm[1] <= LEAF_MM[1][1]):
        return None
    return {'img': out, 'mm': [round(v, 1) for v in mm], 'side_fit_px': dev, 'fold_fit_px': round(res, 2), 'deskew_deg': round(ang, 2),
            'print_tilt_deg': tilt, 'paper_in_dents_px': dents}
