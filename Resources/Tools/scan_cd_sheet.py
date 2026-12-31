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
            # The measured profile already contains the transition from
            # the recess to the straight edge. Keep its fractions when
            # combining it with the original scan coverage.
            columns = np.flatnonzero(native > 0)
            for col in columns:
                depth_px = native[col]
                whole = int(depth_px)
                region[:whole, col] = 0
                if whole < len(region):
                    remaining = round(255 * (1 - (depth_px - whole)))
                    region[whole, col] = min(region[whole, col], remaining)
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


def circle_matches_artwork(cover, photo, x, y, radius, ppm):
    """Recognize the same printed details inside a supposed sticker."""
    center_x, center_y = round(x), round(y)
    half = round(.58 * radius)
    shift = max(1, round(.9 * ppm))
    if (half < 5 or min(center_x, center_y, cover.shape[1] - center_x,
                        cover.shape[0] - center_y) <= half + shift):
        return False

    def detail(image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
        fine = cv2.GaussianBlur(gray, (0, 0), max(1., .17 * ppm))
        return fine - cv2.GaussianBlur(gray, (0, 0), max(2., 1.3 * ppm))

    row, col = center_y - half, center_x - half
    size = 2 * half + 1
    comparison = detail(cv2.resize(photo, cover.shape[1::-1], interpolation=cv2.INTER_CUBIC))
    reference = comparison[row:row+size, col:col+size]
    search = detail(cover)[row-shift:row+size+shift, col-shift:col+size+shift]
    quality = cv2.matchTemplate(search, reference, cv2.TM_CCOEFF_NORMED)
    _, match, _, (left, top) = cv2.minMaxLoc(quality)
    if reference.std() < 5 or match < .86:
        return False
    matched = search[top:top+size, left:left+size]
    regions = ((slice(0, half), slice(0, half)), (slice(half, None), slice(0, half)),
               (slice(0, half), slice(half, None)), (slice(half, None), slice(half, None)))
    scores = [float(cv2.matchTemplate(matched[q], reference[q], cv2.TM_CCOEFF_NORMED)[0, 0])
              for q in regions if reference[q].std() >= 4]
    return len(scores) >= 3 and min(scores) >= .78


def round_sticker_on_cover(small, corners, photo, ppm):
    """Confirm a small closed circle on a case scan, absent from the reference artwork."""
    width, height = np.rint(np.linalg.norm(np.diff(corners[:3], axis=0), axis=1)).astype(int)
    if not (110 <= width / ppm <= 176 and 108 <= height / ppm <= 135
            and np.all(corners >= 0) and np.all(corners < small.shape[1::-1])):
        return None
    transform = cv2.getAffineTransform(corners[:3], np.float32([[0, 0], [width, 0], [width, height]]))
    cover = cv2.warpAffine(small, transform, (width, height))
    circle = sticker_circle(cover, ppm)
    if circle is None:
        return None
    support, x, y, radius = circle
    if min(x, y, width - x, height - y) < radius:
        return None
    if circle_matches_artwork(cover, photo, x, y, radius, ppm):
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


def refine_sticker_edge(scan, x, y, radius, ppm, *, opening=None, backing_chroma=None):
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
    if backing_chroma is None:
        strengths = np.linalg.norm(polar[:, 2 * half:] - polar[:, :-2 * half], axis=2)
    else:
        # A printed highlight can be stronger than the physical edge. Here
        # the outer samples must actually reach the measured scan backing.
        distance = np.linalg.norm(polar[:, :, 1:] - backing_chroma, axis=2)
        inside, outside = distance[:, :-2 * half], distance[:, 2 * half:]
        strengths = np.where(outside <= 5, inside - outside, 0)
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
    if opening is not None:
        hx, hy, hr = opening
        hx, hy = hx - left, hy - top
        cols = slice(max(0, int(np.floor(hx - hr - 1))), int(np.ceil(hx + hr + 1)))
        rows = slice(max(0, int(np.floor(hy - hr - 1))), int(np.ceil(hy + hr + 1)))
        distance = np.hypot(xx[rows, cols] - hx, yy[rows, cols] - hy)
        keep = np.rint(np.clip(distance - hr + .5, 0, 1) * 255).astype(np.uint8)
        np.minimum(alpha[rows, cols], keep, out=alpha[rows, cols])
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


def refit_coloured_flap_run(depth, band, ppm):
    """Align the straight flap to its native edge on a coloured backing."""
    end = int(np.count_nonzero(depth))
    if end < 18 * ppm:
        return depth
    window = max(3, round(.35 * ppm))
    x = np.arange(max(window, end-round(4*ppm)), min(end, len(depth)-window))
    falling = x[depth[x-window] - depth[x+window] >= .27 * (2*window)]
    if not len(falling):
        return depth
    stop = falling[0]-window
    if stop < .7*end:
        return depth
    step = max(2, round(.17 * ppm))
    sample = max(1, round(.18 * ppm))
    center = round(ppm)
    start = round(2 * ppm)
    columns = np.arange(start, stop+1, step)
    lab = cv2.cvtColor(band[:, :stop+sample+1], cv2.COLOR_BGR2LAB).astype(np.float32)
    points = []
    for c in columns:
        profile = np.median(lab[:, c-sample:c+sample+1], axis=1)
        background = np.median(profile[:max(3, round(.24*ppm))], axis=0)
        if np.linalg.norm(background[1:]-128) < 10:
            continue
        row = center + int(depth[c])
        inner = profile[row+round(.15*ppm):row+round(.48*ppm)]
        if len(inner) < 3:
            continue
        difference = np.median(inner[:, 1:], axis=0)-background[1:]
        width = np.linalg.norm(difference)
        if width < 11:
            continue
        colour = (profile[:, 1:]-background[1:]) @ (difference/width)
        lo, hi = max(1,row-round(.80*ppm)), min(len(colour)-4,row-round(.14*ppm)+1)
        run = max(3, round(.14*ppm))
        crossings = np.flatnonzero((colour[:-1] < .50*width) & (colour[1:] >= .50*width))
        for q in crossings[(crossings >= lo) & (crossings < hi)]:
            if np.min(colour[q+1:q+1+run]) < .5*width or np.max(colour[q-run+1:q+1]) > .64*width:
                continue
            position = q+(.50*width-colour[q])/max(.01,colour[q+1]-colour[q])
            points.append((c,position))
            break
    if len(points) < .75*len(columns):
        return depth
    x, y = np.asarray(points).T
    line = np.polyfit(x,y,1)
    agree = abs(y-np.polyval(line,x)) <= max(1.3, .075*ppm)
    if agree.mean() < .83 or abs(line[0]) > .018:
        return depth
    # Do not let a real local bend disappear as outliers to a long fit.
    confirmed = np.isin(columns, x[agree])
    local = max(5, round(1.0 * ppm / step))
    support = np.convolve(confirmed, np.ones(local, dtype=int), mode='valid')
    if support.min() < .5 * local:
        return depth
    x, y = x[agree], y[agree]
    line = np.polyfit(x,y,1)
    new = np.polyval(line, np.arange(stop+1)) + .5*ppm-center
    diff = new-depth[:stop+1]
    if np.max(abs(diff)) > .38*ppm:
        return depth
    # Preserve the measured corner and diagonal. Where the detected line
    # joins those sections, fade over a short distance along the physical edge.
    fade = max(3, round(1.3 * ppm))
    weight = np.clip(np.minimum(np.arange(stop+1), stop-np.arange(stop+1))/fade,0,1)
    blend = weight * weight * (3-2*weight)
    candidate = depth[:stop+1] + blend * diff
    # A stable line with only pixel quantization does not justify a rewrite.
    if np.count_nonzero(abs(np.rint(candidate) - depth[:stop+1]) >= max(2, round(.10*ppm))) < .6*ppm:
        return depth
    # The color samples confirm that the shoulder begins beyond this blend.
    # Joining to a rounded integer profile would bring its pixel steps back.
    join = slice(stop - fade, stop + 1)
    reference = cv2.GaussianBlur(depth[None].astype(float), (0, 1), sigmaX=.20 * ppm)[0]
    candidate[join] += (1 - blend[join]) * (reference[join] - depth[join])
    return np.r_[candidate, depth[stop+1:]]


def measure_flap_transition(depth, band, ppm):
    """Measure a rounded notch transition from the scan at subpixel precision."""
    end = int(np.count_nonzero(depth))
    first = max(0, end - round(4 * ppm))
    last = min(len(depth), end + round(1.25 * ppm))
    columns = np.arange(first, last)
    lab = cv2.cvtColor(band[:, first:last], cv2.COLOR_BGR2LAB).astype(np.float32)
    lab = cv2.GaussianBlur(lab, (0, 0), max(.8, .048 * ppm))
    gradient = np.linalg.norm(np.gradient(lab, axis=0), axis=2)
    center = round(ppm)
    aim = np.rint(center + depth[columns] - .50 * ppm).astype(int)
    reach = round(.43 * ppm)
    window = aim[:, None] + np.arange(-reach, reach + 1)
    if window.min() < 2 or window.max() >= len(band) - 2:
        return depth
    offsets = np.arange(len(columns))
    scores = gradient[window, offsets[:, None]]
    peaks = scores.argmax(axis=1)
    rows = window[offsets, peaks]
    strength = gradient[rows, offsets]
    good = (strength >= 8) & (peaks > 0) & (peaks < 2 * reach)
    if good.mean() < .90:
        return depth
    # Reject isolated peaks from halftone dots and scratches. Retain the
    # continuous curvature at each end of the source's diagonal.
    above = gradient[rows - 1, offsets]
    below = gradient[rows + 1, offsets]
    fractional = .5 * (below - above) / np.maximum(.01, 2 * strength - above - below)
    observed = rows + np.clip(fractional, -.5, .5)
    interpolated = np.interp(columns, columns[good], observed[good])
    median = cv2.medianBlur(interpolated.astype(np.float32)[None], 5)[0]
    agree = good & (np.abs(observed - median) <= .13 * ppm)
    if agree.mean() < .84 or np.max(np.diff(columns[agree])) > .42 * ppm:
        return depth
    interpolated = np.interp(columns, columns[agree], observed[agree])
    envelope = cv2.GaussianBlur(interpolated[None], (0, 1), sigmaX=.15 * ppm)[0]
    # Retain the existing crop where evidence from the local shoulder ends.
    measured = envelope + .50 * ppm - center
    anchor = max(3, round(.55 * ppm))
    offset = measured - depth[columns]
    left_offset, right_offset = np.median(offset[:anchor]), np.median(offset[-anchor:])
    if max(abs(left_offset), abs(right_offset)) > .24 * ppm:
        return depth
    alignment = np.linspace(left_offset, right_offset, len(columns))
    replacement = np.maximum(0, measured - alignment)
    difference = replacement - depth[columns]
    if np.max(abs(difference)) > .45 * ppm:
        return depth
    if np.count_nonzero(abs(difference) > .085 * ppm) < .35 * ppm:
        return depth
    fade = round(.75 * ppm)
    weight = np.clip(np.minimum(offsets, len(offsets) - 1 - offsets) / fade, 0, 1)
    result = depth.astype(float)
    result[columns] += weight * weight * (3 - 2 * weight) * difference
    return result


def join_flat_flap_plateau(depth, band, ppm):
    """Remove a short shelf only when the physical flap is straight across it."""
    from scan_maxi_final import paper_transition

    repaired = depth.copy()
    delta = np.diff(depth)
    minimum = max(2, round(.075 * ppm))
    maximum = max(minimum, round(.29 * ppm))
    jumps = np.flatnonzero((abs(delta) >= minimum) & (abs(delta) <= maximum)) + 1
    flank = max(6, round(.85 * ppm))
    step = max(2, round(.16 * ppm))
    half = max(1, round(.10 * ppm))
    for enter, leave in zip(jumps, jumps[1:]):
        if (delta[enter-1] * delta[leave-1] >= 0 or not .72 * ppm <= leave-enter <= 4.5 * ppm
                or max(abs(delta[enter-1]), abs(delta[leave-1])) < max(3, round(.12 * ppm))):
            continue
        left, right = enter-flank, leave+flank
        if left < half or right+half >= len(depth):
            continue
        spans = (depth[left:enter], depth[enter:leave], depth[leave:right+1])
        if min(span.min() for span in spans) <= 0 or max(np.ptp(span) for span in spans) > 1:
            continue
        if abs(depth[left]-depth[right]) > max(2, round(.10 * ppm)):
            continue
        # Probe both sides and the shelf itself. A few print or dust pixels
        # cannot establish the paper position.
        columns = np.arange(left, right+1, step)
        lab = cv2.cvtColor(band[:, left-half:right+half+1], cv2.COLOR_BGR2LAB).astype(np.float32)
        locations, valid = [], []
        for x in columns:
            center = x-left+half
            profile = np.median(lab[:, center-half:center+half+1], axis=1)
            edge = paper_transition(profile, ppm)
            if edge is None:
                continue
            row = float(np.mean(edge)) - round(ppm)
            if not .14 * ppm <= depth[x]-row <= .70 * ppm:
                continue
            valid.append(x)
            locations.append(row)
        valid = np.asarray(valid, dtype=int)
        sections = ((left, enter), (enter, leave), (leave, right+1))
        if any(np.count_nonzero((valid >= start) & (valid < end)) < max(
            3, .72 * np.count_nonzero((columns >= start) & (columns < end))
        ) for start, end in sections):
            continue
        fitted = np.polyval(np.polyfit(valid, locations, 1), valid)
        if np.max(abs(fitted-locations)) > max(1.1, .055 * ppm):
            continue
        proposed = np.linspace(depth[left], depth[right], right-left+1)
        if np.min(proposed[valid-left]-locations) < .20 * ppm:
            continue
        repaired[left:right+1] = np.rint(proposed)
    return repaired


def join_flap_shelf(depth, band, ppm):
    """Join a small ledge on a flat flap only when the scanned paper continues through it."""
    shoulder = round(1.25 * ppm)
    sample = max(2, round(.12 * ppm))
    guard = max(2, round(.20 * ppm))
    change = np.abs(np.diff(depth))
    jumps = np.flatnonzero((change >= 2) & (change <= guard)) + 1
    gray = cv2.cvtColor(band, cv2.COLOR_BGR2GRAY)
    result = depth.copy()
    for x in jumps:
        start, stop = x - shoulder, x + shoulder
        if start < 0 or stop >= len(depth):
            continue
        before, after = depth[start:x], depth[x:stop+1]
        if min(before.min(), after.min()) <= 0 or max(np.ptp(before), np.ptp(after)) > 1:
            continue
        # Locate the dark paper-edge shadow outside the cut, independently on both sides.
        # Its bright recovery distinguishes that edge from a dark field inside the print.
        lo = round(ppm + min(before.min(), after.min()) - .7 * ppm)
        hi = round(ppm + max(before.max(), after.max()) - .4 * ppm)
        if lo < guard or hi + guard >= len(band):
            continue
        centers = x + np.rint(ppm * np.array([-.95, -.70, -.45, .45, .70, .95])).astype(int)
        profile = np.array([np.median(gray[:, i-sample:i+sample+1], axis=1) for i in centers])
        rows = []
        for p in profile:
            row = next((y for y in range(lo, hi) if p[y] <= min(p[y-1], p[y+1])
                        and p[lo-guard] - p[y] >= 12 and p[y+1:y+guard+1].max() - p[y] >= 12), None)
            if row is not None:
                rows.append(row)
        if len(rows) != len(centers):
            continue
        line = np.polyfit(centers, rows, 1)
        if (np.max(abs(rows - np.polyval(line, centers))) > max(1, .05 * ppm)
                or abs(np.median(rows[:3]) - np.median(rows[3:])) >= abs(depth[x] - depth[x-1]) - 1):
            continue
        # Preserve the measured margins at both ends of the verified stretch.
        result[start:stop+1] = np.rint(np.linspace(depth[start], depth[stop], stop-start+1))
    return join_flat_flap_plateau(result, band, ppm)


def refit_flap_shoulder(depth, band, ppm):
    """Measure a diagonal directly when the detected flap contains a flat ledge on its slope."""
    end = int(np.count_nonzero(depth))
    if end < 3:
        return depth
    level = np.median(depth[:end//3])
    columns = np.flatnonzero((depth > .15*level) & (depth < .90*level)
                             & (np.arange(len(depth)) >= end//2))
    if len(columns) < round(1.25*ppm):
        return depth
    first, last = columns[0], columns[-1]
    ledges = np.diff(np.r_[first, np.flatnonzero(np.diff(depth[first:last+1]))+first+1, last+1])
    if ledges.max() < .35*ppm:
        return depth

    lab = cv2.cvtColor(band[:, first:last+1], cv2.COLOR_BGR2LAB).astype(np.float32)
    lab = cv2.GaussianBlur(lab, (0, 0), max(.8, .042*ppm))
    background = max(3, round(.25*ppm))
    distance = np.linalg.norm(lab - np.median(lab[:background], axis=0), axis=2)
    gradient = np.linalg.norm(np.gradient(lab, axis=0), axis=2)
    hold = max(3, round(.17*ppm))
    reach = round(.32*ppm)
    points = []
    for x in columns[::max(1, round(.13*ppm))]:
        i = x - first
        threshold = max(9., 3*np.percentile(distance[:background, i], 90))
        runs = np.flatnonzero(np.convolve(distance[:, i] > threshold, np.ones(hold), 'valid') >= hold)
        if runs.size and background <= runs[0] < len(lab)-reach:
            y = runs[0]
            points.append((x, y + np.argmax(gradient[y:y+reach+1, i])))
    if len(points) < 8:
        return depth
    x, y = np.array(points).T
    line = np.polyfit(x, y, 1)
    fit = np.abs(y - np.polyval(line, x)) <= .16*ppm
    if fit.sum() < .80*len(x) or np.ptp(x[fit]) < .75*(last-first):
        return depth
    slope, offset = np.polyfit(x[fit], y[fit], 1)
    if not -1.65 <= slope < -.1:
        return depth
    offset += .5*ppm - round(ppm)
    shelf = int(depth[max(0, first - round(ppm)):first].max())
    start = int(np.floor((shelf - offset) / slope))
    stop = max(end, int(np.ceil(-offset / slope)))
    if not max(0, first-round(2*ppm)) <= start < first or not end <= stop < min(len(depth), end+round(ppm)):
        return depth
    candidate = np.rint(np.clip(slope*np.arange(start, stop) + offset, 0, shelf)).astype(int)
    if (abs(depth[start] - candidate[0]) > 1 or abs(depth[stop] - candidate[-1]) > 1
            or np.max(abs(candidate - depth[start:stop])) > 1.2*ppm):
        return depth
    return np.r_[depth[:start], candidate, depth[stop:]]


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


def crop_open_maxi(path, photos, dpi, part, *, geometry=None, edge_notes=None):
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
    from scan_cd_flap_edge import join_confirmed_flap_steps, remove_confirmed_pixel_shelves, retain_fractional_flap_edge
    uncertain = []
    if part == 'insert':
        # An insert's two recesses can be shorter than the ones on the
        # outside flap. Both ends still have to agree.
        outer = round(ppm)
        inner = round(4*ppm)
        top_band = for_edges[pad-outer:pad+inner, pad:pad+w][:, ::-1]
        bottom_band = for_edges[pad+h+outer:pad+h-inner:-1, pad:pad+w][:, ::-1]
        top = notch_depths(edges['t'][::-1], ppm, min_length=5, band=top_band)
        bottom = notch_depths(edges['b'][::-1], ppm, min_length=5, band=bottom_band)
        top = join_confirmed_flap_steps(top, top_band, ppm, uncertain=uncertain)
        bottom = join_confirmed_flap_steps(bottom, bottom_band, ppm, uncertain=uncertain)
        top = retain_fractional_flap_edge(top, top_band, ppm)[::-1]
        bottom = retain_fractional_flap_edge(bottom, bottom_band, ppm)[::-1]
    else:
        outer = round(ppm)
        inner = round(4*ppm)
        top_band = for_edges[pad-outer:pad+inner, pad:pad+w]
        bottom_band = for_edges[pad+h+outer:pad+h-inner:-1, pad:pad+w]
        flaps = []
        for edge, band in ((edges['t'], top_band), (edges['b'], bottom_band)):
            depth = notch_depths(edge, ppm)
            straight = refit_coloured_flap_run(depth, band, ppm)
            discrete = np.rint(straight).astype(int)
            shaped = refit_flap_shoulder(join_flap_shelf(discrete, band, ppm), band, ppm)
            if straight is not depth:
                precise = np.where(shaped == discrete, straight, shaped)
                shaped = measure_flap_transition(precise, band, ppm)
            else:
                shaped = join_confirmed_flap_steps(shaped, band, ppm, uncertain=uncertain)
            shaped = remove_confirmed_pixel_shelves(shaped, band, ppm)
            flaps.append(retain_fractional_flap_edge(shaped, band, ppm))
        top, bottom = flaps
    if abs(np.count_nonzero(top) - np.count_nonzero(bottom)) > 2 * ppm:
        return None
    rows = np.arange(h)[:, None]
    alpha = ((rows >= np.ceil(top).astype(int)) &
             (rows < h - np.ceil(bottom).astype(int))).astype(scan.dtype) * maximum
    for depths, is_top in ((top, True), (bottom, False)):
        columns = np.flatnonzero(depths != np.floor(depths))
        boundary = depths[columns].astype(int)
        alpha[boundary if is_top else h - 1 - boundary, columns] = np.rint(
            (1 - (depths[columns] - boundary)) * maximum).astype(scan.dtype)
    if part == 'front':
        reach = round(3 * ppm)
        fold = pad + w - 1
        right_trim = worn_fold_width(for_edges[pad:pad+h, fold-reach:fold+reach+1], ppm)
        w -= right_trim
        if geometry is not None and right_trim:
            geometry['worn_fold_trim_px'] = right_trim
    if geometry is not None:
        geometry.update(matrix=unpadded, size=(w, h))
    if uncertain and edge_notes is not None:
        edge_notes.append('paper edge: the source could not confirm a small step along the maxi flap')
    return np.dstack((padded[pad:pad+h, pad:pad+w], alpha[:, :w]))


def dark_maxi_outline(small, ppm):
    """Measure a complete compact maxi card against a dark scanner border."""
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    height, width = lab.shape[:2]
    band = max(2, round(.35 * ppm))
    edges = [lab[:band], lab[-band:], lab[:, :band], lab[:, -band:]]
    border = np.concatenate([edge.reshape(-1, 3) for edge in edges])
    background = np.median(border, axis=0)
    if background[0] > 80 or np.linalg.norm(background[1:] - 128) > 10:
        return None
    if any((np.linalg.norm(edge - background, axis=2) < 24).mean() < .80 for edge in edges):
        return None
    # Halftone dots near the edge can look like holes without a physical-scale blur.
    paper = cv2.GaussianBlur(lab, (0, 0), max(.5, .12 * ppm))
    chroma = np.linalg.norm(paper[..., 1:] - background[1:], axis=2)
    # Grey ridges can be brighter than the sheet. Include colour and
    # bright paper (for example a barcode), then reject narrow spikes.
    mask = ((chroma > 9) | (paper[..., 0] > max(145, background[0] + 85))).astype(np.uint8)
    cleanup = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(1, round(.30 * ppm)) + 1,) * 2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cleanup)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cleanup)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    center, (w, h), angle = cv2.minAreaRect(contour)
    long, short = sorted((w / ppm, h / ppm), reverse=True)
    if not (149 <= long <= 173 and 113 <= short <= 132):
        return None
    if cv2.contourArea(contour) < .94 * w * h:
        return None
    x, y, cw, ch = cv2.boundingRect(contour)
    if min(x, y, width-x-cw, height-y-ch) < band:
        return None
    angle = (angle + (90 if w < h else 0) + 90) % 180 - 90
    if abs(angle) > 12:
        return None
    return (long, short), contour, center, angle


def folded_paper_edge(mask, estimate, start, stop, ppm, *, straight):
    """Trace a paper edge from its inside, ignoring a separate scanner ruler."""
    positions = np.arange(start, stop + 1)
    reach = round(5 * ppm)
    rows = np.arange(estimate + reach, estimate - reach - 1, -1)
    if rows[-1] < 0:
        rows = rows[rows >= 0]
    if rows[0] >= mask.shape[0] or len(rows) < reach:
        return None
    if straight:
        rows = rows[::-1]
        border = mask[rows, start:stop + 1]
    else:
        border = ~mask[rows, start:stop + 1]
    wall = border[1:] & border[:-1]
    found = wall.any(axis=0)
    edge = (rows[1:][wall.argmax(axis=0)] + (-1.5 if straight else 1.5)).astype(float)
    central = ((positions >= start + .25*(stop-start)) & (positions <= stop - .25*(stop-start))
               & found & (abs(edge-estimate) <= 2.5*ppm))
    if central.sum() < .32*len(positions):
        return None
    body = np.polyval(np.polyfit(positions[central], edge[central], 1), positions)
    if straight:
        stable = found & (abs(edge-body) <= .45*ppm)
        if stable.mean() < .78:
            return None
        return np.polyval(np.polyfit(positions[stable], edge[stable], 1), positions)

    valid = found & (edge >= body-.60*ppm) & (edge <= body+4.5*ppm)
    if valid.mean() < .78:
        return None
    # A ruler can touch the sheet. Use independent straight stretches on
    # both sides of that gap; extrapolate the corner and body to their join.
    breaks = np.diff(np.r_[False, ~valid, False].astype(int))
    repaired = np.interp(positions, positions[valid], edge[valid])
    for a, b in zip(np.flatnonzero(breaks == 1), np.flatnonzero(breaks == -1)):
        if b-a > 26*ppm:
            return None
        if b-a < 1.5*ppm or a == 0 or b == len(edge):
            continue
        lines = []
        for left, right in ((max(0, a-round(2*ppm)), a), (b, min(len(edge), b+round(2*ppm)))):
            usable = np.flatnonzero(valid[left:right]) + left
            if len(usable) < ppm:
                left, right = (max(0, left-round(5*ppm)), right) if right == a else (left, min(len(edge), right+round(5*ppm)))
                usable = np.flatnonzero(valid[left:right]) + left
            if len(usable) < ppm:
                return None
            line = np.polyfit(usable, edge[usable], 1)
            if np.percentile(abs(np.polyval(line, usable)-edge[usable]), 80) > .45*ppm:
                return None
            lines.append(line)
        segment = np.arange(a, b)
        left_edge, right_edge = [np.polyval(line, segment) for line in lines]
        # A touching ruler can also make the near anchor slope outwards.
        # A sustained body plateau just beyond the contact bounds the sheet.
        body_limits = []
        for left, right in ((max(0, a-round(14*ppm)), max(0, a-round(3*ppm))),
                            (b+round(3*ppm), min(len(edge), b+round(14*ppm)))):
            usable = np.flatnonzero(valid[left:right]) + left
            if len(usable) < 6*ppm:
                continue
            plateau = np.polyfit(usable, edge[usable], 1)
            if (abs(plateau[0]) <= .03 and np.percentile(abs(np.polyval(plateau, usable)-edge[usable]), 90) <= .25*ppm
                    and np.median(abs(edge[usable]-body[usable])) <= .75*ppm):
                body_limits.append(np.polyval(plateau, segment))
        floor = np.min(body_limits, axis=0) if body_limits else body[a:b]-.25*ppm
        if abs(lines[0][0]-lines[1][0]) > .12:
            joint = (lines[1][1]-lines[0][1])/(lines[0][0]-lines[1][0])
            if a-ppm <= joint <= b+ppm:
                repaired[a:b] = np.maximum(floor, np.where(segment < joint, left_edge, right_edge))
                continue
        # The dark border disappears when the glass meets the bottom of the
        # stock. Retain the adjacent main paper edge only if both agree.
        if abs(edge[a-1]-edge[b]) > 1.5*ppm:
            return None
        repaired[a:b] = np.clip(repaired[a:b], body[a:b]-.25*ppm, body[a:b]+1.5*ppm)
    half = max(1, round(.30*ppm))
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(repaired, half, mode='edge'), 2*half+1)
    return np.median(windows, axis=1)


def dark_foldout_outline(small, ppm):
    """Four paper edges of a single complete folded outside on dark glass."""
    height, width = small.shape[:2]
    frame = sorted((height/ppm, width/ppm))
    if not (112 <= frame[0] <= 150 and 258 <= frame[1] <= 330):
        return None
    portrait = height > width
    if portrait:
        small = cv2.transpose(small)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    border = [np.median(edge) for edge in (gray[0], gray[-1], gray[:, 0], gray[:, -1])]
    if max(border) > 65:
        return None
    smoothed = cv2.GaussianBlur(gray, (0, 0), max(.4, .10*ppm))
    mask = smoothed > max(40, max(border)+32)
    rows = np.flatnonzero(mask.sum(axis=1) > .55*w)
    cols = np.flatnonzero(mask.sum(axis=0) > .55*h)
    if not len(rows) or not len(cols):
        return None
    x0, x1 = cols[[0, -1]]; y0, y1 = rows[[0, -1]]
    if not (258 <= (x1-x0)/ppm <= 313 and 112 <= (y1-y0)/ppm <= 132):
        return None
    edges = [folded_paper_edge(side, estimate, start, stop, ppm, straight=straight) for
             side, estimate, start, stop, straight in (
                 (mask, y0, x0, x1, False), (mask[::-1], h-1-y1, x0, x1, False),
                 (mask.T, x0, y0, y1, True), (mask.T[::-1], w-1-x1, y0, y1, True))]
    if any(edge is None for edge in edges):
        return None
    yy, xx = np.ogrid[:h, :w]
    across, down = np.arange(x0, x1+1), np.arange(y0, y1+1)
    shape = ((yy >= np.interp(xx[0], across, edges[0])) & (yy <= h-1-np.interp(xx[0], across, edges[1]))
             & (xx >= np.interp(yy[:, 0], down, edges[2])[:, None])
             & (xx <= w-1-np.interp(yy[:, 0], down, edges[3])[:, None]))
    if portrait:
        shape = shape.T
    contour = max(cv2.findContours(shape.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0],
                  key=cv2.contourArea)
    center, (w, h), angle = cv2.minAreaRect(contour)
    long, short = sorted((w/ppm, h/ppm), reverse=True)
    angle = (angle + (90 if w < h else 0) + 90) % 180 - 90
    return (long, short), contour, center, angle


def recover_light_paper_edge(gray, paper, ppm, *, weak=False):
    """Bridge pale print only across a measured, continuous paper-to-glass line."""
    cols = np.flatnonzero(paper.any(axis=0))
    if len(cols) < 40 * ppm:
        return
    depth = paper[:, cols].argmax(axis=0)
    # The body occupies the centre of a folded cover. A scanner strip or
    # a real notch near a flap may instead lie on a parallel, recessed line.
    ends = len(cols) // 6
    points = np.column_stack((cols[ends:-ends], depth[ends:-ends])).astype(np.float32)
    dx, dy, x0, y0 = cv2.fitLine(points, cv2.DIST_WELSCH, 0, .01, .01).ravel()
    if abs(dy) > .22 * abs(dx):
        return
    line = y0 + (cols - x0) * dy/dx
    anchor = abs(depth-line) <= .22 * ppm
    if np.count_nonzero(anchor) < .45 * len(cols):
        return
    # Require sustained agreement on both sides. A black strand inside
    # white hair can touch the candidate line at just one column.
    support_width = max(3, round(2 * ppm))
    anchor = cv2.morphologyEx(anchor[None].astype(np.uint8), cv2.MORPH_OPEN,
                              np.ones((1, support_width), np.uint8))[0] > 0
    breaks = np.diff(np.r_[False, ~anchor, False].astype(int))
    for a, b in zip(np.flatnonzero(breaks == 1), np.flatnonzero(breaks == -1)):
        if a < support_width or b + support_width > len(cols):
            continue
        if np.max(depth[a:b] - line[a:b]) < .5 * ppm:
            continue
        anchors = np.r_[a-support_width:a, b:b+support_width]
        x = cols[a:b]
        fitted = np.polyval(np.polyfit(cols[anchors], depth[anchors], 1), x)
        if weak:
            # Pale print can leave a deep opening in the threshold mask.
            # Look for the paper wall near the line supported by the rest
            # of the long edge, even when the close anchors have drifted.
            near = measure_light_foldout_line(gray, x, dy/dx, y0-x0*dy/dx, ppm, reach=1.0)
            if near is None:
                continue
            fitted = near + x * dy/dx
        elif np.max(abs(fitted - line[a:b])) > .4 * ppm:
            continue
        y = np.rint(fitted).astype(int)
        # White print still casts a thin edge shadow on a pale scanner
        # backing. An actual cut-out has exposed backing at this position.
        outer = np.arange(-max(3, round(.9*ppm)), -max(1, round(.5*ppm)))
        edge = np.arange(-max(1, round(.20*ppm)), max(2, round(.34*ppm))+1)
        if y.min()+outer.min() < 0 or y.max()+edge.max() >= gray.shape[0]:
            continue
        backing = np.median(gray[y[:, None]+outer, x[:, None]], axis=1)
        wall = np.min(gray[y[:, None]+edge, x[:, None]], axis=1)
        evidence = (backing >= 215) & (backing-wall >= 5)
        blocks = np.array_split(evidence, max(1, len(x)//max(2, round(ppm))))
        if not weak and min(np.mean(block) for block in blocks) < .65:
            continue
        for column, start, stop in zip(x, y, depth[a:b]):
            paper[start:stop, column] = 1


def measure_light_foldout_line(gray, columns, slope, estimate, ppm, *, reach):
    """Local source gradients along a continuous edge on pale backing."""
    columns = columns[::max(1, round(.18*ppm))]
    if len(columns) < 9:
        return None
    radius = max(1, round(.18*ppm))
    step = max(.5, .04*ppm)
    offsets = np.arange(estimate-reach*ppm, estimate+reach*ppm+step, step)
    rows = np.rint(offsets[:, None] + slope*columns).astype(int)
    valid = (rows >= radius) & (rows+radius < gray.shape[0])
    rows = np.clip(rows, radius, gray.shape[0]-radius-1)
    exterior = gray[rows-radius, columns].astype(np.float32)
    interior = gray[rows+radius, columns].astype(np.float32)
    drop = np.where(valid & (exterior >= 205), np.clip(exterior-interior, 0, 25), 0)
    thirds = np.array_split(drop, 3, axis=1)
    support = np.min([np.mean(block >= 4, axis=1) for block in thirds], axis=0)
    strength = np.mean(drop, axis=1)
    best = int(np.argmax(np.where(support >= .55, strength, 0)))
    if support[best] < .55 or strength[best] < 5:
        return None
    return offsets[best]


def foldout_on_light(gray, ppm, backing, contrast, rail=False):
    width = max(3, round(.7 * ppm) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (width, width))
    mask = np.uint8(gray < backing - contrast)
    # Temporarily omit a dark rail while finding the main sheet. Restore the
    # side only if a straight paper edge is measurable in the original pixels.
    reach = round(3 * ppm) if rail else 0
    mask[:, :reach] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    center, (w, h), angle = cv2.minAreaRect(contour)
    long, short = sorted((w / ppm, h / ppm), reverse=True)
    if not (258 <= long <= 313 and 112 <= short <= 132 and cv2.contourArea(contour) >= .94*w*h):
        return None
    x, y, cw, ch = cv2.boundingRect(contour)
    if min(x, y, gray.shape[1]-x-cw, gray.shape[0]-y-ch) < .20 * ppm:
        return None
    paper = np.zeros_like(gray)
    cv2.drawContours(paper, [contour], -1, 1, cv2.FILLED)
    if rail and not restore_foldout_rail_edge(gray, paper, reach, ppm):
        return None
    for field, face in ((gray, paper), (gray[::-1], paper[::-1]),
                        (gray.T, paper.T), (gray.T[::-1], paper.T[::-1])):
        recover_light_paper_edge(field, face, ppm, weak=contrast < 42)
    contour = max(cv2.findContours(paper, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0],
                  key=cv2.contourArea)
    angle = (angle + (90 if w < h else 0) + 90) % 180 - 90
    return (long, short), contour, center, angle


def restore_foldout_rail_edge(gray, paper, reach, ppm):
    """Measure the edge beside the rail using the direction of the long edges."""
    h, w = gray.shape
    columns = np.arange(round(.24*w), round(.76*w), max(1, round(ppm)))
    body = paper[:, columns]
    if not body.any(axis=0).all():
        return False
    top = body.argmax(axis=0)
    bottom = h-1-body[::-1].argmax(axis=0)
    angle = np.mean([np.polyfit(columns, edge, 1)[0] for edge in (top, bottom)])
    if abs(angle) > .09:
        return False
    # Both ends of the narrow strip continue from measured edges next to it.
    # Use the long-edge slope to avoid tilting a tiny crop towards individual
    # dark spots along the edge of a pale barcode flap.
    ends = np.arange(reach+round(.6*ppm), round(17*ppm))
    top_y = measure_light_foldout_line(gray, ends, angle, np.median(top-angle*columns), ppm, reach=3.5)
    lower = measure_light_foldout_line(gray[::-1], ends, -angle,
                                      h-1-np.median(bottom-angle*columns), ppm, reach=3.5)
    if top_y is None or lower is None:
        return False
    bottom_y = h-1-lower
    rows = np.arange(round(top_y+5*ppm), round(bottom_y-5*ppm), max(1, round(.7*ppm)))
    if len(rows) < 20:
        return False
    center_y = (top_y+bottom_y)/2
    gray_strip = cv2.GaussianBlur(gray[:, :round(6*ppm)].astype(np.float32), (0, 0), max(.5, .10*ppm))
    radius = max(1, round(.14*ppm))
    gradient = abs(gray_strip[:, 2*radius:] - gray_strip[:, :-2*radius])
    center_x = np.arange(.3*ppm, reach+ppm, .5)
    line = center_x[:, None] - angle * (rows-center_y)
    x = np.rint(line-radius).astype(int)
    valid = (x >= 0) & (x < gradient.shape[1])
    measured = gradient[rows, np.clip(x, 0, gradient.shape[1]-1)] * valid
    thirds = np.array_split(measured, 3, axis=1)
    support = np.min([np.mean(block >= 10, axis=1) for block in thirds], axis=0)
    strength = np.min([np.mean(np.minimum(block, 42), axis=1) for block in thirds], axis=0)
    best = int(np.argmax(np.where(support >= .72, strength, 0)))
    if support[best] < .72 or strength[best] < 15:
        return False
    # If two distinct source lines fit equally well, the paper boundary is
    # ambiguous and the crop must stay unavailable.
    alternatives = abs(center_x-center_x[best]) > .45*ppm
    if np.any(alternatives & (support >= .72) & (strength >= .94*strength[best])):
        return False
    y, x = np.ogrid[:h, :ends[-1]+1]
    side = center_x[best] - angle*(y-center_y)
    top_at_x, bottom_at_x = top_y + angle*x, bottom_y + angle*x
    if side[round(top_y):round(bottom_y)+1].min() < .20*ppm:
        return False
    extension = (x >= side) & (y >= top_at_x) & (y <= bottom_at_x)
    paper[:, :extension.shape[1]] |= extension
    return True


def foldout_outline(small, ppm):
    """Measure a complete folded outside on either dark or light backing."""
    dark = dark_foldout_outline(small, ppm)
    if dark is not None:
        return dark
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    frame = sorted(np.array(gray.shape) / ppm)
    if not (112 <= frame[0] <= 150 and 258 <= frame[1] <= 330):
        return None
    border = [np.median(edge) for edge in (gray[:, 0], gray[0], gray[:, -1], gray[-1])]
    light = [value for value in border if value >= 220]
    if len(light) < 3 or np.ptp(light) > 25:
        return None
    backing = np.median(light)
    outline = foldout_on_light(gray, ppm, backing, 42)
    if outline is None:
        outline = foldout_on_light(gray, ppm, backing, 20)
    if outline is not None:
        return outline
    dark_sides = [side for side, value in enumerate(border) if value < 35]
    if len(dark_sides) == 1:
        turns = dark_sides[0]
        rotated = np.rot90(gray, turns)
        if np.median(rotated[:, round(3*ppm)]) >= 70:
            found = foldout_on_light(rotated, ppm, backing, 20, rail=True)
            if found is not None:
                # Put the contour back in the unchanged source frame.
                mask = np.zeros_like(rotated)
                cv2.drawContours(mask, [found[1]], -1, 1, cv2.FILLED)
                contour = max(cv2.findContours(np.rot90(mask, -turns).copy(), cv2.RETR_EXTERNAL,
                                              cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea)
                center, (w, h), angle = cv2.minAreaRect(contour)
                long, short = sorted((w / ppm, h / ppm), reverse=True)
                angle = (angle + (90 if w < h else 0) + 90) % 180 - 90
                return (long, short), contour, center, angle
    return None


def front_on_foldout(corners, outline, ppm):
    """One full matched front and one complete adjoining printed panel."""
    panel = corners[1]-corners[0]
    across = panel/np.linalg.norm(panel)
    down = corners[2]-corners[1]
    down /= np.linalg.norm(down)
    projected = (outline[1].reshape(-1, 2) - corners[0])/ppm
    x, y = projected @ across, projected @ down
    width = np.linalg.norm(panel)/ppm
    height = np.linalg.norm(corners[2]-corners[1])/ppm
    extras = sorted((-x.min(), x.max()-width))
    return (115 <= width <= 150 and 112 <= height <= 132 and abs(y.min()) <= .03*height and abs(y.max()-height) <= .03*height
            and -2 <= extras[0] <= 40 and 112 <= extras[1] <= 150)


def dark_maxi_profile(outline, ppm):
    """The two long edges, from physical paper measured in millimetres."""
    _, contour, center, angle = outline
    pose = cv2.getRotationMatrix2D(center, angle, 1)
    polygon = cv2.transform(contour, pose).reshape(-1, 2)
    x0, y0 = np.floor(polygon.min(axis=0)).astype(int)
    width, height = np.ceil(polygon.max(axis=0) - [x0, y0]).astype(int) + 1
    card = np.zeros((height, width), np.uint8)
    cv2.fillPoly(card, [np.rint(polygon - [x0, y0]).astype(np.int32)], 1)
    columns = np.rint(np.linspace(.015, .985, 128) * (width-1)).astype(int)
    profile = np.array([card[:, columns].argmax(axis=0), card[::-1, columns].argmax(axis=0)]) / ppm
    return profile - np.median(profile, axis=1, keepdims=True)


def matching_dark_maxi_profiles(first, second):
    if first is None or second is None:
        return False
    for mirrored in (second[:, ::-1], second[::-1]):
        active = (np.abs(first) > .6) | (np.abs(mirrored) > .6)
        if active.sum() >= 8 and np.percentile(np.abs(first-mirrored)[active], 80) <= .65:
            return True
    return False


def compact_maxi_outline(small, ppm, *, frame_inset=0, preserve_dark_print=False, joined_print=False):
    """Recognize the two notches of a complete maxi leaf on coloured backing."""
    if frame_inset:
        interior = small[frame_inset:-frame_inset, frame_inset:-frame_inset]
        result = compact_maxi_outline(interior, ppm, preserve_dark_print=preserve_dark_print,
                                      joined_print=joined_print)
        if result is None:
            return None
        kind, dimensions, contour = result
        return kind, dimensions, contour + frame_inset
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    height, width = lab.shape[:2]
    band = max(3, round(1.0 * ppm))
    if min(height, width) <= 2 * band:
        return None
    corners = (lab[:band, :band], lab[:band, -band:], lab[-band:, :band], lab[-band:, -band:])
    samples = np.array([np.median(corner.reshape(-1, 3), axis=0) for corner in corners])
    colour = np.median(samples, axis=0)
    if np.linalg.norm(colour[1:] - 128) < 12 or np.max(np.linalg.norm(samples[:, 1:] - colour[1:], axis=1)) > 5:
        return None
    background = np.linalg.norm(lab[:, :, 1:] - colour[1:], axis=2) < 9
    if preserve_dark_print:
        # A saturated illustration can share the backing's hue while being
        # substantially darker. Keep that ink in the paper silhouette.
        background &= lab[:, :, 0] > colour[0] - 24
    if joined_print:
        background &= abs(lab[:, :, 0] - colour[0]) < 22
    background = background.astype(np.uint8)
    gap = max(1, round(.34 * ppm))
    background = cv2.morphologyEx(background, cv2.MORPH_CLOSE, np.ones((2 * gap + 1, 2 * gap + 1), np.uint8))
    foreground = 1 - background
    if joined_print:
        # Bridge gaps in dense print at the paper's edge while testing the
        # measured dimensions and both notches below.
        n = 2 * round(2.6 * ppm) + 1
        foreground = cv2.morphologyEx(foreground, cv2.MORPH_CLOSE, np.ones((n, n), np.uint8))
    _, labels = cv2.connectedComponents(foreground)
    touching = np.unique(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1])))
    enclosed = (~np.isin(labels, touching)).astype(np.uint8)
    contours, _ = cv2.findContours(enclosed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    outline = max(contours, key=cv2.contourArea)
    center, (w, h), angle = cv2.minAreaRect(outline)
    long, short = sorted((w / ppm, h / ppm), reverse=True)
    if not (115 <= short <= 128 and cv2.contourArea(outline) >= .94 * w * h):
        return None
    if 149 <= long <= 173:
        part = 'front'
    elif 124 <= long <= 138:
        part = 'insert'
    else:
        return None
    angle = (angle + (90 if w < h else 0) + 90) % 180 - 90
    profile = dark_maxi_profile(((long, short), outline, center, angle), ppm)
    # A true flap has a narrower, sustained plateau on both long edges,
    # at the same end. Reject rectangular tray cards and stray edge gaps.
    if np.quantile(np.abs(profile[:, 40:88]), .90) > (.95 if joined_print else .65):
        return None
    for end in (profile, profile[:, ::-1]):
        depth = np.median(end[:, 4:13], axis=1)
        flat_end = np.abs(end[:, 95:116])
        if (np.all((.75 <= depth) & (depth <= 4.0))
                and np.quantile(flat_end, .90) <= .65
                and np.max(flat_end) <= (1.35 if joined_print else .65) + 1 / ppm
                and abs(depth[0] - depth[1]) <= 1.0):
            return part, (long, short), outline
    return None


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
