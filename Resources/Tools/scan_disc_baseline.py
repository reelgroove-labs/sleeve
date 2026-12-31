"""Measure the direction and baseline of printed CD text."""

import difflib
import math
import subprocess
import re
import tempfile
from pathlib import Path

import cv2
import numpy as np


def normal(text):
    return ''.join(c for c in text.casefold() if c.isalnum())


def separated_print_rules(image):
    """Measure long, parallel print edges in separate areas of a photo-aligned CD."""
    gray = cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2GRAY)
    if gray.dtype == np.uint16:
        gray = (gray >> 8).astype(np.uint8)
    lines = cv2.createLineSegmentDetector(cv2.LSD_REFINE_NONE).detect(gray)[0]
    if lines is None:
        return None

    height, width = gray.shape
    segments = lines.reshape(-1, 2, 2) / np.array([width, height])
    centers = segments.mean(axis=1)
    delta = segments[:, 1] - segments[:, 0]
    lengths = np.linalg.norm(delta, axis=1)
    angles = (np.degrees(np.arctan2(delta[:, 1], delta[:, 0])) + 90) % 180 - 90
    valid = (lengths >= .095) & (np.abs(angles) <= 1) & (np.linalg.norm(centers - .5, axis=1) < .39)
    edges = np.flatnonzero(valid)
    # Opposite edges of a thin rule are one observation. Keep its longest edge.
    rules = []
    for edge in sorted(edges, key=lambda index: -lengths[index]):
        if not any(abs(centers[edge, 1] - centers[other, 1]) < .006
                   and abs(centers[edge, 0] - centers[other, 0]) < .04 for other in rules):
            rules.append(edge)
    if len(rules) < 3:
        return None

    votes = angles[rules]
    positions = centers[rules]
    groups = []
    for angle in votes:
        agree = np.abs(votes - angle) <= .13
        chosen = positions[agree]
        if (len(chosen) >= 3 and np.ptp(chosen[:, 0]) >= .15 and np.ptp(chosen[:, 1]) >= .07):
            groups.append((int(agree.sum()), float(np.median(votes[agree]))))
    if not groups:
        return None
    count, tilt = max(groups)
    if any(n >= count - 1 and abs(other - tilt) > .18 for n, other in groups):
        return None
    return round(-tilt, 2)


def dark_print_projection_tilt(image):
    """Confirm a small photo tilt across separate patches of faint print."""
    if image.ndim != 3 or image.shape[2] != 4:
        return 0.0
    size = 1050
    preview = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
    maximum = np.iinfo(image.dtype).max
    opaque = preview[:, :, 3] >= .98 * maximum
    gray = cv2.cvtColor(preview[:, :, :3], cv2.COLOR_BGR2GRAY).astype(np.float32) * (255 / maximum)
    if not opaque.any() or np.median(gray[opaque]) > 35:
        return 0.0
    ink = gray - cv2.GaussianBlur(gray, (0, 0), 3)
    height, width = 72, 195
    angles = np.arange(-4, 4.01, .10) + .013
    transforms = [cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1) for angle in angles]
    votes = []
    for y in range(120, 850, 42):
        for x in range(100, 755, 55):
            if not opaque[y:y + height, x:x + width].all():
                continue
            patch = ink[y:y + height, x:x + width]
            if np.std(patch) < .45:
                continue
            scores = []
            for transform in transforms:
                aligned = cv2.warpAffine(patch, transform, (width, height))[9:-9, 8:-8]
                scores.append(float(np.mean(np.diff(aligned.mean(axis=1)) ** 2)))
            peak = int(np.argmax(scores))
            if 8 <= peak < len(scores) - 8 and scores[peak] > 1.24 * max(scores[peak - 8], scores[peak + 8]):
                votes.append((float(angles[peak]), x, y))
    candidates = []
    for angle, _, _ in votes:
        if not .65 <= abs(angle) <= 3.2:
            continue
        agree = [(a, x, y) for a, x, y in votes if abs(a - angle) <= .34]
        if len(agree) < 7:
            continue
        slopes, xs, ys = np.asarray(agree).T
        if np.ptp(xs) >= width and np.ptp(ys) >= 2 * height and len(set(ys)) >= 3:
            candidates.append((len(agree), float(np.median(slopes))))
    if not candidates:
        return 0.0
    count, tilt = max(candidates)
    if any(n >= .75 * count and abs(a - tilt) > .65 for n, a in candidates):
        return 0.0
    # Revisit the confirmed marks at native resolution. Join neighbouring
    # windows on each row to give the finer angle search a longer baseline.
    native = cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2GRAY)
    scale = native.shape[0] / size
    agreed = [(x, y) for angle, x, y in votes if abs(angle - tilt) <= .34]
    refined = []
    for y in sorted({y for _, y in agreed}):
        xs = sorted(x for x, row in agreed if row == y)
        groups = np.split(xs, np.flatnonzero(np.diff(xs) > width // 2) + 1)
        for group in groups:
            left, right = round(group[0] * scale), round((group[-1] + width) * scale)
            top, bottom = round(y * scale), round((y + height) * scale)
            patch = native[top:bottom, left:right].astype(np.float32)
            patch -= cv2.GaussianBlur(patch, (0, 0), 2.5 * scale)
            h, w = patch.shape
            margin = math.ceil(w * math.sin(math.radians(4)) / 2) + 3
            if h <= 2 * margin + 6:
                continue
            fine_angles = tilt + np.arange(-.50, .501, .025)
            scores = []
            for angle in fine_angles:
                matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
                sharp = cv2.warpAffine(patch, matrix, (w, h))[margin:-margin, 8:-8]
                scores.append(float(np.mean(np.diff(sharp.mean(axis=1)) ** 2)))
            peak = int(np.argmax(scores))
            if 0 < peak < len(scores) - 1:
                refined.append((float(fine_angles[peak]), y))
    if len(refined) >= 3 and np.ptp([row for _, row in refined]) >= 2 * height:
        fine = float(np.median([angle for angle, _ in refined]))
        agree = [(angle, row) for angle, row in refined if abs(angle - fine) <= .22]
        if len(agree) >= 3 and len(agree) >= .6 * len(refined) and np.ptp([row for _, row in agree]) >= 2 * height:
            tilt = float(np.median([angle for angle, _ in agree]))
    return round(-tilt, 2)


def straight_ink_angle(grey, box, peak_gain=.025, *, reach_fraction=.063):
    """Project locally contrasted ink at candidate angles, without trusting OCR box angles."""
    x0, y0, x1, y1 = box
    trim = round((x1 - x0) * .04)
    reach = round((x1 - x0) * reach_fraction)
    patch = grey[max(0, y0 - reach):y1 + reach, x0 + trim:x1 - trim].astype(np.float32)
    if min(patch.shape) < 12:
        return None
    local = cv2.GaussianBlur(patch, (0, 0), 12)
    ink = np.maximum(0, local - patch - 7)
    if np.count_nonzero(ink) < 60:
        return None
    height, width = ink.shape
    scores = []
    angles = np.linspace(-6, 6, 121) + .013
    for angle in angles:
        transform = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1)
        projection = cv2.warpAffine(ink, transform, (width, height)).sum(axis=1)
        scores.append(float(projection @ projection))
    best = int(np.argmax(scores))
    if best < 7 or best >= len(angles) - 7:
        return None
    if scores[best] < (1 + peak_gain) * max(scores[best - 7], scores[best + 7]):
        return None
    return float(angles[best])


def fast_vision_rows(photo, timeout=8):
    """Use Vision directly, even when Sleeve's primary reader is Tesseract."""
    from scan_upright import OCR

    vision = Path(OCR).with_name('sleeve_ocr_vision')
    with tempfile.TemporaryDirectory() as work:
        source = str(Path(work) / 'print.png')
        if not cv2.imwrite(source, photo):
            return None
        try:
            result = subprocess.run([str(vision if vision.is_file() else OCR), source, '--fast-boxes'],
                                    capture_output=True, text=True, timeout=timeout, check=True)
        except (OSError, subprocess.SubprocessError):
            return None
    return result.stdout.splitlines()


def checked_photo_print_angle(image, pose, *, known_lines=()):
    """Measure separate straight rows, optionally requiring recognizable release text."""
    from scan_disc_text_recovery import gradient_angle

    height, width = image.shape[:2]
    colors = image[:, :, :3]
    if colors.dtype == np.uint16:
        colors = (colors >> 8).astype(np.uint8)
    if pose:
        transform = cv2.getRotationMatrix2D((width/2, height/2), -pose, 1)
        colors = cv2.warpAffine(colors, transform, (width, height))
    lab = cv2.cvtColor(colors, cv2.COLOR_BGR2LAB)
    equalize = cv2.createCLAHE(3.5, (12, 12))
    plain = cv2.cvtColor(colors, cv2.COLOR_BGR2GRAY)
    chroma = equalize.apply(lab[:, :, 2])
    rows = []
    known_text_read = False
    for view, region in ((plain, (0., 0., 1., 1.)), (chroma, (0., 0., 1., 1.)),
                         (plain, (.10, .59, .90, .91))):
        x0, y0, x1, y1 = [round(v*n) for v,n in zip(region,(width,height,width,height))]
        tile = view[y0:y1, x0:x1]
        scale = min(1., 1650/max(tile.shape))
        preview = cv2.resize(tile, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        for line in fast_vision_rows(preview, timeout=4) or ():
            fields = line.split('\t')
            if len(fields) != 3:
                continue
            text = normal(fields[1])
            if len(text) < 6:
                continue
            try:
                points = [tuple(map(float, s.split(','))) for s in fields[2].split(';')]
                xs, ys = zip(*points)
            except ValueError:
                continue
            box = (round(x0+min(xs)*tile.shape[1]), round(y0+(1-max(ys))*tile.shape[0]),
                   round(x0+max(xs)*tile.shape[1]), round(y0+(1-min(ys))*tile.shape[0]))
            left, top, right, bottom = box
            x, y = (left+right)/(2*width), (top+bottom)/(2*height)
            span = (right-left)/width
            if (not .073 <= span <= .76 or not .007*height <= bottom-top <= .09*height
                    or right-left < 2.6*(bottom-top) or math.hypot(x-.5,y-.5) > .435):
                continue
            # A catalogue number may be in a separate block. Its reading
            # direction corroborates the photo even when other rows set the tilt.
            if text in known_lines:
                known_text_read = True
            if any(abs(x-u) < .07 and abs(y-v) < .014 for u,v,_,_ in rows):
                continue
            slope = gradient_angle(view, box)
            if slope is None:
                continue
            votes = [a for g in (view, 255-view)
                     if (a := straight_ink_angle(g, box, .006, reach_fraction=.030)) is not None]
            if any(abs(slope-a) <= .34 for a in votes):
                rows.append((x, y, slope, span))
    if len(rows) < 3 or (known_lines and not known_text_read):
        return None
    cluster = max(([row for row in rows if abs(row[2]-pivot[2]) <= .32]
                   for pivot in rows), key=lambda group: (len(group), sum(row[3] for row in group)))
    x,y,slopes,widths = zip(*cluster)
    if len(cluster) < max(3, .64*len(rows)) or np.ptp(slopes) > .55 or np.ptp(y) < .037:
        return None
    return float(np.median(slopes)), len(cluster)


def printed_baseline(image, release_words, *, allow_title=False, min_tracks=2, light_ink=False):
    """Return a clockwise correction supported by parallel track rows or the full release title."""
    from scan_upright import ocr_unavailable

    if len(release_words) < 2 or ocr_unavailable():
        return None
    height, width = image.shape[:2]
    grey = cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2GRAY)
    if light_ink:
        grey = np.iinfo(grey.dtype).max - grey
    # Centre text can occur on either half. Exclude the circular rim when accepting rows.
    x0, x1 = round(.11 * width), round(.89 * width)
    y0, y1 = round(.12 * height), round(.88 * height)
    tile = grey[y0:y1, x0:x1]
    lo, hi = np.percentile(tile, (8, 92))
    if hi - lo < 12:
        return None
    contrasted = np.clip((tile.astype(np.float32) - lo) * (255 / (hi - lo)), 0, 255).astype(np.uint8)
    photo = cv2.resize(contrasted, None, fx=min(1., 1600 / tile.shape[1]),
                       fy=min(1., 1600 / tile.shape[1]), interpolation=cv2.INTER_AREA)
    rows = fast_vision_rows(photo)
    if rows is None:
        return None
    title = normal(release_words[1])
    tracks = [normal(t) for t in release_words[2:] if len(normal(t)) >= 8]
    votes, headings = {}, []
    for row in rows:
        fields = row.split('\t')
        if len(fields) < 3:
            continue
        printed = fields[1]
        number = re.match(r'^([1-9]|[iIl])(?:[.)]|\s)\s*', printed)
        content = normal(printed[number.end():] if number else printed)
        is_title = allow_title and not number and len(title) >= 8 and difflib.SequenceMatcher(None, title, content).ratio() >= .86
        is_track = number and len(content) >= 7 and any(
            t.startswith(content) or content.startswith(t[:min(len(t), 12)]) for t in tracks)
        if not (is_title or is_track):
            continue
        try:
            points = [tuple(map(float, s.split(','))) for s in fields[2].split(';')]
            xs, ys = zip(*points)
        except ValueError:
            continue
        box = (round(x0 + min(xs) * tile.shape[1]), round(y0 + (1 - max(ys)) * tile.shape[0]),
               round(x0 + max(xs) * tile.shape[1]), round(y0 + (1 - min(ys)) * tile.shape[0]))
        if (box[2] - box[0] < .11 * width or box[3] - box[1] > .065 * height
                or any(math.hypot(x / width - .5, y / height - .5) > .43
                       for x in box[::2] for y in box[1::2])):
            continue
        angle = straight_ink_angle(grey, box)
        if angle is None:
            continue
        if is_title:
            # One title is enough only if both halves independently have the same baseline.
            left, top, right, bottom = box
            mid = (left + right) // 2
            halves = [straight_ink_angle(grey, b, .006) for b in
                      ((left, top, mid, bottom), (mid, top, right, bottom))]
            if all(a is not None and abs(a - angle) <= .70 for a in halves):
                headings.append(angle)
        else:
            index = number[1].lower().replace('i', '1').replace('l', '1')
            votes.setdefault(index, angle)
    angles = list(votes.values())
    if len(angles) >= min_tracks:
        agreed = [a for a in angles if abs(a - np.median(angles)) <= .38]
        if len(agreed) >= max(min_tracks, len(angles) * .75):
            return round(-float(np.median(agreed)), 2)
    if not angles and len(headings) == 1:
        return round(-headings[0], 2)
    return None


def photo_track_baseline(image, release_words):
    """Test a tilted photo alignment against independently read track rows."""
    if sum(len(normal(track)) >= 8 for track in set(release_words[2:])) < 3:
        return None
    height, width = image.shape[:2]
    middle = image[height//5:4*height//5, width//5:4*width//5, :3]
    light_ink = np.median(middle) < .22 * np.iinfo(image.dtype).max
    matches = []
    for seed in (-11, 11):
        transform = cv2.getRotationMatrix2D((width / 2, height / 2), -seed, 1)
        preview = cv2.warpAffine(image[:, :, :3], transform, (width, height), flags=cv2.INTER_CUBIC)
        correction = printed_baseline(preview, release_words, min_tracks=3, light_ink=light_ink)
        if correction is not None:
            matches.append(round(seed + correction, 2))
    return matches[0] if len(matches) == 1 else None


def photo_title_baseline(image, release_words):
    """Recheck a coarse photo alignment against the full, straight release title."""
    title = normal(release_words[1]) if len(release_words) > 1 else ''
    if len(title) < 10:
        return None
    gray = cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2GRAY)
    if gray.dtype == np.uint16:
        gray = (gray >> 8).astype(np.uint8)
    h, w = gray.shape
    candidates = []
    for seed in (-11, 11):
        rotation = cv2.getRotationMatrix2D((w / 2, h / 2), -seed, 1)
        turned = cv2.warpAffine(gray, rotation, (w, h), flags=cv2.INTER_CUBIC)
        x0, x1 = round(.19*w), round(.81*w)
        for y0, y1 in ((round(.12*h), round(.47*h)), (round(.53*h), round(.88*h))):
            tile = turned[y0:y1, x0:x1]
            scale = min(1., 1250 / tile.shape[1])
            preview = cv2.resize(tile, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            for row in fast_vision_rows(preview, timeout=3) or ():
                fields = row.split('\t', 2)
                if len(fields) != 3 or normal(fields[1]) != title:
                    continue
                try:
                    corners = np.float32([point.split(',') for point in fields[2].split(';')])
                except ValueError:
                    continue
                if corners.shape != (4, 2):
                    continue
                x = x0+corners[:, 0]*tile.shape[1]
                y = y0+(1-corners[:, 1])*tile.shape[0]
                left, right, top, bottom = map(round, (min(x), max(x), min(y), max(y)))
                if not (.15*w < right-left < .60*w and .012*h < bottom-top < .055*h):
                    continue
                box = left, top, right, bottom
                mid = (left+right)//2
                for ink in (turned, 255-turned):
                    estimate = straight_ink_angle(ink, box, .012)
                    if estimate is None or abs(estimate) > 3.8:
                        continue
                    halves = [straight_ink_angle(ink, half, .003) for half in
                              ((left, top, mid, bottom), (mid, top, right, bottom))]
                    if all(angle is not None and abs(angle-estimate) <= .70 for angle in halves):
                        candidates.append(seed-estimate)
    if not candidates or np.ptp(candidates) > .65:
        return None
    correction = float(np.median(candidates))
    return round(correction, 2) if 7 <= abs(correction) <= 14.5 else None


def release_track(text, tracks):
    """A clipped OCR line can identify a track if it contains enough of its name."""
    read = normal(text)
    if len(read) < 12:
        return None
    matches = []
    for track in tracks:
        core = normal(track.split('(', 1)[0])
        full = difflib.SequenceMatcher(None, read, normal(track))
        # A qualifier such as Radio Version can recur without the track name.
        core_chars = sum(max(0, min(pos + size, len(core)) - pos)
                         for _, pos, size in full.get_matching_blocks())
        score = full.ratio() if core_chars >= 4 else 0
        if len(core) >= 12:
            score = max(score, difflib.SequenceMatcher(None, read[:12], core[:12]).ratio())
        matches.append((score, track))
    matches.sort(reverse=True)
    if not matches or matches[0][0] < .83:
        return None
    if len(matches) > 1 and matches[0][0] - matches[1][0] < .07:
        return None
    return matches[0][1]


def light_track_rows(rows, grey, region, tracks, offset, *, fine=False):
    """Match distinct release tracks and measure the baseline on the original light ink."""
    height, width = grey.shape
    x0, y0 = offset
    rh, rw = region.shape
    votes = {}
    inverted = 255 - grey
    for row in rows:
        try:
            _, text, quad = row.split('	')
            points = [tuple(map(float, s.split(','))) for s in quad.split(';')]
            xs, ys = zip(*points)
            if len(xs) != 4 or not all(0 <= v <= 1 for v in (*xs, *ys)):
                continue
        except ValueError:
            continue
        track = release_track(text, tracks)
        if track is None:
            continue
        left, right = (round(x0 + x * rw) for x in (min(xs), max(xs)))
        top, bottom = (round(y0 + (1 - y) * rh) for y in (max(ys), min(ys)))
        if not (.11 * width <= right - left <= .65 * width
                and .008 * height <= bottom - top <= .055 * height):
            continue
        if any(math.hypot(x / width - .5, y / height - .5) > .43
               for x in (left, right) for y in (top, bottom)):
            continue
        reach_fraction = .02 if fine else .063
        angle = straight_ink_angle(inverted, (left, top, right, bottom), .005,
                                   reach_fraction=reach_fraction)
        if angle is None:
            continue
        if track in votes:
            return None
        votes[track] = angle, top, bottom
    if len(votes) < 2:
        return None
    spans = sorted((top, bottom) for _, top, bottom in votes.values())
    for left, right in zip(spans, spans[1:]):
        # A tilted line's axis-aligned box can touch the next line.
        overlap = .15 * min(left[1]-left[0], right[1]-right[0]) if fine else 0
        if left[1] - right[0] > overlap:
            return None
    angles = [angle for angle, _, _ in votes.values()]
    if max(angles) - min(angles) > .45:
        return None
    return float(np.mean(angles)), list(votes)


def faint_track_turn(image, release_words, *, photo_aligned=False):
    """Second opinion for dark CDs. Require parallel release tracks in exactly one direction."""
    tracks = list(dict.fromkeys(t for t in release_words[2:] if len(normal(t)) >= 8))
    if len(tracks) < 2 or image.dtype not in (np.uint8, np.uint16) or image.ndim != 3 or image.shape[2] != 4:
        return None
    grey = cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2GRAY)
    max_value = np.iinfo(image.dtype).max
    if image.dtype == np.uint16:
        grey = np.rint(grey * (255 / max_value)).astype(np.uint8)
    h, w = grey.shape
    # Keep transparent regions and the circular copyright text out of the OCR.
    yy, xx = np.ogrid[:h, :w]
    mask = ((xx / w - .5)**2 + (yy / h - .5)**2 < .43**2) & (image[:, :, 3] > 220 / 255 * max_value)
    if not np.any(mask) or np.median(grey[mask]) > 35:
        return None
    votes = []
    rotations = (None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_COUNTERCLOCKWISE)
    for quarter, turn in enumerate(rotations[:1] if photo_aligned else rotations):
        rotated = cv2.rotate(grey, turn) if turn is not None else grey
        visible = cv2.rotate(mask.astype(np.uint8), turn).astype(bool) if turn is not None else mask
        height, width = rotated.shape
        x0, x1 = round(.14 * width), round(.86 * width)
        y0, y1 = round(.08 * height), round(.92 * height)
        tile = rotated[y0:y1, x0:x1]
        region = visible[y0:y1, x0:x1]
        lo, hi = np.percentile(tile[region], (12, 99.5))
        if hi - lo < 10:
            continue
        photo = np.clip((tile.astype(np.float32) - lo) * 255 / (hi - lo), 0, 255).astype(np.uint8)
        photo[~region] = 0
        # The ROI retains small track lettering while fast Vision stays bounded.
        scale = min(1., 2400 / max(photo.shape))
        if scale < 1:
            photo = cv2.resize(photo, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        rows = fast_vision_rows(photo, timeout=4)
        if rows is None:
            return None
        match = light_track_rows(rows, rotated, region, tracks, (x0, y0), fine=photo_aligned)
        if match:
            angle, found = match
            turn = -angle if photo_aligned else (90 * quarter - angle) % 360
            votes.append((round(turn, 2), found))
    return votes[0] if len(votes) == 1 else None


def numbered_print_turn(image, tracks, *, unknown_direction=False):
    """Match numbered release tracks and measure their ink at a useful OCR angle."""
    names = {int(t['position']): normal(t['title'].split('(', 1)[0])
             for t in tracks if str(t.get('position', '')).isdecimal() and t.get('title')}
    if len(names) < 3:
        return None
    size = image.shape[0]
    gray = cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2GRAY)
    gray = cv2.convertScaleAbs(gray, alpha=255/np.iinfo(gray.dtype).max)
    border = round(.13*size)
    extent = size-2*border
    clahe = cv2.createCLAHE(3, (12, 12))

    def observe(quarter, seed):
        view = np.rot90(gray, -quarter)
        affine = cv2.getRotationMatrix2D((size/2, size/2), seed, 1)
        turned = cv2.warpAffine(view, affine, (size,size)) if seed else np.ascontiguousarray(view)
        low = cv2.GaussianBlur(turned, (0,0), 12).astype(np.float32)
        enhanced = np.clip((turned-low)*4+210,0,255).astype(np.uint8)
        contrasted = clahe.apply(turned)
        candidates = []
        for image in (enhanced, contrasted):
            rows = fast_vision_rows(image[border:-border,border:-border], timeout=4)
            votes = {}
            for row in rows or ():
                fields = row.split('\t')
                if len(fields) != 3:
                    continue
                text = fields[1]
                match = re.match(r'^\s*([1-9Il])[.)\s]*', text)
                if not match:
                    continue
                number = int(match[1].replace('I','1').replace('l','1'))
                name = names.get(number, '')
                body = normal(text[match.end():])
                if len(name) < 4 or len(body) < len(name):
                    continue
                if difflib.SequenceMatcher(None, name, body[:len(name)]).ratio() < .76:
                    continue
                try:
                    xs, ys = zip(*(tuple(map(float,p.split(','))) for p in fields[2].split(';')))
                except ValueError:
                    continue
                box = (round(border+min(xs)*extent), round(border+(1-max(ys))*extent),
                       round(border+max(xs)*extent), round(border+(1-min(ys))*extent))
                x0,y0,x1,y1 = box
                if not (.065*size <= x1-x0 <= .60*size and .007*size <= y1-y0 <= .055*size):
                    continue
                if max(math.hypot(x/size-.5,y/size-.5) for x in (x0,x1) for y in (y0,y1)) > .45:
                    continue
                angle = straight_ink_angle(image, box, .004, reach_fraction=.017)
                if angle is not None:
                    votes[number] = (angle, (y0+y1)/2, text)
            for angle, _, _ in votes.values():
                group = [v for _, v in sorted(votes.items()) if abs(v[0]-angle) <= .34]
                if len(group) >= 2 and all(b[1]-a[1] > .013*size for a,b in zip(group,group[1:])):
                    candidates.append((len(group), float(np.median([v[0] for v in group])),
                                       [v[2] for v in group]))
        if not candidates:
            return None
        count, tilt, found = max(candidates, key=lambda a:a[0])
        if any(other_count >= count and abs(other-tilt) > .6 for other_count,other,_ in candidates):
            return None
        return round(90*quarter-seed-tilt,2), found

    if not unknown_direction:
        # Keep a close photo alignment when corroborating print is already
        # level. A slanted photo can need a larger correction.
        direct = observe(0,0)
        if direct is not None and abs(direct[0]) <= .55:
            return direct
    for quarter in ((1,3,2,0) if unknown_direction else (0,)):
        for seed in (5,-5,0) if unknown_direction else (5,-5):
            result = observe(quarter,seed)
            if result is not None:
                return result
    return None


def parallel_rule_angle(image, *, horizontal=False):
    """Undirected inclination of at least three separate straight printed rules."""
    gray = cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2GRAY)
    if gray.dtype == np.uint16:
        gray = (gray >> 8).astype(np.uint8)
    width = min(gray.shape)
    lines = cv2.createLineSegmentDetector(cv2.LSD_REFINE_NONE).detect(gray)[0]
    if lines is None:
        return None
    segments = lines.reshape(-1, 2, 2) / width
    centers = segments.mean(1) - .5
    delta = segments[:, 1] - segments[:, 0]
    lengths = np.linalg.norm(delta, axis=1)
    angles = np.degrees(np.arctan2(delta[:, 1], delta[:, 0])).astype(float)
    radius = np.linalg.norm(centers, axis=1)
    valid = (lengths >= .064) & (radius < .405) & (radius > .10)
    votes = []
    if horizontal:
        valid &= np.abs((angles+90) % 180-90) < 1.0
    for seed in angles[valid]:
        distances = (angles - seed + 90) % 180 - 90
        indices = np.flatnonzero(valid & (np.abs(distances) < .24))
        if len(indices) < 3:
            continue
        theta = math.radians(seed)
        offsets = centers @ np.array([-math.sin(theta), math.cos(theta)])
        rows = []
        for i in sorted(indices, key=lambda idx: -lengths[idx]):
            if all(abs(offsets[i]-offsets[j]) > .006 for j in rows):
                rows.append(i)
        if len(rows) < 3 or np.ptp(offsets[rows]) < .033:
            continue
        angle = (seed + np.median(distances[rows]) + 90) % 180 - 90
        votes.append((len(rows), float(angle)))
    if not votes:
        return None
    count, slope = max(votes)
    if any(n >= count-1 and abs((other-slope+90) % 180-90) > .35 for n, other in votes):
        return None
    return slope, count


def recover_rule_turn(image, render, *, check_photo=False):
    """Use OCR only to resolve the 180-degree ambiguity, never to set the slope."""
    import time
    from scan_disc_text_recovery import tesseract_rows

    reading = parallel_rule_angle(image)
    if reading is None and check_photo and min(image.shape[:2]) > 1600:
        # Fine halftone dots split thin rules. Only estimate the axis at a
        # lower resolution. Recheck the rendered result at native size.
        reading = parallel_rule_angle(cv2.resize(image, None, fx=.75, fy=.75,
                                                  interpolation=cv2.INTER_AREA))
    if reading is None:
        return None
    slope, count = reading
    # A vertical logo or a small difference is not a reason to override a photo.
    if check_photo and (count < 4 or not 3 < abs(slope) < 87):
        return None
    size = 1500
    gray = cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2GRAY)
    if gray.dtype == np.uint16:
        gray = (gray >> 8).astype(np.uint8)
    h, w = gray.shape
    matrix = cv2.getRotationMatrix2D((w/2, h/2), slope, size / min(h, w))
    matrix[:, 2] += ((size-w)/2, (size-h)/2)
    if check_photo:
        # Isolate contrasting ink even when its luminance matches the silver substrate.
        colors = image[:, :, :3]
        if colors.dtype == np.uint16:
            colors = (colors >> 8).astype(np.uint8)
        sample = cv2.cvtColor(cv2.warpAffine(colors, matrix, (size, size)), cv2.COLOR_BGR2LAB)[:, :, 2].copy()
    else:
        sample = cv2.warpAffine(gray, matrix, (size, size))
    y, x = np.ogrid[:size, :size]
    sample[(x-size/2)**2+(y-size/2)**2 > (.45*size)**2] = 128 if check_photo else 255
    sample = cv2.adaptiveThreshold(sample, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                  cv2.THRESH_BINARY, 51, 7 if check_photo else 13)
    deadline = time.monotonic() + 6
    def support(view):
        rows = tesseract_rows(view, deadline=deadline)
        scores = [float(fields[0]) for fields in (row.split('\t') for row in rows)
                  if len(fields) >= 2 and len(normal(fields[1])) >= 4]
        strong = sum(score >= .80 for score in scores)
        if check_photo and strong == 2 and sum(score >= .90 for score in scores) == 2:
            return sum(score >= .60 for score in scores)
        return strong
    up = support(sample)
    down = support(cv2.rotate(sample, cv2.ROTATE_180))
    if time.monotonic() >= deadline or max(up, down) < (3 if check_photo else 2) or abs(up-down) < 2:
        return None
    correction = round(((180 if down > up else 0) - slope + 180) % 360 - 180, 3)
    candidate = render(correction) if abs(correction) >= .15 else image
    if candidate is None:
        return None
    final = parallel_rule_angle(candidate, horizontal=True)
    if final is None or abs(final[0]) > .18:
        return None
    return candidate, correction, count, abs(final[0]), max(up, down)
