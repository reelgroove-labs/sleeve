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
