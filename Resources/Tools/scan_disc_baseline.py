"""Measure printed text after a Discogs photo has established the CD's orientation."""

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


def straight_ink_angle(grey, box, peak_gain=.025):
    """Project locally contrasted ink at candidate angles, without trusting OCR box angles."""
    x0, y0, x1, y1 = box
    trim = round((x1 - x0) * .04)
    reach = round((x1 - x0) * .063)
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


def printed_baseline(image, release_words, *, allow_title=False):
    """Return a clockwise correction supported by parallel track rows or the full release title."""
    from scan_upright import OCR, ocr_unavailable

    if len(release_words) < 2 or ocr_unavailable():
        return None
    height, width = image.shape[:2]
    grey = cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2GRAY)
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
    with tempfile.TemporaryDirectory() as work:
        source = str(Path(work) / 'print.png')
        cv2.imwrite(source, photo)
        # Use the same axis-aligned Vision boxes with either primary OCR
        # engine. This extra measurement never starts the accurate reader.
        vision = Path(OCR).with_name('sleeve_ocr_vision')
        try:
            rows = subprocess.run([str(vision if vision.is_file() else OCR), source, '--fast-boxes'],
                                  capture_output=True, text=True, timeout=8).stdout.splitlines()
        except (OSError, subprocess.TimeoutExpired):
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
    if len(angles) >= 2:
        agreed = [a for a in angles if abs(a - np.median(angles)) <= .38]
        if len(agreed) >= max(2, len(angles) * .75):
            return round(-float(np.median(agreed)), 2)
    if not angles and len(headings) == 1:
        return round(-headings[0], 2)
    return None
