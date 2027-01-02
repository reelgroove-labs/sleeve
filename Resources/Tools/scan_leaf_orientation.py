"""Last-resort orientation for large, unrecognised booklet pages."""
import json
import os
from cd_ocr.location import word_reader
import subprocess
import tempfile
import time
import cv2 as cv
import numpy as np
import scan_vinyl_ocr


def portrait(gray, *, dense=False):
    folder = getattr(getattr(cv, 'data', None), 'haarcascades', '')
    if not folder:
        return None
    detectors = [cv.CascadeClassifier(folder + 'haarcascade_' + key + '.xml')
                 for key in ('frontalface_default', 'frontalface_alt2', 'eye')]
    if any(item.empty() for item in detectors):
        return None
    turns = []
    scale, neighbours = (1.05, 3) if dense else (1.08, 4)
    for n in range(4):
        view = cv.copyMakeBorder(np.rot90(gray, -n), 170,170,170,170,cv.BORDER_REPLICATE)
        hits = [det.detectMultiScale(view, scale, neighbours, minSize=(320,320)) for det in detectors[:2]]
        if any(len(group) != 1 for group in hits):
            continue
        x,y,w,h = map(float,hits[0][0])
        if np.max(np.abs(hits[0][0]-hits[1][0])) > .2*w:
            continue
        eyes = detectors[2].detectMultiScale(view, scale, neighbours, minSize=(70,70))
        centers = [((a+s/2-x)/w,(b+t/2-y)/h) for a,b,s,t in eyes]
        if any(.11 < l < .46 and .54 < r < .89 and .2 < v < .55 and abs(v-z)<.065
               and .24 < r-l < .58 for l,v in centers for r,z in centers):
            turns.append(n*90)
    return turns[0] if len(turns)==1 else None


def _tesseract():
    return word_reader()


def _deadline(seconds, deadline=None):
    """The earlier full-page read and these crops share one allowance."""
    end = time.monotonic() + seconds
    reader = scan_vinyl_ocr.current()
    if reader is not None:
        reader.remaining()  # Load the original deadline, also across processes.
        end = min(end, reader.end)
    return end if deadline is None else min(end, deadline)


def _local_word_pages(probes, end):
    """Run one bundled worker. A missing page invalidates the whole comparison."""
    from cd_ocr.recognize import RUNTIME
    node, script = RUNTIME / 'node', RUNTIME / 'vision-compatible.cjs'
    if not os.access(node, os.X_OK) or not script.is_file():
        return None
    with tempfile.TemporaryDirectory() as folder:
        paths = []
        for index, probe in enumerate(probes):
            path = os.path.join(folder, f'{index}.png')
            if time.monotonic() >= end or not cv.imwrite(path, probe):
                return None
            paths.append(path)
        remaining = end - time.monotonic()
        if remaining <= 0:
            return None
        proc = subprocess.run([str(node), str(script), *paths], capture_output=True, timeout=remaining)
        if proc.returncode or time.monotonic() >= end:
            return None
        pages = proc.stdout.splitlines()
    if len(pages) != len(paths):
        return None
    results = []
    for raw in pages:
        words = []
        for line_id, line in enumerate(json.loads(raw)['lines']):
            for item in line['words']:
                box = item['bbox']
                words.append((line_id, item['text'].strip(), float(item['confidence']),
                              box['x1'] - box['x0'], box['y1'] - box['y0']))
        results.append(words)
    return results


def booklet_word_rotations(tile, deadline, *, limit=2):
    """Compare all four turns of the same patch before accepting any text."""
    from cd_ocr.location import PACKAGED
    turns = [np.rot90(tile, -n) for n in range(4)]
    if not PACKAGED:
        pages = []
        for turn in turns:
            words = _read_words(turn, 11, deadline, limit=limit)
            if words is None:
                return None
            pages.append(words)
        return pages
    # In the app, even the command named tesseract starts Node. Loading
    # the language data once per angle can exhaust the page budget.
    end = min(deadline, time.monotonic() + 5)
    try:
        pages = _local_word_pages(turns, end)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, subprocess.SubprocessError, cv.error):
        pages = None
    if time.monotonic() >= end:
        pages = None
    reader = scan_vinyl_ocr.current()
    if reader is not None:
        if pages is None:
            reader.mark('booklet-incomplete')
        elif any(pages):
            reader.mark('fallback')
            reader.mark('used-local')
    return pages


def _read_words(probe, psm, deadline, limit=3):
    """An incomplete reading cannot count as an empty vote against the other direction."""
    words = _try_words(probe, psm, deadline, limit)
    reader = scan_vinyl_ocr.current()
    if reader is not None:
        if words is None:
            # A local probe may time out before the shared budget is exhausted.
            # Keep the regular reader available and retry unresolved pages on resume.
            reader.mark('booklet-incomplete')
        elif words:
            reader.mark('fallback')
            reader.mark('used-local')
    return words


def _try_words(probe, psm, deadline, limit):
    end = min(deadline, time.monotonic() + limit)
    if time.monotonic() >= end:
        return None
    try:
        exe = _tesseract()
        if exe:
            data = cv.imencode('.png', probe)[1].tobytes()
            remaining = end - time.monotonic()
            if remaining <= 0:
                return None
            proc = subprocess.run([exe, 'stdin', 'stdout', '--psm', str(psm), 'tsv'],
                                  input=data, capture_output=True, timeout=remaining,
                                  env=dict(os.environ, OMP_THREAD_LIMIT='1'))
            if proc.returncode:
                return None
            words = []
            for row in proc.stdout.decode('utf-8', 'replace').splitlines():
                fields = row.split('\t')
                if len(fields) == 12 and fields[0] == '5':
                    words.append((tuple(fields[2:5]), fields[11], float(fields[10]),
                                  int(fields[8]), int(fields[9])))
        else:
            pages = _local_word_pages([probe], end)
            words = pages[0] if pages else None
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError, cv.error):
        return None
    if time.monotonic() >= end:
        return None
    return words


def _edge_votes(image, deadline):
    scale = min(1., 2600 / max(image.shape[:2]))
    g = cv.resize(image, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
    if g.ndim == 3:
        g = cv.cvtColor(g, cv.COLOR_BGR2GRAY)
    turns = set()
    for n in range(4):
        view = np.rot90(g, -n)
        h, w = view.shape
        inset = w // 6
        band = view[:h//5, inset:w-inset]
        if np.median(band) > 110:
            continue
        ink = band > 135
        rows = ink.mean(axis=1)
        lines = np.diff(np.r_[False, rows > .05, False].astype(int))
        # A grainy photograph can cross the ink threshold many times.
        # Require separate lines with dark gaps above AND below them.
        runs = zip(np.flatnonzero(lines > 0), np.flatnonzero(lines < 0))
        # A line can end right at the sampling boundary. Look past the
        # band for the following gap, and treat the page edge as a boundary.
        profile = np.r_[rows, (view[len(rows):len(rows)+3, inset:w-inset] > 135).mean(axis=1)]
        separated = sum(3 <= stop-start <= 32 and
                        3 * max(profile[max(0, start-3):start].min(initial=1.) if start else 0.,
                                profile[stop:stop+3].min(initial=1.)) < rows[start:stop].max()
                        for start, stop in runs)
        if separated < 4:
            continue
        # A denser edge does not overrule an equally legible opposing credit.
        binary = np.uint8(~ink) * 255
        scores = []
        for probe in (binary, cv.flip(binary, -1)):
            words = _read_words(probe, 6, deadline)
            if words is None:
                return None
            hits = [line for line, word, confidence, _, _ in words
                    if sum(c.isalpha() for c in word) >= 3 and confidence >= 78]
            scores.append(len(hits) if len(set(hits)) >= 3 else 0)
        if max(scores) < 10:
            continue
        if max(scores) <= 3 * min(scores):
            return None
        turns.add(((n + (2 if scores[1] > scores[0] else 0)) % 4) * 90)
        if len(turns) > 1:
            return None
    return turns


def edge_print(image, *, deadline=None):
    """Read all plausible blocks of light credits and require one direction."""
    turns = _edge_votes(image, _deadline(6, deadline))
    return turns.pop() if turns else None


def _margin_votes(image, deadline):
    votes = set()
    if min(image.shape[:2]) < 1600:
        return votes
    for turn in range(4):
        view = np.rot90(image, -turn)
        depth = round(.014*len(view))
        strip = np.ascontiguousarray(view[-depth:])
        if strip.ndim == 3:
            strip = cv.cvtColor(strip, cv.COLOR_BGR2GRAY)
        if np.mean(strip > 195) < .88 or np.mean(strip < 105) < .001:
            continue
        band = cv.resize(strip, (round(60*strip.shape[1]/depth), 60), interpolation=cv.INTER_AREA)
        for flip in (0, 2):
            words = _read_words(np.rot90(band, flip), 7, deadline, limit=3)
            if words is None:
                return None
            hits = {}
            for _, text, confidence, _, height in words:
                if len(text) >= 3 and text.isalpha() and height >= 10:
                    word = text.casefold()
                    hits[word] = max(hits.get(word, 0), confidence)
            scores = list(hits.values())
            if len(scores) >= 2 and max(scores) >= 88 and np.mean(scores) >= 78 and min(scores) >= 60:
                votes.add(90*((turn+flip) % 4))
    return votes


def margin_credit(image, *, deadline=None):
    """Read sparse dark credits in a narrow white border. Check both readings."""
    votes = _margin_votes(image, _deadline(4, deadline))
    return votes.pop() if votes and len(votes) == 1 else None


def _pale_votes(gray, deadline):
    hits = set()
    if np.percentile(gray, 1) < 196 or gray.std() < 1:
        return hits
    # Contrast is applied to OCR probes only.
    for n in range(4):
        g = np.rot90(gray, -n)
        limit = np.percentile(g, 2)
        y = np.flatnonzero(np.mean(g < limit+5, axis=1) > .09)
        if not len(y) or not 15 <= y[-1]-y[0] <= len(g)*.2:
            continue
        inset = round(.01*g.shape[1])
        band = g[y[0]:y[-1]+1, inset:-inset]
        page = cv.copyMakeBorder(np.uint8(band > limit+6)*255, 30, 30, 30, 30, cv.BORDER_CONSTANT, value=255)
        words = _read_words(page, 7, deadline)
        if words is None:
            return None
        for _, text, confidence, width, height in words:
            if text.isalpha() and len(text) >= 5 and confidence >= 82 and width > 2*height and height >= 14:
                hits.add(n*90)
    return hits


def _heading_axis(gray):
    """Only spend a sparse-page OCR pass on aligned, display-sized letter shapes."""
    _, ink = cv.threshold(gray, 0, 255, cv.THRESH_BINARY_INV | cv.THRESH_OTSU)
    stats = cv.connectedComponentsWithStats(ink)[2][1:]
    x, y, w, h, area = stats.T
    axes = set()
    for angle, across, along, height, width in ((0, y, x, h, w), (90, x, y, w, h)):
        likely = ((height >= 14) & (height <= 70) & (width >= 3) & (width < 1.4*height)
                  & (area >= 45) & (area < .92*width*height))
        centres = (across + height/2)[likely]
        for centre in centres:
            row = along[likely][np.abs(centres-centre) <= 3]
            if len(row) >= 6 and np.ptp(row) >= .12 * max(gray.shape):
                axes.add(angle)
                break
    return axes


def _subject_direction(gray, deadline):
    """Small faces may corroborate a strong heading, never determine a page alone."""
    folder = getattr(getattr(cv, 'data', None), 'haarcascades', '')
    if not folder:
        return None
    first, second, eyes = [cv.CascadeClassifier(folder + 'haarcascade_' + key + '.xml')
                           for key in ('frontalface_default', 'frontalface_alt2', 'eye')]
    if any(item.empty() for item in (first, second, eyes)):
        return None
    turns = set()
    minimum = round(.07 * max(gray.shape))
    for angle in (0, 90, 180, 270):
        if time.monotonic() >= deadline:
            return None
        view = np.ascontiguousarray(np.rot90(gray, -angle//90))
        groups = [det.detectMultiScale(view, 1.08, 4, minSize=(minimum, minimum))
                  for det in (first, second)]
        for box in groups[0]:
            x, y, w, h = map(int, box)
            if not any(np.max(np.abs(box-other)) <= .2*w for other in groups[1]):
                continue
            size = max(10, round(.12*w))
            found = eyes.detectMultiScale(view[y:y+h, x:x+w], 1.07, 3, minSize=(size, size))
            centres = [((a+s/2)/w, (b+t/2)/h) for a,b,s,t in found]
            if any(.11 < l < .46 and .54 < r < .89 and .2 < v < .55 and .2 < z < .55
                   and abs(v-z) < .10 and .24 < r-l < .58
                   for l,v in centres for r,z in centres):
                turns.add(angle)
                break
    return turns.pop() if len(turns) == 1 and time.monotonic() < deadline else None


def sparse_booklet_text(image, deadline):
    """Preserve sparse text before repeated whole-page reads can exhaust the allowance."""
    side = max(image.shape[:2])
    if side < 900 or min(image.shape[:2]) < .8*side:
        return None
    scale = 900 / side
    view = cv.resize(image, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
    gray = cv.cvtColor(view, cv.COLOR_BGR2GRAY) if view.ndim == 3 else view
    if np.mean(gray) >= 230:
        # Same pale-heading test as the final fallback, while OCR time is available.
        scale = 720 / side
        view = cv.resize(image, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
        gray = cv.cvtColor(view, cv.COLOR_BGR2GRAY) if view.ndim == 3 else view
        votes = _pale_votes(gray, deadline)
        if votes and len(votes) == 1:
            return dict(rotate_clockwise=votes.pop(), verdict='READABLE',
                        read_upright=['isolated faint booklet heading'])
        return None
    axes = _heading_axis(gray)
    if not axes:
        return None
    # Keep time for the independent face check even on a cold reader.
    pages = booklet_word_rotations(gray, deadline, limit=1.5)
    if pages is None:
        return None
    headings = {}
    for angle, words in zip((0, 90, 180, 270), pages, strict=True):
        rows = {}
        for line, word, confidence, width, height in words:
            if word.isalpha() and len(word) >= 4 and confidence >= 85 and width > 1.5*height and height >= 14:
                rows.setdefault(line, {})[word.casefold()] = word
        for row in rows.values():
            if len(row) >= 2 and sum(map(len, row)) >= 12:
                headings[angle] = list(row.values())
    if len(headings) != 1:
        return None
    turn, words = next(iter(headings.items()))
    if turn % 180 in axes and _subject_direction(gray, deadline) == turn:
        return dict(rotate_clockwise=turn, verdict='READABLE',
                    read_upright=words + ['booklet heading confirmed by a face and eyes'])
    return None


def early_booklet_credit(image):
    """Read narrow footer text before a photo can exhaust the page budget.
    Cache only a completed direction or a veto, never an unopposed partial vote.
    """
    if image is None or min(image.shape[:2]) < .8*max(image.shape[:2]):
        return False, None
    deadline = _deadline(6)
    credits = _margin_votes(image, deadline)
    if credits is None or len(credits) > 1:
        return True, None
    if not credits:
        return False, None
    return True, booklet_direction(image, credits=credits, deadline=deadline)


def booklet_direction(image, *, fallback=None, credits=None, deadline=None):
    if image is None:
        return None
    if min(image.shape[:2]) < .8*max(image.shape[:2]):
        return fallback(image) if fallback else None
    k = 720 / max(image.shape[:2])
    gray = cv.resize(image, None, fx=k, fy=k, interpolation=cv.INTER_AREA)
    if gray.ndim == 3:
        gray = cv.cvtColor(gray, cv.COLOR_BGR2GRAY)
    dark = np.mean(gray) < 230
    deadline = _deadline(6 if dark else 4, deadline)
    turns = _edge_votes(image, deadline) if dark else _pale_votes(gray, deadline)
    # None means incomplete or conflicting readings. Only an empty set
    # means no text evidence, in which case a face can still resolve it.
    if turns is None or len(turns) > 1:
        return None
    if credits is None:
        credits = _margin_votes(image, deadline)
    if credits is None:
        return None
    turns.update(credits)
    if turns:
        return turns.pop() if len(turns) == 1 else None
    if dark:
        direction = portrait(gray)
        if direction is not None:
            return direction
        if image.ndim == 3:
            # Saturated print can hide an eye in luminance.
            turns = {portrait(cv.resize(channel, (720, 720), interpolation=cv.INTER_AREA), dense=True)
                     for channel in cv.split(image[:, :, :3])}
            turns.discard(None)
            if turns:
                return turns.pop() if len(turns) == 1 else None
    return fallback(image) if fallback else None
