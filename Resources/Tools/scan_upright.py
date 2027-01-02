#!/usr/bin/env python3
"""Sets parts upright by facts, without rules.

Facts: print (sleeve, label) is made to be read, and it is known which text is on it (artist, title, tracks, label
of the release on Discogs). Read the part in all four orientations with the macOS text recognition; in the
orientation where that known text can be read, it is upright. No clear winner: DOUBT, the user decides."""
import argparse, contextlib, difflib, fcntl, json, math, os, re, subprocess, sys, tempfile, time
import numpy as np, cv2
import scan_vinyl_ocr as vinyl_ocr

HERE = os.path.dirname(os.path.abspath(__file__))
OCR = os.path.join(HERE, 'sleeve_ocr')
TESSERACT_CD = os.environ.get('SLEEVE_CD_TESSERACT') == '1'
TESSERACT_RECORD = os.environ.get('SLEEVE_RECORD_TESSERACT') == '1'
CD_OCR_JOB = os.environ.get('SLEEVE_CD_OCR_JOB')
READABLE_MIN = 40     # without known text: at least this many letters of real text in the best orientation (as for a sleeve)
CLEAR = 2.0          # the best orientation must give at least this many times more text than the second best
MATCH = 0.85         # how equal a piece of text must be to a known word
BOOKLET_CONFIDENCE = .65  # also required on independent patches after a page timeout


def norm(t):
    return re.sub(r'[^a-z0-9]', '', t.lower())


def found(known, line):
    """Does the known piece of text (normalised) occur in the line that was read?"""
    if len(known) < 3 or len(line) < len(known) - 1:
        return False
    best = max(difflib.SequenceMatcher(None, known, line[i:i + len(known)]).ratio() for i in range(0, max(1, len(line) - len(known) + 1)))
    return best >= MATCH


DEAD_FLAG = os.path.join(CD_OCR_JOB or tempfile.gettempdir(), 'sleeve-ocr-unavailable')


def ocr_unavailable():
    """Did the macOS text recognition not respond at all in the last 10 minutes (fast mode neither)?"""
    if vinyl_ocr.current():
        return vinyl_ocr.current().unavailable()
    if TESSERACT_CD:
        return False
    try:
        return time.time() - os.path.getmtime(DEAD_FLAG) < 600
    except OSError:
        return False


def run_ocr(args, timeout):
    """One call of sleeve_ocr with a hard time limit. If fast reading does not respond either (Mac mini: nothing for
    minutes), read no text for 10 minutes: then the Discogs photo or your choice gives the orientation, instead of
    every part waiting for minutes."""
    if vinyl_ocr.current():
        return vinyl_ocr.current().read(OCR, args, timeout)
    if ocr_unavailable():
        return ''
    try:
        return subprocess.run([OCR] + args, capture_output=True, text=True, timeout=timeout).stdout
    except subprocess.TimeoutExpired:
        if not TESSERACT_CD and '--boxes' not in args:                          # fast reading hung: there is no text recognition
            try:
                open(DEAD_FLAG, 'w').close()
            except OSError:
                pass
        return ''


def read_rotations(path, max_side=2200, *, min_confidence=None):
    """Per orientation (degrees the image must turn clockwise): the lines that were read."""
    im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if im.shape[2] == 4:                                   # record: darken outside the circle
        a = im[:, :, 3:4] / 255.0
        im = (im[:, :, :3] * a + 40 * (1 - a)).astype(np.uint8)
    s = max_side / max(im.shape[:2])
    small = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else im
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, 'x.png'); cv2.imwrite(p, small)
        out = ''
        for attempt in range(2):                           # Vision sometimes returns nothing (the first time)
            out = run_ocr([p], 15)
            if out.strip() or ocr_unavailable():
                break
            time.sleep(0.3)
    lines = {0: [], 90: [], 180: [], 270: []}
    for line in out.splitlines():
        try:
            deg, confidence, text = line.split('\t', 2)
            if min_confidence is not None and not min_confidence <= float(confidence) <= 1:
                continue
        except ValueError:
            continue
        lines[int(deg)].append(text)
    return lines



def faint_known_lines(image, words, *, min_confidence=None):
    """Measure low-contrast print twice; never change export pixels."""
    if not words:
        return []
    readings = []
    for size in (1600, 2200):
        scale = min(1., size / max(image.shape[:2]))
        view = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(view[:, :, :3], cv2.COLOR_BGR2GRAY)
        low, high = np.percentile(gray, [.5, 99.5])
        if not 3 <= high - low < 64:
            return []
        contrast = np.clip((gray.astype(np.float32)-low)*255/(high-low), 0, 255).astype(np.uint8)
        lines = ocr_lines(cv2.cvtColor(contrast, cv2.COLOR_GRAY2BGR), min_confidence=min_confidence)
        readings.append([line for line in lines if any(found(norm(word), norm(line['text'])) for word in words)])
    candidates = []
    for quarter in (0, 90, 180, 270):
        sets = []
        for lines in readings:
            sets.append({norm(word) for word in words if any(
                int(round(line['direction']/90)) % 4 * 90 == quarter
                and found(norm(word), norm(line['text'])) for line in lines)})
        shared = sets[0] & sets[1]
        if sum(map(len, shared)) >= 12:
            candidates.append(quarter)
    if len(candidates) != 1:
        return []
    return [line for line in readings[0]
            if int(round(line['direction']/90)) % 4 * 90 == candidates[0]]


def readable_text_score(lines):
    """Per orientation: how many real words Vision reads (also text that is not from the release). Fact: text only
    reads as words (capital + lower case, or all capitals, with a vowel) when upright; upside down or tilted it
    becomes a mixture like 'aJaAas'."""
    score, hits = {}, {}
    for deg, texts in lines.items():
        good = []
        for t in texts:
            n = sum(len(tok) for tok in t.split() if WORD.match(tok) and re.search('[aeiouyAEIOUY]', tok))
            if n:
                good.append((n, t))
        hits[deg] = [t for _, t in sorted(good, reverse=True)]; score[deg] = sum(n for n, _ in good)
    return score, hits


WORD = re.compile(r'^[(\'"]?(?:[A-Z]?[a-z]{2,}|[A-Z]{3,})[.,;:!?)\'"]?$')


def card_back_text_orientation(image, words):
    """Use body text to resolve a cardboard back read from numbers alone."""
    from scan_disc_baseline import fast_vision_rows

    height, width = image.shape[:2]
    tile = image[round(.05*height):round(.95*height), round(.06*width):round(.94*width)]
    scale = min(1., 2150/max(tile.shape[:2]))
    view = cv2.resize(tile, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.convertScaleAbs(cv2.cvtColor(view, cv2.COLOR_BGR2GRAY),
                              alpha=255/np.iinfo(view.dtype).max)
    gray = cv2.createCLAHE(2, (12, 12)).apply(gray)
    rows = {}
    for turn, mode in ROTATE.items():
        turned = cv2.rotate(gray, mode) if mode is not None else gray
        lines = fast_vision_rows(turned) or []
        rows[turn] = [row.split('\t')[1] for row in lines if row.count('\t') == 2]
    scores, readable = readable_text_score(rows)
    best, second, *_ = sorted(scores, key=scores.get, reverse=True)
    alphabetic = [word for word in words if sum(c.isalpha() for c in word) >= 3]
    _, known = known_text_score(rows, alphabetic)
    if scores[best] < 60 or scores[best] < CLEAR*max(1, scores[second]) or len(readable[best]) < 3:
        return None
    if not known[best] and scores[best] < 140:
        return None
    return {'rotate_clockwise': best, 'verdict': 'GOOD',
            'read_upright': readable[best][:8] + ['direction from printed body text']}


def centre_tile_text(path, side=1400, *, min_confidence=None):
    """Sleeve 0.5.53, fact: Vision does not read small text on a large sheet from the whole sheet (reduced to 2200 px
    it is about 10 px high), but does from a piece at full resolution. For Bitter Or Worse 2021 gold, text side of
    the insert (light lyrics on dark paper, 3600 px): whole sheet 0-16 word characters per orientation; the middle
    piece of 1400 px 1685 at 270 degrees against 566 at 90. Same rule as for the whole image (at least 40, CLEAR
    times the second orientation)."""
    im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if im is None or max(im.shape[:2]) <= 2200 * 1.2:
        return None                                       # the whole image was already read at (almost) full resolution
    h, w = im.shape[:2]; k = min(side, h, w)
    tile = im[(h - k) // 2:(h - k) // 2 + k, (w - k) // 2:(w - k) // 2 + k]
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, 'tile.png'); cv2.imwrite(p, tile)
        rs, rh = readable_text_score(read_rotations(p, max_side=k, min_confidence=min_confidence))
    ranked = sorted(rs, key=rs.get, reverse=True)
    best, second = ranked[0], ranked[1]
    if rs[best] >= 40 and rs[best] >= CLEAR * max(rs[second], 1):
        return {'rotate_clockwise': best, 'readable_text_per_rotation': rs,
                'read_upright': rh[best][:8] + ['readable text at full resolution (centre of the sheet)'], 'verdict': 'READABLE'}
    return None


def _text_patch(gray, glyphs):
    """Keep the original letter scale but read less paper, in either layout."""
    side = 352
    offsets = np.linspace(0, gray.shape[0]-side, 4, dtype=int)
    left, top, width, height, _ = glyphs.T
    right, bottom = left + width, top + height
    best = None
    for y in offsets:
        for x in offsets:
            inside = (left >= x) & (top >= y) & (right <= x+side) & (bottom <= y+side)
            if np.count_nonzero(inside) < 35:
                continue
            # Repeated baselines create peaks in the histogram. Texture
            # may have many similarly sized components but few aligned ones.
            score = max(np.std(np.bincount((axis[inside]-origin)//3, minlength=(side+2)//3))
                        for axis, origin in ((right, x), (bottom, y)))
            if best is None or score > best[0]:
                best = score, gray[y:y+side, x:x+side]
    if best is None:
        return None
    score, patch = best
    return score, (255-patch if np.median(patch) < 120 else patch)


def booklet_text_regions(image, *, compact=False):
    """Prioritise tiles with repeated letter-sized components in either orientation."""
    h, w = image.shape[:2]
    side = min(h, w) // 3
    if side < 700:
        return
    candidates = []
    for y in (0, (h-side)//2, h-side):
        for x in (0, (w-side)//2, w-side):
            tile = cv2.resize(image[y:y+side, x:x+side], (920, 920), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 55, 120)
            stats = cv2.connectedComponentsWithStats(edges)[2][1:]
            widths, heights = stats[:, 2], stats[:, 3]
            letters = ((np.minimum(widths, heights) >= 3) & (np.maximum(widths, heights) >= 9)
                       & (np.maximum(widths, heights) <= 42))
            if compact:
                # Only one patch per disjoint tile can contribute a vote.
                patch = _text_patch(gray, stats[letters])
                if patch is not None:
                    candidates.append(patch)
            else:
                candidates.append((np.count_nonzero(letters), tile))
    for _, tile in sorted(candidates, key=lambda pair: -pair[0])[:4]:
        yield tile


def _booklet_consensus(regions):
    """Two separate, complete four-way readings with distinct lines of text."""
    votes = {}
    confirmed = None
    for lines in regions:
        scores, hits = readable_text_score(lines)
        best, second, *_ = sorted(scores, key=scores.get, reverse=True)
        words = {norm(line) for line in hits[best]}
        if scores[best] < max(READABLE_MIN, CLEAR*scores[second]) or len(words) < 2:
            continue
        if votes and best not in votes:
            return None
        if confirmed is None and best in votes and words.difference(norm(line) for line in votes[best]):
            # A later, independently readable block can still contradict this pair.
            confirmed = dict(rotate_clockwise=best, verdict='READABLE',
                             read_upright=votes[best][:3]+hits[best][:3]+['two booklet text regions'])
        votes[best] = hits[best]
    return confirmed


def native_booklet_text(image):
    """Try small independent tiles if Vision times out or returns no usable text."""
    import scan_leaf_orientation as leaf
    reader = vinyl_ocr.current()
    if reader is None or not leaf._tesseract() or reader.remaining() < 15:
        return None
    # Leave at least one regular local OCR attempt within the same part budget.
    deadline = min(time.monotonic() + 15, reader.end - 12)
    sparse = leaf.sparse_booklet_text(image, min(deadline, time.monotonic() + 4))
    if sparse:
        return sparse

    def regions():
        for tile in booklet_text_regions(image, compact=True):
            if time.monotonic() >= deadline:
                return
            pages = leaf.booklet_word_rotations(tile, deadline)
            if pages is None or time.monotonic() >= deadline:
                return
            lines = {}
            for angle, words in zip(ROTATE, pages, strict=True):
                rows = {}
                for line, word, confidence, _, _ in words:
                    if 100*BOOKLET_CONFIDENCE <= confidence <= 100:
                        rows.setdefault(line, []).append(word)
                lines[angle] = [' '.join(row) for row in rows.values()]
            yield lines

    return _booklet_consensus(regions())


def booklet_timeout_text(image):
    """Retry a dense page on small independent patches within the original deadline."""
    reader = vinyl_ocr.current()
    if not reader or not reader.failed or reader.remaining() < 3:
        return None
    from cd_ocr.recognize import recognize

    def regions(tmp):
        path = os.path.join(tmp, 'booklet.png')
        for tile in booklet_text_regions(image):
            if reader.remaining() < 3 or not cv2.imwrite(path, tile):
                break
            raw = recognize(path, False, deadline=reader.end)
            if raw is None:
                break
            lines = {turn: [] for turn in ROTATE}
            for row in raw.splitlines():
                angle, confidence, text = row.split('\t', 2)
                if BOOKLET_CONFIDENCE <= float(confidence) <= 1:
                    lines[int(angle)].append(text)
            yield lines

    with tempfile.TemporaryDirectory() as tmp:
        result = _booklet_consensus(regions(tmp))
    if result:
        reader.mark('used-local')
    return result


def sheet_margin_text(image):
    """Find small credits at the edge of a large printed sheet after whole-sheet OCR fails."""
    height, width = image.shape[:2]
    if max(height, width) <= 2640 or ocr_unavailable():
        return None
    support = {turn: [] for turn in ROTATE}
    totals = {turn: 0 for turn in ROTATE}
    seen = {turn: {} for turn in ROTATE}

    def disjoint(a, b):
        return a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1]

    with tempfile.TemporaryDirectory() as temp:
        path = os.path.join(temp, 'margin.png')
        for across_rows in (False, True):
            view = image.transpose(1, 0, 2) if across_rows else image
            length, breadth = view.shape[:2]
            band = round(breadth / 4)
            for offset in (0, breadth - band):
                edge = view[:, offset:offset + band]
                for section in range(3):
                    start = max(0, round((section - .15) * length / 3))
                    stop = min(length, round((section + 1.15) * length / 3))
                    tile = edge[start:stop]
                    box = (offset, start, offset + band, stop)
                    if across_rows:
                        tile = tile.transpose(1, 0, 2)
                        box = (start, offset, stop, offset + band)
                    scale = min(1., 2800 / max(tile.shape[:2]))
                    if scale < 1:
                        tile = cv2.resize(tile, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                    if not cv2.imwrite(path, tile):
                        continue
                    lines = read_rotations(path, max_side=2800, min_confidence=BOOKLET_CONFIDENCE)
                    if ocr_unavailable():
                        return None
                    # The bottom/right windows, for example, share a corner.
                    # A second view of those same words contributes no extra votes.
                    for turn, texts in lines.items():
                        lines[turn] = [t for t in texts if all(
                            disjoint(box, old) for old in seen[turn].get(norm(t), ()))]
                        for t in lines[turn]:
                            seen[turn].setdefault(norm(t), []).append(box)
                    scores, readable = readable_text_score(lines)
                    best, second, *_ = sorted(scores, key=scores.get, reverse=True)
                    for turn, count in scores.items():
                        totals[turn] += count
                    if scores[best] >= 100 and scores[best] >= CLEAR * max(1, scores[second]) and len(readable[best]) >= 3:
                        support[best].append((box, readable[best]))
    best, second, *_ = sorted(totals, key=totals.get, reverse=True)
    if not any(disjoint(a, b) for a, _ in support[best] for b, _ in support[best]):
        return None
    if totals[best] < CLEAR * max(1, totals[second]):
        return None
    if any(support[turn] for turn in support if turn != best):
        return None
    lines = list(dict.fromkeys(line for _, tile in support[best] for line in tile))
    return {'rotate_clockwise': best, 'readable_text_per_rotation': totals,
            'read_upright': lines[:8] + ['small print confirmed in more than one margin area'], 'verdict': 'READABLE'}


def sparse_text_orientation(path, first, *, booklet_side=None):
    """Confirm a short title by reading the same words at a second scale."""
    if booklet_side is not None:
        # A small scan would otherwise be read twice at native size. The
        # local fallback also caps both large previews at the same 1800 px.
        reader = vinyl_ocr.current()
        limit = (min(1400, round(.75 * booklet_side))
                 if booklet_side <= 2200 or (reader and reader.offline) else 3200)
        if limit < 1:
            return None
        second = read_rotations(path, max_side=limit, min_confidence=BOOKLET_CONFIDENCE)
    else:
        second = read_rotations(path, max_side=3200)
    return corroborated_short_text(first, second)


def corroborated_short_text(first, second):
    """Keep the word-count gate; corroborate a short OCR error by its full line."""
    candidates = {}
    for angle in first:
        def tokens(lines):
            return {token.lower() for text in lines for token in re.findall(r"[A-Za-z]{3,}", text)
                    if re.search(r"[aeiouy]", token, re.I)}
        common = tokens(first[angle]) & tokens(second[angle])
        if len(common) >= 2 and sum(map(len, common)) >= 12:
            candidates[angle] = common
            continue
        # A short word can be misread while the full phrase agrees. Require
        # two exact repeated words, a complete reading meeting the existing
        # length gate, and the same fuzzy-match limit used for known text.
        def valid_words(text):
            return {norm(token) for token in text.split()
                    if WORD.match(token) and re.search(r'[aeiouy]', token, re.I)}
        for left in first[angle]:
            for right in second[angle]:
                left_words, right_words = valid_words(left), valid_words(right)
                shared = left_words & right_words
                if (len(shared) >= 2
                        and max(sum(map(len, left_words)), sum(map(len, right_words))) >= 12
                        and difflib.SequenceMatcher(None, norm(left), norm(right)).ratio() >= MATCH):
                    candidates[angle] = shared
    if len(candidates) != 1:
        return None
    angle, words = next(iter(candidates.items()))
    return {'rotate_clockwise': angle, 'verdict': 'READABLE',
            'read_upright': sorted(words) + ['same short text at two scales']}


def numbered_track_lines(lines, shape):
    """Identify numbered track rows inside the label, excluding circular text."""
    height, width = shape[:2]
    result = []
    for line in lines:
        x0, y0, x1, y1 = line['box']
        cx, cy = (x0+x1)/2, (y0+y1)/2
        if (re.match(r"^\s*0?[1-9]\d?\s*[.)]?\s*[A-Za-z]", line['text'])
                and len(re.findall(r"[A-Za-z]", line['text'])) >= 6
                and abs(cx-width/2) < .38*width and abs(cy-height/2) < .38*height
                and line['width'] > 2.5*line['height']):
            result.append(line)
    return result


def known_text_score(lines, words):
    """Per orientation: which known words can be read, and their total length."""
    score, hits = {}, {}
    for deg, texts in lines.items():
        got = [w for w in words if any(found(norm(w), norm(t)) for t in texts)]
        hits[deg] = got; score[deg] = sum(len(norm(w)) for w in got)
    return score, hits


# sleeve_ocr reads with CGImagePropertyOrientation .up/.right/.down/.left (0/90/180/270); '.right' means: the image
# must turn 90 degrees clockwise to be upright.
LABEL_MM = 105.0     # fact: a 12" label is about 100 mm; slightly more so the edge is included
ROTATE = {0: None, 90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


def read_image(im):
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, 'x.png'); cv2.imwrite(p, im)
        out = ''
        for attempt in range(2):                           # Vision sometimes returns nothing (the first time)
            out = run_ocr([p], 15)
            if out.strip() or ocr_unavailable():
                break
            time.sleep(0.3)
    lines = {0: [], 90: [], 180: [], 270: []}
    for line in out.splitlines():
        try:
            deg, _, text = line.split('\t', 2)
        except ValueError:
            continue
        lines[int(deg)].append(text)
    return lines


def text_level(label, angle, r_px, hole_px):
    """Fact: the text lines on a label are straight and parallel. Turn around the coarse angle in steps of 0.1 degree;
    where the lines are sharpest horizontally (the largest row-by-row difference in print) the label is straight."""
    g = cv2.cvtColor(label, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mag = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    ink = (mag > np.percentile(mag, 90)).astype(np.float32)
    n = label.shape[0]; c = n / 2
    keep = np.zeros_like(ink); cv2.circle(keep, (int(c), int(c)), int(r_px * .85), 1, -1)
    cv2.circle(keep, (int(c), int(c)), int(hole_px * 2), 0, -1)
    ink *= keep
    best = None
    for a in np.arange(angle - 4, angle + 4.01, 0.1):
        R = cv2.getRotationMatrix2D((c, c), -a, 1.0)
        prof = cv2.warpAffine(ink, R, (n, n)).sum(1)
        score = float(np.var(prof))
        if best is None or score > best[0]:
            best = (score, float(a))
    return best[1]


SLOW_FLAG = os.path.join(CD_OCR_JOB or tempfile.gettempdir(), 'sleeve-accurate-ocr-slow')


FAST_READS = 0       # Sleeve 0.5.60: how many times this process read text in fast mode only (accurate macOS model not available)


def accurate_is_slow():
    """Did accurate reading hang in the last 10 minutes? (shared between all parts)"""
    if TESSERACT_CD:
        return False
    try:
        return time.time() - os.path.getmtime(SLOW_FLAG) < 600
    except OSError:
        return False


def mark_accurate_slow():
    try:
        open(SLOW_FLAG, 'w').close()
    except OSError:
        pass


PREPARE_LOCK = os.path.join(tempfile.gettempdir(), 'sleeve-accurate-ocr-prepare')
PREPARE_WAIT = 480   # seconds; measured on a Mac mini: normally 53, up to 250 when macOS prepares its own models again first


@contextlib.contextmanager
def preparing():
    """One program at a time lets macOS prepare its accurate text model; the others wait for it."""
    with open(PREPARE_LOCK, 'w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def read_after_preparing(path):
    """Accurate reading gave no answer in time. Fact (4 Dec 2026): when the disk is nearly full, macOS throws its
    prepared text model away, also during a job. The next read prepares it again (1 to 4 minutes), but only if it is
    not stopped halfway. So read once with room for that, instead of reading everything in fast mode (labels then
    ended up to 0.4 degrees differently). None: still no answer; then accurate reading is off for 10 minutes."""
    print('SLEEVE_STEP waiting for macOS to prepare its text recognition (1 to 4 minutes)', file=sys.stderr, flush=True)
    with preparing():
        if accurate_is_slow():                             # another part already waited in vain
            return None
        try:
            return subprocess.run([OCR, path, '--boxes'], capture_output=True, text=True, timeout=PREPARE_WAIT).stdout
        except subprocess.TimeoutExpired:
            mark_accurate_slow()
            return None


def read_boxes(path, *, fast_only=False):
    """Read text and corners, sharing the macOS fallback across all reads for a part."""
    global FAST_READS
    reader = vinyl_ocr.current()
    if reader:
        # Never queue behind the unbounded macOS model preparation lock.
        if fast_only or TESSERACT_RECORD:
            return reader.read(OCR,[path,'--fast-boxes'],8)
        out = reader.read(OCR,[path,'--boxes'],8)
        if not out.strip() and not reader.offline and not reader.unavailable():
            out = reader.read(OCR,[path,'--fast-boxes'],8)
            if out.strip() and not reader.offline:
                FAST_READS += 1
        return out
    if fast_only or TESSERACT_RECORD:
        out = run_ocr([path, '--fast-boxes'], 15)
        if out.strip() and not fast_only:
            FAST_READS += 1
        return out
    if TESSERACT_CD:
        return run_ocr([path, '--boxes'], 15)

    accurate_wait = float(os.environ.get('SLEEVE_OCR_ACCURATE_WAIT', 8))
    slow = accurate_is_slow()
    for attempt in range(3):  # Vision sometimes returns no text the first time.
        mode = '--fast-boxes' if slow or attempt > 0 else '--boxes'
        started = time.monotonic()
        out = run_ocr([path, mode], accurate_wait if mode == '--boxes' else 15)
        if mode == '--boxes' and not out.strip() and time.monotonic() - started >= accurate_wait - .5:
            more = None
            if CD_OCR_JOB:
                print('SLEEVE_STEP accurate macOS reading is still starting; trying fast text recognition',
                      file=sys.stderr, flush=True)
            elif 'SLEEVE_OCR_ACCURATE_WAIT' not in os.environ:
                more = read_after_preparing(path)
            if more is None:
                mark_accurate_slow()
                slow = True
            out = more or ''
        if out.strip() or ocr_unavailable():
            if out.strip() and mode == '--fast-boxes':
                FAST_READS += 1
            return out
        time.sleep(0.3 * (attempt + 1))
    return out


def ocr_lines(view, precise_record=False, *, vision=False, min_confidence=None):
    """Read label text with its bounding boxes in pixels."""
    reader = vinyl_ocr.current()
    if reader and reader.unavailable():
        return []
    if vision and not reader:
        from scan_disc_baseline import fast_vision_rows
        raw = fast_vision_rows(view) or []
    else:
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, 'x.png'); cv2.imwrite(p, view)
            if reader and (precise_record or vision):
                out = reader.read(OCR, [p,'--fast-boxes'], 8, independent=precise_record)
            elif precise_record:
                try:
                    command = [sys.executable, os.path.join(HERE, 'cd_ocr', 'recognize.py'), p, '--boxes']
                    out = subprocess.run(command, capture_output=True, text=True, timeout=16, check=True).stdout
                except (OSError, subprocess.SubprocessError):
                    out = ''
            else:
                out = read_boxes(p)
        raw = out.splitlines()
    h, w = view.shape[:2]; lines = []
    for row in raw:
        try:
            conf, text, quad = row.split('\t')
            if min_confidence is not None and not min_confidence <= float(conf) <= 1:
                continue
            pts = np.array([[float(v) for v in q.split(',')] for q in quad.split(';')])
        except ValueError:
            continue
        xs, ys = pts[:, 0] * w, (1 - pts[:, 1]) * h
        P = np.c_[xs, ys]                                  # tl, tr, br, bl
        direction = math.degrees(math.atan2(P[0][1] - P[1][1], P[1][0] - P[0][0]))   # reading direction, anticlockwise from the right
        height = (np.linalg.norm(P[0] - P[3]) + np.linalg.norm(P[1] - P[2])) / 2   # letter height, also when the line is skewed
        lines.append({'text': text, 'box': (xs.min(), ys.min(), xs.max(), ys.max()), 'height': height,
                      'width': (np.linalg.norm(P[0] - P[1]) + np.linalg.norm(P[3] - P[2])) / 2, 'direction': direction})
    return lines


def oblique_disc_text_turn(image):
    """Recover a large turn from several distinct, readable printed rows."""
    if image.ndim != 3 or image.shape[2] != 4 or ocr_unavailable():
        return None
    size = 1200
    thumb = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
    maximum = np.iinfo(thumb.dtype).max
    gray = cv2.cvtColor(thumb[:, :, :3], cv2.COLOR_BGR2GRAY)
    gray = np.uint8(np.rint(gray.astype(np.float32) * (255 / maximum)))
    gray[thumb[:, :, 3] < .94 * maximum] = 255
    edges = cv2.Canny(gray, 60, 150)
    y, x = np.ogrid[:size, :size]
    edges[np.hypot(x - size / 2, y - size / 2) > .44 * size] = 0
    segments = cv2.HoughLinesP(edges, 1, np.pi / 1800, 35, minLineLength=45, maxLineGap=7)
    if segments is None:
        return None
    segments = segments.reshape(-1, 4)
    vectors = segments[:, 2:] - segments[:, :2]
    angles = np.degrees(np.arctan2(vectors[:, 1], vectors[:, 0])) % 180
    lengths = np.linalg.norm(vectors, axis=1)
    votes = [lengths[np.abs((angles - angle + 90) % 180 - 90) < 2].sum() for angle in angles]
    axis = float(angles[np.argmax(votes)])
    if min(axis, 180 - axis) < 12:
        return None

    text, measurements = {}, {}
    for angle in (axis, axis + 180):
        matrix = cv2.getRotationMatrix2D((size / 2, size / 2), angle, 1)
        turned = cv2.cvtColor(cv2.warpAffine(gray, matrix, (size, size), borderValue=255), cv2.COLOR_GRAY2BGR)
        rows = [row for row in ocr_lines(turned, vision=True) if abs(row['direction']) < 3]
        text[angle] = [row['text'] for row in rows]
        measurements[angle] = parallel_label_text(turned, rows)
    scores, hits = readable_text_score(text)
    best = max(scores, key=scores.get)
    measured = measurements[best]
    if (measured is None or measured[1] < 4 or scores[best] < READABLE_MIN
            or scores[best] < CLEAR * scores[(axis + 180) if best == axis else axis]):
        return None
    return round((-best - measured[0]) % 360, 2), hits[best]


def label_number_half_turn(image, catalogue_numbers):
    """Check a weak label direction against a printed release number."""
    numbers = {re.sub(r'[^0-9]', '', value) for value in catalogue_numbers}
    numbers = {value for value in numbers if len(value) >= 6}
    if not numbers or image is None:
        return None
    matches, text = {}, {}
    for size in (1550, 1800):
        thumb = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
        maximum = np.iinfo(thumb.dtype).max
        grey = cv2.cvtColor(thumb[:, :, :3], cv2.COLOR_BGR2GRAY)
        grey = cv2.createCLAHE(3, (12, 12)).apply(np.uint8(np.rint(grey.astype(np.float32)*255/maximum)))
        if thumb.shape[2] == 4:
            grey[thumb[:, :, 3] < .94*maximum] = 255
        for turn, view in ((0, grey), (180, cv2.rotate(grey, cv2.ROTATE_180))):
            rows = []
            for row in ocr_lines(view, vision=True):
                x0, y0, x1, y1 = row['box']
                if (abs(row['direction']) < 3 and row['width'] >= 2.2*row['height']
                        and math.hypot((x0+x1-size)/2, (y0+y1-size)/2) < .44*size):
                    rows.append(row['text'])
            text[turn] = rows
            codes = {re.sub(r'[^0-9]', '', m) for row in rows
                     for m in re.findall(r'(?<![A-Za-z0-9])[0-9][0-9 .-]{4,}[0-9](?![A-Za-z0-9])', row)}
            matches[size, turn] = codes & numbers
        if matches[size, 0]:
            return None
    common = matches[1550, 180] | matches[1800, 180]
    scores, _ = readable_text_score(text)
    if common and scores[180] >= max(24, 2*scores[0]):
        return min(common)
    return None


def label_frame_level(image, initial):
    """Refine a printed frame angle only if spatially separate text agrees."""
    if initial is None or not 1 <= abs(initial) <= 12:
        return 0.
    size = 1550
    thumb = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
    maximum = np.iinfo(thumb.dtype).max
    view = np.uint8(np.rint(thumb[:, :, :3].astype(np.float32)*255/maximum))
    if thumb.shape[2] == 4:
        view[thumb[:, :, 3] < .94*maximum] = 255
    gray = cv2.createCLAHE(3, (12, 12)).apply(cv2.cvtColor(view, cv2.COLOR_BGR2GRAY))
    evidence = []
    for row in ocr_lines(gray, vision=True):
        x0, y0, x1, y1 = row['box']
        center = np.array([(x0+x1)/2, (y0+y1)/2])
        if (row['width'] < .055*size or row['width'] < 2.4*row['height']
                or len(norm(row['text'])) < 4 or np.linalg.norm(center-size/2) > .44*size):
            continue
        angle = -line_angle(view, row['box'], -initial)
        if abs(angle-initial) <= .65:
            evidence.append((center, angle))
    if len(evidence) < 3 or not any(np.linalg.norm(a-b) > .22*size for a, _ in evidence for b, _ in evidence):
        return 0.
    angles = np.array([angle for _, angle in evidence])
    return round(float(np.median(angles)), 2) if np.ptp(angles) <= .5 else 0.


def printed_tracklist_turn(image, tracks):
    """Propose a small turn from glyph geometry and confirm it with the printed tracklist."""
    known = [(str(track.get('position', '')), norm(track.get('title') or '')) for track in tracks]
    known = [(position, title) for position, title in known if position.isdecimal() and len(title) >= 4]
    if len(known) < 3:
        return None

    side = 1400
    green = image[:, :, 1]
    if green.dtype == np.uint16:
        green = (green >> 8).astype(np.uint8)
    gray = cv2.resize(green, (side, side), interpolation=cv2.INTER_AREA)
    yy, xx = np.ogrid[:side, :side]
    radius_sq = ((xx - side / 2)**2 + (yy - side / 2)**2) / side**2

    proposals = []
    for channel in (gray, 255 - gray):
        mask = cv2.adaptiveThreshold(channel, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY, 33, -7)
        mask[(radius_sq > .48**2) | (radius_sq < .16**2)] = 0
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        x, y, w, h, area = stats[1:].T
        glyph = (h >= 6) & (h <= 43) & (w >= 2) & (w <= 41) & (area >= 14) & (w < 2.1 * h)
        if np.count_nonzero(glyph) < 20:
            continue
        px, py = x[glyph] + .5 * w[glyph], y[glyph] + h[glyph]
        votes = []
        for angle in np.linspace(-25, 25, 501):
            radians = np.deg2rad(angle)
            rows = np.rint(-np.sin(radians) * px + np.cos(radians) * py).astype(int)
            bins = np.convolve(np.bincount(rows - rows.min()), [1, 2, 2, 1], 'same')
            peaks = bins[1:-1][(bins[1:-1] >= bins[:-2]) & (bins[1:-1] > bins[2:])]
            votes.append((float(np.sum(peaks**2)), float(angle)))
        score, angle = max(votes)
        proposals.append((score, angle, mask))

    for _, angle, mask in sorted(proposals, key=lambda proposal: proposal[0], reverse=True):
        if not .25 <= abs(angle) < 25:
            continue
        matrix = cv2.getRotationMatrix2D((side / 2, side / 2), angle, 1)
        preview = cv2.warpAffine(255 - mask, matrix, (side, side), borderValue=255)
        matched = []
        for line in sorted(ocr_lines(preview, precise_record=True), key=lambda row: row['box'][1]):
            match = re.search(r"\b\d{1,2}[:.'’][0-5]\d\b", line['text'])
            if match is None or abs(line['direction']) > 1:
                continue
            prefix = line['text'][:match.start()]
            hits = [int(position) for position, title in known
                    if re.search(rf'\b{position}\b', prefix) and found(title, norm(prefix))]
            if len(hits) == 1:
                matched.append((hits[0], line))
        for start in range(len(matched) - 2):
            rows = matched[start:start+3]
            first = rows[0][0]
            if [number for number, _ in rows] == list(range(first, first + 3)):
                return round(-angle, 2) % 360, [line['text'] for _, line in matched]
    return None


def dark_disc_text_turn(image):
    """Read two parallel label lines on a temporary shadow-stretched view."""
    if image.ndim != 3 or image.shape[2] != 4 or ocr_unavailable():
        return None
    size = 1050
    thumb = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(thumb[:, :, :3], cv2.COLOR_BGR2GRAY)
    opaque = thumb[:, :, 3] >= 240
    if not np.any(opaque) or np.median(gray[opaque]) > 35:
        return None
    view = np.clip((gray.astype(np.int16) - 9) * 17, 0, 255).astype(np.uint8)
    view[~opaque] = 0

    def delta(a, b):
        return (a - b + 180) % 360 - 180

    votes = []
    for quarter in (0, 90, 180, 270):
        trial = cv2.rotate(view, ROTATE[quarter]) if quarter else view
        rows = []
        for line in ocr_lines(cv2.cvtColor(trial, cv2.COLOR_GRAY2BGR)):
            left, top, right, bottom = line['box']
            center = np.array([(left + right) / 2, (top + bottom) / 2])
            text = line['text']
            if (np.linalg.norm(center - size / 2) <= .43 * size
                    and line['width'] >= max(.09 * size, 1.8 * line['height'])
                    and sum(ch.isalpha() for ch in text) >= 4):
                rows.append((line, center))
        for title, center in rows:
            text = title['text']
            if len(re.findall(r"[^\W\d_]+", text)) < 2 or sum(ch.isalpha() for ch in text) < 8:
                continue
            angle = title['direction']
            theta = math.radians(angle)
            normal = np.array([math.sin(theta), math.cos(theta)])
            for other, second in rows:
                gap = abs((second - center) @ normal)
                if (other is title or norm(other['text']) == norm(text)
                        or abs(delta(angle, other['direction'])) > 4
                        or np.linalg.norm(second - center) > .40 * size
                        or gap < .6 * max(title['height'], other['height'])):
                    continue
                votes.append((quarter, (angle + quarter) % 360, text, other['text']))
    if not votes:
        return None
    matches = [
        (first, second) for i, first in enumerate(votes) for second in votes[i + 1:]
        if first[0] != second[0] and abs(delta(first[1], second[1])) <= 4
        and difflib.SequenceMatcher(None, norm(first[2]), norm(second[2])).ratio() >= .82
    ]
    if not matches:
        return None
    origin = matches[0][0][1]
    if any(abs(delta(vote[1], origin)) > 5 for pair in matches for vote in pair):
        return None
    support = {vote for pair in matches for vote in pair}
    angle = (origin + float(np.median([delta(vote[1], origin) for vote in support]))) % 360
    return round(angle, 2), sorted({vote[2] for vote in support})


def line_angle(view, box, around, *, search=4.):
    """Angle of one text line: turn a wide piece around the line in steps of 0.1 degree and then take exactly the line
    from it (so no empty corners fall in the measurement); straight is where the tops and bottoms of the letters
    coincide sharpest per row."""
    x0, y0, x1, y1 = box; hgt = y1 - y0; wid = x1 - x0
    pad = int(max(.08, math.tan(math.radians(search))/2) * wid + hgt)                                 # wide enough for 4 degrees over half the line
    X0, X1 = int(max(0, x0 - pad)), int(min(view.shape[1], x1 + pad))
    Y0, Y1 = int(max(0, y0 - pad)), int(min(view.shape[0], y1 + pad))
    g = cv2.cvtColor(view[Y0:Y1, X0:X1], cv2.COLOR_BGR2GRAY).astype(np.float32)
    gy = np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1))
    c = ((x0 + x1) / 2 - X0, (y0 + y1) / 2 - Y0)
    bx0, bx1 = int(x0 - X0), int(x1 - X0); by0, by1 = int(y0 - X0 * 0 - Y0 - .4 * hgt), int(y1 - Y0 + .4 * hgt)
    best = None
    for a in np.arange(around - search, around + search + .01, 0.1):
        R = cv2.getRotationMatrix2D(c, a, 1.0)
        band = cv2.warpAffine(gy, R, (g.shape[1], g.shape[0]))[max(0, by0):by1, max(0, bx0):bx1]
        sc = float(np.var(band.sum(1)))
        if best is None or sc > best[0]:
            best = (sc, float(a))
    return best[1]


def label_lines(view, words):
    """Lines on the label; if Vision finds no tracklist, read once more at double size (small or circled digits) and
    scale the boxes back."""
    lines = ocr_lines(view)
    def track_count(rows):
        return sum(any(found(norm(w), norm(l['text'])) for w in words[2:]) for l in rows)
    if track_count(lines) >= 2:
        return lines
    big = cv2.resize(view, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    more = ocr_lines(big)
    for l in more:
        l['box'] = tuple(v / 2 for v in l['box']); l['height'] /= 2; l['width'] /= 2
    return more if (track_count(more), len(more)) > (track_count(lines), len(lines)) else lines


def parallel_label_text(view, lines, *, search=4.):
    """Measure a consensus of separate central text rows, never a lone title.

    Each baseline's angular interval allows one pixel over the measured row
    width plus half the existing 0.1-degree search step. Competing consensuses
    remain uncertain. The outer circular lettering cannot supply these rows.
    """
    h, w = view.shape[:2]
    rows = []
    for line in sorted(lines, key=lambda l: -l['width']):
        x0, y0, x1, y1 = line['box']
        if (len(re.findall('[A-Za-z]', line['text'])) < 6
                or line['width'] <= 2.5*line['height']
                or math.hypot((x0+x1)/2-w/2, (y0+y1)/2-h/2) >= .38*min(w,h)):
            continue
        # Several OCR fragments on one baseline are still only one row.
        if any(min(y1, other['box'][3]) > max(y0, other['box'][1]) for other in rows):
            continue
        rows.append(line)
    if len(rows) < 3:
        return None
    offsets = np.asarray([line_angle(view, line['box'], 0.0, search=search) for line in rows])
    uncertainty = np.degrees(np.arctan(1/np.asarray([line['width'] for line in rows]))) + .05
    low, high = offsets-uncertainty, offsets+uncertainty
    endpoints = np.sort(np.r_[low, high])
    probes = (endpoints[:-1]+endpoints[1:])/2
    groups = set()
    for angle in probes:
        indices = np.flatnonzero((low <= angle) & (high >= angle))
        # Distinct fragments of one sloping row must remain one observation.
        # Project onto the normal of this baseline and undo the axis-aligned
        # bounding box's expansion to recover its actual text-height band.
        theta = math.radians(angle); bands=[]; independent=[]
        for i in indices:
            x0,y0,x1,y1=rows[i]['box']; cx,cy=(x0+x1)/2,(y0+y1)/2
            centre=cy*math.cos(theta)-cx*math.sin(theta)
            height=max(1, ((y1-y0)*math.cos(theta)-(x1-x0)*abs(math.sin(theta)))/math.cos(2*theta))
            band=(centre-height/2-.5, centre+height/2+.5)
            if any(min(band[1],other[1])>max(band[0],other[0]) for other in bands):
                continue
            bands.append(band);independent.append(int(i))
        groups.add(tuple(independent))
    count = max(map(len, groups), default=0)
    best = [group for group in groups if len(group) == count]
    if count < 3 or len(best) != 1:
        return None
    group = list(best[0])
    return float((low[group].max()+high[group].min())/2), count


def disc_print_level(image):
    """Measure several independent printed lines after photo alignment."""
    for size in (1550, 1750):
        thumb = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
        maximum = np.iinfo(thumb.dtype).max
        view = cv2.convertScaleAbs(thumb[:, :, :3], alpha=255/maximum)
        gray = cv2.createCLAHE(3, (12, 12)).apply(cv2.cvtColor(view, cv2.COLOR_BGR2GRAY))
        gray[thumb[:, :, 3] < .95*maximum] = 255
        consensus = parallel_label_text(view, ocr_lines(gray, vision=True), search=10.)
        if consensus is not None and consensus[1] >= 5:
            return -consensus[0]
    return None


def wide_label_turn(view, words, tracks):
    """Test a coarse skew outside the narrow baseline search on a preview only."""
    if len(words) < 4:
        return None
    directions = [row['direction'] for row in tracks if 'direction' in row]
    if len(directions) >= 2 and max(directions)-min(directions) < 2:
        offset = float(np.median(directions))
        if abs(offset) <= 4:
            return None
    else:
        # Fast Vision returns axis-aligned boxes even for sloping letters.
        # Search the central print only. A gradient peak is a proposal, never proof.
        if len(tracks) >= 2:
            return None
        grey = cv2.resize(cv2.cvtColor(view, cv2.COLOR_BGR2GRAY), (512,512), interpolation=cv2.INTER_AREA)
        ink = np.abs(grey.astype(np.float32)-cv2.GaussianBlur(grey,(0,0),3))
        y,x = np.ogrid[-256:256,-256:256]
        ink[x*x+y*y > 190**2] = 0
        scores = []
        for a in range(-30,31):
            matrix = cv2.getRotationMatrix2D((256,256), -a, 1.)
            profile = cv2.warpAffine(ink,matrix,(512,512)).sum(axis=1)
            scores.append(float(np.var(np.diff(profile))))
        offset = int(np.argmax(scores))-30
        if abs(offset) <= 4 or max(scores) <= 1.5*max(scores[26:35]):
            return None
    if not 4 < abs(offset) <= 30:
        return None
    n = view.shape[0]
    rotated = cv2.warpAffine(view, cv2.getRotationMatrix2D((n/2,n/2), -offset, 1.),
                             (n,n), flags=cv2.INTER_CUBIC, borderValue=(255,255,255))
    rows = []
    for row in label_lines(rotated,words):
        x,y,u,v = row['box']
        if math.hypot((x+u-n)/2,(y+v-n)/2) >= n*.38 or u-x < 3*(v-y):
            continue
        name = norm(row['text'])
        track = next((norm(t) for t in words[2:] if len(norm(t)) >= 4 and found(norm(t),name)),None)
        if not track or any(track == t or min(v,b)>max(y,a) for t,a,b in rows):
            continue
        if abs(line_angle(rotated,row['box'],0.)) <= 1.:
            rows.append((track,y,v))
        if len(rows) >= 2:
            return offset
    return None


def level_label(label, coarse, words, *, vinyl=True):
    """Fact: the tracklist on a label is straight. Turn the label to the coarse orientation and set the lines of the
    tracklist (known from Discogs) exactly horizontal. If no tracklist can be read, use the largest text (artist or
    title). Measure, turn and measure again until the lines are straight (the coarse orientation can be up to about
    7.5 degrees off)."""
    n = label.shape[0]; c = (n / 2, n / 2); angle = coarse; how = 'none'
    # Sleeve 0.5.58, fact: the edge text runs around the label outside RIM_MM; a word in it can look like a track
    # title ('ALL RIGHTS' ~ 'Alright', Hotel New York 2023 yellow side B) and is never straight. Only lines inside
    # RIM_MM count. And the coarse orientation can be more than 7.5 degrees off (side B: about 20 degrees, at most 4
    # per step): keep measuring until it is straight.
    inner = RIM_MM / (LABEL_MM / 2) * n / 2
    def within(l):
        x0, y0, x1, y1 = l['box']; return math.hypot((x0 + x1) / 2 - n / 2, (y0 + y1) / 2 - n / 2) < inner
    for _ in range(10):
        R = cv2.getRotationMatrix2D(c, -angle, 1.0)
        view = cv2.warpAffine(label, R, (n, n), flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))
        lines = [l for l in label_lines(view, words) if len(re.findall(r'\w', l['text'])) >= 3 and within(l)]
        titles = [l for l in lines if any(found(norm(w), norm(l['text'])) for w in words[:2])]
        tracks = [l for l in lines if any(found(norm(w), norm(l['text'])) for w in words[2:])]
        # Fact (owner, 8 Nov): the tracklist on a label is (almost) always straight. It leads; only if no tracklist
        # can be read, use the largest text (artist or title). A track title that is also the album title (for example
        # 'Set This Thing On Fire') does not count as a tracklist line.
        tracks = [l for l in tracks if l not in titles or len(tracks) == 1 and not titles]
        if vinyl and _ == 0:
            turn = wide_label_turn(view, words, tracks)
            if turn is not None:
                angle = (angle + turn) % 360
                continue
        if not words:
            tracks = numbered_track_lines(lines, view.shape)
            if not tracks:
                # No numbered lines read (on a sharp label Vision read the number separately, or as another letter:
                # 'TOO LONG', 'З HAIL'); the durations (m:ss) of the tracklist are also straight below each other
                hh_, ww_ = view.shape[:2]
                tracks = [l for l in lines if re.match(r'^\s*\d{1,2}[:.]\d{2}\s*$', l['text'])
                          and abs((l['box'][0] + l['box'][2]) / 2 - ww_ / 2) < .38 * ww_ and abs((l['box'][1] + l['box'][3]) / 2 - hh_ / 2) < .38 * hh_]
                if len(tracks) < 3:
                    tracks = []
        # Once track rows established the angle, preserve their measurement
        # if a later OCR pass misses them. This fallback must not replace it.
        parallel = (parallel_label_text(view, lines)
                    if not tracks and (how == 'none' or how.startswith('parallel label text')) else None)
        if tracks:
            off = float(np.median([line_angle(view, l['box'], 0.0) for l in tracks]))
            how = 'tracklist (%d lines)' % len(tracks)
        elif parallel:
            off, count = parallel
            how = 'parallel label text (%d rows)' % count
        elif titles and how == 'none':
            big = max(titles, key=lambda l: l['height'])
            off, how = line_angle(view, big['box'], 0.0), 'largest text: ' + big['text']
        else:
            break
        angle = (angle - off) % 360
        if abs(off) < 0.15:
            break
    if how.startswith('parallel label text') and abs(off) >= .15:
        how = 'none'       # A clipped search peak is not a converged baseline.
    return angle, how


RIM_MM = 44.0        # edge text of a 12" label runs around outside this radius (mm from the centre)


def confirm_record_text(path, words, px_mm, result):
    """Independently read straight track titles after the coarse orientation search."""
    if vinyl_ocr.current() and vinyl_ocr.current().offline:
        return result  # Tesseract cannot independently corroborate itself.
    if not TESSERACT_RECORD or not _clear(result, words) or len(words) < 4:
        return result
    angle, scores, hits = result
    image = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    h, w = image.shape[:2]
    radius = min(round(LABEL_MM / 2 * px_mm), h // 2, w // 2)
    if radius < 2:
        return result
    view = image[h//2-radius:h//2+radius, w//2-radius:w//2+radius, :3]
    centre = (radius, radius)
    turn = cv2.getRotationMatrix2D(centre, -angle, 1)
    view = cv2.warpAffine(view, turn, (2*radius, 2*radius), flags=cv2.INTER_CUBIC,
                          borderValue=(255, 255, 255))
    # Keep the straight text away from the circular rim. A solid circular mask
    # can make Tesseract segment the entire label as one graphical object.
    y_inset, x_inset = round(.24 * radius), round(.30 * radius)
    view = view[y_inset:2*radius-y_inset, x_inset:2*radius-x_inset]
    tracks = {norm(title): title for title in words[2:] if len(norm(title)) >= 3}
    longest_first = sorted(tracks, key=len, reverse=True)
    def read_titles(preview):
        titles = set()
        for line in ocr_lines(preview, precise_record=True):
            if abs(line['direction']) < 8:
                text = norm(line['text'])
                title = next((tracks[key] for key in longest_first if found(key, text)), None)
                if title:
                    titles.add(title)
        return titles
    titles = read_titles(view)
    if len(titles) < 2:
        # Pale or textured paper can hide narrow print in the normal colour view.
        gray = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)
        block = max(3, (round(min(view.shape[:2]) / 28) | 1))
        clean = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block, 12)
        titles |= read_titles(cv2.cvtColor(clean, cv2.COLOR_GRAY2BGR))
    if len(titles) >= 2:
        return angle, scores, hits + ['tracklist confirmed with Tesseract: ' + ', '.join(sorted(titles))]
    return result


def confirmed_record_side(path, px_mm, result, side):
    """Resolve a title-only direction by reading the same side marker twice."""
    angle, _, hits = result
    if side not in ('a','b','c','d') or 'title only' not in hits:
        return result
    index = 'abcd'.index(side)
    endings = (side,str(index+1),('one','two','three','four')[index])
    expected = {prefix+ending for prefix in ('side','kant','seite','face') for ending in endings}
    image = cv2.imread(path,cv2.IMREAD_UNCHANGED)
    if image is None:
        return result
    h,w = image.shape[:2]
    radius = min(round(52*px_mm),h//2,w//2)
    if radius < 20:
        return result
    tile = cv2.cvtColor(image[h//2-radius:h//2+radius,w//2-radius:w//2+radius,:3],cv2.COLOR_BGR2GRAY)
    if tile.dtype == np.uint16:
        tile = cv2.convertScaleAbs(tile,alpha=1/257)
    names = {0:[],180:[]}
    for size in (1240,1680):
        gray = cv2.resize(tile,(size,size),interpolation=cv2.INTER_AREA)
        rotation = cv2.getRotationMatrix2D((size/2,size/2),-angle,1.)
        gray = cv2.warpAffine(gray,rotation,(size,size),borderValue=255)
        gray = cv2.createCLAHE(2,(12,12)).apply(gray)
        for turn,view in ((0,gray),(180,cv2.rotate(gray,cv2.ROTATE_180))):
            for line in ocr_lines(cv2.cvtColor(view,cv2.COLOR_GRAY2BGR),vision=True):
                if abs(line['direction'])<=3 and norm(line['text']) in expected:
                    names[turn].append(line['text'])
                    break
    proven = [turn for turn in names if len(names[turn])==2 and not names[(turn+180)%360]]
    if len(proven)!=1:
        return result
    turn=proven[0]
    angle=(angle+turn)%360
    return angle,{angle:2},[names[turn][0],'printed side marker confirmed at two resolutions']


def textured_record_tracklist(path, words, px_mm, side, *, reserve=0.):
    """Measure separate track lines when the label artwork hides the letters."""
    from scan_disc_baseline import straight_ink_angle
    from scan_disc_text_recovery import heading_angle

    if side not in ('a', 'b', 'c', 'd') or len(words) < 4:
        return None
    tracks = {norm(title): title for title in words[2:] if len(norm(title)) >= 4}
    if len(tracks) < 2:
        return None
    gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return None
    h, w = gray.shape
    radius = min(round(50 * px_mm), h // 2, w // 2)
    if radius < 20:
        return None
    label = gray[h//2-radius:h//2+radius, w//2-radius:w//2+radius]

    def measure(angle, size, polarity):
        reader = vinyl_ocr.current()
        if reserve and reader and (reader.offline or reader.remaining() <= reserve + vinyl_ocr.VISION_LIMIT):
            return None
        tile = cv2.resize(label, (size, size), interpolation=cv2.INTER_AREA)
        m = cv2.getRotationMatrix2D((size/2, size/2), -angle, 1)
        turned = cv2.warpAffine(tile, m, (size, size), borderValue=255)
        kernel = round(size / 135) | 1
        ink = cv2.morphologyEx(turned, polarity, np.ones((kernel, kernel), np.uint8))
        view = 255 - cv2.normalize(ink, None, 0, 255, cv2.NORM_MINMAX)
        rows, titles = [], set()
        for line in ocr_lines(view, vision=True):
            text = norm(line['text'])
            marker = re.fullmatch(r'(?:side|kant|seite|face)([abcd])', text)
            if marker and marker[1] != side:
                return None
            known = {title for title in tracks if found(title, text)}
            if not known:
                continue
            x0, y0, x1, y1 = box = tuple(round(v) for v in line['box'])
            if math.hypot((x0+x1-size)/2, (y0+y1-size)/2) > .42*size:
                continue
            slope = straight_ink_angle(view, box, .008)
            axis = heading_angle(view, box)
            if slope is None or axis is None or abs(slope-axis) > .9 or abs(slope) >= 8:
                continue
            radians = math.radians(slope)
            center = ((y0+y1-size)/2)*math.cos(radians) - ((x0+x1-size)/2)*math.sin(radians)
            height = max(4., (y1-y0)*math.cos(radians) - (x1-x0)*abs(math.sin(radians)))
            if any(abs(center-other) < .6*min(height, half) for other, half, _ in rows):
                continue
            rows.append((center, height, slope))
            titles.update(known)
        if len(rows) < 2 or len(titles) < 2:
            return None
        slopes = [slope for _, _, slope in rows]
        if np.ptp(slopes) > .65:
            return None
        return float(np.median(slopes)), titles

    for angle in range(0, 360, 45):
        for polarity in (cv2.MORPH_TOPHAT, cv2.MORPH_BLACKHAT):
            first = measure(angle, 960, polarity)
            if first is None:
                continue
            second = measure(angle, 1240, polarity)
            if second is None or abs(first[0]-second[0]) > .45:
                continue
            titles = first[1] & second[1]
            if len(titles) >= 2:
                turn = (angle - (first[0]+second[0])/2) % 360
                return turn, {turn: len(titles)}, [tracks[t] for t in sorted(titles)] + [
                    'level: tracklist confirmed from the print at two resolutions']
    return None


def printed_record_orientation(path, words, px_mm, side):
    """Confirm a direction from central print at two scales and level its text rows."""
    if len(words) < 2:
        return None
    image = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if image is None:
        return None
    h, w = image.shape[:2]
    radius = min(round(50 * px_mm), h // 2, w // 2)
    if radius < 20:
        return None
    label = image[h//2-radius:h//2+radius, w//2-radius:w//2+radius]
    if label.ndim == 3:
        label = label[:, :, :3].min(axis=2)
    if label.dtype == np.uint16:
        label = (label >> 8).astype(np.uint8)
    headings = {norm(word) for word in words[:2] if len(norm(word)) >= 4}
    tracks = {norm(word) for word in words[2:] if len(norm(word)) >= 4}
    side_marker = re.compile(r'(?:side|kant|seite|face)([abcd1-4]|one|two|three|four)')
    sides = {key: letter for i, letter in enumerate('abcd')
             for key in (letter, str(i+1), ('one', 'two', 'three', 'four')[i])}

    def measure(angle, size, contrast, reach):
        gray = cv2.resize(label, (size, size), interpolation=cv2.INTER_AREA)
        rotation = cv2.getRotationMatrix2D((size/2, size/2), -angle, 1)
        gray = cv2.warpAffine(gray, rotation, (size, size))
        y, x = np.ogrid[:size, :size]
        gray[(x-size/2)**2 + (y-size/2)**2 > (.41*size)**2] = 0
        if contrast:
            kernel = np.ones((round(size/100) | 1,)*2, np.uint8)
            gray = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
        view = 255-gray
        bgr = cv2.cvtColor(view, cv2.COLOR_GRAY2BGR)
        rows = []
        for line in ocr_lines(view, vision=True):
            text = norm(line['text'])
            if abs(line['direction']) > 22 or len(text) < 4:
                continue
            marker = side_marker.fullmatch(text)
            if marker and sides[marker[1]] != side:
                return None
            titles = {title for title in tracks if found(title, text)}
            heading = any(text in title or title in text for title in headings) and len(text) >= 5
            if not (marker or titles or heading):
                continue
            box = line['box']
            offset = line_angle(bgr, box, 0, search=reach)
            if abs(offset) >= reach-.15:
                continue
            x0, y0, x1, y1 = box
            theta = math.radians(offset)
            baseline = ((y0+y1-size)*math.cos(theta) - (x0+x1-size)*math.sin(theta))/2
            height = max(4., (y1-y0)*math.cos(theta) - (x1-x0)*abs(math.sin(theta)))
            rows.append((offset, baseline, height, bool(marker), heading, titles, line['text']))
        for anchor in sorted(rows, key=lambda row: (len(row[5]), row[3]), reverse=True):
            group = [anchor]
            for row in rows:
                if abs(row[0]-anchor[0]) > 1.1:
                    continue
                if any(abs(row[1]-old[1]) < .7*min(row[2],old[2]) for old in group):
                    continue
                group.append(row)
            titles = set.union(*(row[5] for row in group))
            marked = any(row[3] for row in group)
            heading = any(row[4] for row in group)
            track_rows = [row for row in group if row[5]]
            verified_tracks = len(track_rows) >= 2 and len(titles) >= 2
            if len(group) < 2 or not (verified_tracks or marked and (heading or titles)):
                continue
            priority = track_rows or [row for row in group if row[3]] or group
            return float(np.median([row[0] for row in priority])), {r[6] for r in group}, marked, titles
        return None

    for coarse in (*range(0, 360, 45), *range(22, 360, 45)):
        for contrast in (False, True):
            first = measure(coarse, 1450, contrast, 16)
            if first is None:
                continue
            refined = coarse-first[0]
            second = measure(refined, 1120, contrast, 3)
            if second is None or abs(second[0]) > .8:
                continue
            if not (first[2] and second[2] or len(first[3] & second[3]) >= 2):
                continue
            checked = (refined-second[0]) % 360
            opposite = measure((checked+180) % 360, 1120, contrast, 3)
            if opposite is None:
                return checked, {checked: 2}, sorted(first[1] | second[1]) + [
                    'level: parallel label text confirmed at two resolutions']
    return None


def disc_angle(path, words, px_mm, record_side=None):
    """Record: read only the label (centre, full resolution), turned in steps. The angle at which the known text reads
    best is upright. Returns (clockwise angle, score per tested angle, words that were read).
    
    Without known text, fact: the small edge text runs around the label and so reads a little in every orientation;
    tracklist and title are straight and read in one orientation only. If the winner is not clear, read once more
    without the edge; that only counts if it is clear then (otherwise it stays DOUBT)."""
    vinyl = record_side is not None or TESSERACT_RECORD
    first = _disc_angle(path, words, px_mm, vinyl=vinyl, record_side=record_side)
    if vinyl_ocr.current() and vinyl_ocr.current().unavailable():
        return 0., {0.:0}, ['level: none', 'label reading incomplete']
    if _clear(first, words):
        return confirm_record_text(path, words, px_mm, first)
    second = _disc_angle(path, words, px_mm, RIM_MM, vinyl=vinyl)
    if vinyl_ocr.current() and vinyl_ocr.current().unavailable():
        return 0., {0.:0}, ['level: none', 'label reading incomplete']
    if _clear(second, words):
        print('label: rim text left out, upright from the straight text', file=sys.stderr)
        return confirm_record_text(path, words, px_mm, (second[0], second[1], second[2] + ['rim text left out']))
    if words:
        # Vision is not invariant under a half-turn. If neither view gives
        # reliable text, read an exact half-turn of the same label pixels.
        # Accept only multiple actual track rows; a title remains uncertain.
        image = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        h, w = image.shape[:2]
        r = min(int(LABEL_MM / 2 * px_mm), h // 2, w // 2)
        label = image[h//2-r:h//2+r, w//2-r:w//2+r]
        with tempfile.TemporaryDirectory() as folder:
            flipped = os.path.join(folder, 'label-half-turn.png')
            cv2.imwrite(flipped, cv2.rotate(label, cv2.ROTATE_180))
            third = _disc_angle(flipped, words, px_mm, vinyl=vinyl)
        tracks = any(re.search(r'level: track(?:list| direction) \(([2-9]|[1-9][0-9]+) lines\)', text)
                     for text in third[2])
        if tracks and _clear(third, words):
            translated = ((float(third[0]) + 180) % 360,
                          {(float(angle) + 180) % 360: score for angle, score in third[1].items()},
                          third[2] + ['track rows confirmed in a half-turn OCR view'])
            return confirm_record_text(path, words, px_mm, translated)
    marked = confirmed_record_side(path,px_mm,first,record_side)
    if _clear(marked, words) or not record_side:
        return marked
    return (printed_record_orientation(path, words, px_mm, record_side)
            or textured_record_tracklist(path, words, px_mm, record_side) or marked)


def _clear(res, words):
    best, per_angle, got = res
    far = [v for k, v in per_angle.items() if abs(((k - best + 180) % 360) - 180) >= 30]
    top = max(per_angle.values(), default=0)
    enough = 1 if words else READABLE_MIN
    return (top >= enough and top >= CLEAR * max(max(far, default=0), 1)
            and 'title only' not in got and 'level: none' not in got)


def _disc_angle(path, words, px_mm, rim_mm=None, *, vinyl=True, record_side=None):
    im = cv2.imread(path, cv2.IMREAD_UNCHANGED)[:, :, :3]
    h, w = im.shape[:2]; r = min(int(LABEL_MM / 2 * px_mm), h // 2, w // 2)
    label = im[h // 2 - r:h // 2 + r, w // 2 - r:w // 2 + r].copy()
    mask = np.zeros(label.shape[:2], np.uint8); cv2.circle(mask, (r, r), min(r, int(rim_mm * px_mm)) if rim_mm else r, 255, -1)
    label[mask == 0] = 255
    small = cv2.resize(label, (1240, 1240), interpolation=cv2.INTER_AREA) if label.shape[0] > 1300 else label
    # Vision reads text in any orientation and gives the reading direction per line: the tracklist (or else
    # artist/title) tells at once how the label is turned.
    lines = label_lines(small, words)
    tracks = [l for l in lines if any(found(norm(w), norm(l['text'])) for w in words[2:])]
    heads = [l for l in lines if any(found(norm(w), norm(l['text'])) for w in words[:2])]
    use = tracks if len(tracks) >= 2 else []          # only the tracklist gives the orientation at once here; otherwise search by turning
    if not heads and words:
        # the title over two lines ('TO GET HER' / 'TOGETHER'): a line of at least 6 characters that is in artist or
        # title
        heads = [l for l in lines if len(norm(l['text'])) >= 6 and any(norm(l['text']) in norm(w) for w in words[:2])]
    # Artist/title lines and their reading direction (Vision reads them in any orientation, but the reading direction
    # tells how they lie). Check on the search by turning below (To Get Her Together 2022: only 'TO GET HER
    # TOGETHER').
    head_dir = None
    sides_ = [l for l in lines if re.fullmatch(r'(side|kant)[abcd1-4]|(side|kant)(one|two|three|four)', norm(l['text']))]
    if sides_:
        # 'SIDE A' is always straight; a title can be designed at an angle (To Get Her Together: title 18 degrees
        # slanted, 'SIDE A' straight). Then use 'SIDE A' as the reading direction.
        heads = sides_
    if not heads:
        # No artist/title recognised: long straight lines (wide compared to high: tracklist on one line, 'SIDE A',
        # copyright) share one reading direction; the edge text runs around and spreads in all directions (Sad
        # Singalong Songs 2023: '1. THE RULES 2. PRETENDING AS ALWAYS')
        longs = [l for l in lines if l['width'] >= 6 * max(l['height'], 1) and len(norm(l['text'])) >= 8]
        if len(longs) >= 2:
            dd = np.array([l['direction'] for l in longs])
            best_ = max(range(len(dd)), key=lambda i: int((np.abs(((dd - dd[i] + 180) % 360) - 180) < 8).sum()))
            group = [l for l in longs if abs(((l['direction'] - dd[best_] + 180) % 360) - 180) < 8]
            if len(group) >= 2 and len(group) >= .6 * len(longs):
                heads = group
    if heads and (words or len(heads) >= 2):
        hd = np.array([l['direction'] for l in heads]); ref_ = hd[0]
        if np.median(np.abs(((hd - ref_ + 180) % 360) - 180)) < 10:
            head_dir = (float(np.median(((hd - ref_ + 180) % 360) - 180)) + ref_) % 360
    if use:
        dirs = np.array([l['direction'] for l in use])
        ref = dirs[0]; spread = np.abs(((dirs - ref + 180) % 360) - 180)
        if np.median(spread) < 10:
            est = (float(np.median(((dirs - ref + 180) % 360) - 180)) + ref) % 360   # turn this much clockwise
            fine, how = level_label(small, est, words, vinyl=vinyl)
            if not how.startswith('tracklist') and len(use) >= 3 and spread.max() <= 1.0:
                # Three or more actual track rows agree on their read direction.
                # A later OCR miss must not replace that fact with a logo/title.
                fine, how = est, 'track direction (%d lines)' % len(use)
            got = [w for w in words if any(found(norm(w), norm(l['text'])) for l in lines)]
            # Only artist/title read, no tracklist: a title can be designed at an angle (Set This Thing On Fire, side
            # B). Then doubt instead of trust.
            note = [] if use is tracks and how.startswith(('tracklist', 'track direction')) else ['title only']
            if use is tracks and how.startswith('none'):
                # Two or more tracklist lines with the same reading direction are the fact, even if fine straightening
                # found nothing (Sad Singalong Songs 2023: tracks on one long line): that direction
                fine, note = est, []
            return fine, {round(est, 1): len(use)}, got + ['direction from %d lines' % len(use), 'level: ' + how] + note
    # With no direct track rows, try the two-scale ink test before paying
    # for eleven four-way searches. Keep at least half the shared allowance.
    reader = vinyl_ocr.current()
    if record_side and reader and len(words) >= 4 and not reader.offline:
        tracks_result = textured_record_tracklist(path, words, px_mm, record_side,
                                                  reserve=vinyl_ocr.TOTAL / 2)
        if tracks_result:
            return tracks_result
    tried = {}
    def score_at(base):
        n_ = small.shape[0]                                       # search at about 300 dpi: fast, and Vision reads well there
        R = cv2.getRotationMatrix2D((n_ / 2, n_ / 2), -base, 1.0)    # turn clockwise
        view = cv2.warpAffine(small, R, (n_, n_), flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))
        # No known text (no Discogs link): then the number of real words Vision reads counts. Fact: text only reads
        # upright.
        sc, hits = (known_text_score(read_image(view), words) if words else readable_text_score(read_image(view)))
        for q, v in sc.items():
            tried[(base + q) % 360] = (v, hits[q])
    for base in range(0, 90, 15):
        if vinyl_ocr.current() and vinyl_ocr.current().unavailable():
            return 0., {0.:0}, ['level: none', 'label reading incomplete']
        score_at(base)
    coarse = max(tried, key=lambda k: tried[k][0])
    for base in np.arange(coarse - 6, coarse + 6.1, 3):
        score_at(float(base) % 90)
    best = max(tried, key=lambda k: (tried[k][0], -abs(((k - coarse + 180) % 360) - 180)))
    if head_dir is not None and abs(((best - head_dir + 180) % 360) - 180) > 30:
        # the search points the other way than the reading direction of artist/title: the reading direction is the
        # fact
        fine, how = level_label(small, head_dir, words, vinyl=vinyl)
        if how.startswith('none'):
            fine = head_dir
        return fine, {round(head_dir, 1): len(heads)}, ['direction from the title (%d lines)' % len(heads), 'level: ' + how, 'title only']
    # Check after the search by turning: read once more in the orientation that was found. If 'SIDE x' or artist/title
    # reads upside down there (reading direction about 180), add a half turn (To Get Her Together 2022 side B: 'Music
    # On Vinyl' pointed the wrong way; the label was 60 degrees skewed at first and 'SIDE B' could not be read then)
    side_seen = False
    try:
        n0 = small.shape[0]
        def keys_at(angle_):
            v_ = cv2.warpAffine(small, cv2.getRotationMatrix2D((n0 / 2, n0 / 2), -angle_, 1.0), (n0, n0), flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))
            l_ = ocr_lines(v_)
            return sum(1 for l in l_ if re.fullmatch(r'(side|kant)[abcd1-4]|(side|kant)(one|two|three|four)', norm(l['text']))
                       or (words and len(norm(l['text'])) >= 6 and any(norm(l['text']) in norm(w) for w in words[:2])))
        here, flipped = keys_at(best), keys_at((best + 180) % 360)
        if flipped > here:
            best = (best + 180) % 360
        side_seen = max(here, flipped) > 0
    except Exception:
        pass
    fine, how = level_label(small, best, words, vinyl=vinyl)          # fine angle at about 300 dpi: Vision reads the lines best there
    print('label level:', how, f'({fine:.1f} degrees)', file=sys.stderr)
    if how.startswith('none') and side_seen:
        # orientation confirmed by 'SIDE x' or artist/title, only not finely aligned: show this orientation (with
        # doubt)
        return best, {round(k, 1): v[0] for k, v in sorted(tried.items())}, tried[best][1] + ['level: ' + how, 'title only']
    return fine, {round(k, 1): v[0] for k, v in sorted(tried.items())}, tried[best][1] + ['level: ' + how]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('image'); p.add_argument('--out')
    p.add_argument('--card-back', action='store_true', help='require body text to confirm a numeric-only reading')
    p.add_argument('--loose-vinyl-sheet', action='store_true', help='check the margins for small credits on separate vinyl print')
    p.add_argument('--booklet-overlap', action='store_true', help='check independent regions of a stitched vinyl sheet')
    p.add_argument('--pixels', help='source pixels to rotate after measuring the label on image')
    p.add_argument('--words', required=True, help='JSON list with the known text of the release (Discogs)')
    p.add_argument('--disc', action='store_true', help='record side: read the label, any angle')
    p.add_argument('--record-side', choices=('a','b','c','d'), help='confirm a weak orientation from the printed side marker')
    p.add_argument('--dpi', type=float, default=300.0)
    p.add_argument('--lanczos', action='store_true', help='rotate the record with Lanczos (sharper than cubic)')
    a = p.parse_args()
    words = json.load(open(a.words))
    if a.disc:
        best, per_angle, got = disc_angle(a.image, words, a.dpi / 25.4, record_side=a.record_side)
        top = sorted(per_angle.values(), reverse=True)
        # second candidate: the best score at least 30 degrees further
        far = [v for k, v in per_angle.items() if abs(((k - best + 180) % 360) - 180) >= 30]
        enough = 1 if words else READABLE_MIN                  # without known text enough real text must have been read
        verdict = 'GOOD' if top[0] >= enough and top[0] >= CLEAR * max(max(far, default=0), 1) else 'DOUBT'
        if 'title only' in got or 'level: none' in got:
            verdict = 'DOUBT'                        # label straightened on the title only: you check
        result = {'rotate_clockwise': round(best, 1), 'known_text_best': top[0], 'next_best_elsewhere': max(far, default=0), 'read_upright': got, 'verdict': verdict}
        print(json.dumps(result, ensure_ascii=False))
        if a.out:
            im = cv2.imread(a.pixels or a.image, cv2.IMREAD_UNCHANGED); hh, ww = im.shape[:2]
            R = cv2.getRotationMatrix2D((ww / 2, hh / 2), -best, 1.0)
            cv2.imwrite(a.out, cv2.warpAffine(im, R, (ww, hh), flags=cv2.INTER_LANCZOS4 if a.lanczos else cv2.INTER_CUBIC, borderValue=(0, 0, 0, 0)))
        return
    # Sleeve: Vision reads text in any orientation and gives the reading direction per line. Known text of the release
    # (fact) in one clear direction = how the sleeve must turn (a sleeve is always on a quarter turn).
    im0 = cv2.imread(a.image, cv2.IMREAD_UNCHANGED)[:, :, :3]
    reader = vinyl_ocr.current() if a.loose_vinyl_sheet and a.booklet_overlap else None
    if reader is not None:
        class ConfirmedBooklet(Exception):
            """End the nested OCR search as soon as the fallback proves the direction."""

        def before_local():
            confirmed = native_booklet_text(im0)
            if confirmed:
                raise ConfirmedBooklet(confirmed)

        reader.before_local = before_local
        try:
            result, best = sheet_reading(a, words, im0)
            # Vision can finish successfully without reading a single line.
            # Only use the unused, budgeted fallback in that case. Never
            # override a decision or competing text in different directions.
            if (reader.before_local is not None and result['verdict'] == 'DOUBT'
                    and not result.get('read_upright')
                    and not any((result.get('known_text_per_rotation') or {}).values())):
                reader.before_local = None
                before_local()
        except ConfirmedBooklet as done:
            result = done.args[0]
            best = result['rotate_clockwise']
        finally:
            reader.before_local = None
    else:
        result, best = sheet_reading(a, words, im0)
    print(json.dumps(result, ensure_ascii=False))
    if a.out:
        im = cv2.imread(a.image, cv2.IMREAD_UNCHANGED)
        if ROTATE[best] is not None:
            im = cv2.rotate(im, ROTATE[best])
        cv2.imwrite(a.out, im)


def sheet_reading(a, words, im0):
    k0 = 1600 / max(im0.shape[:2])
    view0 = cv2.resize(im0, None, fx=k0, fy=k0, interpolation=cv2.INTER_AREA) if k0 < 1 else im0
    confidence = BOOKLET_CONFIDENCE if a.loose_vinyl_sheet else None
    known = [l for l in ocr_lines(view0, min_confidence=confidence) if any(found(norm(w), norm(l['text'])) for w in words)]
    if not known:
        known = faint_known_lines(im0, words, min_confidence=confidence)
    votes = {}
    for l in known:
        q = int(round(l['direction'] / 90.0)) % 4 * 90               # reading direction to a quarter turn
        votes[q] = votes.get(q, 0) + len(norm(l['text']))
    if votes:
        ranked = sorted(votes, key=votes.get, reverse=True)
        best = ranked[0]; second = votes[ranked[1]] if len(ranked) > 1 else 0
        verdict = 'GOOD' if votes[best] >= CLEAR * max(second, 1) else 'DOUBT'
        result = {'rotate_clockwise': best, 'known_text_per_rotation': votes, 'read_upright': [l['text'] for l in known][:12] + ['direction from Vision'], 'verdict': verdict}
    else:
        rot = read_rotations(a.image, min_confidence=confidence)
        score, hits = known_text_score(rot, words)
        ranked = sorted(score, key=score.get, reverse=True)
        best, second = ranked[0], ranked[1]
        verdict = 'GOOD' if score[best] > 0 and score[best] >= CLEAR * max(score[second], 1) else 'DOUBT'
        result = {'rotate_clockwise': best, 'known_text_per_rotation': score, 'read_upright': hits[best], 'verdict': verdict}
        if score[best] == 0:
            # no text of the release: then the orientation in which Vision clearly reads other text
            rs, rh = readable_text_score(rot)
            ranked = sorted(rs, key=rs.get, reverse=True)
            best, second = ranked[0], ranked[1]
            if rs[best] >= 40 and rs[best] >= CLEAR * max(rs[second], 1):
                result = {'rotate_clockwise': best, 'readable_text_per_rotation': rs,
                          'read_upright': rh[best][:8] + ['readable text (not of the release)'], 'verdict': 'READABLE'}
            elif (tile := centre_tile_text(a.image, min_confidence=confidence)) is not None:
                result = tile; best = tile['rotate_clockwise']
            elif not words:
                sparse = sparse_text_orientation(a.image, rot, booklet_side=max(im0.shape[:2]) if a.loose_vinyl_sheet else None)
                if sparse:
                    result = sparse
                    best = sparse['rotate_clockwise']
    if a.loose_vinyl_sheet and result['verdict'] == 'GOOD':
        # A rotated title or artist on the spine is not an independent body-text vote.
        lines = ([l['text'] for l in known if round(l['direction']/90) % 4 * 90 == best]
                 if votes else [t for t in rot[best] if any(found(norm(w), norm(t)) for w in words)])
        if len({norm(line) for line in lines}) < 2:
            rotations = read_rotations(a.image, min_confidence=confidence) if votes else rot
            body = {angle: [t for t in texts if not any(found(norm(w), norm(t)) for w in words)]
                    for angle, texts in rotations.items()}
            scores, hits = readable_text_score(body)
            order = sorted(scores, key=scores.get, reverse=True)
            result['verdict'] = 'DOUBT'
            if (len(order) >= 2 and scores[order[0]] >= max(40, CLEAR * scores[order[1]])
                    and len({norm(t) for t in hits[order[0]]}) >= 2):
                best = order[0]
                result = dict(rotate_clockwise=best, readable_text_per_rotation=scores,
                              read_upright=hits[best][:8] + ['independent booklet text'], verdict='READABLE')
    if a.loose_vinyl_sheet and result['verdict'] == 'DOUBT':
        margins = sheet_margin_text(im0) or booklet_timeout_text(im0)
        if margins is not None:
            result = margins
            best = margins['rotate_clockwise']
    evidence = result.get('read_upright') or []
    numeric_only = any(any(ch.isdigit() for ch in line) for line in evidence) and not any(
        re.search(r'[A-Za-z]{3}', line) for line in evidence if line != 'direction from Vision')
    if a.card_back and (numeric_only or result['verdict'] == 'DOUBT'):
        confirmed = card_back_text_orientation(im0, words)
        if confirmed is not None:
            result = confirmed
            best = confirmed['rotate_clockwise']
        elif numeric_only:
            result['verdict'] = 'DOUBT'
    return result, best


if __name__ == '__main__':
    main()
