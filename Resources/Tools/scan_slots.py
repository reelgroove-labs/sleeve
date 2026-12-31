#!/usr/bin/env python3
"""Fills the slots in advance. First stacks: which part scans belong to one part. Then the name per stack, by facts
only. A stack without a certain name becomes an unnamed slot ('unknown'): you choose the part with one click
instead of dragging every scan.

Stacks (facts, measured on the 17 releases of the fixed test, 14 Nov):
- part scans of one part share print (overlap, at scale 1: same scanner, same dpi); without overlap with the
current stack a new part starts
- the scans are walked in file order (you scan part after part)
- a scan at the same place as a scan of the current stack (< 12 mm, < 20 degrees) is a next part with the same
print (side B after side A, two equal inserts)
- so is a scan that matches much more weakly (< 0.35 x what is normal within the stack): the same print in another
part (the sleeve repeated on an insert)
- a scan with a CD of 120 mm never belongs with a scan without a CD

Names:
  back    the scan holds the barcode of this release (Discogs barcode, digit for digit)
  front   the scan demonstrably matches the sleeve photo of Discogs (type 'primary'), or without a primary the
first photo Discogs shows as the sleeve; and no other Discogs photo better (enough matching points)
  cd      (CD release, one disc) there is a circle of 120 mm in the scan, measured with the resolution from the
file
  side    (vinyl) the stack shows the continuous edge of a record of about 30 cm; the sides get A, B, C, D in scan
order. That is a proposal: after processing Sleeve reads the letter on the label and doubts if it is wrong.
front/back exist only once: two stacks with the same fact are one part (scanned again).

Usage: scan_slots.py <discogs-url> <cd|vinyl> <slots,comma> <scan> ...
Output: one JSON line {"groups": [{"part": ..., "files": [...]}], "why": {scan: reason}}"""
import json, os, re, subprocess, sys, tempfile, math, statistics
import numpy as np, cv2

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import scan_dpi
import scan_vinyl_ocr as vinyl_ocr
import scan_discogs as D

OCR = os.path.join(HERE, 'sleeve_ocr')
THUMB = 1600
MIN_FRONT = 30          # matching points with the sleeve photo
FRONT_MIN_MM = {'vinyl': 250, 'cd': 96}   # how wide the sleeve photo is on the front itself (LP sleeve 305-318 mm, CD 120-125 mm: 80%)
PXMM = 2.0              # stacks: small images at 2 px/mm (enough print, fast)
MIN_LINK = 15           # this many matching points = overlap
SAME_PLACE_MM, SAME_PLACE_DEG = 12.0, 20.0
WEAK = 0.35
RECORD_RIM = 0.21       # part of the circle (r 147-151 mm) visible as a continuous edge (median of the stack)
SIDES = ['sidea', 'sideb', 'sidec', 'sided']


def thumb(path, work):
    """Small version through ImageIO (fast, also for large PNGs); returns image and scale relative to the original."""
    # the whole folder counts: two scans with the same name from different folders must not read each other's
    # thumbnail
    import hashlib
    out = os.path.join(work, hashlib.sha1(os.path.abspath(path).encode()).hexdigest()[:10] + '_' + os.path.basename(path) + '.jpg')
    subprocess.run(['/usr/bin/sips', '-Z', str(THUMB), '-s', 'format', 'jpeg', path, '--out', out], capture_output=True)
    im = cv2.imread(out)
    if im is None:
        return None, 0
    w = int(subprocess.run(['/usr/bin/sips', '-g', 'pixelWidth', path], capture_output=True, text=True).stdout.split()[-1])
    return im, im.shape[1] / max(1, w)


BARCODE_PROBLEMS = {}     # scan -> why the barcode could not be read (not: 'no barcode found')


def barcodes(path):
    """Barcodes on the scan. If reading itself fails (too long, unreadable file, text recognition fails), try once
    more; if it still fails, the reason is in BARCODE_PROBLEMS. Sleeve 0.5.53: Graduated Fool 2022 green 0009
    silently gave nothing in one run (the back stayed open) and the barcode in five later runs (2.8 s; 5.8 s with
    three at once). A failed read is not the same as 'no barcode on this scan' and is reported as such."""
    problem = None
    for _ in range(2):
        try:
            # reading a full tif from the NAS takes 14-20 s (TA clear 0008: 14.4 s); 20 s was too tight
            r = subprocess.run([OCR, path, '--identify'], capture_output=True, text=True, timeout=120)
        except subprocess.TimeoutExpired:
            problem = 'reading the scan took longer than 120 s'
            continue
        except OSError as e:
            problem = f'the text recognition could not be started ({e.strerror or e})'
            continue
        if r.returncode != 0:
            tail = (r.stderr or '').strip().splitlines()
            problem = f'the text recognition stopped with an error ({tail[-1][:120] if tail else "code " + str(r.returncode)})'
            continue
        try:
            found = [re.sub(r'\D', '', c) for c in json.loads(r.stdout).get('barcodes', [])]
        except (ValueError, AttributeError):
            problem = 'the text recognition gave no readable answer'
            continue
        BARCODE_PROBLEMS.pop(path, None)
        return found
    BARCODE_PROBLEMS[path] = problem
    return []


SIDE_TRACKS = {}       # Sleeve 0.5.56: side -> track titles according to Discogs (A1, A2 ... -> 'sidea'), set in main()


def norm_title(t):
    return re.sub(r'[^A-Z0-9]', '', t.upper())


def tracks_side(lines):
    """Fact: the songs on a label are the songs of that side according to Discogs (A1-A5 side A, B1-B6 side B). A side
    counts if at least two titles of that side are on the label and none of another side. Returns 'sidea'... or
    None."""
    if not SIDE_TRACKS:
        return None
    text = [norm_title(l) for l in lines]
    hits = {sd: sum(1 for t in titles if len(t) >= 4 and any(t in x for x in text)) for sd, titles in SIDE_TRACKS.items()}
    found = [sd for sd, n in hits.items() if n]
    return found[0] if len(found) == 1 and hits[found[0]] >= 2 else None


@vinyl_ocr.for_scan
def printed_record_side(path, work, single_letters=False):
    """Read side lettering on the dark label at multiple physical rotations."""
    import scan_upright as upright
    from pathlib import Path
    # Sleeve 0.5.56: read the whole scan once (about 107 MB from the NAS) and take from it both the 2200 px copy (to
    # find the label) and the label at full resolution (to read the text). Fact: at 2200 px (the label about 730 px)
    # small label text cannot be read (Who's Your Momma 2016 silver: "SIDP. ONF"), from the scan itself it can ("SIDE
    # TW", tracklist readable).
    try:
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None
        with Image.open(path) as original:
            full = cv2.cvtColor(np.asarray(original.convert('RGB')), cv2.COLOR_RGB2BGR)
    except Exception:
        return None
    k = 2200 / max(full.shape[:2])
    image = cv2.resize(full, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else full
    k = min(k, 1.0)
    # Full record scans show only part of the outer rim. The dark printed
    # label still provides the readable side designation.
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mask = cv2.morphologyEx(np.uint8(gray < 80), cv2.MORPH_CLOSE, np.ones((5,5),np.uint8))
    count, labels, stats, centres = cv2.connectedComponentsWithStats(mask)
    candidates = []
    for idx in range(1, count):
        x, y, width, height, area = stats[idx]
        if area < .006*gray.size or not .55 < width/max(1,height) < 1.8:
            continue
        if max(width,height) > .65*max(gray.shape):
            continue
        candidates.append((area, x, y, width, height))
    if not candidates:
        # A light label (US white: light grey on white vinyl) is not a dark spot. Then find the label as a circle
        # (scan_label.label_boundary; the whole label must be on the scan).
        try:
            import scan_label
            from PIL import Image
            dpi = scan_dpi.read(path)
            found = scan_label.label_boundary(image, dpi / 25.4 * image.shape[1] / full.shape[1], vinyl=True, sorting=True) if dpi else None
        except Exception:
            found = None
        if found is None:
            if not single_letters:
                return None
            # A pale label can blend into white vinyl. Look for its physical
            # circle in luminance and saturation as we do for separate labels.
            circle = label_circle(path, work)
            return label_side(path, circle, isolated=True) if circle else None
        _, cx, cy, radius, _ = found
        x, y, width, height = int(cx - radius), int(cy - radius), int(2 * radius), int(2 * radius)
        candidates.append((width * height, max(0, x), max(0, y), width, height))
    _, x, y, width, height = max(candidates)
    pad = max(8, round(.12*max(width,height)))
    box = (max(0,x-pad), max(0,y-pad), min(image.shape[1],x+width+pad), min(len(image),y+height+pad))
    crop = full[round(box[1] / k):round(box[3] / k), round(box[0] / k):round(box[2] / k)]   # the label at full resolution
    side_px = 1600                                                 # at 1600 px the tracklist can be read
    crop = cv2.resize(crop, None, fx=side_px/max(crop.shape[:2]), fy=side_px/max(crop.shape[:2]),
                      interpolation=cv2.INTER_AREA if max(crop.shape[:2]) > side_px else cv2.INTER_CUBIC)
    values = {'ONE':'a','TWO':'b','THREE':'c','FOUR':'d','1':'a','2':'b','3':'c','4':'d'}
    choices = set(); all_lines = []
    for angle in range(0,90,15):
        h,w = crop.shape[:2]
        matrix = cv2.getRotationMatrix2D((w/2,h/2),-angle,1)
        view = cv2.warpAffine(crop,matrix,(w,h),borderValue=(255,255,255))
        readings = upright.read_image(view)
        for lines in readings.values():
            all_lines += lines
            for line in lines:
                match = re.fullmatch(r'\s*SIDE[ :.-]*(ONE|TWO|THREE|FOUR|[ABCD1-4]|ON|TW|THR|FOU)\s*',
                                     line.strip(' -._:').upper())
                if match:
                    # fact: a line below the side text covers the last letter ("SIDE TWO" underlined: "SIDE TW"); the
                    # start of the word is still unambiguous then
                    word = {'ON':'ONE','TW':'TWO','THR':'THREE','FOU':'FOUR'}.get(match[1], match[1])
                    choices.add('side'+values.get(word,word.lower()))
    if len(choices) == 1:
        return choices.pop()
    # Sleeve 0.5.56, fact: the side text cannot always be read (Who's Your Momma 2016 silver: "SIDE TWO" underlined,
    # read as "SIDE TW" or not at all), the tracklist on the label can: those songs are the songs of that side
    by_tracks = tracks_side(all_lines)
    if by_tracks and (not choices or by_tracks in choices):
        return by_tracks
    if single_letters and not choices:
        circle = label_circle(path, work)
        return label_side(path, circle, isolated=True) if circle else None
    return None


@vinyl_ocr.for_scan
def read_level_record_label(path):
    """Check a complete label twice after straightening its printed lines."""
    from PIL import Image
    from scan_label import label_boundary
    from scan_upright import ocr_lines

    dpi = scan_dpi.read(path)
    if not dpi:
        return None
    pixels_per_mm = dpi / 25.4
    with Image.open(path) as original:
        width, height = original.size
        size = tuple(round(n * PXMM / pixels_per_mm) for n in (width, height))
        if min(size) < 64:
            return None
        preview = cv2.cvtColor(np.asarray(original.resize(size).convert('RGB')), cv2.COLOR_RGB2BGR)
        rim_center = []
        if record_rim(preview, rim_center) < RECORD_RIM:
            return None
        label = label_boundary(preview, PXMM, vinyl=True, sorting=True)
        if label is None or math.dist(label[1:3], rim_center) > 5 * PXMM:
            return None
        x, y = np.array(label[1:3]) * pixels_per_mm / PXMM
        half = 52 * pixels_per_mm
        if min(x, y, width-x, height-y) < half:
            return None
        gray = np.asarray(original.crop(tuple(round(n) for n in (x-half, y-half, x+half, y+half))).convert('L'))

    size = 1000
    level = cv2.createCLAHE(2, (12, 12))
    edges = cv2.Canny(level.apply(cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)), 60, 150)
    y, x = np.ogrid[:size, :size]
    edges[np.hypot(x-size/2, y-size/2) > .41*size] = 0
    lines = cv2.HoughLinesP(edges, 1, np.pi/1800, 35, minLineLength=35, maxLineGap=7)
    if lines is None:
        return None
    segments = lines.reshape(-1, 4)
    vectors = segments[:, 2:] - segments[:, :2]
    lengths = np.linalg.norm(vectors, axis=1)
    angles = np.degrees(np.arctan2(vectors[:, 1], vectors[:, 0])) % 180
    deviations = (angles[:, None] - angles + 90) % 180 - 90
    axis = angles[np.argmax((np.abs(deviations) < 2) @ lengths)]

    votes = []
    for size in (1240, 1680):
        view = level.apply(cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA))
        found = set()
        for angle in (axis, axis+180):
            matrix = cv2.getRotationMatrix2D((size/2, size/2), angle, 1)
            turned = cv2.warpAffine(view, matrix, (size, size), borderValue=255)
            for line in ocr_lines(cv2.cvtColor(turned, cv2.COLOR_GRAY2BGR), vision=True):
                marker = re.fullmatch(r'(?:SIDE|KANT|SEITE|FACE)([ABCD1-4]|ONE|TWO|THREE|FOUR)', norm_title(line['text']))
                if marker and abs(line['direction']) < 3:
                    found.add('side' + SIDE_WORDS.get(marker[1], marker[1].lower()))
        votes.append(found)
    return next(iter(votes[0])) if votes[0] == votes[1] and len(votes[0]) == 1 else None


def label_reading_angles(label):
    """Prioritize the existing OCR views that put printed rows close to horizontal."""
    small = cv2.resize(label, (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32)
    ink = np.abs(small - cv2.GaussianBlur(small, (0, 0), 2))
    y, x = np.ogrid[-128:128, -128:128]
    ink[x*x + y*y > 105**2] = 0

    def strength(angle):
        turn = cv2.getRotationMatrix2D((128, 128), -angle, 1.)
        rows = cv2.warpAffine(ink, turn, (256, 256)).sum(axis=1)
        return float(np.var(np.diff(rows)))

    # The profile cannot distinguish upright text from upside-down text.
    # It only sets the search order, never the side or the output rotation.
    peak = max(range(0, 180, 2), key=strength)
    return sorted(range(0, -360, -45), key=lambda a: abs((a + peak + 90) % 180 - 90) > 22.5)


@vinyl_ocr.for_scan
def read_measured_record_label(path):
    """Read the tracklist inside the measured paper label."""
    from scan_label import extract
    from scan_upright import ocr_lines

    dpi = scan_dpi.read(path)
    if not dpi or not SIDE_TRACKS:
        return None
    image, facts = extract(path, dpi, vinyl=True, sorting=True)
    if image is None or facts.get('edge_coverage', 0) < .8:
        return None
    size = 960
    label = cv2.resize(cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2GRAY), (size, size),
                       interpolation=cv2.INTER_AREA)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    # Extract the lettering from the halftone artwork before reading it.
    # Try both ink polarities and require text that identifies the same side.
    for angle in label_reading_angles(label):
        matrix = cv2.getRotationMatrix2D((size/2, size/2), angle, 1)
        turned = cv2.warpAffine(label, matrix, (size, size), borderValue=255)
        for polarity in (cv2.MORPH_TOPHAT, cv2.MORPH_BLACKHAT):
            letters = cv2.morphologyEx(turned, polarity, kernel)
            view = 255 - cv2.normalize(letters, None, 0, 255, cv2.NORM_MINMAX)
            lines = [row['text'] for row in ocr_lines(view, vision=True) if abs(row['direction']) < 12]
            side = tracks_side(lines)
            markers = set()
            for line in lines:
                marker = re.fullmatch(r'(?:SIDE|KANT|SEITE|FACE)([ABCD1-4]|ONE|TWO|THREE|FOUR)', norm_title(line))
                if marker:
                    letter = marker[1]
                    markers.add('side' + SIDE_WORDS.get(letter, letter.lower()))
            if side and (not markers or markers == {side}):
                return side
    return None


def assign_printed_sides(named, expected=()):
    """Use confirmed labels to resolve the record stacks and move individual scans."""
    record_groups = [item for item in named if item[0] == 'side']
    if not record_groups:
        return named
    paths = [path for item in record_groups for path in item[1]]
    from concurrent.futures import ThreadPoolExecutor
    lone = len(record_groups) == 1 and len(expected) == 2
    recheck = len(record_groups) == len(expected) or lone
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(2) as pool:
        # Keep all passes on a scan in one job. Its deadline starts at the
        # first OCR call and must not run down waiting for the other labels.
        @vinyl_ocr.for_scan
        def read(path, idx):
            folder = os.path.join(work, str(idx))
            os.mkdir(folder)
            side = printed_record_side(path, folder, single_letters=len(expected) > 2)
            reader = vinyl_ocr.current()
            if not side and recheck and not reader.unavailable():
                try:
                    side = read_measured_record_label(path)
                    if not side and not reader.unavailable():
                        side = read_level_record_label(path)
                except (OSError, ValueError, cv2.error):
                    pass
            return side, not side and reader.unavailable()

        readings = list(pool.map(read, paths, range(len(paths))))
    sides = [side for side, interrupted in readings]
    interrupted = {p for p, (_, failed) in zip(paths, readings) if failed}
    if lone and any(side and side not in expected for side in sides):
        record_groups[0][0] = 'unknown'
        record_groups[0][2] += '; the printed label does not match the expected sides'
        return named
    if any(side is None for side in sides) or len(set(sides)) != len(record_groups):
        result = partial_printed_sides(named, record_groups, dict(zip(paths, sides)), expected)
        if interrupted and len(record_groups) == 2:
            # An interrupted label may be the first scan of the opposite
            # side. Never silently keep it in a stack based on file order.
            for item in record_groups:
                if item[0] == 'unknown':
                    continue
                uncertain = [p for p in item[1] if p in interrupted]
                reason = 'label reading was interrupted; verify the record side'
                if item[0] == 'side' or len(uncertain) == len(item[1]):
                    item[0], item[2] = 'unknown', reason
                elif uncertain:
                    item[1] = [p for p in item[1] if p not in interrupted]
                    result.append(['unknown', uncertain, reason])
        return result
    record = [[side, sorted((p for p, label in zip(paths, sides) if label == side), key=number_key),
               f'the printed label reads SIDE {side[-1].upper()} on each scan'
               + ('; check the scan DPI before export' if any(
                    'check the scan DPI' in item[2] and any(path in item[1] and label == side
                                                           for path,label in zip(paths,sides))
                    for item in record_groups) else '')]
              for side in SIDES if side in sides]
    it = iter(record)
    return [next(it) if item[0] == 'side' else item for item in named]


def partial_printed_sides(named, record_groups, read, expected=()):
    """The label cannot be read on every scan (edge scans, gloss). Fact: what was read is right. Per stack the side(s)
    that were read; a stack with one side read is that side; a stack with two reads the side that does not belong
    to another stack yet (GF green: stack 0010-0015 read A on 0014 and B on 0015; stack 0016-0019 read B). A scan
    whose label reads another side than its stack moves to the stack of that side. Only if every stack gets exactly
    one side of its own that way; otherwise nothing changes."""
    seen = [{read[p] for p in item[1] if read.get(p)} for item in record_groups]
    side_of = [None] * len(record_groups)
    for _ in range(len(record_groups)):
        taken = {x for x in side_of if x}
        for i, got in enumerate(seen):
            if side_of[i] is None:
                left = got - taken
                if len(left) == 1:
                    side_of[i] = left.pop(); taken.add(side_of[i])
    # When a scan straddles the boundary in either direction, the outer
    # marker belongs to this stack. The inner marker goes to its neighbour.
    if None in side_of and len(record_groups) == 2 and sorted(len(s) for s in seen) == [0, 2]:
        i = 0 if len(seen[0]) == 2 else 1
        outer = min if i == 0 else max
        marker = outer((p for p in record_groups[i][1] if read.get(p)), key=number_key)
        side_of[i] = read[marker]
        side_of[1 - i] = (seen[i] - {side_of[i]}).pop()
    # A single printed side identifies the other stack by exclusion only
    # when the release explicitly has two sides. Two readings of the same
    # side are not evidence of opposite sides, regardless of scan order.
    single_marker = len(record_groups) == 2 and sorted(map(len, seen)) == [0, 1]
    if single_marker:
        unread = seen.index(set())
        known = side_of[1 - unread]
        if len(set(expected)) == 2 and known in expected:
            side_of[unread] = next(side for side in expected if side != known)
        else:
            for item, side in zip(record_groups, side_of):
                item[0] = side or 'unknown'
                item[2] += (f'; the printed label reads SIDE {side[-1].upper()}' if side else
                            '; the side could not be verified from the other printed label')
            return named
    if len(expected) > 2 and len(expected) == len(record_groups):
        from collections import Counter
        from itertools import permutations

        votes = [Counter(read.get(path) for path in item[1]) for item in record_groups]
        candidates = [
            (sum(counts[side] for counts, side in zip(votes, assignment)), assignment)
            for assignment in permutations(expected)
        ]
        best = max(score for score, _ in candidates)
        winners = [assignment for score, assignment in candidates if score == best]
        scan_order = tuple(expected)
        if all(got <= set(expected) for got in seen):
            if best and len(winners) == 1:
                side_of = list(winners[0])
            elif scan_order in winners and any(counts[side] >= 2 for counts, side in zip(votes, scan_order)):
                # Keep the existing scan order for unresolved stacks when it
                # agrees with the strongest reading and a label corroborates it.
                side_of = list(scan_order)
    if None in side_of or len(set(side_of)) != len(side_of):
        if any(seen):
            order_matches = len(expected) > 2 and len(expected) == len(seen) and all(
                got <= {side} for got, side in zip(seen, expected)
            )
            if not order_matches:
                for item in record_groups:
                    item[0] = 'unknown'
                    item[2] += '; the printed labels do not resolve the record stacks'
        return named
    if any(
        all(read.get(path) not in (None, side) for path in item[1])
        for side, item in zip(side_of, record_groups)
    ):
        for item in record_groups:
            item[0] = 'unknown'
            item[2] += '; moving scans by the printed labels would empty a record stack'
        return named
    where = {side: item for side, item in zip(side_of, record_groups)}
    moved = []
    for side, item in zip(side_of, record_groups):
        for p in list(item[1]):
            r = read.get(p)
            if r and r != side and r in where:
                item[1].remove(p); where[r][1].append(p); moved.append((os.path.basename(p), r))
    for side, item, got in zip(side_of, record_groups, seen):
        item[1].sort(key=number_key)
        item[0] = side
        if side in got:
            item[2] = f'the printed label reads SIDE {side[-1].upper()} on part of these scans'
        elif single_marker:
            item[2] = f'assigned SIDE {side[-1].upper()} from the other printed label and expected sides'
        else:
            item[2] = f'assigned SIDE {side[-1].upper()} from scan order and the other printed labels'
    for name, r in moved:
        where[r][2] += f'; {name} moved here: its label reads SIDE {r[-1].upper()}'
    return named


def other_version_covers(rel, fmt, limit=4):
    """Sleeve photos (primary) of other releases of the same album (Discogs master), same kind of medium."""
    want = 'cd' if str(fmt).startswith('cd') else 'vinyl'
    out = []
    try:
        versions = json.loads(D.get(f"https://api.discogs.com/masters/{rel['master_id']}/versions?per_page=100")).get('versions', [])
    except Exception:
        return out
    for v in versions:
        if len(out) >= limit:
            break
        if v.get('id') == rel.get('id') or want not in (v.get('format') or '').lower() and not (want == 'vinyl' and 'lp' in (v.get('format') or '').lower()):
            continue
        try:
            r = json.loads(D.get(f"https://api.discogs.com/releases/{v['id']}"))
            prim = next((i for i in r.get('images', []) if i.get('type') == 'primary'), None)
            if prim:
                arr = cv2.imdecode(np.frombuffer(D.get(prim['uri']), np.uint8), cv2.IMREAD_COLOR)
                if arr is not None:
                    out.append(arr)
        except Exception:
            continue
    return out


def same_barcode(a, b):
    a, b = a.lstrip('0'), b.lstrip('0')
    return len(a) >= 8 and a == b


def corroborated_cd(im, center, radius, px_mm, gx, gy):
    """A narrow rim recheck and an independent physical spindle wall."""
    from cd_uitsnijden import native_hole_wall, spindle_wall_sectors

    dpi = px_mm*25.4
    wall = native_hole_wall(im, (*center, 7.5*px_mm), dpi)
    if (wall is None or np.linalg.norm(wall[:2]-center) > .65*px_mm
            or spindle_wall_sectors(im, wall, dpi) < 7):
        return False

    angles = np.arange(144)*2*np.pi/144
    directions = np.column_stack((np.cos(angles), np.sin(angles))).astype(np.float32)
    offsets = np.arange(-.37*px_mm, .37*px_mm+.15, .35, dtype=np.float32)
    points = center + (radius+offsets[:, None, None])*directions
    x, y = points[..., 0].astype(np.float32), points[..., 1].astype(np.float32)
    height, width = gx.shape
    valid = (x > 1) & (x < width-2) & (y > 1) & (y < height-2)
    dx = cv2.remap(gx, x, y, cv2.INTER_LINEAR)
    dy = cv2.remap(gy, x, y, cv2.INTER_LINEAR)
    gradient = np.where(valid, np.abs(dx*directions[:, 0]+dy*directions[:, 1]), 0.)
    observed = valid.any(axis=0)
    peaks = gradient.argmax(axis=0)
    supported = gradient[peaks, np.arange(len(angles))] >= 40
    if observed.sum() < 120 or supported.sum() < .85*observed.sum():
        return False
    return np.ptp(np.percentile(offsets[peaks[supported]], (10, 90))) <= .35*px_mm


def has_cd(im, px_mm):
    """Circle of 120 mm (within 2 mm) with a clear edge all around."""
    if px_mm <= 0:
        return False
    g = cv2.medianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), 5)
    r0 = 60 * px_mm
    c = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, dp=1, minDist=r0, param1=80, param2=40,
                         minRadius=int(58 * px_mm), maxRadius=int(62 * px_mm) + 1)
    if c is None:
        return False
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0); gy = cv2.Sobel(g, cv2.CV_32F, 0, 1); mag = np.hypot(gx, gy)
    h, w = g.shape
    for x, y, r in c[0][:3]:
        hits = n = 0
        for k in range(144):
            t = 2 * math.pi * k / 144
            xs = int(round(x + r * math.cos(t))); ys = int(round(y + r * math.sin(t)))
            if 1 <= xs < w - 1 and 1 <= ys < h - 1:
                n += 1
                hits += mag[ys - 1:ys + 2, xs - 1:xs + 2].max() > 40
        if n >= 120 and hits / n >= 0.85:
            return True
        if n >= 120 and hits / n >= .80 and corroborated_cd(im, (x, y), r, px_mm, gx, gy):
            return True
    return False


NAME_ORDER = False      # main(): True if the numbers in the names are not a running counter


def natural(path):
    """Natural name order as in the Finder: 'Scan' before 'Scan 1' before 'Scan 2' before 'Scan 10'."""
    stem = os.path.splitext(os.path.basename(path))[0]
    return [(0, int(x)) if x.isdigit() else (1, x.lower()) for x in re.split(r'(\d+)', stem) if x]


def numbers(path):
    """All numbers in the name, from left to right: date, time and sequence number of the scanner (IMG_20261112_0012
    -> 20261112, 12; 'Scan 2026-11-14 at 10.32.05' -> 2026, 11, 14, 10, 32, 5; 'Scan' -> none)."""
    return tuple(int(x) for x in re.findall(r'\d+', os.path.splitext(os.path.basename(path))[0]))


def set_order(scans):
    """Fact: a running counter (the scanner numbers every scan) runs on, also if you give another name in between
    (queen_..._0017, queen_sidea_label_..._0018, queen_..._0019). If two series with an own name each count the
    same numbers again (us_white_sidea_20261114_0001 .. 0004, us_white_sideb_20261114_0001 .. 0004), there is a
    counter per name and the name is the order. Before, only the last number counted: all 0001's first, the parts
    mixed up (us_new_white_back3, 15 Nov)."""
    global NAME_ORDER
    series = {}
    for s in scans:
        series.setdefault(re.sub(r'\d+', '#', os.path.splitext(os.path.basename(s))[0].lower()), []).append(numbers(s))
    spans = sorted((min(v), max(v)) for v in series.values() if len(v) >= 2)
    NAME_ORDER = any(b[0] <= a[1] for a, b in zip(spans, spans[1:]))


def number_key(path):
    """Scan order. Running counter: all numbers in the name, from left to right (so also across two days, and an own
    word in the name changes nothing: queen_sidea_label_20261114_0018 belongs between 0017 and 0019). A counter per
    name (set_order): the name, in natural order."""
    return (natural(path),) if NAME_ORDER else (numbers(path), natural(path))


def small(path, work):
    """Small grey version at PXMM pixels per mm (through the resolution in the file)."""
    dpi = scan_dpi.read(path) or 300.0
    try:
        w = int(subprocess.run(['/usr/bin/sips', '-g', 'pixelWidth', path], capture_output=True, text=True).stdout.split()[-1])
    except (ValueError, IndexError):
        return None
    out = os.path.join(work, f'{abs(hash(path))}_s.png')
    subprocess.run(['/usr/bin/sips', '--resampleWidth', str(max(64, int(round(w / dpi * 25.4 * PXMM)))), '-s', 'format', 'png', path, '--out', out], capture_output=True)
    return cv2.imread(out)


SIFT = cv2.SIFT_create(nfeatures=4000)
BF = cv2.BFMatcher(cv2.NORM_L2)


def features(im):
    g = cv2.createCLAHE(2.0, (8, 8)).apply(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
    k, d = SIFT.detectAndCompute(g, None)
    return (np.float32([p.pt for p in k]) if k else np.zeros((0, 2), np.float32), d, g.shape)


def link(a, b):
    """Overlap between two scans: (number of matching points, shift in mm, rotation in degrees). Only at scale 1 (same
    scanner, same dpi); otherwise no overlap."""
    (pa, da, sa), (pb, db, sb) = a, b
    if da is None or db is None or len(da) < 10 or len(db) < 10:
        return 0, 0.0, 0.0
    m = [x[0] for x in BF.knnMatch(da, db, k=2) if len(x) == 2 and x[0].distance < .75 * x[1].distance]
    if len(m) < 8:
        return 0, 0.0, 0.0
    M, inl = cv2.estimateAffinePartial2D(pa[[x.queryIdx for x in m]], pb[[x.trainIdx for x in m]],
                                         method=cv2.RANSAC, ransacReprojThreshold=3.0, maxIters=3000)
    if M is None or abs(float(np.hypot(M[0, 0], M[1, 0])) - 1) > .04:
        return 0, 0.0, 0.0
    moved = M @ np.array([sa[1] / 2, sa[0] / 2, 1.0]) - np.array([sb[1] / 2, sb[0] / 2])
    ang = abs((np.degrees(np.arctan2(M[1, 0], M[0, 0])) + 180) % 360 - 180)
    LINKS[id(a), id(b)] = M                                  # for the size of the whole stack (extent)
    return int(inl.sum()), float(np.hypot(*moved) / PXMM), float(ang)


LINKS = {}


def extent_mm(g, feats):
    """Width and height (mm) of what the part scans of a stack cover together: every scan in its place through the
    overlap with an earlier scan of the stack. An opened sleeve is about 62 cm wide, a sheet about 30 cm."""
    T = {g[0]: np.eye(3)}
    for s in g[1:]:
        best = None
        for x in T:
            M = LINKS.get((id(feats[s]), id(feats[x])))
            if M is not None and (best is None or True):
                best = (x, M); break
        if best is None:
            return None
        x, M = best
        T[s] = T[x] @ np.vstack([M, [0, 0, 1]])
    pts = []
    for s, t in T.items():
        h, w = feats[s][2]
        c = np.array([[0, 0, 1], [w, 0, 1], [w, h, 1], [0, h, 1]], np.float64).T
        pts.append((t @ c)[:2].T)
    P = np.vstack(pts)
    return float((P[:, 0].max() - P[:, 0].min()) / PXMM), float((P[:, 1].max() - P[:, 1].min()) / PXMM)


def sheet_outlines(g, feats):
    """Like extent_mm, but every scan in its place through its strongest overlap with a scan already placed (a weak
    overlap of an almost empty piece of paper must not determine the size). None if not everything can be placed."""
    T = {g[0]: np.eye(3)}; todo = list(g[1:])
    while todo:
        best = None
        for s in todo:
            for x in T:
                n = link(feats[s], feats[x])[0]
                M = LINKS.get((id(feats[s]), id(feats[x])))
                if n >= MIN_LINK and M is not None and (best is None or n > best[0]):
                    best = (n, s, x, M)
        if best is None:
            return None
        _, s, x, M = best
        T[s] = T[x] @ np.vstack([M, [0, 0, 1]]); todo.remove(s)
    outlines = {}
    for s, t in T.items():
        h, w = feats[s][2]
        c = np.array([[0, 0, 1], [w, 0, 1], [w, h, 1], [0, h, 1]], np.float64).T
        outlines[s] = (t @ c)[:2].T
    return outlines


def sheet_extent(g, feats):
    outlines = sheet_outlines(g, feats)
    if outlines is None:
        return None
    points = np.vstack(list(outlines.values()))
    width, height = np.ptp(points, axis=0) / PXMM
    return float(width), float(height)


def fills_gatefold_gap(inside, extra, feats):
    """Extra scans must match the print and cover a real hole inside the gatefold."""
    if len(inside) < 3 or len(extra) < 2 or any(path not in feats for path in inside + extra):
        return False
    matches = {(a, b) for a in inside for b in extra if link(feats[b], feats[a])[0] >= 80}
    if len(matches) < 3 or len({a for a, _ in matches}) < 2 or {b for _, b in matches} != set(extra):
        return False
    outlines = sheet_outlines(inside + extra, feats)
    if outlines is None:
        return False
    center, (width, height), angle = cv2.minAreaRect(np.vstack(list(outlines.values())).astype(np.float32))
    short, long = sorted((width / PXMM, height / PXMM))
    if not (290 <= short <= 420 and 580 <= long <= 750):
        return False
    # Ignore the glass margin: only new coverage well inside the sheet counts.
    margin = 30 * PXMM
    interior = cv2.boxPoints((center, (width - 2 * margin, height - 2 * margin), angle))
    origin = np.floor(interior.min(axis=0)).astype(int)
    cols, rows = np.ceil(interior.max(axis=0) - origin).astype(int) + 1
    region = np.zeros((rows, cols), np.uint8)

    def paint(mask, polygon):
        cv2.fillConvexPoly(mask, np.rint(polygon - origin).astype(np.int32), 1)

    paint(region, interior)
    covered = np.zeros_like(region)
    for path in inside:
        paint(covered, outlines[path])
    missing = (region > 0) & (covered == 0)
    for path in extra:
        paint(covered, outlines[path])
    area = np.count_nonzero(region)
    old_gap = np.count_nonzero(missing)
    new_gap = np.count_nonzero(missing & (covered == 0))
    return old_gap >= .04 * area and new_gap <= .03 * area and new_gap <= .25 * old_gap


def sticker_on(path):
    with tempfile.TemporaryDirectory() as work:
        result = is_sticker(path, work)
        return None if result is None else bool(result)


def record_rim(im, center=None):
    """Part of a circle of an LP (radius 147-151 mm) that is a continuous edge in the scan, also if the centre lies
    outside the scan. Votes along the gradient; then count the edge: perpendicular to the radius and in pieces of
    at least 10 degrees (a record edge runs on, print does not)."""
    g = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (0, 0), 1.0).astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0); gy = cv2.Sobel(g, cv2.CV_32F, 0, 1); mag = np.hypot(gx, gy)
    h, w = g.shape
    ys, xs = np.nonzero(mag > max(20.0, np.percentile(mag, 90)))
    if len(xs) > 60000:
        sel = np.random.default_rng(0).choice(len(xs), 60000, replace=False); ys, xs = ys[sel], xs[sel]
    if not len(xs):
        return 0.0
    nx = gx[ys, xs] / mag[ys, xs]; ny = gy[ys, xs] / mag[ys, xs]
    t = np.linspace(0, 2 * np.pi, 720, endpoint=False); best = 0.0
    for rmm in (147, 149, 151):
        r = rmm * PXMM; pad = int(r) + 4
        acc = np.zeros((h + 2 * pad, w + 2 * pad), np.float32)
        for sgn in (1, -1):
            np.add.at(acc, (np.round(ys + sgn * ny * r).astype(int) + pad, np.round(xs + sgn * nx * r).astype(int) + pad), 1)
        cy, cx = np.unravel_index(np.argmax(cv2.GaussianBlur(acc, (0, 0), 1.5)), acc.shape); cy -= pad; cx -= pad
        px = np.round(cx + r * np.cos(t)).astype(int); py = np.round(cy + r * np.sin(t)).astype(int)
        inside = (px >= 2) & (px < w - 2) & (py >= 2) & (py < h - 2)
        if inside.sum() < 60:
            continue
        hits = np.zeros(720, bool)
        for k in np.nonzero(inside)[0]:
            y1, x1 = max(0, py[k] - 3), max(0, px[k] - 3)
            win = mag[y1:py[k] + 4, x1:px[k] + 4]
            j = np.unravel_index(np.argmax(win), win.shape); yy, xx = y1 + j[0], x1 + j[1]
            if mag[yy, xx] >= 40:
                hits[k] = abs((gx[yy, xx] * np.cos(t[k]) + gy[yy, xx] * np.sin(t[k])) / mag[yy, xx]) > .92
        good = run = 0
        for k in range(720):
            run = run + 1 if hits[k] else 0
            if run and (k == 719 or not hits[k + 1]) and run >= 20:
                good += run
        score = good / 720.0
        if score > best:
            best = score
            if center is not None:
                center[:] = [cx, cy]
    return best


def scaled_record_evidence(image):
    """Recognize a record at the other common scanner resolution using three shapes."""
    doubled = cv2.resize(image, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    rim_center = []
    if record_rim(doubled, rim_center) < RECORD_RIM:
        return False
    gray = cv2.cvtColor(doubled, cv2.COLOR_BGR2GRAY)
    labels = cv2.HoughCircles(cv2.medianBlur(gray, 5), cv2.HOUGH_GRADIENT, dp=1,
                              minDist=30, param1=80, param2=35, minRadius=70, maxRadius=125)
    if labels is None:
        return False
    h, w = gray.shape
    for x, y, _ in labels[0]:
        x, y = round(float(x)), round(float(y))
        if x < 26 or y < 26 or x >= w - 26 or y >= h - 26:
            continue
        if math.hypot(x - rim_center[0], y - rim_center[1]) > 8 * PXMM:
            continue
        # A spindle hole is about 7 mm across and centered on the label.
        patch = gray[y-25:y+26, x-25:x+26]
        yy, xx = np.ogrid[-25:26,-25:26]
        distance = np.hypot(xx, yy)
        spindle = patch[distance <= 8]
        label = patch[(distance >= 15) & (distance <= 23)]
        if abs(float(np.median(spindle)) - float(np.median(label))) >= 15:
            return True
    return False


def related_paper_groups(groups, feats, rims, paper_notes):
    """Link adjacent scan rounds when the same printing supplies several matches."""
    i = 0
    while i + 1 < len(groups):
        first, second = groups[i:i+2]
        if any(rims.get(path, 0) >= RECORD_RIM or path not in feats for path in first+second):
            i += 1
            continue
        strong = []
        for left in first:
            for right in second:
                count, shift, angle = link(feats[right], feats[left])
                if count >= 80:
                    strong.append((left, right, count, shift, angle))
        linked_left = {x[0] for x in strong}
        linked_right = {x[1] for x in strong}
        repeat = any(count >= 180 and shift <= SAME_PLACE_MM and angle <= 5
                     for _, _, count, shift, angle in strong)
        corroborated = len(linked_left) >= 2 and len(linked_right) >= 2 and len(strong) >= 3
        duplicate = repeat and len(strong) >= 3
        # Sleeve 0.5.53, fact: a second scan round of the same sheet brings every piece with print back to the same
        # place. Two sheets with the same layout (Queen For A Day 2021: lyric sheet side A and side B, same photo and
        # logo; 31-35 217, 34-38 411 points at the same place) do not share the text quarter (32 and 36: 0 points):
        # that is another sheet.
        if duplicate:
            def same_place(right):
                return any((lambda c: c[0] >= MIN_LINK and c[1] <= SAME_PLACE_MM and c[2] <= 5)(link(feats[right], feats[left]))
                           for left in first)
            printed = [right for right in second if len(feats[right][0]) >= 200]
            duplicate = all(same_place(right) for right in printed)
        if not (corroborated or duplicate):
            i += 1
            continue
        # Do not attach another capture to a complete scan round. The full
        # processing job should still use one suitable set of scans.
        a, b = extent_mm(first, feats), extent_mm(second, feats)
        union = extent_mm(first+second, feats)
        sizes = [scan_dpi.size_px(path) for path in first+second]
        total_pixels = sum(w*h for w,h in sizes) if all(sizes) else None
        fits = total_pixels is not None and total_pixels <= 700_000_000
        extends = a is not None and union is not None and (
            max(union) >= max(a) + 30 or min(union) >= min(a) + 30)
        safe_same_sheet = union is not None and min(union) <= 465 and max(union) <= 760
        if corroborated and extends and safe_same_sheet and fits and not (
                a and b and min(a) >= 305 and min(b) >= 305):
            groups[i] = first + second
            del groups[i+1]
            paper_notes[first[0]] = 'matching print extends the coverage of this paper stack'
            continue
        first_name = os.path.basename(first[0])
        if extends and safe_same_sheet and total_pixels is not None and not fits:
            paper_notes[second[0]] = (f'overlaps the stack starting with {first_name}; '
                                      f'together they exceed the full-resolution limit ({total_pixels / 1e6:.0f} Mpx)')
        elif duplicate:
            paper_notes[second[0]] = (f'one scan aligns to the same position in the stack starting with {first_name}; '
                                      'kept as a separate scan round')
        else:
            paper_notes[second[0]] = (f'printed details also appear in the stack starting with {first_name}; '
                                      'check whether they belong to the same part')
        i += 1
    return groups


def is_sticker(scan, work):
    """Fact: a sticker is a small closed shape with rounded corners (or a circle) on an otherwise empty scan (its
    plastic sleeve). A CD booklet or card has sharp corners; a CD is a circle of 120 mm.
    Return a description for a sticker, '' for a negative result, None if the probe failed."""
    out = os.path.join(work, 'sticker_probe.png')
    try:
        r = subprocess.run([sys.executable, os.path.join(HERE, 'scan_sticker.py'), scan, '--out', out, '--small-probe'], capture_output=True, text=True, timeout=180)
        res = json.loads(r.stdout.strip().splitlines()[-1])
        if r.returncode or not isinstance(res, dict) or not res.get('verdict'):
            return None
    except (ValueError, IndexError, subprocess.TimeoutExpired, OSError):
        return None
    if res.get('verdict') == 'FAILED' or not res.get('area_frac') or res['area_frac'] > .15:
        return ''
    # A sticker is at least 25 mm in both directions (MOV: about 50 x 80 mm). TA clear 0003: a shape of 11 x 31 mm in
    # the print of the sleeve otherwise counted as a sticker.
    if res.get('size_mm') and min(res['size_mm']) < 25:
        return ''
    dpi = res.get('dpi') or 0
    if res.get('shape') == 'circle':
        if res.get('verdict') != 'GOOD':
            return ''                                     # edge of the circle only partly visible: no sticker (Paradise 2014 Scan 6: 61%)
        d = (res.get('size_mm') or [0])[0]
        if dpi and 112 <= d <= 125:
            return ''                                     # a CD, not a sticker
        return 'a round sticker'
    if dpi and res.get('corner_px', 0) / dpi * 25.4 < 1.5:
        return ''                                         # sharp corners: a card or booklet
    return 'a small card with rounded corners (a sticker)'


def identify_window_scans(named, front, feats, label_scans, allow_pair):
    """The detail and the sticker can overlap and form a stack if no record separates them."""
    import scan_window_detail as WD

    failed = set()
    for group in list(named):
        paths = group[1]
        if (group[0] != 'unknown' or len(paths) not in (1, 2)
                or any(p in label_scans for p in paths) or (len(paths) == 2 and not allow_pair)):
            continue
        windows = {}
        for path in paths:
            if path not in feats:
                continue
            overlap = max((link(feats[path], feats[f])[0] for f in front if f in feats), default=0)
            if overlap >= MIN_LINK and WD.has_window(path):
                windows[path] = overlap
        if not windows:
            continue
        # Probe both sources separately. A sticker outline can look like a
        # window. A timeout does not prove that the window is unobstructed.
        if len(paths) == 1:
            stickers = {paths[0]: sticker_on(paths[0])}
        else:
            with tempfile.TemporaryDirectory() as work:
                stickers = {p: is_sticker(p, work) for p in paths}
        if any(result is None for result in stickers.values()):
            failed.update(paths)
            group[2] = 'the sticker check failed; verify the cover detail before processing'
            continue
        details = [p for p in windows if not stickers[p]]
        if len(details) != 1:
            continue
        detail = details[0]
        if len(paths) == 2:
            other = next(p for p in paths if p != detail)
            if not stickers[other]:
                continue  # no positive evidence to break up a normal sheet
            named.append(['sticker', [other], f'{stickers[other]} lies on this scan', 0])
            allow_pair = False
        group[0], group[1] = 'front', [detail]
        group[2] = (f'a detail scan of the window in the front ({windows[detail]} points overlap with the front, '
                    'a whole rectangular opening): used for the window')
    return failed


def shape_in_print(scan, others, work):
    """Fact: if the small shape that was found (scan_sticker) is also on another scan of the same stack, it is part of
    the print of the sleeve, not a sticker on it. Compared at 2 px/mm, inside the rounded corners, in four
    orientations (a sleeve is turned half way). Print: 0.91-0.98; sticker on the wrap: 0.23-0.25."""
    out = os.path.join(work, 'shape_probe.png')
    try:
        r = subprocess.run([sys.executable, os.path.join(HERE, 'scan_sticker.py'), scan, '--out', out], capture_output=True, text=True, timeout=180)
        res = json.loads(r.stdout.strip().splitlines()[-1]); crop = cv2.imread(out)
    except (ValueError, IndexError, subprocess.TimeoutExpired, OSError):
        return False
    dpi = res.get('dpi') or scan_dpi.read(scan)
    if crop is None or not dpi:
        return False
    f = PXMM * 25.4 / dpi
    c = cv2.cvtColor(cv2.resize(crop, None, fx=f, fy=f, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    m = max(4, int(.15 * min(c.shape))); c = c[m:-m, m:-m]
    if min(c.shape) < 8:
        return False
    for t in others:
        sm = small(t, work)
        if sm is None:
            continue
        g = cv2.cvtColor(sm, cv2.COLOR_BGR2GRAY)
        for k in range(4):
            q = np.ascontiguousarray(np.rot90(c, k))
            if q.shape[0] <= g.shape[0] and q.shape[1] <= g.shape[1] and float(cv2.matchTemplate(g, q, cv2.TM_CCOEFF_NORMED).max()) >= .6:
                return True
    return False


def card_size(scan, work):
    """Size (mm) of the card on one CD scan, measured as in cutting (scan_facts, as the back card of a jewel case:
    136-154 x 114-120 mm). Returns (width, height), or None if there is no such card."""
    import shutil as _sh
    d = tempfile.mkdtemp(dir=work); src = os.path.join(d, 'scan' + os.path.splitext(scan)[1])
    try:
        os.symlink(os.path.abspath(scan), src)
        dpi = scan_dpi.read(scan)
        if not dpi:
            return None
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None
        with Image.open(scan) as im:
            w, h = im.size
            im.convert('RGBA').save(os.path.join(d, 'raw.png'))
        json.dump({'scale': 1, 'dpi': dpi, 'scans': [{'scan': 'scan', 'corners': [[0, 0], [w, 0], [w, h], [0, h]]}]}, open(os.path.join(d, 'raw.png.scans.json'), 'w'))
        r = subprocess.run([sys.executable, os.path.join(HERE, 'scan_facts.py'), os.path.join(d, 'raw.png'), 'back', '--format', 'cd'], capture_output=True, text=True, timeout=300)
        try:
            res = json.loads(r.stdout[r.stdout.index('{'):r.stdout.rindex('}') + 1]) if '{' in r.stdout else {}
        except ValueError:
            res = {}
        box = res.get('precise_mm') or res.get('box_mm')
        if res.get('verdict') == 'FAILED' or not box or len(box) < 4:
            return None
        return box[2], box[3]
    except (OSError, subprocess.TimeoutExpired):
        return None
    finally:
        _sh.rmtree(d, ignore_errors=True)


def real(M):
    """A real match with a Discogs photo has a scale; scale 0 is a degenerate solution."""
    return M is not None and float(np.hypot(M[0, 0], M[1, 0])) > .05


def background(sm):
    """Background along the scan edge: 'lid' (white lid: light and colourless) or 'sheet' (coloured or dark sheet)."""
    h, w = sm.shape[:2]; b = max(3, int(.03 * min(h, w)))
    lab = cv2.cvtColor(sm, cv2.COLOR_BGR2LAB).astype(np.float32)
    ring = np.concatenate([lab[:b].reshape(-1, 3), lab[-b:].reshape(-1, 3), lab[:, :b].reshape(-1, 3), lab[:, -b:].reshape(-1, 3)])
    white = (ring[:, 0] * 100 / 255 > 80) & (np.hypot(ring[:, 1] - 128, ring[:, 2] - 128) < 10)
    return 'lid' if white.mean() > .25 else 'sheet'


def complete(g, feats):
    """Does this stack already cover a whole sleeve (at least 305 mm in both directions)? If not, a weak but real
    overlap may join: a sleeve turned half way shares little print between the two halves (US white front: 39
    points against 151 within a half), but only if that makes the stack a whole sleeve. An insert with the sleeve
    on it comes after a complete sleeve stack and stays separate; two booklet pages of 29 cm together are not a
    sleeve and also stay separate (US green)."""
    e = extent_mm(g, feats) if len(g) > 1 else None
    return e is not None and min(e) >= 305


def stacks(scans, feats, discs):
    """Part scans in file order into stacks: see the facts at the top."""
    order = sorted(scans, key=number_key)
    if not order:  # every input may already be a separate sticker
        return []
    groups, strengths = [[order[0]]], [[]]
    for s in order[1:]:
        g = groups[-1]
        links = {x: link(feats[s], feats[x]) for x in g} if feats.get(s) and all(feats.get(x) for x in g) else {}
        best = max([v[0] for v in links.values()] or [0])
        new = (best < MIN_LINK
               or discs.get(s) != discs.get(g[0])
               or any(v[0] >= MIN_LINK and v[1] < SAME_PLACE_MM and v[2] < SAME_PLACE_DEG for v in links.values())
               or (strengths[-1] and best < WEAK * statistics.median(strengths[-1]) and (complete(g, feats) or not complete(g + [s], feats))))
        if new:
            groups.append([s]); strengths.append([])
        else:
            g.append(s); strengths[-1].append(best)
    # Sleeve 0.5.51, fact: a sheet of which one piece is almost empty (Urban Solitude 2025 crystal clear, back 0007:
    # cream paper, 7-10 points with the scans before it) started a new stack, while the scans after it (0008, 0009) do
    # clearly fit the first pieces (53-82 points, another place on the sheet). Two consecutive stacks that are not a
    # whole sleeve yet belong together if a scan of the second really overlaps the first (at least MIN_LINK points, at
    # least WEAK x the median within those stacks) and together they cover exactly one sheet (305-470 mm on both
    # sides).
    merged = [groups[0]] if groups else []
    for g in groups[1:]:
        a = merged[-1]
        if all(feats.get(x) for x in a + g) and not complete(a, feats) and not complete(g, feats):
            cross = max(link(feats[y], feats[x])[0] for y in g for x in a)
            inside = [link(feats[y], feats[x])[0] for h in (a, g) for i, y in enumerate(h) for x in h[:i]]
            e = sheet_extent(a + g, feats)
            if (cross >= MIN_LINK and (not inside or cross >= WEAK * statistics.median(inside))
                    and e is not None and 305 <= min(e) and max(e) <= 470):
                merged[-1] = a + g
                continue
        merged.append(g)
    groups = merged
    # Fact: two pages with the same layout (columns, digits) share some points, but far fewer than the two scans of
    # one page do (US booklet x0003-4 and x0005-6: 1254 and 1402 within, at most 50 between = 4%). One page in four
    # pieces shares much more between its halves (GF face: 100 and 338 within, 40 between = 40%; TA about 36%; US
    # front half turn 26%). A stack of at least 4 scans that falls apart in two like this (each at least 2 scans, in
    # order) is two sheets.
    out = []
    for g in groups:
        best_k = None
        if len(g) >= 4 and all(feats.get(x) for x in g):
            L = {(a, b): link(feats[g[a]], feats[g[b]])[0] for a in range(len(g)) for b in range(a)}
            for k in range(2, len(g) - 1):
                wa = max(L[a, b] for a in range(k) for b in range(a))
                wb = max(L[a, b] for a in range(k, len(g)) for b in range(k, a))
                cross = max(L[a, b] for a in range(k, len(g)) for b in range(k))
                if cross < .15 * min(wa, wb) and (best_k is None or cross / min(wa, wb) < best_k[1]):
                    best_k = (k, cross / min(wa, wb))
        out += [g[:best_k[0]], g[best_k[0]:]] if best_k else [g]
    return out


CLOSEUP_MM = 140       # the largest size of a separate crop (label, sticker) in both directions
LOOKALIKE = str.maketrans({'А': 'A', 'В': 'B', 'С': 'C', 'Д': 'D', 'а': 'A', 'в': 'B', 'с': 'C'})   # Cyrillic that Vision sometimes reads
SIDE_WORDS = {'ONE': 'a', 'TWO': 'b', 'THREE': 'c', 'FOUR': 'd', '1': 'a', '2': 'b', '3': 'c', '4': 'd'}


def scan_mm(path):
    """Width and height of the scan itself in mm (pixels and dpi from the file), or None."""
    sz = scan_dpi.size_px(path); dpi = scan_dpi.read(path)
    return (sz[0] / dpi * 25.4, sz[1] / dpi * 25.4) if sz and dpi else None


def label_circle(path, work):
    """A separate label scan. Fact: the scanner crops to the label only (about 100-130 mm), and a label is a circle of
    80-106 mm (LP label about 100 mm). Returns (x, y, r) in mm on the scan, or None. Measured at 4 px/mm (tested on
    24 releases: every label 89-100 mm; no sticker, text strip or card gave such a circle)."""
    sz = scan_dpi.size_px(path); dpi = scan_dpi.read(path)
    if not sz or not dpi:
        return None
    out = os.path.join(work, f'{abs(hash(path))}_l.png')
    subprocess.run(['/usr/bin/sips', '--resampleWidth', str(max(64, int(sz[0] / dpi * 25.4 * 4))), '-s', 'format', 'png', path, '--out', out], capture_output=True)
    im = cv2.imread(out)
    if im is None:
        return None
    g = cv2.medianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), 5)
    sat = cv2.medianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2HSV)[:, :, 1], 5)
    c = None
    # second and third attempt: a coloured label on transparent vinyl has little contrast in grey (Fake It 2021 Scan
    # 10: orange on transparent pink); in saturation or with a slightly lower threshold it does (no false circles on
    # the 24 releases)
    for img_, p2 in ((g, 40), (sat, 40), (g, 30)):
        c = cv2.HoughCircles(img_, cv2.HOUGH_GRADIENT, dp=1, minDist=50, param1=80, param2=p2, minRadius=160, maxRadius=212)
        if c is not None:
            break
    if c is None:
        return None
    x, y, r = (float(v) / 4 for v in c[0][0])
    return (x, y, r) if 0 < x < g.shape[1] / 4 and 0 < y < g.shape[0] / 4 else None


@vinyl_ocr.for_scan
def label_side(path, circle, *, isolated=False):
    """The side on a separate label scan, read from the label itself (accurate reading, 8 orientations). Fact: 'SIDE
    A', 'SIDE ONE', 'A SIDE' is the side. So is a single letter ('A', '- A -'), but only if it is read in at least
    two orientations (a loose D from 'DEENA' appeared in one). One side, otherwise None."""
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    dpi = scan_dpi.read(path)
    if not dpi:
        return None
    x, y, r = circle; k = dpi / 25.4
    try:
        with Image.open(path) as im:
            crop = np.asarray(im.crop((int(max(0, (x - r) * k)), int(max(0, (y - r) * k)), int((x + r) * k), int((y + r) * k))).convert('RGB'))[:, :, ::-1]
    except (OSError, ValueError):
        return None
    if not crop.size:
        return None
    f = 2000 / max(crop.shape[:2]); crop = cv2.resize(crop, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    if isolated:
        return isolated_side_letter(crop)
    strong, letters = _read_label_sides(crop)
    if vinyl_ocr.current().unavailable():
        return None  # incomplete sweep cannot rule out a conflicting side
    got = set(strong) or {sd for sd, n in letters.items() if n >= 2}
    return got.pop() if len(got) == 1 else None


def isolated_side_letter(crop):
    """Read an isolated glyph inside a measured label, away from the circular rim."""
    size = 600
    gray = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (size, size))
    ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    _, components, stats, centers = cv2.connectedComponentsWithStats(ink)
    candidates = []
    for index, (x, y, width, height, area) in enumerate(stats[1:], 1):
        radius = np.linalg.norm(centers[index] - size / 2) / (size / 2)
        extent = max(width, height)
        if not (27 <= extent <= 69 and min(width, height) >= 20 and .25 < radius < .82 and area > 120):
            continue
        pad = round(extent * .35)
        region = components[y-pad:y+height+pad, x-pad:x+width+pad]
        if np.count_nonzero((region != index) & (region > 0)) <= .12 * area:
            candidates.append((centers[index], extent))
    if len(candidates) != 1:
        return None

    center, extent = candidates[0]
    h, w = crop.shape[:2]
    x, y = np.rint(center * np.array([w, h]) / size).astype(int)
    reach = round(1.3 * extent * max(w, h) / size)
    if not (reach <= x < w - reach and reach <= y < h - reach):
        return None
    glyph = crop[y-reach:y+reach, x-reach:x+reach]
    votes = {}
    reader = vinyl_ocr.current() or vinyl_ocr.Reader()
    with tempfile.TemporaryDirectory() as work:
        path = os.path.join(work, 'letter.png')
        for angle in range(0, 360, 15):
            matrix = cv2.getRotationMatrix2D((reach, reach), -angle, 1)
            view = cv2.warpAffine(glyph, matrix, (2*reach, 2*reach), borderValue=(255, 255, 255))
            cv2.imwrite(path, view)
            text = reader.read(OCR, [path,'--fast-boxes'], 5)
            if reader.unavailable():
                return None
            marks = {row[1].translate(LOOKALIKE).upper().strip() for line in text.splitlines()
                     if len(row := line.split('\t')) >= 2}
            for mark in marks & {'A', 'B', 'C', 'D'}:
                votes[mark] = votes.get(mark, 0) + 1
    if len(votes) == 1:
        letter, count = next(iter(votes.items()))
        if count >= 2:
            return 'side' + letter.lower()
    return None


def _read_label_sides(crop):
    """The side mark on a label, read in 8 orientations. Returns (strong hits, single letters) per side."""
    reader = vinyl_ocr.current() or vinyl_ocr.Reader()
    strong, letters = {}, {}
    with tempfile.TemporaryDirectory() as td:
        for ang in range(0, 360, 45):
            h, w = crop.shape[:2]
            v = cv2.warpAffine(crop, cv2.getRotationMatrix2D((w / 2, h / 2), -ang, 1), (w, h), borderValue=(255, 255, 255))
            pth = os.path.join(td, 'v.png'); cv2.imwrite(pth, v)
            out = reader.read(OCR, [pth,'--boxes'], 8)
            if reader.unavailable():
                return {}, {}
            for row in out.splitlines():
                parts = row.split('\t')
                if len(parts) < 2:
                    continue
                t = parts[1].translate(LOOKALIKE).upper().strip()
                m = (re.fullmatch(r'(?:SIDE|KANT|FACE)\s*[:.\-]?\s*(ONE|TWO|THREE|FOUR|[ABCD1-4])', t.strip(' -._:'))
                     or re.fullmatch(r'([ABCD])\s*-?\s*SIDE', t.strip(' -._:')))
                if m:
                    side = 'side' + SIDE_WORDS.get(m[1], m[1].lower()); strong[side] = strong.get(side, 0) + 1
                    continue
                m = re.fullmatch(r'[\-–—~•·]?\s*([ABCD])\s*[\-–—~•·]?', t)
                if m:
                    side = 'side' + m[1].lower(); letters[side] = letters.get(side, 0) + 1
    return strong, letters


def small_sticker(path, mm, work):
    """A separate sticker scan (the scanner crops to the sticker). Fact: a card with round corners that fills most of
    a small scan, or a small scan (at most 125 mm) whose card runs to the edge (then no edge can be found all
    around). Returns the reason or None."""
    out = os.path.join(work, 'closeup_probe.png')
    # about 2000 px is enough to recognise it (1200 dpi took longer than the time limit: Trails of Fails Scan 23)
    src, extra = path, []
    sz = scan_dpi.size_px(path); dpi0 = scan_dpi.read(path)
    if sz and dpi0 and max(sz) > 2000:
        src = os.path.join(work, 'closeup_small.png'); f = 2000 / max(sz)
        subprocess.run(['/usr/bin/sips', '--resampleWidth', str(int(sz[0] * f)), '-s', 'format', 'png', path, '--out', src], capture_output=True)
        extra = ['--dpi', str(dpi0 * f)]
    try:
        r = subprocess.run([sys.executable, os.path.join(HERE, 'scan_sticker.py'), src, '--out', out] + extra, capture_output=True, text=True, timeout=180)
        res = json.loads(r.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError, subprocess.TimeoutExpired, OSError):
        return None
    dpi = res.get('dpi') or 0
    if res.get('shape', '').startswith('rectangle') and res.get('size_mm') and min(res['size_mm']) >= 25 and dpi \
            and res.get('corner_px', 0) / dpi * 25.4 >= 1.5:
        return f'a separate scan of one small card with rounded corners ({res["size_mm"][0]:.0f} x {res["size_mm"][1]:.0f} mm): the sticker'
    if res.get('verdict') == 'FAILED' and max(mm) <= 125:
        return f'a separate small scan ({mm[0]:.0f} x {mm[1]:.0f} mm) of one small card that fills it: the sticker'
    return None


def place_label_scans(named, label_scans, feats, expected_sides=None, *, unresolved=()):
    """Separate label scans to their side. Fact 1: the side on the label (label_side). Fact 2: the same picture at the
    same place as a label scan that was read has the same side. Fact 3: no side read and it already lies with a
    side: leave it there. Fact 4: otherwise the side of the record scan it overlaps most. A label scan that has
    nowhere to go is not an insert or sticker but a label of which you choose the side."""
    sides = {x[0]: x for x in named if x[0] in SIDES}
    # An interrupted or contradictory label is already marked for review.
    # A close-up of shared artwork must not undo that decision.
    if unresolved:
        if not sides:
            return named
        label_scans = {p: circle for p, circle in label_scans.items() if p not in unresolved}
    if len(expected_sides or ()) > 2:
        read = {scan: label_side(scan, circle, isolated=True) for scan, circle in label_scans.items()}
    else:
        read = {scan: label_side(scan, circle) for scan, circle in label_scans.items()}
    # On a multi-disc release, the common artwork can match across
    # different letters. Never inherit a side from another label scan.
    if len(expected_sides or ()) <= 2:
        for s in label_scans:
            if read[s] is None and feats.get(s):
                for t in label_scans:
                    if t != s and read[t] and feats.get(t):
                        n, shift, deg = link(feats[s], feats[t])
                        if n >= MIN_LINK and shift < SAME_PLACE_MM and deg < SAME_PLACE_DEG:
                            read[s] = read[t]; break
    if not sides:
        # Only labels scanned, no record (Fake It 2021): every label is the label of its side (slot labela, labelb
        # ...). Fact: the side that is on it; otherwise scan order (as for the record sides), same picture same side.
        if any(('rim of a 30 cm record' in x[2] or 'printed label reads' in x[2]) and any(t not in label_scans for t in x[1]) for x in named):
            return named                                   # there are record scans (without a fixed side): do not guess
        # Record scans whose edge cannot be seen (transparent vinyl: Who's Your Momma 2022, pink): a larger scan
        # (150-330 mm) in an insert/unknown slot with a complete label on it. Then there are record sides: every
        # record scan to the side on its label, otherwise to the label scan it overlaps most (and clearly more than
        # another side). If that does not work for every record scan, change nothing (do not guess).
        with tempfile.TemporaryDirectory() as work6:
            recs = {}
            for x in named:
                if x[0] not in ('insert', 'unknown'):
                    continue
                for t in x[1]:
                    mm = scan_mm(t) if t not in label_scans else None
                    # and it shares print with a label scan (the same label); a round picture on a lyric sheet does
                    # not (Fake It 2021: Scan 14-15, 0 points with the labels)
                    if mm and 150 <= max(mm) <= 330 and feats.get(t) and any(
                            feats.get(u) and link(feats[t], feats[u])[0] >= 2 * MIN_LINK for u in label_scans):
                        c = label_circle(t, work6)
                        if c:
                            recs[t] = c
        if recs:
            side_of = {}
            for t, c in recs.items():
                sd = label_side(t, c)
                if sd is None and feats.get(t):
                    sc = {}
                    for u in label_scans:
                        if read[u] and feats.get(u):
                            sc[read[u]] = max(sc.get(read[u], 0), link(feats[t], feats[u])[0])
                    rk = sorted(sc.items(), key=lambda kv: -kv[1])
                    if rk and rk[0][1] >= 2 * MIN_LINK and (len(rk) == 1 or rk[0][1] >= 2 * rk[1][1]):
                        sd = rk[0][0]
                if sd is None:
                    return named
                side_of[t] = sd
            for u in label_scans:
                if read[u]:
                    side_of[u] = read[u]
            for x in named:
                x[1] = [t for t in x[1] if t not in side_of and t not in label_scans]
            named = [x for x in named if x[1]]
            for sd in sorted(set(side_of.values())):
                fs = sorted((t for t, v in side_of.items() if v == sd), key=number_key)
                named.append([sd, fs, f'record scans with a whole label (the rim of a clear record does not show) and separate label scans; '
                                      f'the label reads SIDE {sd[-1].upper()}'])
            for u in label_scans:
                if u not in side_of:
                    named.append(['unknown', [u], 'a separate scan of a record label; its side could not be read: choose it'])
            return named
        read0 = dict(read)
        taken = {read[s] for s in label_scans if read[s]}
        free = [sd for sd in (expected_sides or SIDES[:2]) if sd not in taken]
        by_side, left = {}, []
        for s in sorted(label_scans, key=number_key):
            sd = read[s]
            if sd is None and feats.get(s):
                # the same label scanned again (cropped slightly differently or shifted, not rotated): same side (Fake
                # It 2021: Scan 9 and 10 are both label A)
                for sd_, fs_ in by_side.items():
                    if any(feats.get(t) and (lambda r: r[0] >= MIN_LINK and r[1] < 40 and r[2] < SAME_PLACE_DEG)(link(feats[s], feats[t])) for t in fs_):
                        sd = sd_; break
            if sd is None and free:
                sd = free.pop(0)
            read[s] = sd
            if sd:
                by_side.setdefault(sd, []).append(s)
            else:
                left.append(s)
        for x in named:
            x[1] = [t for t in x[1] if t not in label_scans]
        named = [x for x in named if x[1]]
        for sd, fs in sorted(by_side.items()):
            named.append(['label' + sd[-1], fs, f'a separate scan of the label of side {sd[-1].upper()}; no record scans: only the label'
                          + ('' if any(read0.get(t) for t in fs) else ' (side by scan order)')])
        for s in left:                                     # never lose a scan
            named.append(['unknown', [s], 'a separate scan of a record label; its side could not be read and all sides have a label: choose it'])
        return named
    where = {s: x for x in named for s in x[1]}
    record = [(s, x[0]) for x in named if x[0] in SIDES for s in x[1] if s not in label_scans]
    for s in sorted(label_scans, key=number_key):
        cur = where.get(s)
        side = read[s] if read[s] in sides else None
        how = f'its label reads SIDE {side[-1].upper()}' if side else None
        if side is None and cur is not None and cur[0] in SIDES:
            # already lies with a side, but the side on the label was not read: leave it, but say so (A and B often
            # look alike, so the overlap alone does not prove the side)
            cur[2] += f'; {os.path.basename(s)} is a separate scan of a label whose side could not be read: left here, check it'
            continue
        if side is None and feats.get(s):
            scores = {}
            for r, sd in record:
                if feats.get(r):
                    scores[sd] = max(scores.get(sd, 0), link(feats[s], feats[r])[0])
            ranked = sorted(scores.items(), key=lambda pair: -pair[1])
            if ranked and ranked[0][1] >= MIN_LINK and (len(ranked) == 1 or ranked[0][1] >= 2 * ranked[1][1]):
                side = ranked[0][0]
                how = f'it overlaps most with the record scans of side {side[-1].upper()}'
        if side is None:
            if cur is not None and all(t in label_scans for t in cur[1]) and cur[0] in ('insert', 'sticker', 'unknown'):
                cur[0], cur[2] = 'unknown', 'a separate scan of a record label; its side could not be read: choose it'
            continue
        if cur is sides[side]:
            continue
        if cur is not None:
            cur[1].remove(s)
        sides[side][1].append(s); sides[side][1].sort(key=number_key); where[s] = sides[side]
        sides[side][2] += f'; {os.path.basename(s)} is a separate scan of the label, placed here: {how}'
    # Record scan without a visible edge (transparent vinyl: To Get Her Together 2022 Scan 17) in an insert or unknown
    # slot: if it shows a complete label and overlaps the scans of one side (the label scans of that side), it belongs
    # to that side. Two sides equally good: do nothing.
    with tempfile.TemporaryDirectory() as work5:
        for x in [x for x in named if x[0] in ('insert', 'unknown') and x[1]]:
            for s in list(x[1]):
                if s in unresolved or s in label_scans or not feats.get(s):
                    continue
                mm = scan_mm(s)
                circ = label_circle(s, work5) if mm and max(mm) <= 330 else None
                if circ is None:
                    continue
                score = {}
                for sd, g in sides.items():
                    score[sd] = max((link(feats[s], feats[t])[0] for t in g[1] if feats.get(t)), default=0)
                ranked = sorted(score.items(), key=lambda kv: -kv[1])
                if not ranked or ranked[0][1] < 2 * MIN_LINK:
                    continue                                # overlaps no side at all: not a scan of this record
                sd = label_side(s, circ)                    # the side on the label (A and B often look alike)
                how = f'its label reads SIDE {sd[-1].upper()}' if sd in sides else None
                if how is None and (len(ranked) == 1 or ranked[0][1] >= 2 * ranked[1][1]):
                    sd, how = ranked[0][0], f'it overlaps with this side ({ranked[0][1]} points)'
                if how is None:
                    continue
                x[1].remove(s); sides[sd][1].append(s); sides[sd][1].sort(key=number_key)
                sides[sd][2] += f'; {os.path.basename(s)} shows a whole label and {how}: a record scan'
    return [x for x in named if x[1]]


def pair_booklet_halves(groups, feats, rims, excluded, paper_notes):
    """Find separate left/right passes through a booklet, without breaking known stacks."""
    candidates = []
    for group in groups:
        path = group[0]
        if (len(group) != 1 or path not in feats or path in excluded
                or rims.get(path, 0) >= RECORD_RIM or path in paper_notes):
            continue
        short, long = sorted(side / PXMM for side in feats[path][2])
        # A partial page fits on the glass in one direction only.
        if short < 280 <= long <= 355:
            candidates.append(path)
    if len(candidates) < 2:
        return groups, set()
    alternatives = {path: [] for path in candidates}
    for i, first in enumerate(candidates):
        for second in candidates[i+1:]:
            count, shift, angle = link(feats[second], feats[first])
            if count < MIN_LINK or shift < SAME_PLACE_MM or angle > 5:
                continue
            size = extent_mm([first, second], feats)
            if size and 280 <= min(size) and max(size) <= 355:
                alternatives[first].append((count, second))
                alternatives[second].append((count, first))
    # The strongest match must be unambiguous in both directions. Repeated
    # decoration alone can otherwise join pages from different spreads.
    best = {}
    for path, matches in alternatives.items():
        matches.sort(reverse=True)
        if matches and matches[0][0] >= 80 and (len(matches) == 1 or matches[1][0] * 2 < matches[0][0]):
            best[path] = matches[0][1]
    paired = {a: b for a, b in best.items() if best.get(b) == a}
    result, used, ambiguous = [], set(), set()
    for group in groups:
        path = group[0]
        if path in used:
            continue
        if path in paired:
            other = paired[path]
            used.add(other)
            result.append([path, other])
            paper_notes[path] = 'the two partial scans uniquely match and cover a full page'
        else:
            if alternatives.get(path):
                ambiguous.add(path)
                paper_notes[path] = 'ambiguous page overlap; check the partial scans together'
            result.append(group)
    return result, ambiguous


def loose_printed_sheets(groups, fmt, feats, label_scans, rims, paper_notes):
    """Find separate printed sheets when there is no evidence of a record or sleeve back."""
    if (fmt == 'cd' or label_scans
            or any(group[0] in ('back', 'side', 'sidea', 'sideb', 'sidec', 'sided', 'labela', 'labelb', 'inside')
                   for group in groups)
            or any(rims.get(path, 0) >= RECORD_RIM for group in groups for path in group[1])):
        return []
    sheets = [group for group in groups if group[0] in ('front', 'unknown')
              and 'same position' not in paper_notes.get(group[1][0], '')]
    if len(sheets) < 2:
        return []
    for _, paths, *_ in sheets:
        if len(paths) > 1 and all(path in feats for path in paths):
            size = extent_mm(paths, feats)
            if size is not None and max(size) >= 520:
                return []
    return sheets


def main():
    url, fmt, slots = sys.argv[1], sys.argv[2], [s for s in sys.argv[3].split(',') if s]
    scans = sys.argv[4:]
    set_order(scans)
    # Fact from the user. If 'sticker' is in the file name of a scan, it is the sticker, also if part of the front is
    # on the scan too (otherwise the app recognises it as the front).
    named_stickers = [s for s in scans if 'sticker' in os.path.basename(s).lower()]
    scans = [s for s in scans if s not in named_stickers]
    derived = [(s, scan_dpi.derived_by(s)) for s in scans]
    derived = [(s, d) for s, d in derived if d]               # Sleeve 0.5.52: stitched/marked file, not a scan
    scans = [s for s in scans if s not in {x for x, _ in derived}]
    codes, imgs, primary = [], [], None
    cover_unavailable = False
    if url:
        rid = re.search(r'/release/(\d+)', url); mid = re.search(r'/master/(\d+)', url)
        if not rid and mid:                                # master link: its main release
            main_ = json.loads(D.get(f'https://api.discogs.com/masters/{mid.group(1)}')).get('main_release')
            rid = re.search(r'/release/(\d+)', f'/release/{main_}') if main_ else None
        rel = json.loads(D.get(f'https://api.discogs.com/releases/{rid.group(1)}')) if rid else {}
        for t in rel.get('tracklist', []):
            m = re.match(r'\s*([A-D])\d', t.get('position') or '', re.I)
            if m and t.get('title') and norm_title(t['title']):
                SIDE_TRACKS.setdefault('side' + m[1].lower(), []).append(norm_title(t['title']))
        if not fmt:
            fmt = 'cd' if any((f.get('name') or '').lower() == 'cd' for f in rel.get('formats', [])) else 'vinyl'
        codes = [re.sub(r'\D', '', i.get('value', '')) for i in rel.get('identifiers', []) if i.get('type') == 'Barcode']
        # Choose the original metadata entry before attempting any download.
        # Index zero in the decoded list could be a back or an insert.
        images = rel.get('images') or []
        cover_index = next((i for i, im in enumerate(images) if im.get('type') == 'primary'), 0)
        for index, im in enumerate(images):
            try:
                arr = cv2.imdecode(np.frombuffer(D.get(im['uri']), np.uint8), cv2.IMREAD_COLOR)
                if arr is not None:
                    if index == cover_index:
                        primary = len(imgs)
                    imgs.append(arr)
            except Exception:
                pass
        cover_unavailable = bool(images) and primary is None
    # Discogs photos of the sleeve: the main photo and the photos that clearly resemble it (often two sleeve photos)
    front_photos = set()
    if primary is not None:
        # only photos in which the sleeve fills the whole photo (a photo of a lyric sheet with the sleeve small on it
        # does not count: Queen 2021, photos 2 and 3)
        front_photos = {primary} | {n for k, n, M in D.matches(imgs[primary], imgs)
                                    if k >= 40 and real(M) and imgs[primary].shape[1] * float(np.hypot(M[0, 0], M[1, 0])) >= .7 * imgs[n].shape[1]}
    facts, why, feats, discs, rims, photo, backs = {}, {}, {}, {}, {}, {}, {}
    shown_mm = {}                                        # how wide the sleeve photo is on this scan (mm)
    barcode_scans = set()
    scale_candidates = set()
    scaled_records = set()
    paper_notes = {}
    with tempfile.TemporaryDirectory() as work:
        # Reducing and reading barcodes are separate programs (sips, sleeve_ocr): three scans at once
        from concurrent.futures import ThreadPoolExecutor
        def prep(s):
            try:
                sm = small(s, work)
            except (OSError, ValueError, IndexError, cv2.error):
                sm = None
            try:
                preview = thumb(s, work)
            except (OSError, ValueError, IndexError, cv2.error):
                preview = None, 0
            return sm, preview, (barcodes(s) if codes else [])
        with ThreadPoolExecutor(3) as pool:
            pre = dict(zip(scans, pool.map(prep, scans)))
        for n, s in enumerate(scans):
            print(f'SLEEVE_STEP looking at scan {n + 1} of {len(scans)}', file=sys.stderr, flush=True)
            sm, (im, scale), bcs = pre[s]
            if sm is not None:
                feats[s] = features(sm)
                backs[s] = background(sm)
                if fmt != 'cd':
                    rims[s] = record_rim(sm)
                    if fmt == 'vinyl' and .08 <= rims[s] < RECORD_RIM and scaled_record_evidence(sm):
                        scale_candidates.add(s)
            found = []
            if codes and any(same_barcode(b, c) for b in bcs for c in codes):
                found.append(('back', 'the release barcode is on this scan'))
                barcode_scans.add(s)
            if im is not None and imgs:
                m = [x for x in D.matches(im, imgs) if real(x[2])]
                if m:
                    photo[s] = (m[0][1], m[0][0])          # the Discogs photo that fits this scan best
                # A scan with the sticker on the sleeve sometimes fits another Discogs photo better (GF green 0001:
                # 294 points on a sticker photo, 37 on the sleeve photo); then the best matching sleeve photo.
                fm = next((x for x in m if x[1] in front_photos), None)
                if fm is not None and fm is not m[0] and fm[0] >= MIN_FRONT:
                    m = [fm] + [x for x in m if x is not fm]
                if m and m[0][1] in front_photos and m[0][0] >= MIN_FRONT:
                    # Fact: the front shows the sleeve photo at true size (about 31 cm); a lyric sheet or insert with
                    # the sleeve on it shows it smaller (Queen 2021: two lyric sheets with the sleeve photo). Size of
                    # the Discogs photo in this scan: its width through the match (scale) and the resolution in mm.
                    dpi_ = scan_dpi.read(s)
                    sM = float(np.hypot(m[0][2][0, 0], m[0][2][1, 0]))
                    shown = (imgs[m[0][1]].shape[1] / sM) / (dpi_ * scale / 25.4) if dpi_ and sM > 0 else None
                    if shown:
                        shown_mm[s] = shown
                    if shown is None or shown >= FRONT_MIN_MM.get(fmt, 96):
                        found.append(('front', f'matches the Discogs cover photo ({m[0][0]} points' + (f', shown {shown:.0f} mm wide)' if shown else ')')))
                    else:
                        why[s] = f'shows the cover photo only {shown:.0f} mm wide: a print of the cover, not the sleeve'
            if im is not None and fmt == 'cd':
                dpi = scan_dpi.read(s)
                if dpi and has_cd(im, dpi * scale / 25.4):
                    discs[s] = True
                    found.append(('cd', 'a 120 mm disc lies on this scan'))
            if len(found) == 1:            # two facts that contradict each other: do not choose
                facts[s] = found[0]
            elif found:
                why[s] = 'conflicting facts: ' + ', '.join(p for p, _ in found)
        # No scan fits the sleeve photo of this release (well enough) (bad photo on Discogs, GF green 2022: 25-29
        # points). Fact: other releases of the same album (same master) have the same sleeve; then use their sleeve
        # photos, with the same requirements (enough points, at true size).
        if imgs and rel.get('master_id') and not any(f[0] == 'front' for f in facts.values()):
            extra = other_version_covers(rel, fmt)
            for s in scans:
                if s in facts or s in why or not extra:
                    continue
                im, scale = pre[s][1]
                if im is None:
                    continue
                m = [x for x in D.matches(im, extra) if real(x[2])]
                if not m or m[0][0] < MIN_FRONT:
                    continue
                dpi_ = scan_dpi.read(s)
                sM = float(np.hypot(m[0][2][0, 0], m[0][2][1, 0]))
                shown = (extra[m[0][1]].shape[1] / sM) / (dpi_ * scale / 25.4) if dpi_ and sM > 0 else None
                if shown is None or shown >= FRONT_MIN_MM.get(fmt, 96):
                    facts[s] = ('front', f'matches the cover photo of another release of this album on Discogs ({m[0][0]} points'
                                + (f', shown {shown:.0f} mm wide)' if shown else ')'))
                    if fmt == 'vinyl' and shown is not None:
                        shown_mm[s] = shown
    usable = [s for s in scans if s in feats or s in barcode_scans] or scans
    # Separate crops (vinyl). A label scan simply takes part in the stacks (it belongs to its side and often overlaps
    # the record scans); after the sides it goes to the right side (place_label_scans). A sticker scan leaves the
    # series before the stacks are made: it overlaps nothing and would break a stack in two (Paradise 2014: a strip
    # sticker between the scans of the sleeve). Not if it overlaps a neighbouring scan: then it is a piece of a larger
    # sheet (Hotel New York: text strips in parts).
    label_scans, sticker_closeups = {}, []
    if fmt == 'vinyl':
        order_ = sorted(usable, key=number_key)
        with tempfile.TemporaryDirectory() as work4:
            for i_, s in enumerate(order_):
                mm = scan_mm(s)
                if not mm or max(mm) > CLOSEUP_MM or min(mm) < 20 or rims.get(s, 0.0) >= RECORD_RIM or s in facts:
                    continue
                c = label_circle(s, work4)
                if c:
                    label_scans[s] = c
                    continue
                nb = [t for t in order_[max(0, i_ - 1):i_ + 2] if t != s]
                if any(feats.get(s) and feats.get(t) and link(feats[s], feats[t])[0] >= MIN_LINK for t in nb):
                    continue
                why_ = small_sticker(s, mm, work4)
                if why_:
                    sticker_closeups.append((s, why_))
        usable = [s for s in usable if s not in {x for x, _ in sticker_closeups}]
    # A single apparent circle on a sleeve is insufficient. Require a
    # second independently scanned view in the same overlap stack.
    if scale_candidates:
        for group in stacks(usable, feats, discs):
            supported = set(group) & scale_candidates
            if len(supported) >= 2:
                scaled_records.update(supported)
        for path in scaled_records:
            rims[path] = RECORD_RIM
    # only scans of a record (the edge of an LP is visible): option A exists for vinyl only. A sleeve can happen to
    # have scans with and without white lid along the edge (Deena inside).
    rec = [s for s in usable if rims.get(s, 0.0) >= RECORD_RIM]
    lids = [s for s in rec if backs.get(s) == 'lid']; sheets = [s for s in rec if backs.get(s) == 'sheet']
    if len(lids) >= 2 and len(sheets) >= 2:
        # Option A (translucent vinyl): per position one scan with the white lid and one with a sheet on the record. A
        # sheet scan lies at the same place as its lid scan: first make stacks of the lid scans, then add every sheet
        # scan to the stack it fits best. (Otherwise every sheet scan started a new stack: 'same place'.)
        groups = stacks(lids, feats, discs)
        rest = [s for s in usable if s not in lids and s not in sheets]
        for sh in sorted(sheets, key=number_key):
            best = max(((link(feats[sh], feats[x])[0], gi) for gi, g in enumerate(groups) for x in g), default=(0, None))
            if best[0] >= MIN_LINK:
                groups[best[1]].append(sh)
            else:
                groups.append([sh])
        groups += stacks(rest, feats, discs) if rest else []
        groups.sort(key=lambda g: min(number_key(x) for x in g))       # scan order (side A before side B)
    else:
        groups = stacks(usable, feats, discs) if scans else []
    ambiguous_pages = set()
    if fmt == 'vinyl':
        groups = related_paper_groups(groups, feats, rims, paper_notes)
        groups, ambiguous_pages = pair_booklet_halves(groups, feats, rims, set(facts) | set(label_scans) | barcode_scans, paper_notes)
    def best_photo(g):
        got = [photo[s] for s in g if s in photo]
        return max(got, key=lambda x: x[1]) if got else (None, 0)
    named = []
    for g in groups:
        parts = {facts[s][0] for s in g if s in facts}
        if 'back' in parts and 'front' in parts:
            # Fact: a barcode is only on the back; a back can show the sleeve at small size
            parts = {'back'}
        part, reason, score = 'unknown', 'no fact for this part yet: choose it', 0
        # A printed arc can resemble a record rim. Two overlapping matches
        # at jacket size cannot be a picture printed on the centre label.
        jacket_size = sum(facts.get(s, ('',))[0] == 'front' and 250 <= shown_mm.get(s, 0) <= 350 for s in g) >= 2
        if fmt != 'cd' and g and not jacket_size and statistics.median(rims.get(s, 0.0) for s in g) >= RECORD_RIM:
            part, reason = 'side', 'the rim of a 30 cm record is on these scans'
            if any(s in scaled_records for s in g):
                reason = 'the rim, round label and spindle hole agree at twice the stated scale; check the scan DPI before export'
        elif len(parts) == 1:
            part = parts.pop(); src = next(s for s in g if s in facts and facts[s][0] == part); reason = facts[src][1] + f' ({os.path.basename(src)})'
            score = best_photo(g)[1]
        elif len(parts) > 1:
            reason = 'conflicting facts: ' + ', '.join(sorted(parts))
        named.append([part, g, reason, score])
    # Fact: the stack with the barcode is the back; so it is also known which Discogs photo shows the back. Another
    # stack that fits that same photo best (scanned again) is the back too.
    backs = [x for x in named if x[0] == 'back']
    bps = {best_photo(x[1])[0] for x in backs}
    if len(bps) == 1:                                       # all stacks with the barcode fit the same photo
        bp = bps.pop()
        for x in named:
            if x[0] == 'unknown' and bp is not None and best_photo(x[1])[0] == bp and bp not in front_photos and best_photo(x[1])[1] >= MIN_FRONT:
                x[0], x[2] = 'back', f'matches the Discogs photo of the back, like the scan with the barcode'
    # The sleeve exists once, but an insert or poster can carry exactly the same picture. If more stacks resemble the
    # sleeve, it cannot be determined which one is: no name (you choose).
    fronts = [x for x in named if x[0] == 'front']
    if len(fronts) > 1 and fmt != 'cd':
        # Fact: an LP sleeve is at least 305 mm in both directions. What the scans of a stack cover together must be
        # at least that large; if it is smaller in one direction, it is not the sleeve but a smaller sheet with the
        # sleeve on it (Urban Solitude green: a print of the sleeve in 2 scans).
        for x in fronts:
            e = extent_mm(x[1], feats)
            if e is not None and min(e) < 305:
                x[0], x[2] = 'unknown', f'looks like the cover, but these scans cover only {min(e):.0f} mm one way: smaller than a sleeve (305 mm)'
        fronts = [x for x in named if x[0] == 'front']
    if len(fronts) > 1 and fmt != 'cd':
        # Fact: a booklet or insert is inside the sleeve and so smaller; if the sleeve photo is on it, it is smaller
        # than on the sleeve itself (TA gold: sleeve 315-317 mm, front of the booklet 304-306 mm). If one stack is
        # clearly the largest print (at least 5 mm larger than any other, and not larger than a sleeve), that is the
        # front.
        med = {id(x): float(np.median([shown_mm[t] for t in x[1] if t in shown_mm])) for x in fronts if any(t in shown_mm for t in x[1])}
        if len(med) == len(fronts):
            big = max(fronts, key=lambda x: med[id(x)])
            if med[id(big)] <= 330 and all(med[id(big)] - med[id(x)] >= 5 for x in fronts if x is not big):
                for x in fronts:
                    if x is not big:
                        x[0], x[2] = 'unknown', (f'shows the cover photo {med[id(x)]:.0f} mm wide, the front {med[id(big)]:.0f} mm: '
                                                 'a smaller print of the cover (booklet or insert)')
        fronts = [x for x in named if x[0] == 'front']
    # A jacket back can repeat the artwork at full scale, including on
    # every scan carrying a barcode. Keep both observations until grouping.
    # A second jacket confirms which is which even without a record scan.
    if fmt == 'vinyl' and not backs and barcode_scans:
        marked = [(x, next(p for p in x[1] if p in barcode_scans)) for x in named
                  if x[0] in ('front', 'unknown') and barcode_scans.intersection(x[1])]
        other = [x for x in fronts if not barcode_scans.intersection(x[1])]
        for rear, source in marked:
            if (len(marked) == len(other) == 1 and len(rear[1]) >= 2
                    and sum(250 <= shown_mm.get(s, 0) <= 350 for s in other[0][1]) >= 2
                    and not any(s in BARCODE_PROBLEMS for s in other[0][1])):
                rear[0] = 'back'
                rear[2] = f'release barcode on {os.path.basename(source)}; cover artwork also appears on the back'
            else:
                rear[0] = 'unknown'
                rear[2] = 'the release barcode and the cover artwork overlap; choose the part'
            why[source] = rear[2]
        fronts = other
    if len(fronts) > 1:
        for x in fronts:
            x[0], x[2] = 'unknown', f'{len(fronts)} stacks look like the cover (a print of it on an insert?): choose which is the front'
    # The back (barcode) exists once. Consecutive back stacks: scanned again, one part. Not consecutive: the strongest
    # match keeps the name.
    for part in ('back',):
        i = 0
        while i < len(named) - 1:
            repeated = 'separate scan round' in paper_notes.get(named[i + 1][1][0], '')
            # If every stack already covers the whole sleeve, they are two complete scan rounds, not halves: do not
            # merge (Hotel New York 2022: 8 scans of the back did not fit together); the best one stays (below)
            both_whole = all(complete(named[j][1], feats) for j in (i, i + 1) if all(t in feats for t in named[j][1]))
            if named[i][0] == part and named[i + 1][0] == part and not repeated and not both_whole:
                named[i][1] += named[i + 1][1]; named[i][3] = max(named[i][3], named[i + 1][3]); del named[i + 1]
            else:
                i += 1
        same = [x for x in named if x[0] == part]
        if len(same) > 1:
            keep = max(same, key=lambda x: x[3])
            for x in same:
                if x is not keep:
                    x[0], x[2] = 'unknown', f'also looks like the {part}, but {os.path.basename(keep[1][0])} matches better: choose it'
    # A release has one front and one back. If both were found, every other sheet (no record, no CD) is an insert, or
    # the inside of a gatefold if it is wider than 45 cm in total (about 62 x 31 cm). Detail scan of the window in the
    # front (US white: the EYES scan 0009). Fact: a single scan that overlaps the front (same print) and shows a
    # complete rectangular window. Own slot 'front'; the bridge uses it as the detail for the window
    # (scan_window_detail.merge_detail), not as an extra piece of sleeve.
    fronts_ = [x for x in named if x[0] == 'front']
    sticker_failures = set()
    if fmt == 'vinyl' and len(fronts_) == 1:
        sticker_failures = identify_window_scans(
            named, fronts_[0][1], feats, label_scans, allow_pair=not (named_stickers or sticker_closeups))
    # Sticker: a single scan with a small closed shape with rounded corners or a circle (its plastic sleeve around it)
    if sticker_closeups:
        # the same sticker scanned twice (overlap): one slot; the app has one sticker slot per release
        sgroups = []
        for s, why_ in sticker_closeups:
            hit = next((g for g in sgroups if feats.get(s) and any(feats.get(t) and link(feats[s], feats[t])[0] >= MIN_LINK for t in g[1])), None)
            if hit:
                hit[1].append(s)
            else:
                sgroups.append(['sticker', [s], why_, 0])
        for k_, g in enumerate(sgroups):
            if k_ or named_stickers or any(x[0] == 'sticker' for x in named):
                g[0], g[2] = 'unknown', g[2].replace(': the sticker', '') + '; another sticker is already found: choose it'
        named += sgroups
    own_sticker = next((x for x in named if x[0] == 'sticker' and x[2].startswith('a separate')), None)
    if not named_stickers and (own_sticker or not any(x[0] == 'sticker' for x in named)):
        with tempfile.TemporaryDirectory() as work3:
            for x in named:
                if not own_sticker and x[0] == 'unknown' and len(x[1]) == 1 and x[1][0] not in label_scans:
                    if x[1][0] in sticker_failures:
                        continue
                    why_ = is_sticker(x[1][0], work3)
                    if why_ is None and fmt == 'vinyl':
                        sticker_failures.add(x[1][0])
                        x[2] = 'the sticker check failed; verify this scan before processing'
                    elif why_:
                        x[0], x[2] = 'sticker', f'{why_} lies on this scan'
            # The sticker scanned on the sleeve (part of the front on the scan too) ends up in the stack of the front
            # or back. Fact: that one scan shows a small shape with rounded corners; the normal pieces do not. Only if
            # it is exactly one scan, and the stack without it still covers the whole sleeve (≥ 305 mm on both sides):
            # then it is a separate scan of the sticker, not a piece of the sleeve. (If the sticker has its own
            # separate scan, the scan of the sleeve with sticker simply stays with the sleeve: without it the front
            # missed 5.5% (Hotel New York 2023, 00 3); the sleeve is as it is, with sticker.)
            if (fmt == 'vinyl' and not sticker_failures and not any(x[0] == 'sticker' for x in named)
                    and not loose_printed_sheets(named, fmt, feats, label_scans, rims, paper_notes)):
                hits = []
                for x in named:
                    if x[0] in ('front', 'back') and len(x[1]) >= 2:
                        for s_ in x[1]:
                            if s_ in barcode_scans or s_ in label_scans:
                                continue                    # the scan with the barcode is the back (Paradise 2014: Scan 6)
                            why_ = is_sticker(s_, work3)
                            if why_:
                                hits.append((x, s_, why_))
                if len(hits) > 1:
                    # Sleeve 0.5.51: a shape with rounded corners in the print (a tile on the photo, Together Alone
                    # 2016 black 0002) is also on the other scans of that stack; a sticker on the shrink wrap (0001)
                    # is not.
                    hits = [h for h in hits if not shape_in_print(h[1], [t for t in h[0][1] if t != h[1]], work3)]
                if len(hits) == 1:
                    x, s_, why_ = hits[0]
                    rest = [t for t in x[1] if t != s_]
                    e = extent_mm(rest, feats) if all(t in feats for t in rest) else None
                    if e is not None and min(e) >= 305:
                        x[1] = rest
                        x[2] = x[2].replace(f' ({os.path.basename(s_)})', '')
                        if own_sticker:
                            named.append(['unknown', [s_], f'{why_} lies on this scan, with part of the {x[0]} (the {x[0]} is whole without it); '
                                                           f'the sticker also has its own scan ({os.path.basename(own_sticker[1][0])}): not needed', 0])
                        else:
                            named.append(['sticker', [s_], f'{why_} lies on this scan, with part of the {x[0]} (the {x[0]} is whole without it)', 0])
    # The size is what the part scans cover together (glass, so larger than the sheet): a sheet of 30 cm in 4 parts
    # 330-460 mm, an opened sleeve about 670 mm (measured on the fixed test). If the release has an inside, no other
    # stack gets 'insert': a loose piece of that inside would otherwise be called insert.
    if fmt != 'cd' and any(x[0] == 'front' for x in named) and any(x[0] == 'back' for x in named):
        open_ = [x for x in named if x[0] == 'unknown' and (x[2].startswith('no fact') or 'smaller than a sleeve' in x[2] or 'smaller print of the cover' in x[2])
                 and 'same position' not in paper_notes.get(x[1][0], '') and not all(t in label_scans for t in x[1])]   # second scan round, label scan: not an insert
        size = {id(x): extent_mm(x[1], feats) for x in open_}
        for x in open_:
            if size[id(x)] and max(size[id(x)]) > 580:
                x[0], x[2] = 'inside', f'front and back are found; these scans cover {max(size[id(x)]):.0f} mm: the inside of a gatefold'
        insides = [x for x in named if x[0] == 'inside']
        if len(insides) == 1:
            inside = insides[0]
            for x in list(open_):
                if x[0] == 'unknown' and fills_gatefold_gap(inside[1], x[1], feats):
                    inside[1].extend(x[1])
                    inside[1].sort(key=number_key)
                    inside[2] += '; the extra scans match the print and fill a gap inside the gatefold'
                    named.remove(x)
                    open_.remove(x)
        inside_scans = [t for x in insides for t in x[1]]
        for x in open_:
            if x[0] == 'unknown' and size[id(x)] and max(size[id(x)]) < 520:
                # If there is an inside, a stack that shares print with it is a loose piece of it (not an insert); a
                # stack without shared print is a sheet of its own (Deena & Jim white: two lyric sheets next to the
                # gatefold)
                if inside_scans and any(feats.get(t) and feats.get(u) and link(feats[t], feats[u])[0] >= MIN_LINK
                                        for t in x[1] for u in inside_scans):
                    continue
                x[0], x[2] = 'insert', 'front and back are found and this is another sheet: an insert'
    # Sleeve 0.5.53, fact: the record was scanned but no sleeve (no stack fits the Discogs sleeve photo, no barcode).
    # A separate sheet of at most one sheet in size is then not a sleeve but an insert (Queen For A Day 2021: two
    # lyric sheets; For Bitter Or Worse 2021 gold: a sheet with photo and lyrics). Only if Discogs gave photos to
    # compare with.
    if fmt != 'cd' and primary is not None and any(x[0] in ('side', 'sidea', 'sideb', 'sidec', 'sided') for x in named) \
            and not any(x[0] in ('front', 'back', 'inside') for x in named):
        loose_ = [x for x in named if x[0] == 'unknown' and x[2].startswith('no fact')
                  and 'same position' not in paper_notes.get(x[1][0], '') and not all(t in label_scans for t in x[1])
                  and not any(rims.get(t, 0.0) >= RECORD_RIM for t in x[1])]
        for x in loose_:
            e_ = extent_mm(x[1], feats) if len(x[1]) > 1 and all(t in feats for t in x[1]) else None
            if e_ is None or max(e_) < 520:
                x[0], x[2] = 'insert', ('the record is here but no sleeve (no scan matches the Discogs cover photo, no barcode): '
                                        'this sheet is an insert')
    # Missing reference material or an unresolved barcode is not proof
    # that the supplied jackets are merely loose booklet pages.
    sheets = loose_printed_sheets(named, fmt, feats, label_scans, rims, paper_notes)
    if sticker_failures or (fmt == 'vinyl' and (barcode_scans or cover_unavailable) and set(slots) != {'insert'}):
        sheets = []
    for sheet in sheets:
        cover = sheet[0] == 'front'
        sheet[0], sheet[2] = 'insert', ('no record and no sleeve back among these scans: a separate printed sheet (booklet or insert)'
                                      + ('; it shows the cover picture' if cover else ''))
    # CD (jewel case): there are exactly two parts about 150 mm wide, the back card and the inlay (the two sides of
    # the card in the tray). If the back card was found, another separate scan with such a card is the inlay. A square
    # card of 120 mm can be insert, inside or the back of a promo: no name.
    if fmt == 'cd' and any(x[0] == 'back' for x in named) and not any(x[0] == 'inlay' for x in named):
        wide = []
        with tempfile.TemporaryDirectory() as work2:
            for x in named:
                if x[0] == 'unknown' and len(x[1]) == 1:
                    sz = card_size(x[1][0], work2)
                    if sz and 145 <= max(sz) <= 154 and 114 <= min(sz) <= 120:   # about 150 x 118 (a booklet of 120 mm came out at the lower limit of 136)
                        wide.append((x, sz))
        if len(wide) == 1:
            x, sz = wide[0]
            x[0], x[2] = 'inlay', f'the back is found; this card is {max(sz):.0f} x {min(sz):.0f} mm, the other card of that size in a jewel case: the inlay'
    named += [['sticker', [s], f'the file name says sticker ({os.path.basename(s)})', 0] for s in named_stickers]
    named += [['unknown', [s], f'made by {d} (it puts scans together or marks them), not a scan: left out of the stacks; '
                               'drag it into a slot only if you want this file', 0] for s, d in derived]
    named = [x[:3] for x in named]
    if fmt == 'cd':                       # one CD disc: more stacks with a CD is no longer a fact
        cds = [x for x in named if x[0] == 'cd']
        if len(cds) > 1:
            for x in cds:
                x[0], x[2] = 'unknown', 'more than one scan has a disc'
    expected = [side for side in slots if side in SIDES]
    if fmt == 'vinyl':
        record_inputs = {p for part, files, _ in named if part == 'side' for p in files}
        named = assign_printed_sides(named, expected)
    # Discogs gives the number of sides (slots). If the record stacks do not agree with it and the side was not read
    # from the label, 'by scan order' is no longer a fact (Deena & Jim black: 3 stacks, 4 sides; the labels look alike
    # and scans of two sides ended up in one stack). Then do not guess: you sort them.
    pending = [x for x in named if x[0] == 'side']
    if fmt == 'vinyl' and expected and pending and len(pending) + sum(x[0] in SIDES for x in named) != len(expected):
        n_ = len(pending) + sum(x[0] in SIDES for x in named)
        for x in pending:
            x[0], x[2] = 'unknown', (f'{x[2]}; the record scans form {n_} stacks but this release has {len(expected)} sides on Discogs, '
                                     'and the side could not be read on the labels: put these scans into the side slots yourself')
    k = 0
    for x in named:                       # sides in scan order (the label checks it after processing)
        if x[0] == 'side':
            if k < len(SIDES):
                x[0] = SIDES[k]; x[2] += f'; side {SIDES[k][-1].upper()} by scan order (the label is checked after processing)'
            else:
                x[0] = 'unknown'
            k += 1
    if fmt == 'vinyl' and label_scans:
        unresolved = {p for part, files, _ in named if part == 'unknown' for p in files if p in record_inputs}
        named = place_label_scans(named, label_scans, feats, expected, unresolved=unresolved)
    # Sleeve 0.5.53: if the barcode on a scan of an open slot was not read (failed, not absent), say so and why
    for x in named:
        if x[0] == 'unknown':
            failed = [(t, BARCODE_PROBLEMS[t]) for t in x[1] if t in BARCODE_PROBLEMS]
            if failed:
                x[2] += '; the barcode could not be checked on ' + ', '.join(f'{os.path.basename(t)} ({why_})' for t, why_ in failed) + \
                        ': this may be the back; sort the scans again to read it once more'
    # safety net: every scan that went in is in a slot (otherwise 'unknown')
    placed = {t for x in named for t in x[1]}
    for s_ in sys.argv[4:]:
        if s_ not in placed:
            named.append(['unknown', [s_], 'no fact for this part yet: choose it']); placed.add(s_)
    for item in named:
        part, g, reason = item
        if part == 'insert' and len(g) == 1 and g[0] in ambiguous_pages:
            item[0] = 'unknown'
            reason = item[2] = 'choose the page for this scan'
        if g and g[0] in paper_notes:
            item[2] = reason + '; ' + paper_notes[g[0]]
        for s in g:
            why.setdefault(s, reason)
    print(json.dumps({'groups': [{'part': p, 'files': g, 'why': r} for p, g, r in named], 'why': why}, ensure_ascii=False))


if __name__ == '__main__':
    main()
