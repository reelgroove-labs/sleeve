#!/usr/bin/env python3
"""One part through the facts route: stitch, cut out by facts, set upright, apply the user's decision, give it a name.

Result per part: GOOD, or DOUBT with the reason and the choices. With DOUBT Sleeve does not
guess; the user chooses, and that choice is remembered per part (.sleeve-decisions.json in the folder with the
scans) and applied next time.

Usage (from studio_bridge.py):
  scan_facts_route.py --part sidea --discogs <link> --out <folder> --work <temporary folder> scan1 scan2 ...
[--decision '{"crop":"square","rotate":90}']
Writes one JSON line with the result to stdout."""
import argparse, json, math, os, re, shutil, subprocess, sys, tempfile
from pathlib import Path
import numpy as np, cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import scan_legacy
PY = sys.executable
DECISIONS = '.sleeve-decisions.json'
VINYL_INSET_MM = 2.0
ROTATE = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


def step(text):
    """What is happening now, for the progress in the app (through the bridge)."""
    print('SLEEVE_STEP ' + text, file=sys.stderr, flush=True)


def key_for(scans):
    """A part is recognised by its scans (names, sorted)."""
    return '|'.join(sorted(os.path.basename(s) for s in scans))


def load_decisions(folder):
    try:
        return scan_legacy.load(os.path.join(folder, DECISIONS))
    except (OSError, ValueError):
        return {}


def fingerprint(scans):
    """Size and modification time per scan: a new scan with the same name is another part."""
    out = {}
    for s in scans:
        try:
            st = os.stat(s); out[os.path.basename(s)] = [st.st_size, int(st.st_mtime)]
        except OSError:
            out[os.path.basename(s)] = None
    return out


def insert_sources(scans):
    """Keep distinct source identities for pages assembled from several folders."""
    sources = {}
    for path in scans:
        try:
            st = os.stat(path)
        except OSError:
            return None
        sources[os.path.realpath(path)] = [st.st_size, st.st_mtime_ns]
    return sources


def remembered(folder, scans, part=None):
    """The remembered decision for exactly these scans. Fact: a decision was about what you saw; if a scan was
    replaced since (same name, other content), it no longer applies (0.5.29: a new scan silently got 'leave as is'
    from the old one)."""
    got = load_decisions(folder).get(key_for(scans), {})
    if part == 'insert' and got.get('part') != 'insert':
        return {}
    if part in (None, 'insert') and got.get('part') == 'insert':
        if 'insert_sources' in got:
            if not got['insert_sources'] or got['insert_sources'] != insert_sources(scans):
                return {}
        elif len({os.path.basename(path) for path in scans}) != len(scans):
            # Legacy entries lost a source when two tiles had the same name.
            return {}
    if got.get('files') != fingerprint(scans):
        return {}
    return got.get('decision', {})


def save_decision(folder, scans, part, decision):
    data = load_decisions(folder)
    key = key_for(scans)
    sources = insert_sources(scans) if part == 'insert' else None
    old = data.get(key, {})
    if (sources and old.get('insert_sources') == sources and decision.get('crop') == 'keep'
            and 'rotate' not in decision and old.get('decision', {}).get('rotate') in (0, *ROTATE)):
        decision = dict(decision, rotate=old['decision']['rotate'])
    data[key] = {'part': part, 'decision': decision, 'files': fingerprint(scans)}
    if part == 'insert':
        data[key]['insert_sources'] = sources
    try:
        json.dump(data, open(os.path.join(folder, DECISIONS), 'w'), indent=1, ensure_ascii=False)
    except OSError:
        pass                                               # read-only folder: then do not remember


def release_data(discogs):
    """The release from Discogs (through scan_net: fetched once, then from the cache), or None without a link. If
    fetching fails, the error is raised; the caller reports it."""
    import scan_name as N
    m = re.search(r'/(release|master)/(\d+)', discogs or '')
    if not m:
        return None
    r = N.get(f'https://api.discogs.com/{"masters" if m[1] == "master" else "releases"}/{m[2]}')
    if m[1] == 'master':
        r = N.get(f'https://api.discogs.com/releases/{r["main_release"]}')
    return r


def picture_side(release, part):
    """Recognize a trackless side explicitly described as decorated."""
    if not release or part not in ('sidea', 'sideb', 'sidec', 'sided'):
        return False
    letter = part[-1]
    positions = [str(track.get('position', '')).strip().lower() for track in release.get('tracklist', [])
                 if track.get('type_') not in ('heading', 'index')]
    if not any(re.match(r'^[a-d][0-9]', position) for position in positions):
        return False
    if any(re.match(rf'^{letter}(?:\d|$)', position) for position in positions):
        return False
    side = rf'(?:side[ -]+{letter}\b|\b{letter}[ -]+side\b)'
    decoration = r'(?:photo[ -]?print|printed image|artwork|etching|etched (?:design|image))'
    return any(re.search(rf'{side}[^.!?\n]{{0,45}}{decoration}\b|\b{decoration}\b[^.!?\n]{{0,45}}{side}',
                         line, re.IGNORECASE) for line in (release.get('notes') or '').splitlines())


def release_words(discogs, disc=False):
    """Known text of the release: artist, title, tracks, labels (fact for setting upright)."""
    r = release_data(discogs)
    if not r:
        return []
    if disc:
        # Keep the two heading fields separate from actual track titles.
        # Publisher/logo text is often curved or independently rotated.
        return [' / '.join(a['name'] for a in r.get('artists', [])), r.get('title', '')] + [
            t['title'] for t in r.get('tracklist', []) if t.get('title')]
    return ([a['name'] for a in r.get('artists', [])] + [r.get('title', '')] +
            [t['title'] for t in r.get('tracklist', []) if t.get('title')] + [l['name'] for l in r.get('labels', [])])


def release_format(discogs):
    """Fact (Discogs): CD or vinyl."""
    r = release_data(discogs)
    if not r:
        return None
    names = {(f.get('name') or '').lower() for f in r.get('formats', [])}
    return 'cd' if names & {'cd', 'cdr'} else ('vinyl' if 'vinyl' in names else None)


def scan_resolution(path, release_dpi=0.0):
    """Fact: the resolution from the file (EXIF/JFIF, see scan_dpi); if it holds no reliable one, that of the other
    scans of this release (same scanner)."""
    import scan_dpi
    return scan_dpi.read(path) or (release_dpi if release_dpi and 50 < release_dpi < 5000 else 0.0)


def already_cut(path, spec, release_dpi=0.0, inset_mm=0.0):
    """Was this image already cut out? The visible (non-transparent) part then already has the size the facts give for
    this part. Returns (image, note) or None."""
    dpi = scan_resolution(path, release_dpi)
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    cut_out = False
    if img.shape[2] == 4:
        ys, xs = np.nonzero(img[:, :, 3] > 0)
        if not len(xs):
            return None
        cut_out = (img[:, :, 3] == 0).any()                # transparent around it: already cut out
        img = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    inferred = False
    if not dpi and cut_out:
        # No resolution in the file, but already cut out: the known size of the part (fact) gives the resolution, if
        # the ratio fits.
        h_px, w_px = img.shape[:2]
        if spec[0] == 'disc':
            if abs(w_px - h_px) <= .015 * w_px:
                dpi = w_px / (sum(spec[1]) / 2 / 25.4); inferred = True
        else:
            (wl, wh), (hl, hh) = spec[1], spec[2]
            for W_, H_ in ((w_px, h_px), (h_px, w_px)):
                lo_d = max(W_ / (wh / 25.4), H_ / (hh / 25.4)); hi_d = min(W_ / (wl / 25.4), H_ / (hl / 25.4))
                if lo_d <= hi_d:
                    dpi = (lo_d + hi_d) / 2; inferred = True; break
    if not dpi:
        return None
    w_mm, h_mm = img.shape[1] / dpi * 25.4, img.shape[0] / dpi * 25.4
    if spec[0] == 'disc':
        ok = spec[1][0] - 1 - (2 * inset_mm if cut_out else 0) <= w_mm <= spec[1][1] + 1 and abs(w_mm - h_mm) < 1.5
    else:
        (wl, wh), (hl, hh) = spec[1], spec[2]
        ok = (wl <= w_mm <= wh and hl <= h_mm <= hh) or (wl <= h_mm <= wh and hl <= w_mm <= hh)
    return (img, {'mm': [round(w_mm, 1), round(h_mm, 1)], 'dpi': dpi, 'dpi_from_size': inferred, 'transparent': bool(cut_out)}) if ok else None


def inset_vinyl(img, dpi, diameter_mm):
    """Apply a radial cut at native scale to the already-centred disc."""
    import scan_facts as SF
    n = img.shape[0]
    if img.shape != (n, n, 4) or not diameter_mm or dpi <= 0:
        return None
    # Circle coordinates in the centred output follow soft_disc's n / 2.
    radius = (diameter_mm / 2 - VINYL_INSET_MM) * dpi / 25.4
    if radius <= 0 or abs(n - diameter_mm * dpi / 25.4) > 2:
        return None
    border = int(math.floor(n / 2 - radius))
    if border < 1:
        return None
    trimmed = img[border:n-border, border:n-border].copy()
    np.minimum(trimmed[:, :, 3], SF.soft_disc(trimmed.shape[0], radius),
               out=trimmed[:, :, 3])
    return trimmed


def face_orientation(img):
    """Orientation from faces (Apple Vision): a face is upright. Only if there is a large face (the subject, at least
    15% of the width or height), clearly recognised, tilted within 20 degrees of a quarter turn, and all large
    faces agree (GF booklet: only a face and a logo, no text). Returns the clockwise rotation (0/90/180/270) or
    None."""
    im = img
    if im.ndim == 3 and im.shape[2] == 4:
        a = im[:, :, 3:4] / 255.0; im = (im[:, :, :3] * a + 255 * (1 - a)).astype(np.uint8)
    k = 1200 / max(im.shape[:2]); sm = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else im
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, 'face.png'); cv2.imwrite(path, sm)
        try:
            # A face is the last fallback, not a fresh minute of Vision
            # time after this part's shared reading budget was exhausted.
            import scan_vinyl_ocr
            reader = scan_vinyl_ocr.current()
            timeout = min(scan_vinyl_ocr.VISION_LIMIT, reader.remaining()) if reader is not None else 60
            if timeout <= 0:
                return None
            out = subprocess.run([os.path.join(HERE, 'sleeve_ocr'), path, '--faces'], capture_output=True, text=True, timeout=timeout).stdout
            faces = json.loads(out or '[]')
        except (OSError, ValueError, subprocess.TimeoutExpired):
            return None
    turns = set()
    for f in faces:
        if f.get('confidence', 0) < .6 or max(f.get('w', 0), f.get('h', 0)) < .15 or abs(f.get('roll', 999)) > 360:
            continue
        q = round(f['roll'] / 90.0)
        if abs(f['roll'] - 90 * q) > 20:
            return None
        turns.add(int(90 * q) % 360)
    return turns.pop() if len(turns) == 1 else None


def discogs_orientation(img, discogs, disc=False):
    """Fact: the Discogs photos of this release show how the part stands. Matching points (SIFT, rotation invariant)
    between our image and every photo; the rotation of the best matching photo is the orientation. Sleeve: rounded
    to a quarter turn. Returns (degrees clockwise, number of points), or None if nothing clearly fits."""
    import scan_discogs as SD
    try:
        _, photos = SD.release_images(discogs)
    except Exception:
        return None
    if not photos:
        return None
    base = img[:, :, :3] if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.ndim == 3 and img.shape[2] == 4:
        a_ = img[:, :, 3:4] / 255.0
        base = (img[:, :, :3] * a_ + 255 * (1 - a_)).astype(np.uint8)
    k = 1200 / max(base.shape[:2])
    small = cv2.resize(base, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else base
    found = SD.matches(small, photos, with_coverage=True)
    return SD.matched_orientation(found,disc)


def insert_orientation(image, reading, credit, discogs, overlapping):
    """Resolve the vinyl sheet once, then use that turn for pixels and source geometry."""
    from scan_leaf_orientation import booklet_direction
    checked, margin = credit
    verdict = reading.get('verdict')
    text = reading.get('rotate_clockwise') if verdict in ('GOOD', 'READABLE') else None
    conflict = 'the booklet text and margin indicate different reading directions'
    if checked and margin is None:
        return None, [], 'the booklet margin readings conflict or are incomplete'
    if checked and text is not None and text != margin:
        return None, [], conflict
    if verdict == 'GOOD':
        return text, reading.get('read_upright') or [], ''
    photo = discogs_orientation(image, discogs) if discogs else None
    if photo:
        angle, count = photo
        if checked and angle != margin:
            return None, [], 'the booklet margin and Discogs photo indicate different reading directions'
        return angle, [f'Discogs photo ({count} matching points)'], 'upright from the Discogs photo'
    if text is not None:
        return text, reading.get('read_upright') or [], 'upright from readable text'
    if checked:
        return margin, ['verified booklet margin credit'], 'upright from booklet orientation check'
    if overlapping:
        # The early probe already completed both margin readings on this exact
        # crop. Repeating an empty vote after a timeout would veto a portrait.
        turn = booklet_direction(image, credits=set(), fallback=face_orientation)
        if turn is not None:
            return turn, ['booklet text or portrait orientation'], 'upright from booklet orientation check'
        return None, [], 'the booklet has no unambiguous reading direction'
    turn = face_orientation(image)
    if turn is not None:
        return turn, ['face (upright)'], 'upright from a face'
    return None, [], 'no text could be read clearly' + (', and no Discogs photo matches clearly' if discogs else '')


def save_insert(path, image, dpi):
    """Keep the previous output intact until the complete PNG and resolution are on disk."""
    from PIL import Image
    with tempfile.NamedTemporaryFile(dir=Path(path).parent, prefix='.insert-', suffix='.png', delete=False) as f:
        temporary = Path(f.name)
    try:
        if not cv2.imwrite(str(temporary), image):
            raise OSError('Could not write the insert PNG')
        with Image.open(temporary) as page:
            page.load()
            page.save(temporary, dpi=(dpi, dpi))
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def choices_for(why):
    """Which choices belong to a doubt."""
    out = ['keep']
    for w in why:
        if w.startswith('not square'):
            out.append('square')
    return out


def backing_mask(L, lab, pm):
    """Fact: outside the part lies the lid, or the sheet placed behind it: plain, and visible along the edge of the
    scan. Returns the pixels with that colour, or None if the edge of the scan is not plain (then the part itself
    runs to the edge). L in 0-100, lab as OpenCV gives it."""
    b = max(2, int(1.5 * pm))
    q = np.dstack([L, lab[:, :, 1] - 128, lab[:, :, 2] - 128])
    strip = np.concatenate([q[:b].reshape(-1, 3), q[-b:].reshape(-1, 3), q[:, :b].reshape(-1, 3), q[:, -b:].reshape(-1, 3)])
    med = np.median(strip, 0)
    if (np.linalg.norm(strip - med, axis=1) < 12).mean() < .7:
        return None
    return np.linalg.norm(q - med, axis=2) < 12, med


def print_outside(raw, facts):
    """Is there clearly print instead of plain light lid between the cut and the image edge (on at least one side, a
    strip of at least 0.3 mm)?"""
    im = cv2.imread(raw, cv2.IMREAD_UNCHANGED)
    if im is None:
        return False
    dpi = facts.get('dpi') or 300.0
    k = min(1.0, 300.0 / dpi); pm = dpi * k / 25.4
    im = cv2.resize(im[:, :, :3], None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else im[:, :, :3]
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[:, :, 0] * 100 / 255; C = np.hypot(lab[:, :, 1] - 128, lab[:, :, 2] - 128)
    lid = (L > 85) & (C < 10)
    back = backing_mask(L, lab, pm)                        # a dark or coloured sheet behind the part is not print either
    if back is not None:
        lid |= back[0]
    x, y, w, h = (facts.get('precise_mm') or facts.get('box_mm'))[:4]
    H, W = lid.shape; m = int(.3 * pm)
    x0, y0, x1, y1 = int(x * pm), int(y * pm), int((x + w) * pm), int((y + h) * pm)
    bands = [lid[y0:y1, :max(0, x0 - 1)], lid[y0:y1, min(W, x1 + 1):], lid[:max(0, y0 - 1), x0:x1], lid[min(H, y1 + 1):, x0:x1]]
    for b in bands:
        if b.size and min(b.shape) >= m and (~b).mean() > .5:
            return True
    return False


def colour_extent(raw, dpi, cut, fmt, part):
    """Fact: everything coloured belongs to the card; the card is never smaller than its coloured area. If the
    coloured area clearly (>= 2 mm) extends beyond the cut and itself fits a size of this packaging, the cut is a
    print border: cut on the coloured area. (Places To Go: yellow frame almost up to the image edge, orange area
    inside it.) White card on white lid: only the print is coloured and it lies inside the cut."""
    import scan_facts as SF
    full = cv2.imread(raw, cv2.IMREAD_UNCHANGED)
    if full is None:
        return None
    if full.ndim == 2:
        full = cv2.cvtColor(full, cv2.COLOR_GRAY2BGR)
    bgr = full[:, :, :3]
    k = min(1.0, 300.0 / dpi)
    small = cv2.resize(bgr, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else bgr
    pm = dpi * k / 25.4
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[:, :, 0] * 100 / 255; C = np.hypot(lab[:, :, 1] - 128, lab[:, :, 2] - 128)
    mask = (C > 18) | (L < 60)                                      # clearly coloured or dark
    back = backing_mask(L, lab, pm)
    if back is not None and back[1][0] < 45 and np.hypot(back[1][1], back[1][2]) < 15:
        mask &= ~back[0]                                            # fact: a dark sheet behind the part is not a card
    mask = mask.astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((max(3, int(pm)),) * 2, np.uint8))
    n, lab_, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n < 2:
        return None
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    pts = cv2.findNonZero((lab_ == big).astype(np.uint8))
    (cx, cy), (rw, rh), ang = cv2.minAreaRect(pts)
    if ang > 45:
        ang -= 90; rw, rh = rh, rw
    wm, hm = rw / pm, rh / pm
    cw, ch = cut.shape[1] / dpi * 25.4, cut.shape[0] / dpi * 25.4
    if not (min(wm, hm) >= min(cw, ch) + 2 and max(wm, hm) >= max(cw, ch) + 2):
        return None
    for f in [fmt] + [x for x in ('cd', 'cd-slimjewel', 'cd-cardsleeve', 'cd-digipak') if x != fmt]:
        spec = SF.SHAPES[f].get(part)
        if spec and spec[0] == 'rect':
            (wl, wh), (hl, hh) = spec[1], spec[2]
            if (wl - 1 <= wm <= wh + 1 and hl - 1 <= hm <= hh + 1) or (wl - 1 <= hm <= wh + 1 and hl - 1 <= wm <= hh + 1):
                break
    else:
        return None
    s = 1 / k                                                        # back to full resolution
    R = cv2.getRotationMatrix2D((cx * s, cy * s), ang, 1.0)
    W, H = int(round(rw * s)), int(round(rh * s))
    R[0, 2] += W / 2 - cx * s; R[1, 2] += H / 2 - cy * s
    out = cv2.warpAffine(full, R, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return out, (wm, hm)


def square_up(img, sides):
    """Decision 'square': the side with the weakest edge evidence moves in."""
    h, w = img.shape[:2]; k = abs(h - w)
    long_sides = ('top', 'bottom') if h > w else ('left', 'right')
    weak = min(long_sides, key=lambda s: sides[s]['cover'])
    sl = {'top': (slice(k, None), slice(None)), 'bottom': (slice(0, h - k), slice(None)),
          'left': (slice(None), slice(k, None)), 'right': (slice(None), slice(0, w - k))}[weak]
    return img[sl], weak


def side_on_label(img, dpi):
    """Side letter as printed on the label (SIDE A / SIDE ONE ...), or None."""
    h, w = img.shape[:2]; r = int(52 / 25.4 * dpi)
    lab = img[max(0, h // 2 - r):h // 2 + r, max(0, w // 2 - r):w // 2 + r, :3]
    s = 1600 / max(lab.shape[:2])
    if s < 1:
        lab = cv2.resize(lab, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    # same safe text recognition as for setting upright (accurate at most 8 s, otherwise fast; it used to wait 4 x 120
    # s, and when it hung the whole side failed: 'only 1 LP done')
    import scan_upright as R
    try:
        out = '\n'.join(l['text'] for l in R.ocr_lines(lab))
    except Exception:
        out = ''
    return side_letter(out)


SIDE_WORDS = {'one': 'a', 'two': 'b', 'three': 'c', 'four': 'd', '1': 'a', '2': 'b', '3': 'c', '4': 'd'}
SIDE_PATTERNS = (r'\b(?:side|kant|seite)\s*([abcd]|one|two|three|four|[1-4])\b',   # SIDE A, Side One, Side 1, Kant A, Seite 2
                 r'\b([abcd])-side\b')                                               # A-Side


def side_letter(text):
    """The side as printed on a label (a-d), or None. Only spellings that really point to a side; a single letter or a
    word from a title does not count."""
    for line in text.splitlines():
        for pattern in SIDE_PATTERNS:
            m = re.search(pattern, line, re.I)
            if m:
                v = m[1].lower(); return SIDE_WORDS.get(v, v)
    return None


STITCH_FILES = ('scan_stitch.py', 'scan_light_columns.py', 'scan_blend.py', 'scan_fields.py', 'scan_memory.py', 'scan_progress.py', 'scan_dpi.py', 'scan_edges.py', 'scan_cutout.py', 'scan_facts.py', 'scan_line_source.py', 'scan_seam_probe.py', 'scan_paper_light.py')


def stitch_key(scans, halved, disc):
    """Key of a stitched image: the scans (name, size, time), the options and the stitching code."""
    import hashlib
    h = hashlib.sha1()
    for f in STITCH_FILES:
        p = os.path.join(HERE, f)
        if os.path.exists(p):
            h.update(open(p, 'rb').read())
    # Duplicate tile names use input indices in the stitch metadata.
    names = [os.path.basename(s) for s in scans]
    for s in (scans if len(set(names)) != len(names) else sorted(scans)):
        st = os.stat(s); h.update(f'{os.path.abspath(s)}|{st.st_size}|{int(st.st_mtime)}'.encode())
    env = '|'.join(os.environ.get(v, '') for v in ('SLEEVE_SEAM_LEVEL', 'SLEEVE_LOCAL_ALIGN', 'SLEEVE_TONE_KEY'))
    if os.environ.get('SLEEVE_LIGHT_COLUMNS'):
        env += '|light-columns:' + hashlib.sha1(open(os.environ['SLEEVE_LIGHT_COLUMNS'], 'rb').read()).hexdigest() + '|no-colour-v2'
    h.update(f'{halved}|{disc}|{env}'.encode())
    return h.hexdigest()


def stitch_cache_get(scans, halved, disc, raw):
    """Fixed test: reuse an earlier stitched image of exactly these scans with exactly this code."""
    d = os.environ.get('SLEEVE_STITCH_CACHE')
    if not d:
        return None
    k = os.path.join(d, stitch_key(scans, halved, disc))
    if not all(os.path.exists(k + x) for x in ('.png', '.png.scans.json', '.log')):
        return None
    shutil.copyfile(k + '.png', raw); shutil.copyfile(k + '.png.scans.json', raw + '.scans.json')
    os.utime(k + '.png')                                   # last used (for cleaning up)
    return subprocess.CompletedProcess([], 0, open(k + '.log').read(), '')


def stitch_cache_put(scans, halved, disc, raw, log):
    d = os.environ.get('SLEEVE_STITCH_CACHE')
    if not d or not os.path.exists(raw + '.scans.json'):
        return
    try:
        os.makedirs(d, exist_ok=True)
        # never fill the disk: only keep it if there is still ample room for the stitching itself
        if shutil.disk_usage(d).free < 8e9 + os.path.getsize(raw):
            return
        k = os.path.join(d, stitch_key(scans, halved, disc))
        shutil.copyfile(raw, k + '.png'); shutil.copyfile(raw + '.scans.json', k + '.png.scans.json'); open(k + '.log', 'w').write(log)
        # stay within the budget: least recently used goes first
        budget = float(os.environ.get('SLEEVE_STITCH_CACHE_GB', '3')) * 1e9
        items = sorted((os.path.getmtime(p), p) for p in (os.path.join(d, f) for f in os.listdir(d)) if p.endswith('.png') and not p.endswith('.scans.json'))
        total = sum(os.path.getsize(p) for _, p in items)
        for _, p in items:
            if total <= budget:
                break
            total -= os.path.getsize(p)
            for x in ('', '.scans.json'):
                try: os.remove(p + x)
                except OSError: pass
            try: os.remove(p[:-4] + '.log')
            except OSError: pass
    except OSError:
        pass                                               # disk full: continue without cache


def dark_sticker_upright(crop, words_path, work):
    """Orientation of a dark sticker from a black-and-white version. Smooth (removes the noise of the gold), local
    threshold (text darker than the ground around it). Returns the scan_upright result if it is GOOD or READABLE
    (readable), otherwise None. Only the orientation counts; the pixels of the sticker stay those of the scan."""
    im = cv2.imread(crop, cv2.IMREAD_UNCHANGED)
    if im is None:
        return None
    bgr = im[:, :, :3].astype(np.float32)
    if im.ndim == 3 and im.shape[2] == 4:
        a_ = im[:, :, 3:4] / 255.0
        ground = np.median(bgr[im[:, :, 3] > 200], axis=0) if (im[:, :, 3] > 200).any() else np.array([128, 128, 128])
        bgr = bgr * a_ + ground * (1 - a_)                 # outside the round corners: the colour of the sticker itself
    grey = cv2.cvtColor(bgr.astype(np.uint8), cv2.COLOR_BGR2GRAY)
    k = max(grey.shape) / 1880.0                           # measured on TA clear / GF pink (1880 px long)
    grey = cv2.GaussianBlur(grey, (0, 0), max(1.0, 3 * k))
    block = int(75 * k) | 1
    bw = cv2.adaptiveThreshold(grey, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, max(15, block), 4)
    bw = cv2.medianBlur(bw, 5)
    bw = cv2.resize(bw, None, fx=.6, fy=.6, interpolation=cv2.INTER_AREA)
    path = os.path.join(work, 'sticker_blackwhite.png')
    cv2.imwrite(path, cv2.cvtColor(bw, cv2.COLOR_GRAY2BGR))   # scan_upright reads three channels
    ro = subprocess.run([PY, os.path.join(HERE, 'scan_upright.py'), path, '--words', words_path], stdout=subprocess.PIPE, text=True)
    try:
        got = json.loads(ro.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return None
    return got if got.get('verdict') in ('GOOD', 'READABLE') else None


def dark_sticker_headings(image, words, work):
    """Check both release headings on separate lines in one rotation only."""
    import scan_vinyl_ocr
    reader = scan_vinyl_ocr.current()
    if not reader or len(words) < 2:
        return None
    def clean(text):
        return ''.join(ch for ch in text.casefold() if ch.isalnum())
    artist, title = map(clean, words[:2])
    if len(artist) < 4 or len(title) < 5 or artist in title or title in artist:
        return None
    gray = cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2GRAY)
    if np.median(gray) > 65:
        return None
    scale = min(1., 1900 / max(gray.shape))
    if scale < 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    smooth = cv2.GaussianBlur(gray, (0, 0), 1.2)
    background = cv2.GaussianBlur(smooth, (0, 0), 15)
    view = np.clip(225 + 12 * (smooth.astype(np.float32) - background), 0, 255).astype(np.uint8)
    path = str(Path(work) / 'sticker_headings.png')
    if not cv2.imwrite(path, view):
        return None
    rows = {str(angle): [] for angle in (0, 90, 180, 270)}
    for row in reader.read(os.path.join(HERE, 'sleeve_ocr'), [path], 8).splitlines():
        fields = row.split('\t', 2)
        if len(fields) == 3 and fields[0] in rows:
            rows[fields[0]].append(fields[2])
    matches = []
    for angle, lines in rows.items():
        pair = next(([a,b] for a in lines for b in lines if a != b and clean(a) == artist
                     and title in clean(b) and len(clean(b)) <= len(title)+2), None)
        if pair:
            matches.append((int(angle), pair))
    return matches[0] if len(matches) == 1 else None


def embossed_sticker_orientation(image, work):
    """Read dark relief on a temporary contrast image, with the optional text reader."""
    from cd_ocr.location import RUNTIME as runtime
    if not os.access(runtime / 'node', os.X_OK) or not (runtime / 'vision-compatible.cjs').is_file():
        return None
    h, w = image.shape[:2]
    if max(h, w) < 400 or max(h, w) < 1.5 * min(h, w):
        return None
    gray = cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2GRAY)
    opaque = image[:, :, 3] >= 240 if image.shape[2] == 4 else np.ones(gray.shape, bool)
    if not np.any(opaque) or np.median(gray[opaque]) > 50:
        return None
    # Keep both the light and shadow of raised letters; the original pixels are only rotated.
    landscape_turn = 90 if h > w else 0
    if landscape_turn:
        gray = cv2.rotate(gray, ROTATE[landscape_turn])
        opaque = cv2.rotate(opaque.astype(np.uint8), ROTATE[landscape_turn]).astype(bool)
    scale = 1890 / gray.shape[1]
    if scale != 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR if scale > 1 else cv2.INTER_AREA)
        opaque = cv2.resize(opaque.astype(np.uint8), (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
    gray = gray.copy()
    gray[~opaque] = round(float(np.median(gray[opaque])))
    smooth = cv2.GaussianBlur(gray, (0, 0), 1.1)
    relief = np.abs(smooth.astype(np.float32) - cv2.GaussianBlur(smooth, (0, 0), 8))
    relief = cv2.morphologyEx(relief, cv2.MORPH_CLOSE, np.ones((3, 4), np.uint8))
    preview = (255 - np.clip(17 * relief, 0, 255)).astype(np.uint8)
    preview[~opaque] = 255
    # Relief can fragment into fine isolated highlights. If one strong line
    # survives, require it again plus a second line at a different scale.
    import time
    deadline = time.monotonic() + 16
    reader = os.path.join(HERE, 'cd_ocr', 'recognize.py')
    first = None
    for scale in (1., 1.3):
        path = str(Path(work) / ('sticker_relief.png' if first is None else 'sticker_relief_large.png'))
        view = preview if first is None else cv2.resize(preview, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        if not cv2.imwrite(path, view):
            return None
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        try:
            read = subprocess.run([PY, reader, path], capture_output=True, text=True, timeout=remaining, check=True)
        except (OSError, subprocess.SubprocessError):
            return None
        choices = {0: {}, 180: {}}
        for line in read.stdout.splitlines():
            try:
                quarter, confidence, text = line.split('\t', 2)
                quarter, confidence = int(quarter), float(confidence)
            except ValueError:
                continue
            words = re.findall(r'[^\W\d_]{4,}', text.casefold())
            if quarter in choices and confidence >= .70 and len(words) >= 2:
                choices[quarter][' '.join(words)] = text
        candidates = [(angle, list(lines.values())) for angle, lines in choices.items()
                      if len(lines) >= 2 and max(len(text.split()) for text in lines.values()) >= 3]
        if len(candidates) == 1:
            angle, lines = candidates[0]
            if first is not None and (choices[180-angle] or not first[angle].keys() & choices[angle].keys()):
                return None
            return (angle + landscape_turn) % 360, lines
        if bool(choices[0]) == bool(choices[180]):
            return None
        first = choices
    return None


def sticker_route(a, decision):
    """Sticker (own scan, the sticker on its plastic sleeve): cut out by facts (scan_sticker.py: frame and edge, or
    circle), straighten on the text (artist and title of the release, or other clearly readable text; a round
    sticker to the degree, like a label), save with transparent corners."""
    os.makedirs(a.work, exist_ok=True)
    crop = os.path.join(a.work, 'sticker_crop.png'); up = os.path.join(a.work, 'sticker_up.png')
    result = {'part': 'sticker', 'scans': a.scans, 'verdict': 'GOOD', 'why': [], 'choices': [], 'decision': decision}
    if len(a.scans) > 1:
        result['why'].append(f'a sticker is one scan; only {os.path.basename(a.scans[0])} was used')
    dpi = scan_resolution(a.scans[0], a.release_dpi) or 0.0
    step('finding the edge of the sticker')
    r = subprocess.run([PY, os.path.join(HERE, 'scan_sticker.py'), a.scans[0], '--out', crop, '--vinyl'] + (['--dpi', str(dpi)] if dpi else []), capture_output=True, text=True)
    try:
        st = json.loads(r.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        st = {'verdict': 'FAILED', 'why': [(r.stderr or 'sticker not found').strip().splitlines()[-1]]}
    if st.get('verdict') == 'FAILED' or not os.path.exists(crop):
        # A small scan (at most 140 mm) that the scanner cropped to the sticker itself: no edge can be found all
        # around, the scan is the sticker (Hotel New York 2023, 00 18: 55 x 86 mm)
        import scan_dpi as _sd
        sz_ = _sd.size_px(a.scans[0])
        if dpi and sz_ and max(sz_) / dpi * 25.4 <= 140:
            from PIL import Image as _Im
            _Im.MAX_IMAGE_PIXELS = None
            with _Im.open(a.scans[0]) as im_:
                cv2.imwrite(crop, cv2.cvtColor(np.asarray(im_.convert('RGB')), cv2.COLOR_RGB2BGR))
            st = {'verdict': 'GOOD', 'why': [], 'shape': 'rectangle'}
            result['applied'] = (f'the scanner cut this scan to the sticker itself ({sz_[0] / dpi * 25.4:.0f} x {sz_[1] / dpi * 25.4:.0f} mm, '
                                 'no edge found inside); not cropped again')
        else:
            result.update(verdict='FAILED', why=st.get('why', ['sticker not found'])); print(json.dumps(result, ensure_ascii=False)); return
    result['why'] += st.get('why', []); result['shape'] = st.get('shape')
    img = cv2.imread(crop, cv2.IMREAD_UNCHANGED)
    words_note = None
    try:
        words = release_words(a.discogs) if a.discogs else []
    except Exception as e:
        words, words_note = [], f'which way is up: the text of the release could not be fetched from Discogs ({e})'
    circle = st.get('shape') == 'circle'
    embossed = headings = None
    if 'rotate' not in decision and decision.get('crop') != 'keep' and st.get('shape') == 'rectangle':
        headings = dark_sticker_headings(img, words, a.work)
        if not headings:
            embossed = embossed_sticker_orientation(img, a.work)
    if decision.get('rotate') in ROTATE or decision.get('rotate') == 0:
        if decision['rotate']:
            img = cv2.rotate(img, ROTATE[decision['rotate']])
        result['applied'] = f'rotated {decision["rotate"]}'
    elif headings or embossed:
        angle, lines = headings or embossed
        if angle:
            img = cv2.rotate(img, ROTATE[angle])
        result['upright'] = {'rotate_clockwise': angle, 'verdict': 'GOOD', 'read_upright': lines}
        result['applied'] = ('upright from the artist and title on a contrast preview' if headings
                             else 'upright from text read in the embossed print')
    else:
        step('reading text to set it upright (macOS text recognition)')
        json.dump(words, open(os.path.join(a.work, 'words.json'), 'w'))
        args = [PY, os.path.join(HERE, 'scan_upright.py'), crop, '--words', os.path.join(a.work, 'words.json'), '--out', up]
        if circle:
            args += ['--disc', '--dpi', str(dpi or 300.0)]
        def read_upright(env=None):
            ro = subprocess.run(args, stdout=subprocess.PIPE, text=True, env=env)
            try:
                return json.loads(ro.stdout.strip().splitlines()[-1])
            except (ValueError, IndexError):
                return {'verdict': 'DOUBT'}
        upright = read_upright()
        import scan_upright as RT
        if upright.get('verdict') not in ('GOOD', 'READABLE') and RT.accurate_is_slow():
            # Fact (TA black sticker, black relief on black): only accurate reading reads that text, fast reading
            # gives nothing. Accurate reading was off because an earlier attempt did not make the 8 s (cold start: 98
            # s, then 0.4 s). Once more, with room to start up.
            try:
                os.remove(RT.SLOW_FLAG)
            except OSError:
                pass
            step('reading text again with accurate recognition (it was starting up)')
            second = read_upright(dict(os.environ, SLEEVE_OCR_ACCURATE_WAIT='120'))
            if second.get('verdict') in ('GOOD', 'READABLE'):
                upright = second
        result['upright'] = {k: upright.get(k) for k in ('rotate_clockwise', 'verdict', 'read_upright')}
        dark = None
        if upright.get('verdict') not in ('GOOD', 'READABLE') and not circle:
            # Dark sticker (black text on dark gold, TA clear / GF pink): Vision does not read the colours. Read once
            # more in a black-and-white version (smooth, local threshold); the orientation found there applies to the
            # real sticker.
            dark = dark_sticker_upright(crop, os.path.join(a.work, 'words.json'), a.work)
            if dark:
                result['upright'] = {k: dark.get(k) for k in ('rotate_clockwise', 'verdict', 'read_upright')}
        if dark:
            if dark['rotate_clockwise'] in ROTATE:
                img = cv2.rotate(img, ROTATE[dark['rotate_clockwise']])
            result['applied'] = 'upright from ' + ('known text of the release' if dark['verdict'] == 'GOOD' else 'readable text') + ' (read in black and white)'
        elif upright.get('verdict') in ('GOOD', 'READABLE') and os.path.exists(up):
            img = cv2.imread(up, cv2.IMREAD_UNCHANGED)
            result['applied'] = 'upright from ' + ('known text of the release' if upright.get('verdict') == 'GOOD' else 'readable text')
        else:
            result['why'].append(words_note or 'which way is up: no text could be read clearly')
    if result['why'] and decision.get('crop') == 'keep':
        result['applied'] = (result.get('applied', '') + ' kept as it is').strip(); result['why'] = []
    if result['why']:
        result['verdict'] = 'DOUBT'; result['choices'] = ['keep'] + (['rotate90', 'rotate180', 'rotate270'] if any(w.startswith('which way is up') for w in result['why']) else [])
    name = None
    if a.discogs and not a.own_names:
        try:
            import scan_name as N
            name = N.release_name(a.discogs, 'sticker', a.variant, a.year)
        except Exception as e:
            result['name_note'] = str(e)
    result['namesApplied'] = bool(name and not a.target)
    name = name or f'{os.path.splitext(os.path.basename(a.scans[0]))[0]}_sticker'
    os.makedirs(a.out, exist_ok=True)
    path = a.target or os.path.join(a.out, name + '.png'); n = 2
    while not a.target and os.path.exists(path) and not a.decision:
        path = os.path.join(a.out, f'{name}_{n}.png'); n += 1
    cv2.imwrite(path, img)
    if dpi:
        try:
            from PIL import Image
            with Image.open(path) as im_:
                im_.load(); im_.save(path, dpi=(dpi, dpi))
        except Exception:
            pass
    result['path'] = path; result['dpi'] = dpi
    result['size_mm'] = [round(img.shape[1] / dpi * 25.4, 1), round(img.shape[0] / dpi * 25.4, 1)] if dpi else None
    for f in (crop, up):
        if os.path.exists(f):
            os.remove(f)
    note_fast_reading(result)
    print(json.dumps(result, ensure_ascii=False))


def scan_background(path):
    """Background of a record scan along the scan edge: 'lid' (the white lid: light and colourless) or 'sheet' (a
    coloured or dark sheet on the record). Option A for translucent vinyl uses a set of each."""
    im = cv2.imread(path, cv2.IMREAD_REDUCED_COLOR_8)
    if im is None:
        im = cv2.imread(path)
        if im is None:
            return 'unknown'
        im = cv2.resize(im, None, fx=.125, fy=.125, interpolation=cv2.INTER_AREA)
    h, w = im.shape[:2]; b = max(3, int(.03 * min(h, w)))
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(np.float32)
    ring = np.concatenate([lab[:b].reshape(-1, 3), lab[-b:].reshape(-1, 3), lab[:, :b].reshape(-1, 3), lab[:, -b:].reshape(-1, 3)])
    # the record itself can lie up to the scan edge: only count the part of the edge that is white and colourless
    white = (ring[:, 0] * 100 / 255 > 80) & (np.hypot(ring[:, 1] - 128, ring[:, 2] - 128) < 10)
    return 'lid' if white.mean() > .25 else 'sheet'


def map_circle(src_raw, dst_raw, circle):
    """Places a circle (X, Y, R in px) of one stitched image on another: same record, so a similarity (shift, rotate,
    scale 1). On matching points (label, grooves), at 1/4."""
    a_ = cv2.imread(src_raw, cv2.IMREAD_REDUCED_GRAYSCALE_4); b_ = cv2.imread(dst_raw, cv2.IMREAD_REDUCED_GRAYSCALE_4)
    if a_ is None or b_ is None:
        return None
    clahe = cv2.createCLAHE(2.0, (8, 8)); sift = cv2.SIFT_create(8000)
    ka, da = sift.detectAndCompute(clahe.apply(a_), None); kb, db = sift.detectAndCompute(clahe.apply(b_), None)
    if da is None or db is None:
        return None
    m = [x[0] for x in cv2.BFMatcher().knnMatch(da, db, k=2) if len(x) == 2 and x[0].distance < .75 * x[1].distance]
    if len(m) < 30:
        return None
    M, inl = cv2.estimateAffinePartial2D(np.float32([ka[x.queryIdx].pt for x in m]), np.float32([kb[x.trainIdx].pt for x in m]),
                                         method=cv2.RANSAC, ransacReprojThreshold=1.5, maxIters=5000, confidence=.999)
    if M is None or int(inl.sum()) < 30 or abs(float(np.hypot(M[0, 0], M[1, 0])) - 1) > .01:
        return None
    X, Y, R = circle
    x2, y2 = M @ np.array([X / 4, Y / 4, 1.0])
    return [float(x2 * 4), float(y2 * 4), float(R * np.hypot(M[0, 0], M[1, 0]))]


def stitch_covers_circle(path, circle):
    """Check that the measured disc is present in the stitched source pixels."""
    from PIL import Image

    with Image.open(path) as image:
        width, height = image.size
        scale = min(1., 1024 / max(width, height))
        size = (round(width * scale), round(height * scale))
        alpha = (np.asarray(image.getchannel('A').resize(size, Image.Resampling.NEAREST))
                 if 'A' in image.getbands() else np.full(size[::-1], 255, np.uint8))
    x, y, radius = (value * scale for value in circle)
    if min(x, y, size[0] - x, size[1] - y) < .99 * radius:
        return False
    yy, xx = np.ogrid[:size[1], :size[0]]
    inside = (xx - x)**2 + (yy - y)**2 < (.99 * radius)**2
    return bool(inside.any() and np.mean(alpha[inside] < 128) < .001)


def corroborate_spindle_arcs(arcs, dpi):
    """Use a circle only when registered arcs from several TIFFs agree."""
    if len(arcs) < 3:
        return {}
    px_mm = dpi/25.4
    _, anchor, _, _ = arcs[0]
    agreeing = [row for row in arcs if np.hypot(*(row[1][:2]-anchor[:2])) <= .18*px_mm
                and abs(row[1][2]-anchor[2]) <= .075*px_mm]
    if len(agreeing) < 3 or len(agreeing)*2 <= len(arcs):
        return {}
    x, y, radius = np.median([row[1] for row in agreeing], axis=0)
    if np.ptp([row[1][2] for row in agreeing]) > .10*px_mm:
        return {}
    support = np.zeros(36, np.int32)
    for _, _, points, _ in agreeing:
        dx, dy = (points-[x,y]).T
        on_circle = np.abs(np.hypot(dx,dy)-radius) <= .17*px_mm
        bins = np.floor(np.arctan2(dy[on_circle],dx[on_circle]) * (18/np.pi)).astype(int) % len(support)
        support += np.bincount(bins,minlength=len(support)) >= 5
    coverage = float(np.mean(support > 0))
    if coverage < .72 or np.mean(support >= 2) < .55:
        return {}
    source, _, _, _ = agreeing[0]
    return {'source_spindle':[float(x),float(y),float(radius),coverage],
            'spindle_source':source, 'spindle_arc_sources':[row[0] for row in agreeing],
            'spindle_registration_points':min(row[3] for row in agreeing[1:])}


def pale_spindle_rim(raw, circle, ppm):
    """Refine a short arc fit only where a light crescent is enclosed by a visible lip."""
    x,y,r,confidence=circle
    if ppm<12 or r/ppm>3.74 or confidence>.92:
        return None
    angles=np.arange(360)*np.pi/180
    uv=np.column_stack([np.cos(angles),np.sin(angles)])
    span=round(.55*ppm)
    steps=np.arange(-span,span+1)
    xy=np.float32([x,y])+uv[:,None,:]*(r+steps[:,None])
    band=cv2.remap(raw,np.float32(xy),None,cv2.INTER_LINEAR).astype(float)
    g=band[:,:,1]
    if np.percentile(g[:,-3:],10)<170:
        return None
    # A narrow, dark trough between the bright scanner bed and pale paper.
    i=g[:,span-1:span+round(.36*ppm)].argmin(axis=1)+span-1
    low=g[np.arange(len(g)),i]
    outer=np.median(g[:,-3:],axis=1)
    rim=(outer-low>14)&(outer>165)&(i<span+round(.36*ppm)-1)
    light=(g[:,span]>205)&(g[:,span]-low>12)&(i>span+1)&rim
    if light.sum()<24 or rim.sum()<275 or np.min(rim.reshape(8,-1).sum(axis=1))<10:
        return None
    design=np.column_stack([uv,np.ones(len(angles))])
    use=rim
    for _ in range(3):
        model=np.linalg.lstsq(design[use],steps[i[use]],rcond=None)[0]
        use=rim&(abs(design@model-steps[i])<.095*ppm)
    dx,dy,dr=model
    if (use.sum()<250 or np.hypot(dx,dy)>.14*ppm or not .055*ppm<dr<.23*ppm
            or (r+dr)/ppm>3.98 or np.mean((design@model)[light]>1)<.9):
        return None
    return [float(x+dx),float(y+dy),float(r+dr),confidence]


def registered_outer_lip(raw,circle,ppm):
    """Reject a short inner arc only with a complete, independently observed paper lip."""
    x,y,r,conf=circle
    if ppm<12 or r/ppm>=3.55 or min(x,y,raw.shape[1]-x,raw.shape[0]-y)<5*ppm:
        return None
    angles=np.arange(360)*np.pi/180
    uv=np.column_stack([np.cos(angles),np.sin(angles)])
    steps=np.arange(round(2.8*ppm),round(4.7*ppm))
    xy=np.float32([x,y])+uv[:,None,:]*steps[:,None]
    g=cv2.remap(raw,np.float32(xy),None,cv2.INTER_LINEAR).astype(float)[:,:,1]
    outer=np.median(g[:,-4:],axis=1)
    diff=g[:,4:]-g[:,:-4]
    i=diff.argmax(axis=1)
    rim=(outer>175)&(diff.max(axis=1)>22)
    pts=uv*(steps[i]+2)[:,None]
    use=rim
    for cut in [.22,.14,.10,.08,.08]:
        if use.sum()<280 or min(use.reshape(8,45).sum(axis=1))<18:
            return None
        mat=np.column_stack([2*pts,np.ones(360)])
        a,b,s=np.linalg.lstsq(mat[use],(pts**2).sum(axis=1)[use],rcond=None)[0]
        rad=np.sqrt(s+a*a+b*b)
        use=rim&(abs(np.linalg.norm(pts-[a,b],axis=1)-rad)<cut*ppm)
    if (use.sum()>=280 and min(use.reshape(8,45).sum(axis=1))>=18
                    and 3.55<rad/ppm<4.02 and np.hypot(a,b)<.4*ppm
                    and .13*ppm<rad-r<.65*ppm and rad-r>np.hypot(a,b)):
        return [float(x+a),float(y+b),float(rad),conf]
    return None


def refine_registered_rim(result,path,dpi):
    if not result or not path or len(result.get('spindle_arc_sources',()))<3:
        return result
    raw=cv2.imread(str(path),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
    if raw is not None:
        refined=registered_outer_lip(raw,result['source_spindle'],dpi/25.4) or pale_spindle_rim(raw,result['source_spindle'],dpi/25.4)
        if refined:
            result=dict(result,source_spindle=refined)
    return result


def spindle_from_other_label(image, facts, dpi, candidates, *, target_path=None):
    """Transfer an observed spindle through the print of the same label."""
    from scan_discogs import matches

    def preview(label):
        factor = min(1., 1200 / max(label.shape[:2]))
        small = cv2.resize(label[:, :, :3], None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
        # Match paper details around the opening, independent of the trial alpha edge.
        grey = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        cv2.circle(grey, (grey.shape[1]//2, grey.shape[0]//2), round(min(grey.shape)*.075),
                   int(np.median(grey)), -1)
        return cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR), factor

    if not facts.get('source_bounds'):
        return {}
    target, target_scale = preview(image)
    left, top = facts['source_bounds'][:2]
    measured = []
    target_arc = facts.get('spindle_arc')
    arcs = []
    if target_path and target_arc:
        arcs.append((os.path.basename(target_path), np.asarray(target_arc['circle']),
                     np.asarray(target_arc['points']), 0))
    for path, donor, evidence, donor_dpi in candidates:
        spindle = evidence.get('source_spindle')
        arc = evidence.get('spindle_arc') if arcs else None
        if spindle is None and arc is None:
            continue
        source, source_scale = preview(donor)
        found = matches(source, [target], with_coverage=True)
        if not found:
            continue
        points, _, transform, coverage = found[0]
        source_left, source_top = evidence['source_bounds'][:2]
        scale = np.hypot(*transform[:, 0]) * source_scale / target_scale
        physical_scale = dpi / donor_dpi
        if points < 100 or coverage < .18 or abs(scale / physical_scale - 1.) > .012:
            continue
        if arc is not None:
            cx,cy,radius = arc['circle']
            offset = np.array([source_left,source_top])
            def register(positions):
                return ((np.asarray(positions)-offset)*source_scale @ transform[:,:2].T
                        + transform[:,2])/target_scale + [left,top]
            x,y = register([cx,cy])
            arcs.append((os.path.basename(path),np.array([x,y,radius*physical_scale]),
                         register(arc['points']),points))
        if spindle is None:
            continue
        x, y, radius, confidence = spindle
        x, y = (transform @ np.array([(x-source_left)*source_scale, (y-source_top)*source_scale, 1.])) / target_scale
        if np.hypot(x-image.shape[1]/2, y-image.shape[0]/2) > 2.5*dpi/25.4:
            continue
        measured.append((confidence, points, os.path.basename(path),
                         [float(x+left), float(y+top), float(radius*physical_scale), confidence]))
    if not measured:
        return refine_registered_rim(corroborate_spindle_arcs(arcs,dpi),target_path,dpi)
    middle = np.median([row[3][:3] for row in measured], axis=0)
    agreeing = [row for row in measured if abs(row[3][2]-middle[2]) <= .09*dpi/25.4
                and np.hypot(row[3][0]-middle[0], row[3][1]-middle[1]) <= .35*dpi/25.4]
    if len(agreeing)*2 <= len(measured):
        return {}
    _, points, path, spindle = max(agreeing, key=lambda row: (row[0], row[1]))
    return {'source_spindle': spindle, 'spindle_source': path, 'spindle_registration_points': points}


def spindle_from_raw_overlaps(path, dpi, facts, scans, release_dpi):
    """Use registered partial label scans when only one scan shows the whole label."""
    from scan_label import spindle_arc
    from scan_spindle_overlap import confirmed_opening

    anchor = facts.get('spindle_arc')
    ellipse = facts.get('source_label_ellipse')
    if len(set(scans)-{path}) < 2 or not (anchor or ellipse and facts.get('edge_coverage', 0) >= .8):
        return {}

    def prepare(filename):
        raw = cv2.imread(str(filename), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if raw is None:
            return None, None, None, None
        scale = min(1., 2800/max(raw.shape[:2]))
        preview = cv2.resize(raw, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        points, features = sift.detectAndCompute(cv2.cvtColor(preview, cv2.COLOR_BGR2GRAY), None)
        return raw, scale, points, features

    sift = cv2.SIFT_create(nfeatures=4200)
    matcher = cv2.BFMatcher()
    raw, scale, points, descriptors = prepare(path)
    if descriptors is None:
        return {}
    origin = np.asarray(anchor['circle'][:2] if anchor else ellipse[:2], dtype=float)
    arcs = [(os.path.basename(path), np.asarray(anchor['circle']), np.asarray(anchor['points']), 0)] if anchor else []
    width = int(round(12.2*dpi/25.4))
    half = (width-1)/2
    registered = []

    def add_tile(image, transform, name):
        centre = transform[:, :2] @ origin + transform[:, 2]
        dx, dy = half * np.sum(np.abs(transform[:, :2]), axis=1)
        h, w = image.shape[:2]
        x, y = centre
        if not (dx <= x < w-dx and dy <= y < h-dy):
            return
        local = transform.copy()
        local[:, 2] = centre - transform[:, :2] @ [half, half]
        pixels = cv2.warpAffine(image, local, (width, width), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)
        registered.append((os.path.basename(name), cv2.cvtColor(pixels, cv2.COLOR_BGR2LAB)))

    add_tile(raw, np.eye(2, 3), path)
    del raw
    for donor in dict.fromkeys(scans):
        if donor == path:
            continue
        donor_dpi = scan_resolution(donor, release_dpi)
        if not donor_dpi:
            continue
        raw, donor_scale, donor_points, features = prepare(donor)
        if features is None:
            continue
        matches = [a for pair in matcher.knnMatch(descriptors, features, k=2) if len(pair) == 2
                   for a, b in [pair] if a.distance < .72*b.distance]
        if len(matches) < 100:
            continue
        ref_xy = np.float32([points[m.queryIdx].pt for m in matches])/scale
        copy_xy = np.float32([donor_points[m.trainIdx].pt for m in matches])/donor_scale
        matrix, inliers = cv2.estimateAffinePartial2D(ref_xy, copy_xy, method=cv2.RANSAC,
                                                      ransacReprojThreshold=.17*donor_dpi/25.4)
        if matrix is None or inliers is None:
            continue
        inlier_count = int(inliers.sum())
        physical_scale = donor_dpi/dpi
        if inlier_count < 100 or abs(np.hypot(*matrix[:, 0])/physical_scale-1.) > .012:
            continue
        centre = matrix[:, :2] @ origin + matrix[:, 2]
        # Evidence must span the hole, not merely match a piece of distant artwork.
        area = cv2.convexHull(copy_xy[inliers.ravel() > 0])
        if cv2.pointPolygonTest(area, tuple(map(float, centre)), True) < -.5*donor_dpi/25.4:
            continue
        add_tile(raw, matrix, donor)
        arc = spindle_arc(raw, centre, donor_dpi/25.4)
        if arc is None:
            continue
        inv = cv2.invertAffineTransform(matrix)
        x, y, radius = arc['circle']
        xy = inv[:, :2] @ [x, y] + inv[:, 2]
        samples = np.asarray(arc['points']) @ inv[:, :2].T + inv[:, 2]
        arcs.append((os.path.basename(donor), np.r_[xy,radius/physical_scale], samples, inlier_count))
    measured = corroborate_spindle_arcs(arcs, dpi)
    if measured:
        return refine_registered_rim(measured,path,dpi)
    tiles = [tile for _, tile in registered]
    joint = confirmed_opening(tiles, dpi)
    if not joint:
        from scan_spindle_contour import circular_bore
        joint = circular_bore(tiles, dpi)
    if not joint:
        from scan_spindle_dark import confirmed_dark_bore
        joint = confirmed_dark_bore(tiles, dpi)
    if not joint and anchor and facts.get('edge_coverage', 0) >= .8 and not facts.get('why'):
        from scan_spindle_overlap import corroborate_visible_rim
        joint = corroborate_visible_rim(tiles, dpi, facts.get('hole_mm'))
    if not joint:
        return {}
    x_mm, y_mm, radius_mm, coverage = joint
    x, y = origin + np.array([x_mm, y_mm])*dpi/25.4
    return {'source_spindle':[float(x), float(y), float(radius_mm*dpi/25.4), float(coverage)],
            'spindle_source':os.path.basename(path), 'spindle_arc_sources':[name for name, _ in registered]}


def sharpest_label(scans, release_dpi):
    """All vinyl: which scan of this side has the sharpest complete label. Per scan, scan_label.extract cuts out the
    label (own edge and hole measured); a weak edge on one side (doubt) is allowed. Sharpness = Laplace variance
    within 40 mm of the label centre, after stretching the tone (so only sharpness counts). Returns (path, label
    RGBA, facts, dpi, scores) or None."""
    import scan_label
    cands = []
    for f in scans:
        dpi = scan_resolution(f, release_dpi)
        if not dpi:
            continue
        try:
            lab, facts = scan_label.extract(f, dpi, vinyl=True)
        except Exception:
            continue
        if lab is None or not facts.get('diameter_mm'):
            continue
        al = lab[..., 3] == 255
        g = cv2.cvtColor(lab[..., :3], cv2.COLOR_BGR2GRAY).astype(np.float32)
        lo, hi = np.percentile(g[al], [5, 99.5])
        # fixed area (radius 40 mm around the label centre): the measured size differs per scan (92 or 100 mm: inner
        # ring or outer edge), and more edge text would otherwise count as 'sharper'
        hh, ww = al.shape
        yy, xx = np.ogrid[:hh, :ww]
        core = (np.hypot(xx - ww / 2, yy - hh / 2) < 40 * dpi / 25.4) & (cv2.erode(al.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)
        sc = float(cv2.Laplacian(((g - lo) / max(hi - lo, 1) * 100).astype(np.float32), cv2.CV_32F)[core].var())
        cands.append((sc, f, lab, facts, dpi))
    if not cands:
        return None
    scores = [(os.path.basename(c[1]), round(c[0], 1), c[3]['diameter_mm']) for c in cands]
    sc, f, lab, facts, dpi = max(cands, key=lambda c: c[0])
    if not facts.get('source_spindle'):
        facts.update(spindle_from_other_label(lab, facts, dpi,
                                              (c[1:] for c in cands if c[1] != f),target_path=f))
    if not facts.get('source_spindle'):
        facts.update(spindle_from_raw_overlaps(f, dpi, facts, scans, release_dpi))
    return f, lab, facts, dpi, scores, [c[1] for c in cands if c[1] != f]   # the other complete labels: for compose_label


_COMPOSED = {}


def compose_label(piece, centre, others, dpi):
    """Composes the label from the sharpest scan per spot (GF magenta A, 20 Nov: in label scan 0010 the edge text at
    the top right was smeared sideways, in 0002 it was 1.5-3x sharper there; elsewhere the other way round).
    
    - Base and dimensions: the label scan (piece). Every other scan with a complete label: first aligned by
    similarity (SIFT inside the label), then locally: the label was not equally flat in every scan, up to 6 px
    difference at the edge. Phase correlation on a grid (every 2.5 mm, window 8 mm), outliers removed, smooth field
    (sigma 3 mm). Checked on a shifted grid; a scan that is not within 0.6 px (median) afterwards does not take
    part.
    - Tone locally (per channel, 3 mm) to that of the label scan; per spot the sharpest scan (Laplace after tone
    stretch, sigma 3 mm; the label scan keeps it unless another is 1.5x sharper), transition 2 mm, 4 mm at the edge
    of another scan. Only between 9 mm from the centre (hole and spindle stay from the label scan) and 1 mm inside
    the label edge: the edge itself and the vinyl stay exactly as the label scan shows them, so the edge logic of
    paste_label does not change.
    - No gain (edge text per 30 degrees nowhere 1.2x sharper, or below 0.93x somewhere) or no usable scan: piece
    unchanged.
    Returns (piece, text)."""
    import scan_label
    from scan_stitch import open_srgb
    pm = dpi / 25.4; q = 4
    cx, cy, sr = centre
    H, W = piece.shape[:2]
    yy, xx = np.ogrid[:H, :W]
    dist = np.hypot(xx - cx, yy - cy)
    # outer edge of the label in the label scan (label_boundary sometimes finds a printed inner ring: GF magenta A 92
    # mm)
    r_edge = sr
    r_out = float(scan_label.outer_material_boundary(piece, cx, cy, sr, pm))
    if r_out > sr + .5 * pm:
        col = lambda m: np.median(piece[m].astype(np.float64), 0)
        band = col((dist > sr + .3 * pm) & (dist < r_out - .3 * pm))
        if np.linalg.norm(band - col((dist > .6 * sr) & (dist < .85 * sr))) < np.linalg.norm(band - col((dist > r_out + 1 * pm) & (dist < r_out + 3 * pm))):
            r_edge = r_out
    sift = cv2.SIFT_create(8000); clahe = cv2.createCLAHE(2.0, (8, 8))
    grey = lambda x: clahe.apply(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY))
    pmask = ((dist < .95 * r_edge) * 255).astype(np.uint8)
    kb, db = sift.detectAndCompute(grey(piece), pmask)
    soft = lambda x: cv2.GaussianBlur(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.5)
    base_s = soft(piece)
    P = int(round(4 * pm))
    hw = cv2.createHanningWindow((2 * P, 2 * P), cv2.CV_32F)
    def shifts(img, cov, step, off):
        g = soft(img); pts = []; sh = []
        for y in range(P + off, H - P, step):
            for x in range(P + off, W - P, step):
                r = math.hypot(x - cx, y - cy)
                if r < 9 * pm or r > r_edge - .5 * pm or not cov[y - P:y + P, x - P:x + P].all():
                    continue
                pb = base_s[y - P:y + P, x - P:x + P]
                if pb.std() < 6:
                    continue
                # copies: phaseCorrelate (OpenCV 5.0) damaged the window after a first round, then 0 hits
                (dx, dy), resp = cv2.phaseCorrelate(pb.copy(), g[y - P:y + P, x - P:x + P].copy(), hw.copy())
                if resp > .15 and abs(dx) < 10 and abs(dy) < 10:
                    pts.append((x, y)); sh.append((dx, dy))
        return np.array(pts, np.float32).reshape(-1, 2), np.array(sh, np.float32).reshape(-1, 2)
    step = int(round(2.5 * pm))
    gy, gx = np.mgrid[0:H:16, 0:W:16].astype(np.float32)
    fy, fx = np.mgrid[:H, :W].astype(np.float32)
    used = [('labelscan', piece.astype(np.float32), np.ones((H, W), bool))]
    notes = []
    for path in others:
        name = os.path.basename(path)
        try:
            with open_srgb(path) as s:
                src = cv2.cvtColor(np.asarray(s), cv2.COLOR_RGB2BGR)
            f = scan_label.label_boundary(cv2.resize(src, None, fx=1/q, fy=1/q, interpolation=cv2.INTER_AREA), pm / q, vinyl=True)
            if f is None:
                notes.append(f'{name}: no label edge'); continue
            if os.environ.get('SLEEVE_LIGHT_COLUMNS'):
                import scan_light_columns
                scan_light_columns.apply(src, scan_light_columns.load_profile(os.environ['SLEEVE_LIGHT_COLUMNS']))
            ox, oy, orr = f[1] * q, f[2] * q, f[3] * q; m = int(orr + 8 * pm)
            a0, b0 = max(0, int(ox) - m), max(0, int(oy) - m)
            O = src[b0:int(oy) + m, a0:int(ox) + m].copy(); src = None
            om = np.zeros(O.shape[:2], np.uint8); cv2.circle(om, (int(ox - a0), int(oy - b0)), int(.95 * orr), 255, -1)
            ko, do = sift.detectAndCompute(grey(O), om)
            if do is None or db is None:
                notes.append(f'{name}: no match'); continue
            mm = [x[0] for x in cv2.BFMatcher().knnMatch(do, db, k=2) if len(x) == 2 and x[0].distance < .75 * x[1].distance]
            if len(mm) < 20:
                notes.append(f'{name}: no match'); continue
            T, inl = cv2.estimateAffinePartial2D(np.float32([ko[x.queryIdx].pt for x in mm]), np.float32([kb[x.trainIdx].pt for x in mm]),
                                                 method=cv2.RANSAC, ransacReprojThreshold=1.5, maxIters=5000, confidence=.999)
            if T is None or int(inl.sum()) < 50 or abs(float(np.hypot(T[0, 0], T[1, 0])) - 1) > .01:
                notes.append(f'{name}: not aligned'); continue
            V = cv2.warpAffine(O, T, (W, H), flags=cv2.INTER_LANCZOS4)
            cov = cv2.warpAffine(np.full(O.shape[:2], 255, np.uint8), T, (W, H), flags=cv2.INTER_NEAREST) == 255; O = None
            pts, sh = shifts(V, cov, step, 0)
            if len(pts) < 40:
                notes.append(f'{name}: too little structure to align'); continue
            keep = np.array([np.hypot(*(sh[i] - np.median(sh[np.hypot(*(pts - pts[i]).T) < 4 * pm], 0))) <= 1.0 for i in range(len(pts))])
            pts, sh = pts[keep], sh[keep]
            s2 = 2 * (3 * pm) ** 2
            F = np.zeros(gx.shape + (2,), np.float32); Wt = np.zeros(gx.shape, np.float32)
            for (x, y), (dx, dy) in zip(pts, sh):
                w_ = np.exp(-((gx - x) ** 2 + (gy - y) ** 2) / s2); F[..., 0] += w_ * dx; F[..., 1] += w_ * dy; Wt += w_
            F /= np.maximum(Wt, 1e-6)[..., None]
            F = cv2.resize(F, (W, H), interpolation=cv2.INTER_LINEAR)
            V = cv2.remap(V, fx + F[..., 0], fy + F[..., 1], cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT)
            cov = cv2.remap(cov.astype(np.uint8) * 255, fx + F[..., 0], fy + F[..., 1], cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT) == 255
            cov = cv2.erode(cov.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
            p2, s2_ = shifts(V, cov, step, step // 2)
            rest = float(np.median(np.hypot(*s2_.T))) if len(p2) >= 20 else 99.
            if rest > .6:
                notes.append(f'{name}: lies {rest:.2f} px off after local alignment, not used'); continue
            # tone locally (per channel, sigma 3 mm) to that of the label scan: one factor for the whole label showed
            # a seam where the scans were exposed differently (Together Alone clear A: darker area next to the edge
            # text)
            v = V.astype(np.float32); V = None
            cw = (cov & (dist < r_edge - .5 * pm)).astype(np.float32)
            blur = lambda x: cv2.GaussianBlur(x, (0, 0), 3 * pm)
            den = np.maximum(blur(cw), 1e-3)
            for ch in range(3):
                ratio = (blur(piece[..., ch].astype(np.float32) * cw) / den + 1) / (blur(v[..., ch] * cw) / den + 1)
                v[..., ch] *= np.clip(ratio, .7, 1.4)
            used.append((name, v, cov))
            notes.append(f'{name}: local shift up to {float(np.abs(F[cov]).max()):.1f} px, {rest:.2f} px after')
        except Exception as e:                           # never let the label fail because of an extra scan
            notes.append(f'{name}: skipped ({e})')
    if len(used) == 1:
        return piece, 'label from one scan (' + '; '.join(notes) + ')' if notes else 'label from one scan'
    lab = dist < r_edge - .5 * pm
    rim = (dist > r_edge - 6 * pm) & (dist < r_edge - 1 * pm)
    sharp = []
    for _, v, cov in used:
        g = cv2.cvtColor(np.clip(v, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
        lo, hi = np.percentile(g[lab & cov], [5, 99.5])
        L = cv2.Laplacian(((g - lo) / max(hi - lo, 1) * 100).astype(np.float32), cv2.CV_32F) ** 2
        sharp.append(cv2.GaussianBlur(L, (0, 0), 3 * pm) * cov)
    # one scan per spot (no average: mixing two equally sharp scans averages out noise and a remaining difference of
    # 0.3 px, and cost sharpness); the label scan keeps it unless another is 1.5x sharper there. Soft transition over
    # 0.5 mm.
    S = np.stack(sharp); S[0] *= 1.5
    pick = S.argmax(0)
    # transition 2 mm, and at the edge of another scan (where that scan ends) go back to the label scan over 4 mm: a
    # sharper scan also shows the paper structure sharper; with 0.5 mm there was a straight seam (Together Alone clear
    # A). The transition lies completely inside the piece of the other scan (0 at the border, full 2 mm further): a
    # transition across the border mixed in the blurrier scan where the label scan was sharper (edge text 0.83x there)
    Wt = np.zeros((len(used), H, W), np.float32)
    for i in range(1, len(used)):
        Wt[i] = np.clip(2 * cv2.GaussianBlur((pick == i).astype(np.float32), (0, 0), 2 * pm) - 1, 0, 1)
    for i in range(1, len(used)):
        edge_d = cv2.distanceTransform(used[i][2].astype(np.uint8), cv2.DIST_L2, 5)
        Wt[i] *= np.clip(edge_d / (4 * pm), 0, 1)
    Wt[0] = np.clip(1 - Wt[1:].sum(0), 0, 1)
    region = (np.clip((dist - 9 * pm) / pm, 0, 1) * np.clip((r_edge - 1.0 * pm - dist) / (.5 * pm), 0, 1)).astype(np.float32)
    mix = sum(Wt[i][..., None] * u[1] for i, u in enumerate(used))
    out = np.clip(mix * region[..., None] + piece.astype(np.float32) * (1 - region[..., None]), 0, 255).astype(np.uint8)
    # gain per 30 degrees of edge text (one number over the whole edge averaged gain in one place against noise
    # elsewhere)
    ang = (np.degrees(np.arctan2(yy - cy, xx - cx)) + 360) % 360
    def rim_sharp(img):
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        lo, hi = np.percentile(g[lab], [5, 99.5])
        L = cv2.Laplacian(((g - lo) / max(hi - lo, 1) * 100).astype(np.float32), cv2.CV_32F)
        return np.array([L[rim & (ang >= a) & (ang < a + 30)].var() for a in range(0, 360, 30)])
    ratio = rim_sharp(out) / np.maximum(rim_sharp(piece), 1e-6)
    share = ', '.join(f'{u[0]} {100 * float(Wt[i][lab & (region > 0)].mean()):.0f}%' for i, u in enumerate(used))
    if ratio.max() < 1.2 or ratio.min() < .93:
        return piece, f'label from one scan (combining: rim text {ratio.min():.2f}-{ratio.max():.2f}x per 30 degrees, not enough; ' + '; '.join(notes) + ')'
    return out, f'label combined from the sharpest scan per spot ({share}; rim text up to {ratio.max():.2f}x sharper, nowhere below {ratio.min():.2f}x; ' + '; '.join(notes) + ')'


def _rim_offset(t):
    """Unit displacement with a short easing at both ends, constant slope between."""
    t = np.clip(t, 0., 1.)
    return np.where(t < .1, 5*t*t, np.where(t > .9, .9 - 5*(1-t)**2, t - .05)) / .9


def _rim_shadow_inset(crop, aligned, paper, centre, radius, pm, gain):
    """Measure a dark fringe in the label scan absent from the merged record.

    Return the extra sampling depth per direction in pixels. The paper mask
    and the output geometry stay fixed. Require light vinyl in both views,
    agreement inside the paper and a sustained dip only in the label scan.
    """
    cx, cy = centre
    angles = 1440
    phi = (np.arange(angles) * (2*np.pi / angles))[:, None]
    def sample(img, r):
        mx = (cx + np.cos(phi) * r).astype(np.float32)
        my = (cy + np.sin(phi) * r).astype(np.float32)
        return cv2.remap(img, mx, my, cv2.INTER_LINEAR)
    offsets = np.linspace(-.9, .9, 73) * pm
    mask = sample(paper, radius + offsets)
    valid = (mask[:, 0] > 240) & (mask[:, -1] < 15)
    edge = radius + offsets[np.argmax(mask < 128, axis=1), None]
    delta = np.linspace(-.8, 1.8, 105)
    r = edge + delta * pm
    native = (sample(aligned, r) * gain).mean(2)
    record = sample(crop, r)
    valid &= (record[:, :, 3] == 255).all(axis=1)
    def smooth(v):
        return cv2.GaussianBlur(np.pad(v, ((6, 6), (0, 0)), mode='wrap'),
                                (3, 11), .65, sigmaY=1.6)[6:-6]
    native = smooth(native)
    merged = smooth(record[:, :, :3].mean(2))
    inner = (delta >= -.75) & (delta <= -.5)
    level = np.median(native[:, inner], axis=1)
    valid &= (level > 24) & (np.abs(level - np.median(merged[:, inner], axis=1)) < 10)
    valid &= np.ptp(native[:, inner], axis=1) < 18
    for view in (native, merged):
        valid &= np.median(view[:, delta > 1.3], axis=1) > level + 30
    band = (delta >= -.45) & (delta <= .025)
    dip = ((native[:, band] < level[:, None] - np.maximum(9, .15*level[:, None]))
           & (merged[:, band] > level[:, None] - 6))
    # A thin printed border visible in both views is not a shadow.
    valid &= np.min(merged[:, (delta >= -.5) & (delta <= .15)], axis=1) > level - 9
    valid &= dip.sum(axis=1) >= 2
    depth = np.where(valid, .1 - delta[band][dip.argmax(axis=1)], 0.)
    # Isolated marks or letter strokes cannot establish a shadow arc.
    depth = np.median(np.lib.stride_tricks.sliding_window_view(
        np.pad(depth, 5, mode='wrap'), 11), axis=1)
    return np.convolve(np.pad(depth, 6, mode='wrap'), np.ones(13)/13, mode='valid') * pm


def expand_label_rim(crop, aligned, cover, paper, centre, radius, pm, gain):
    """Extend the measured outer edge by 1 mm. Never resample the label centre.

    Work in registered coordinates. Within the outer 1.5 mm of paper, start the
    displacement at zero with zero slope. Reach 1 mm at the new edge.
    The inverse mapping remains monotone (minimum derivative 5/9).
    """
    cx, cy = centre
    if not (pm > 0 and radius > 10 * pm):
        raise ValueError('invalid label scale')
    yy, xx = np.ogrid[:crop.shape[0], :crop.shape[1]]
    distance = np.hypot(xx - cx, yy - cy)
    # Allow for an elliptical paper mask, but never touch an inner ring.
    y, x = np.nonzero((distance > radius - 1.5 * pm) & (distance < radius + 2 * pm)
                      & (crop[..., 3] != 0))
    if not len(x):
        raise ValueError('paper edge outside the record')
    r = distance[y, x]
    t = (r - radius + 1.5 * pm) / (2.5 * pm)
    shift = pm * _rim_offset(t) / r
    inset = _rim_shadow_inset(crop, aligned, paper, centre, radius, pm, gain)
    if inset.any():
        phase = np.arctan2(y - cy, x - cx) * len(inset) / (2 * np.pi)
        # Interpolate rather than jumping at sector boundaries. Move only
        # the colour samples inward. Alpha still follows the measured edge.
        shift_rgb = shift + np.interp(phase, np.arange(len(inset)), inset,
                                      period=len(inset)) * _rim_offset(t) / r
    else:
        shift_rgb = None
    # Keep both dimensions of remap below OpenCV's signed short limit.
    changed = False
    for start in range(0, len(x), 24000):
        sl = slice(start, start + 24000)
        ix, iy = x[sl], y[sl]
        mx = (ix - (ix - cx) * shift[sl]).astype(np.float32)[:, None]
        my = (iy - (iy - cy) * shift[sl]).astype(np.float32)[:, None]
        alpha = cv2.remap(paper, mx, my, cv2.INTER_LINEAR)[:, 0] / 255.
        valid = (alpha > 0) & cover[iy, ix]
        if not valid.any():
            continue
        if shift_rgb is not None:
            mx = (ix - (ix - cx) * shift_rgb[sl]).astype(np.float32)[:, None]
            my = (iy - (iy - cy) * shift_rgb[sl]).astype(np.float32)[:, None]
        rgb = cv2.remap(aligned, mx, my, cv2.INTER_LANCZOS4)[:, 0][valid]
        ix, iy = ix[valid], iy[valid]
        weight = alpha[valid, None]
        crop[iy, ix, :3] = np.clip(rgb * gain * weight + crop[iy, ix, :3] * (1 - weight), 0, 255)
        changed |= bool(np.any(distance[iy, ix] > radius + .5 * pm))
    return changed


def paste_label(raw, scan_path, dpi, others=(), expand_mm=None, label_data=None, spindle_measurements=None):
    """Puts the label from the scan with the sharpest label on the stitched image.
    
    - Piece: the scan around the label (label edge + 3 mm), aligned with SIFT, similarity (shift, rotate, scale 1),
    first coarse at 1/4, then sharp at true size, only on points inside the label.
    - Border: the label edge as the stitched image shows it (the other scans: clean edge, no shadow), measured per
    half degree and limited to -0.2..+0.45 mm around the circle (deeper there is text along the edge); up to 0.1 mm
    inside it, soft over 1 px. The label scan's own edge was sometimes weak or had a strip of shadow (GF magenta A,
    0010).
    - Tone per channel to the light of the stitched label.
    Returns (text, None) or (None, reason)."""
    if expand_mm is None:
        expand_mm = 1.0 if os.environ.get('SLEEVE_LABEL_EXPAND_MM') == '1' else 0.0
    if expand_mm not in (0, 1):
        return None, 'unsupported label retouch amount'
    import scan_label
    from scan_stitch import open_srgb
    im = cv2.imread(raw, cv2.IMREAD_UNCHANGED)
    if im is None or im.ndim != 3 or im.shape[2] != 4:
        return None, 'the merged image could not be read'
    pm = dpi / 25.4; q = 4
    spindle_facts = label_data[1] if label_data is not None else {}
    label_facts = spindle_facts
    if expand_mm:
        # Reuse the native material cut. A Hough print ring is not a paper mask.
        # Confirm a lasting material change independently of the print-circle finder.
        rim_pixels, rim_facts = scan_label.extract(scan_path, dpi, material_only=True, vinyl=True)
        if (rim_pixels is None or not rim_facts.get('source_bounds')
                or not rim_facts.get('source_label_ellipse')
                or rim_facts.get('edge_coverage', 0) < .8):
            return None, 'retouch not applied: native paper boundary was not measured'
    # label circle in the label scan and in the stitched image (at 1/4)
    with open_srgb(scan_path) as src_img:
        src = cv2.cvtColor(np.asarray(src_img), cv2.COLOR_RGB2BGR)
    # measure the label edge on the raw scan (the edge finder is sensitive: with the light correction it no longer
    # found the label in Together Alone clear 0013), then the same light correction as in stitching (otherwise the
    # stripes return)
    fs = scan_label.label_boundary(cv2.resize(src, None, fx=1/q, fy=1/q, interpolation=cv2.INTER_AREA), pm / q, vinyl=True)
    for q2 in ((5, 3) if fs is None else ()):
        # The circle finder sometimes picks a wrong candidate at one scale (US white B, label scan 0015: nothing at
        # 1/4, the same edge at 1/5 and 1/3). Then use another scale, converted back to 1/4.
        f2 = scan_label.label_boundary(cv2.resize(src, None, fx=1/q2, fy=1/q2, interpolation=cv2.INTER_AREA), pm / q2, vinyl=True)
        if f2 is not None:
            fs = (f2[0], f2[1] * q2 / q, f2[2] * q2 / q, f2[3] * q2 / q, f2[4])
            break
    if fs is None:
        fs = scan_label.closeup_label(cv2.resize(src, None, fx=1/q, fy=1/q, interpolation=cv2.INTER_AREA), pm / q)   # separate label scan
    if fs is not None:
        # The label lies around the centre hole. No hole in the centre of the circle that was found, or no LP label
        # size, but a hole elsewhere with a label edge around it: that is the label (Trails of Fails 2022 side B: the
        # circle was a round piece of photo between the branches)
        from scan_facts import find_hole as _fh
        X_, Y_, R_ = fs[1] * q, fs[2] * q, fs[3] * q; k_ = int(6 * pm)
        sub_ = src[int(max(0, Y_ - k_)):int(Y_ + k_), int(max(0, X_ - k_)):int(X_ + k_)]
        st_ = _fh(sub_, 3.6 * pm, 1.7 * pm)[2] if sub_.size else 0
        if st_ < .3 or 2 * R_ / pm < 97:
            h_ = scan_label.hole_in_scan(src, pm)
            if h_ is not None and np.hypot(h_[0] - X_, h_[1] - Y_) > 3 * pm:
                e_ = scan_label.median_edge(src, h_[0], h_[1], pm)
                if e_ is not None and 97 <= 2 * e_ / pm <= 103:
                    fs = (fs[0], h_[0] / q, h_[1] / q, e_ / q, fs[4])
    if os.environ.get('SLEEVE_LIGHT_COLUMNS'):
        import scan_light_columns
        scan_light_columns.apply(src, scan_light_columns.load_profile(os.environ['SLEEVE_LIGHT_COLUMNS']))
    small = cv2.resize(im[..., :3], None, fx=1/q, fy=1/q, interpolation=cv2.INTER_AREA)
    small[cv2.resize(im[..., 3], (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST) == 0] = 255
    fr = scan_label.label_boundary(small, pm / q, vinyl=True)
    for q2 in ((5, 3) if fr is None else ()):
        # same as for the label scan: at another scale the circle finder sometimes does find the edge (FBOW 2023 red)
        sm2 = cv2.resize(im[..., :3], None, fx=1/q2, fy=1/q2, interpolation=cv2.INTER_AREA)
        sm2[cv2.resize(im[..., 3], (sm2.shape[1], sm2.shape[0]), interpolation=cv2.INTER_NEAREST) == 0] = 255
        f2 = scan_label.label_boundary(sm2, pm / q2, vinyl=True)
        if f2 is not None:
            fr = (f2[0], f2[1] * q2 / q, f2[2] * q2 / q, f2[3] * q2 / q, f2[4]); break
    if fr is None and fs is not None:
        # On the whole stitched image (much white, scan edges) the circle finder sometimes missed the label (Together
        # Alone clear A, 20 Nov). Then first locate it coarsely with the label scan (SIFT at 1/4), and measure the
        # edge on a crop there.
        r4 = int(fs[3] + 6 * pm / q)
        lab4 = cv2.resize(src, None, fx=1/q, fy=1/q, interpolation=cv2.INTER_AREA)
        lab4 = lab4[max(0, int(fs[2]) - r4):int(fs[2]) + r4, max(0, int(fs[1]) - r4):int(fs[1]) + r4]
        sf = cv2.SIFT_create(4000); cl = cv2.createCLAHE(2.0, (8, 8))
        ka, da = sf.detectAndCompute(cl.apply(cv2.cvtColor(lab4, cv2.COLOR_BGR2GRAY)), None)
        kb, db = sf.detectAndCompute(cl.apply(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)), None)
        if da is not None and db is not None:
            mm = [x[0] for x in cv2.BFMatcher().knnMatch(da, db, k=2) if len(x) == 2 and x[0].distance < .75 * x[1].distance]
            if len(mm) >= 20:
                T, inl = cv2.estimateAffinePartial2D(np.float32([ka[x.queryIdx].pt for x in mm]), np.float32([kb[x.trainIdx].pt for x in mm]),
                                                     method=cv2.RANSAC, ransacReprojThreshold=2.0)
                if T is not None and int(inl.sum()) >= 20:
                    gx, gy = T @ np.array([lab4.shape[1] / 2, lab4.shape[0] / 2, 1.0])
                    c0, c1 = max(0, int(gx) - r4), max(0, int(gy) - r4)
                    sub = small[c1:int(gy) + r4, c0:int(gx) + r4]
                    f2 = scan_label.label_boundary(sub, pm / q, vinyl=True)
                    if f2 is not None:
                        fr = (f2[0], f2[1] + c0, f2[2] + c1, f2[3], f2[4])
                    else:
                        # Fact: the alignment places the label of the label scan on the stitched image; that is the
                        # spot (coarse; precise alignment and the edge follow below at true size)
                        fr = (0.0, float(gx), float(gy), float(fs[3]), 0.0)
    if fs is None or fr is None:
        return None, 'the label edge could not be found'
    sx, sy, sr = fs[1] * q, fs[2] * q, fs[3] * q
    rx, ry, rr = fr[1] * q, fr[2] * q, fr[3] * q
    m = int(sr + 8 * pm)                                 # wide: the circle can be an inner ring (92 mm on a 100 mm label)
    a0, b0 = max(0, int(sx) - m), max(0, int(sy) - m)
    piece = src[b0:min(src.shape[0], int(sy) + m), a0:min(src.shape[1], int(sx) + m)].copy(); src = None
    yy, xx = np.ogrid[:piece.shape[0], :piece.shape[1]]
    pmask = ((np.hypot(xx - (sx - a0), yy - (sy - b0)) < .95 * sr) * 255).astype(np.uint8)
    compose_note = ''
    match_piece = piece                                  # align on the label scan's own label: same placement as without composing
    if others:                                           # per spot the sharpest scan (compose_label)
        key = (scan_path, tuple(others), piece.shape)
        if key not in _COMPOSED:                         # straightened variant: the same piece, do not compose again
            _COMPOSED[key] = compose_label(piece, (sx - a0, sy - b0, sr), others, dpi)
        piece, compose_note = _COMPOSED[key][0].copy(), _COMPOSED[key][1]
    M = int(rr + 9 * pm)
    x0, y0 = max(0, int(rx) - M), max(0, int(ry) - M); x1, y1 = min(im.shape[1], int(rx) + M), min(im.shape[0], int(ry) + M)
    crop = im[y0:y1, x0:x1]
    sift = cv2.SIFT_create(8000); clahe = cv2.createCLAHE(2.0, (8, 8))
    def grey(x):
        return clahe.apply(cv2.cvtColor(x[..., :3], cv2.COLOR_BGR2GRAY))
    def match(a_img, a_mask, b_img, thr):
        ka, da = sift.detectAndCompute(grey(a_img), a_mask); kb, db = sift.detectAndCompute(grey(b_img), None)
        if da is None or db is None:
            return None, 0
        mm = [x[0] for x in cv2.BFMatcher().knnMatch(da, db, k=2) if len(x) == 2 and x[0].distance < .75 * x[1].distance]
        if len(mm) < 20:
            return None, 0
        T, inl = cv2.estimateAffinePartial2D(np.float32([ka[x.queryIdx].pt for x in mm]), np.float32([kb[x.trainIdx].pt for x in mm]),
                                             method=cv2.RANSAC, ransacReprojThreshold=thr, maxIters=5000, confidence=.999)
        return T, (0 if T is None else int(inl.sum()))
    A, n = match(match_piece, pmask, crop, 1.5); match_piece = None
    if A is None or n < 50 or abs(float(np.hypot(A[0, 0], A[1, 0])) - 1) > .01:
        return None, 'the sharpest label could not be laid precisely on the record'
    w = cv2.warpAffine(piece, A, (x1 - x0, y1 - y0), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    cover = cv2.warpAffine(np.full(piece.shape[:2], 255, np.uint8), A, (x1 - x0, y1 - y0), flags=cv2.INTER_NEAREST) > 0
    piece = None
    # label edge per half degree in the stitched image. First search widely and fit a circle through the edge points
    # (the coarse circle was sometimes about 0.5 mm off centre: the limit then cut through text along the edge), then
    # per degree.
    cx, cy = rx - x0, ry - y0
    N = 720
    th = np.arange(N, dtype=np.float32)[:, None] * (2 * np.pi / N)
    stp = max(.25, .05 * pm)
    j = max(1, int(round(.15 * pm / stp)))
    src_f = crop[..., :3].astype(np.float32)
    def edges(cx, cy, r0, lo, hi, img=None, first=False):
        rad = (r0 + np.arange(lo * pm, hi * pm, stp, dtype=np.float32))[None, :]
        prof = cv2.remap(src_f if img is None else img, (cx + np.cos(th) * rad).astype(np.float32), (cy + np.sin(th) * rad).astype(np.float32), cv2.INTER_LINEAR)
        prof = cv2.GaussianBlur(prof, (0, 0), sigmaX=max(1.0, .1 * pm / stp), sigmaY=1.0)
        grad = np.linalg.norm(prof[:, 2 * j:] - prof[:, :-2 * j], axis=2)
        at = grad.argmax(1)
        if first:
            # the outermost spot that still has the colour of the label (measured inside the label): text and print
            # lie inside it, the light rim or vinyl of a label scan from another session outside it (Together Alone
            # clear 0013: light rim; with 'first transition' the inner side of white edge text counted as the edge, GF
            # magenta B, 20 Nov)
            src_ = src_f if img is None else img
            ring_ = cv2.remap(src_, (cx + np.cos(th) * (r0 * np.linspace(.86, .94, 8))[None, :]).astype(np.float32),
                              (cy + np.sin(th) * (r0 * np.linspace(.86, .94, 8))[None, :]).astype(np.float32), cv2.INTER_LINEAR)
            label_col = np.median(ring_.reshape(-1, 3), 0)
            like = np.linalg.norm(prof - label_col, axis=2) < max(30.0, .25 * np.linalg.norm(label_col - np.median(prof[:, -max(2, prof.shape[1] // 6):].reshape(-1, 3), 0)))
            has = like.any(1)
            last = prof.shape[1] - 1 - np.argmax(like[:, ::-1], 1)
            at = np.clip(np.where(has, last - j, at), 0, grad.shape[1] - 1)
            return rad[0, np.minimum(at + j, rad.shape[1] - 1)].copy(), has & (last < prof.shape[1] - 2)
        return rad[0, at + j].copy(), grad[np.arange(N), at] >= 20
    # the outer edge of the label (paper to vinyl): label_boundary sometimes finds a printed inner ring (GF magenta A:
    # 92 mm, the real edge 99.6 mm); scan_label.outer_material_boundary finds the material transition outside it. Only
    # use that transition if the strip between the two circles is label (colour like the label inside), not vinyl. If
    # the first circle already was the real edge (magenta B without colour step: 99.6 mm), outer_material_boundary
    # found a transition further on in the vinyl, cut the label there, and a strip of vinyl from the label scan came
    # along (20 Nov).
    r_out = float(scan_label.outer_material_boundary(crop[..., :3], cx, cy, rr, pm))
    if r_out > rr + .5 * pm:
        yy_, xx_ = np.ogrid[:crop.shape[0], :crop.shape[1]]
        d_ = np.hypot(xx_ - cx, yy_ - cy)
        ok_px = crop[..., 3] == 255
        col = lambda m: np.median(crop[..., :3][m & ok_px].astype(np.float64), 0)
        band = col((d_ > rr + .3 * pm) & (d_ < r_out - .3 * pm))
        inside = col((d_ > .6 * rr) & (d_ < .85 * rr))
        outside = col((d_ > r_out + 1.0 * pm) & (d_ < r_out + 3.0 * pm))
        if np.linalg.norm(band - inside) < np.linalg.norm(band - outside):
            rr = r_out
    e0, ok = edges(cx, cy, rr, -.25, 2.0)
    if ok.sum() >= N // 2:
        px_ = cx + np.cos(th[:, 0]) * e0; py_ = cy + np.sin(th[:, 0]) * e0; keep = ok.copy()
        for _ in range(4):
            xs, ys = px_[keep], py_[keep]
            d_, e_, f_ = np.linalg.lstsq(np.c_[xs, ys, np.ones(len(xs))], -(xs * xs + ys * ys), rcond=None)[0]
            fx, fy = -d_ / 2, -e_ / 2; fr_ = np.sqrt(max(0, (d_ * d_ + e_ * e_) / 4 - f_))
            new_keep = ok & (np.abs(np.hypot(px_ - fx, py_ - fy) - fr_) < .3 * pm)
            if new_keep.sum() < N // 3 or np.array_equal(new_keep, keep):
                break
            keep = new_keep
        if abs(fr_ - rr) < 2 * pm and np.hypot(fx - cx, fy - cy) < 2 * pm:   # only a small correction
            cx, cy, rr = fx, fy, fr_
    # Measure around the label as the label scan shows it (its own circle, through the alignment to this image): in
    # the stitched scans a shadow next to the label sometimes makes the edge 0.3-0.5 mm larger, and then a light rim
    # of vinyl from the label scan came along (Together Alone clear A, 20 Nov). Only if that circle fits the edge that
    # was found.
    lx_, ly_ = A @ np.array([sx - a0, sy - b0, 1.0])
    if abs(sr - rr) < 1.5 * pm and np.hypot(lx_ - cx, ly_ - cy) < 1.5 * pm:
        cx, cy, rr = float(lx_), float(ly_), float(sr)
    edge, ok = edges(cx, cy, rr, -.25, 1.2)                # not deeper than -0.25 mm: there is text along the edge
    # the same measurement in the aligned label scan; per degree the smaller edge of the two: where one of them has a
    # shadow next to the label, the label stays inside the real edge (no pink strip in the label, no smear outside it)
    edge2, ok2 = edges(cx, cy, rr, -.9, 1.2, w.astype(np.float32), first=True)   # wider inwards: the shadow in the stitched scans sometimes makes rr 0.5 mm too large
    if ok2.sum() >= N // 3:
        # where the label scan shows no clear edge: take its edge from the neighbours, not the edge of the stitched
        # image (larger because of shadow); otherwise a white patch of the label scan came along (Together Alone clear
        # A)
        i2 = np.flatnonzero(ok2)
        edge2 = np.where(ok2, edge2, np.interp(np.arange(N), np.r_[i2 - N, i2, i2 + N], np.r_[edge2[i2], edge2[i2], edge2[i2]]))
        edge = np.where(ok, np.minimum(edge, edge2), edge2); ok = np.ones(N, bool)
    else:
        edge = np.where(ok & ok2, np.minimum(edge, edge2), np.where(ok2, edge2, edge)); ok = ok | ok2
    weak = ~ok
    if ok.sum() >= 8:                                    # no clear edge: take it from the neighbours with a clear edge (all around)
        ii = np.flatnonzero(ok)
        edge[weak] = np.interp(np.flatnonzero(weak), np.r_[ii - N, ii, ii + N], np.r_[edge[ii], edge[ii], edge[ii]])
    else:
        edge[weak] = rr
    edge = np.concatenate([edge[-7:], edge, edge[:7]])
    edge = np.clip(np.array([np.median(edge[i:i + 15]) for i in range(N)], np.float32), rr - .8 * pm, rr + .45 * pm)
    yy, xx = np.ogrid[:y1 - y0, :x1 - x0]
    dist = np.hypot(xx - cx, yy - cy)
    e = edge[(((np.arctan2(yy - cy, xx - cx) + 2 * np.pi) % (2 * np.pi)) * (N / (2 * np.pi))).astype(np.int32) % N]
    # Explicit user retouch: enlarge the measured PAPER, never an inner print ring.
    al = (np.clip(e - .1 * pm - dist + .5, 0, 1) * cover * (crop[..., 3] > 0)).astype(np.float32)[..., None]
    inner = (dist < .9 * rr) & cover & (crop[..., 3] == 255)
    gain = crop[..., :3][inner].astype(np.float64).mean(0) / np.maximum(w[inner].astype(np.float64).mean(0), 1)
    gain = np.clip(gain, .8, 1.25)
    crop[..., :3] = np.clip(w * gain * al + crop[..., :3] * (1 - al), 0, 255).astype(np.uint8)
    shadow_note = ''
    if os.environ.get('SLEEVE_LIGHT_COLUMNS') and not os.environ.get('SLEEVE_LABEL_SHADOW_OFF'):   # off: for comparison
        # Transparent vinyl: shadow of the label edge on the vinyl just outside the label (Together Alone clear B, 20
        # Nov: all four side scans had a dark, blurred band of up to 43 grey levels on the same side; the label scan
        # did not). In the strip up to 3 mm outside the edge only brighten, towards what the label scan shows there
        # (with its tone further on, 3.5-6 mm, evened out). The structure of the vinyl stays from the stitched scans.
        ok_ = cover & (crop[..., 3] == 255)
        vin = (ok_ & (dist > e + .03 * pm) & (dist < e + 6 * pm)).astype(np.float32)   # from the cut (was 0.15 mm)
        far = (ok_ & (dist > e + 3.5 * pm) & (dist < e + 6 * pm)).astype(np.float32)
        def nblur(x, m, s):
            return cv2.GaussianBlur(x * m, (0, 0), s) / np.maximum(cv2.GaussianBlur(m, (0, 0), s), 1e-3)
        # not the edge pixels of the label: those became a light brown rim (first trial). The label scan (clean,
        # aligned) says what is label; going by the brightness of the stitched image itself left the darkest shadow
        # (as dark as the label; second trial)
        grey_w = (w.astype(np.float32) * gain).mean(2)
        vin_tone = np.median(grey_w[far > 0]) if far.any() else 200.
        vinyl_w = np.clip((cv2.GaussianBlur(grey_w, (0, 0), 1.0) - .5 * vin_tone) / (.3 * vin_tone), 0, 1)
        # only from 0.3 mm outside the edge (full at 0.55 mm): the thin dark rim of the label itself is all around in
        # every side scan and belongs to it; only the blurred shadow outside it goes (the fourth trial removed that
        # rim too). 21 Nov (owner: yellow B and clear B do not join neatly): starting at 0.3 mm left a grey band of
        # 0.3-0.5 mm (clear B 135-146 against vinyl 195). Now from 0.05 mm outside the cut (full at 0.2 mm); the cut
        # itself already lies 0.1 mm inside the edge, so the rim of the label stays.
        fade = (np.clip((e + 3 * pm - dist) / pm, 0, 1) * np.clip((dist - e - .05 * pm) / (.15 * pm), 0, 1) * vinyl_w * ok_).astype(np.float32)
        # add the difference, do not multiply: in the side scans the dark of the label runs 0.3 mm further than in the
        # label scan (49.8 against 50.1 mm); a factor (at most 1.8) made a light brown rim there (third trial). Only
        # brighten (difference >= 0); the fine structure of the vinyl stays from the stitched scans.
        add = np.zeros(crop.shape[:2] + (3,), np.float32)
        for ch in range(3):
            mc = crop[..., ch].astype(np.float32); wc = w[..., ch].astype(np.float32) * gain[ch]
            tone = (nblur(mc, far, 3 * pm) + 1) / (nblur(wc, far, 3 * pm) + 1)          # tone of label scan -> stitched, locally
            add[..., ch] = np.maximum(nblur(wc, vin, .2 * pm) * tone - nblur(mc, vin, .2 * pm), 0)
        add = add.min(2, keepdims=True) * fade[..., None]                                # equal over the channels: no colour cast
        band = fade > 0
        if band.any() and float(np.percentile(add[band], 99)) > 5:
            crop[..., :3] = np.clip(crop[..., :3] + add, 0, 255).astype(np.uint8)
            shadow_note = f'; label shadow on the vinyl lifted (up to +{float(np.percentile(add[band], 99.9)):.0f} within 3 mm of the edge)'
        # 21 Nov (owner: clear B and yellow B do not join neatly). Right next to the label is a raised rim that gives
        # a grey band of 0.3-0.5 mm on the side of the light in every scan (also in the label scan, TA clear 0018: at
        # 90 degrees 156-160 over 0.4 mm, at 180 degrees clean). Only brighten that strip (up to 0.8 mm outside the
        # cut) towards the vinyl just outside it (0.9-1.6 mm), measured locally; structure stays.
        near = (ok_ & (dist > e + .03 * pm) & (dist < e + .8 * pm)).astype(np.float32)
        ring = (ok_ & (dist > e + .9 * pm) & (dist < e + 1.6 * pm)).astype(np.float32)
        if near.any() and ring.any() and not os.environ.get('SLEEVE_LABEL_EDGEBAND_OFF'):   # off: for comparison
            lift = np.stack([np.maximum(nblur(crop[..., ch].astype(np.float32), ring, 1.5 * pm)
                                        - nblur(crop[..., ch].astype(np.float32), near, .15 * pm), 0) for ch in range(3)], 2).min(2)
            edge_fade = (np.clip((e + .9 * pm - dist) / (.3 * pm), 0, 1) * np.clip((dist - e - .03 * pm) / (.1 * pm), 0, 1)
                         * ok_).astype(np.float32)
            lift = lift * edge_fade
            if float(np.percentile(lift[near > 0], 99)) > 5:
                crop[..., :3] = np.clip(crop[..., :3].astype(np.float32) + lift[..., None], 0, 255).astype(np.uint8)
                shadow_note += f'; edge band beside the label lifted to the nearby vinyl (up to +{float(np.percentile(lift[near > 0], 99.9)):.0f})'
    elif (label_data is not None and label_data[1].get('edge_coverage', 0) >= .8
          and not os.environ.get('SLEEVE_LABEL_SHADOW_OFF')):
        from scan_label_shadow import lift_shadow
        label_pixels, material = label_data
        left, top = material['source_bounds'][:2]
        mask_transform = A.copy()
        mask_transform[:, 2] += A[:, :2] @ np.array([left-a0, top-b0])
        paper = cv2.warpAffine(label_pixels[:, :, 3], mask_transform, crop.shape[1::-1],
                               flags=cv2.INTER_LINEAR)
        amount = lift_shadow(crop, paper, cx, cy, rr, edge, pm)
        if amount:
            shadow_note = f'; directional label shadow on pale vinyl lifted (up to +{amount} within 1.65 mm)'
    if expand_mm:
        ex, ey, da, db, _ = rim_facts['source_label_ellipse']
        centre = A @ np.array([ex - a0, ey - b0, 1.])
        radius = (da + db) / 4 * float(np.hypot(A[0, 0], A[1, 0]))
        mask_A = A.copy()
        left, top = rim_facts['source_bounds'][:2]
        mask_A[:, 2] += A[:, :2] @ np.array([left - a0, top - b0])
        paper = cv2.warpAffine(rim_pixels[..., 3], mask_A, crop.shape[1::-1], flags=cv2.INTER_LINEAR)
        if not expand_label_rim(crop, w, cover, paper, centre, radius, pm, gain):
            return None, 'retouch not applied: insufficient outer paper coverage'
    im[y0:y1, x0:x1] = crop
    if not cv2.imwrite(raw, im, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
        return None, 'the merged image could not be saved'
    if not label_facts.get('source_spindle'):
        label_facts = spindle_facts
    spindle = label_facts.get('source_spindle')
    if spindle_measurements is not None and spindle is not None:
        hx, hy, radius, coverage = spindle
        # A registers the original scan. The optional enlargement applies to
        # the printed label around the spindle and does not scale its opening.
        x, y = A @ np.array([hx-a0,hy-b0,1.])
        scale = np.hypot(A[0,0],A[1,0])
        spindle_measurements[raw] = ([x+x0,y+y0,radius*scale,coverage],
                                     label_facts.get('spindle_source',os.path.basename(scan_path)),
                                     label_facts.get('spindle_arc_sources'))
    dev = (edge - rr) / pm
    cut_note = (f'cut at the label edge of the merged image ({dev.min():+.2f} to {dev.max():+.2f} mm from the circle'
                + (f', {int(weak.sum())} of {N} directions without a clear edge' if weak.any() else '') + ')')
    if expand_mm:
        cut_note = 'cut from the native source paper mask; inner printed rings not used'
        shadow_note += '; user retouch: paper label rim enlarged 1 mm radially (2 mm diameter); centre preserved'
    return (f'{n} matching points, tone x{gain[2]:.3f}/{gain[1]:.3f}/{gain[0]:.3f} (R/G/B), ' + cut_note
            + shadow_note + (f'; {compose_note}' if compose_note else '')), None


def note_fast_reading(result):
    """Sleeve 0.5.60: if text (side, orientation, label) was read in fast mode only because the accurate macOS model
    did not work (28 Nov: 'ANECompilerService ... mkdir failed'), the result says so; orientation and side are less
    certain then."""
    import scan_upright as R_
    reads = (result.get('upright') or {}).get('read_upright') or []
    directory = os.environ.get('SLEEVE_VINYL_READ_DIR')
    if directory and (Path(directory) / 'ocr-fallback').exists():
        # The bridge reports the actual reader, including failed attempts.
        return
    if any(line.startswith('tracklist confirmed with Tesseract: ') for line in reads):
        result['ocr_precision'] = 'tesseract-tracklist'
    elif getattr(R_, 'FAST_READS', 0) or (R_.TESSERACT_RECORD and reads):
        result['ocr_fast_only'] = True
        result['applied'] = (result.get('applied', '') + ' text read in fast mode only (accurate macOS text recognition unavailable)').strip()


def trim_disc(path, target_mm, dpi):
    """Sleeve 0.5.58: makes a cut-out record side (RGBA, centre of the image) smaller all around to target_mm: cut out
    the centre with the same soft circle edge as in cutting. Profile and dpi stay. Returns the new size in mm."""
    import scan_facts as SF
    from PIL import Image
    with Image.open(path) as im:
        info = {k: im.info[k] for k in ('icc_profile', 'dpi') if k in im.info}
        arr = np.array(im.convert('RGBA'))
    n = arr.shape[0]; m = int(round(target_mm * dpi / 25.4))
    if arr.shape[0] != arr.shape[1] or m >= n or m < n - int(3 * dpi / 25.4):
        raise ValueError(f'unexpected sizes ({n} px -> {m} px)')
    b = (n - m) // 2; out = arr[b:b + m, b:b + m].copy()
    np.minimum(out[:, :, 3], SF.soft_disc(m, m / 2), out=out[:, :, 3])
    tmp = path + '.trim.png'; Image.fromarray(out, 'RGBA').save(tmp, **info); os.replace(tmp, path)
    return round(m / dpi * 25.4, 1)


def paper_on_lid(raw, facts):
    """Sleeve 0.5.57, fact: white paper on the white lid of the scanner has no visible edge. Who's Your Momma booklet,
    pages 3 and 4 (lyrics, white up to the edge): the paper 252-254, the lid about 230, and the cut came 4-6 mm
    inside the edge (293.9 and 296.2 mm against about 300) while it was reported as GOOD. If the paper just inside
    the cut is almost as light as the background just outside it (less than 12 L points difference on a side), the
    edge cannot be seen: doubt, with the reason. With dark paper behind it the difference is large and nothing is
    reported. Returns the reason or None."""
    box = (facts or {}).get('precise_mm') or (facts or {}).get('box_mm')
    try:
        dpi = float(json.load(open(raw + '.scans.json')).get('dpi') or 0)
    except (OSError, ValueError):
        dpi = 0
    if not box or len(box) < 4 or not dpi:
        return None
    im = cv2.imread(raw, cv2.IMREAD_UNCHANGED)
    if im is None:
        return None
    k = 4; im = im[::k, ::k]; pm = dpi / 25.4 / k
    a_ = im[:, :, 3] > 0 if im.ndim == 3 and im.shape[2] == 4 else np.ones(im.shape[:2], bool)
    L = cv2.cvtColor(np.ascontiguousarray(im[:, :, :3]), cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32) * 100 / 255
    x0, y0, w0, h0 = (v * pm for v in box[:4]); x1, y1 = x0 + w0, y0 + h0; H_, W_ = L.shape
    def band(xa, xb, ya, yb):
        xa, xb, ya, yb = (int(round(v)) for v in (max(0, xa), min(W_, xb), max(0, ya), min(H_, yb)))
        if xb - xa < 3 or yb - ya < 3:
            return None
        sel = a_[ya:yb, xa:xb]
        return float(np.median(L[ya:yb, xa:xb][sel])) if sel.sum() > 50 else None
    near, far = 3 * pm, 8 * pm; mx, my = .25 * w0, .25 * h0
    sides = {'left': (band(x0 + near, x0 + far, y0 + my, y1 - my), band(x0 - far, x0 - near, y0 + my, y1 - my)),
             'right': (band(x1 - far, x1 - near, y0 + my, y1 - my), band(x1 + near, x1 + far, y0 + my, y1 - my)),
             'top': (band(x0 + mx, x1 - mx, y0 + near, y0 + far), band(x0 + mx, x1 - mx, y0 - far, y0 - near)),
             'bottom': (band(x0 + mx, x1 - mx, y1 - far, y1 - near), band(x0 + mx, x1 - mx, y1 + near, y1 + far))}
    flat = [n for n, (pin, pout) in sides.items() if pin is not None and pout is not None and pin >= 85 and abs(pin - pout) < 12]
    if not flat:
        return None
    return ('white paper on the white scanner lid (' + ', '.join(flat) + ' edge): the paper edge cannot be seen clearly, so the '
            'size may be too small; scan it again with dark paper behind it')


def facts_levelled(crop):
    try:
        return bool(json.load(open(crop + '.facts.json')).get('seam_levelled'))
    except (OSError, ValueError):
        return False


def restore_label_rim(image, radius, pm):
    """Undo just expand_label_rim's displacement for a label taken from a plate."""
    h, w = image.shape[:2]
    trim = round(pm)
    if not (radius > 10 * pm and 0 < 2 * trim < min(h, w)):
        raise ValueError('invalid label rim dimensions')
    cx, cy = (w - 1) / 2, (h - 1) / 2
    out = image[trim:-trim, trim:-trim].copy()
    yy, xx = np.ogrid[trim:h-trim, trim:w-trim]
    dist = np.hypot(xx - cx, yy - cy)
    y, x = np.nonzero(dist > radius - 1.5 * pm)
    # Tabulate the inverse of the monotone displacement in pixels.
    t = np.linspace(0., 1., 1025)
    delta = pm * _rim_offset(t)
    original = radius - 1.5 * pm + 2.5 * pm * t - delta
    for start in range(0, len(x), 24000):
        ix, iy = x[start:start+24000], y[start:start+24000]
        r = dist[iy, ix]
        factor = np.interp(r, original, delta) / r
        mx = ix + trim + (ix + trim - cx) * factor
        my = iy + trim + (iy + trim - cy) * factor
        out[iy, ix] = cv2.remap(image, mx.astype(np.float32)[:, None],
                                my.astype(np.float32)[:, None], cv2.INTER_LINEAR)[:, 0]
    return out


def label_route(a, decision):
    import scan_label
    import scan_upright

    result = {'part': a.part, 'scans': a.scans, 'verdict': 'DOUBT',
              'why': [], 'choices': [], 'decision': decision}
    if len(a.scans) > 1:
        # The same label scanned more than once (Fake It 2021: Scan 9 and 10, both label A): the scan with the
        # sharpest complete label (as for a side: sharpest_label)
        pick = sharpest_label(a.scans, a.release_dpi)
        if pick:
            result['applied'] = f'{len(a.scans)} scans of this label; the sharpest is used ({os.path.basename(pick[0])})'
            a.scans = [pick[0]]
    if len(a.scans) != 1:
        result['why'] = ['a loose label needs exactly one complete label scan']
        print(json.dumps(result))
        return
    source = a.scans[0]
    dpi = scan_resolution(source, a.release_dpi)
    if not dpi:
        result['why'] = ['the label scan has no reliable resolution']
        print(json.dumps(result))
        return
    step('measuring the printed label edge and centre hole')
    image, facts = scan_label.extract(source, dpi, trim_paper_shadow=True, vinyl=True)
    if image is not None and not facts.get('source_spindle') and a.spindle_scans:
        def alternates():
            for path in a.spindle_scans:
                if path == source:
                    continue
                native_dpi = scan_resolution(path, a.release_dpi)
                if not native_dpi:
                    continue
                try:
                    pixels, evidence = scan_label.extract(path, native_dpi, vinyl=True)
                except (OSError, ValueError, cv2.error):
                    continue
                if pixels is not None and (evidence.get('source_spindle') or evidence.get('spindle_arc')):
                    yield path, pixels, evidence, native_dpi

        spindle = spindle_from_other_label(image, facts, dpi, alternates(), target_path=source)
        if not spindle:
            spindle = spindle_from_raw_overlaps(source, dpi, facts, a.spindle_scans, a.release_dpi)
        if spindle:
            image, facts = scan_label.extract(source, dpi, vinyl=True, registered_spindle=spindle['source_spindle'],
                                              trim_paper_shadow=True)
            if facts.get('source_spindle'):
                facts['spindle_source'] = spindle['spindle_source']
                if spindle.get('spindle_arc_sources'):
                    facts['spindle_arc_sources'] = spindle['spindle_arc_sources']
    facts.pop('spindle_arc',None)
    result.update(facts)
    if facts.get('source_spindle'):
        # Even a fit supplied by an overlapping donor is expressed in
        # the selected label scan's coordinates, not in the donor's.
        result['spindle_target'] = source
    if image is None:
        print(json.dumps(result))
        return
    if facts.get('paper_shadow_trimmed'):
        result['applied'] = 'cast shadow outside the paper label left out'
    parent = a.parent_spindle
    inherited = None
    if parent and facts.get('source_bounds'):
        left, top = facts['source_bounds'][:2]
        inherited = scan_label.transparent_hole(source,left,top,image.shape,dpi/25.4,alpha_threshold=128)
        if inherited is not None and abs(2*inherited[2]*25.4/dpi - parent['diameter_mm']) > .12:
            inherited = None
    grow = getattr(a, 'label_enlarged_mm', 0.0) or 0.0
    if inherited is not None:
        # A half-opacity measurement on the parent includes the antialiased
        # opening. Extraction can leave a narrower ring of opaque pixels.
        if (not grow or getattr(a, 'label_rim_only', False)) and parent['diameter_mm'] - facts['hole_mm'] > 25.4 / dpi:
            from scan_facts import cut_label_spindle

            x, y, _ = inherited
            cut_label_spindle(image, x, y, parent['diameter_mm'] * dpi / 50.8)
            result['hole_mm'] = parent['diameter_mm']
    if grow > 0 and facts.get('diameter_mm'):
        # Fact: a label has its own size (99-100 mm); enlarging it by 1 mm all around is a retouch of the side
        # (paste_label: the paper scaled around the centre of the label). A separate label from that side (no scan
        # shows the whole label: For Bitter Or Worse 2021 gold, 101.0 mm) gets that scale back, so it is the same size
        # as a label from a separate label scan.
        d = float(facts['diameter_mm']); k = (d - 2 * grow) / d
        height,width = image.shape[:2]
        if getattr(a, 'label_rim_only', False):
            pm = dpi / 25.4
            image = restore_label_rim(image, (d / 2 - grow) * pm, grow * pm)
        else:
            # Projects produced by the older full-label scaling method.
            image = cv2.resize(image, (max(1, round(width*k)), max(1, round(height*k))), interpolation=cv2.INTER_AREA)
            if inherited is not None:
                from scan_facts import cut_label_spindle
                x,y,_ = inherited
                x = (x+.5)*image.shape[1]/width-.5
                y = (y+.5)*image.shape[0]/height-.5
                cut_label_spindle(image,x,y,parent['diameter_mm']*dpi/50.8)
        result['diameter_mm'] = round(d - 2 * grow, 2)
        result['applied'] = (result.get('applied', '') + f' label enlargement of the side undone ({d:.2f} -> {d - 2 * grow:.2f} mm): the label at its own size').strip()
    if parent:
        result['vinyl_label_spindle'] = parent
    if inherited is not None:
        result['applied'] = (result.get('applied', '') + ' confirmed spindle diameter retained from the record').strip()
    os.makedirs(a.work, exist_ok=True)
    os.makedirs(a.out, exist_ok=True)
    raw = os.path.join(a.work, 'label.png')
    if not cv2.imwrite(raw, image):
        raise OSError('Could not save the label for text recognition')
    angle = decision.get('rotate')
    if angle not in (0, 90, 180, 270):
        try:
            words = release_words(a.discogs, disc=True) if a.discogs else []
        except Exception:
            words = []
        step('reading the tracklist on the loose label')
        angle, scores, hits = scan_upright.disc_angle(raw, words, dpi / 25.4, record_side=a.part[-1])
        other = [value for degree, value in scores.items()
                 if abs(((degree - angle + 180) % 360) - 180) >= 30]
        enough = 1 if words else scan_upright.READABLE_MIN
        score = max(scores.values(), default=0)
        if any(h_.startswith('direction from the title') for h_ in hits):
            # No tracklist, but the reading direction of artist/title (To Get Her Together 2022): apply that
            # orientation, with doubt (a title can be designed at an angle)
            result['why'].append('which way is up: set upright on the title (no tracklist on the label); a title can be printed at an angle')
        elif not score >= max(enough, scan_upright.CLEAR * max(other, default=1)) or 'title only' in hits:
            result['why'].append('which way is up: no label tracklist could be confirmed')
            angle = 0
        result['upright'] = {'rotate_clockwise': round(angle, 2), 'read_upright': hits}
    if angle:
        h, w = image.shape[:2]
        matrix = cv2.getRotationMatrix2D((w / 2, h / 2), -angle, 1)
        image = cv2.warpAffine(image, matrix, (w, h), flags=cv2.INTER_CUBIC,
                                borderValue=(255, 255, 255, 0))
    if decision.get('crop') == 'keep':
        result['why'] = []
    result['verdict'] = 'DOUBT' if result['why'] else 'GOOD'
    result['choices'] = ['keep', 'rotate90', 'rotate180', 'rotate270'] if result['why'] else []
    try:
        import scan_name
        side_name = scan_name.release_name(a.discogs, 'side' + a.part[-1], a.variant, a.year) if a.discogs and not a.own_names else ''
    except Exception:
        side_name = ''
    result['namesApplied'] = bool(side_name and not a.target)
    if a.own_names:                                        # the name of the scan, with the side behind it
        side_name = re.sub(r'_side[a-d]$', '', Path(source).stem) + '_side' + a.part[-1]
    filename = (side_name + '_label') if side_name else Path(source).stem + '_cut'
    path = a.target or os.path.join(a.out, filename + '.png')
    if not a.target:
        counter = 2
        while os.path.exists(path):
            path = os.path.join(a.out, filename + f'_{counter}.png')
            counter += 1
    from PIL import Image
    Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA)).save(path, dpi=(dpi, dpi))
    result.update(path=path, dpi=dpi, size_mm=[round(image.shape[1] / dpi * 25.4, 1),
                                               round(image.shape[0] / dpi * 25.4, 1)])
    note_fast_reading(result)
    print(json.dumps(result, ensure_ascii=False))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--packaging', default='')
    p.add_argument('--window-detail', help='complete detail scan of a framed cover opening, at the same dpi')
    p.add_argument('scans', nargs='+'); p.add_argument('--part', required=True)
    p.add_argument('--discogs', default=''); p.add_argument('--out', required=True); p.add_argument('--work', required=True)
    p.add_argument('--decision', default=''); p.add_argument('--variant', default=''); p.add_argument('--format', default=''); p.add_argument('--release-dpi', type=float, default=0.0); p.add_argument('--year', default='')
    p.add_argument('--own-names', action='store_true')       # "Name files from Discogs" is off: the name of the scan, with the part behind it
    p.add_argument('--seam-level', action='store_true')       # option: even out the tone along the seams (edges from the normal run)
    p.add_argument('--level-vinyl', action='store_true')     # option: even out the brightness of plain light vinyl (scan_even)
    p.add_argument('--occurrence', type=int, default=1)    # Sleeve 0.5.53: the rank of this part among those with this name in scan order (insert, insert_2, ...)
    p.add_argument('--label-rim-only', action='store_true')
    p.add_argument('--label-enlarged-mm', type=float, default=0.0)   # separate label from a side on which the label was already enlarged this many mm all around
    p.add_argument('--spindle-scans', nargs='+', default=[])
    p.add_argument('--parent-spindle', type=json.loads)
    p.add_argument('--target', default='')                 # decision: replace exactly this file (not another part with the same name)
    p.add_argument('--keep-booklet-stitch', action='store_true', help='keep the stitched booklet for the final source check')
    a = p.parse_args()
    folder = os.path.dirname(os.path.abspath(a.scans[0]))
    decision = json.loads(a.decision) if a.decision else remembered(folder, a.scans, a.part)
    if a.decision:
        save_decision(folder, a.scans, a.part, decision)
    if a.part == 'sticker':
        sticker_route(a, decision); return
    if a.part in ('labela', 'labelb', 'labelc', 'labeld'):
        label_route(a, decision); return
    import scan_facts as SF
    fmt_note = None
    fmt = a.format
    if not fmt and a.discogs:
        try:
            fmt = release_format(a.discogs)
        except Exception as e:                             # Discogs cannot be reached: the slot determines the format, with a message
            fmt_note = f'the format (cd or vinyl) could not be read from Discogs ({e}); taken from the slot'
    fmt = fmt or ('cd' if a.part.startswith('cd') else 'vinyl')
    fact_part = a.part if a.part in SF.SHAPES[fmt] else ('insert' if a.part.startswith('insert') else 'front')
    result_fmt = fmt
    os.makedirs(a.work, exist_ok=True)
    raw = os.path.join(a.work, f'{a.part}_raw.png'); crop = os.path.join(a.work, f'{a.part}_crop.png')
    edge_raw = os.path.join(a.work, f'{a.part}_raw_edge.png'); edge_crop = os.path.join(a.work, f'{a.part}_crop_edge.png')
    edge_circle = cut_circle = None
    level_raw = os.path.join(a.work, f'{a.part}_raw_level.png'); levelled = False
    up = os.path.join(a.work, f'{a.part}_up.png')
    for f in (raw, raw + '.scans.json', level_raw, level_raw + '.scans.json', edge_raw, edge_raw + '.scans.json', edge_crop, edge_crop + '.facts.json', crop, crop + '.facts.json', up):   # never use an old intermediate file
        if os.path.exists(f):
            os.remove(f)
    result = {'part': a.part, 'scans': a.scans, 'verdict': 'GOOD', 'why': [fmt_note] if fmt_note else [], 'choices': [], 'decision': decision}
    image_side = False
    if fmt == 'vinyl' and fact_part.startswith('side') and a.discogs:
        try:
            image_side = picture_side(release_data(a.discogs), fact_part)
        except Exception:
            pass  # Keep the ordinary checks when release data is unavailable.
    if image_side:
        result['picture_side'] = True
    already = already_cut(a.scans[0], SF.SHAPES[fmt][fact_part], a.release_dpi,
                          VINYL_INSET_MM if fmt == 'vinyl' and fact_part.startswith('side') else 0.0) if len(a.scans) == 1 else None
    # Fact: only transparency all around proves that an image was already cut out. A normal scan with the right outer
    # size can still have lid around it (white sleeve on white lid, placed at an angle): first really search for
    # edges; only if that finds nothing, 'already cut out'.
    opaque_fallback = None
    scans_in = a.scans
    label_pick = None                                       # scan with the sharpest label (searched once)
    if already and not already[1].get('transparent'):
        opaque_fallback, already = already, None
    if already:
        # Fact: this image already has exactly the size of this part: it was already cut out.
        img0, note = already
        cv2.imwrite(crop, img0)
        json.dump({'verdict': 'GOOD', 'why': [], 'dpi': note['dpi'], 'already_cut': note}, open(crop + '.facts.json', 'w'))
        result['applied'] = f'already cut ({note["mm"][0]} x {note["mm"][1]} mm matches the facts); not cropped again' + (' (no resolution in the file: taken from the known size)' if note.get('dpi_from_size') else '')
        st = subprocess.CompletedProcess([], 0, '', '')
    elif len(a.scans) == 1:
        # one scan: nothing to stitch; the scan itself is the whole image
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None
        dpi0 = scan_resolution(a.scans[0], a.release_dpi)
        with Image.open(a.scans[0]) as im:
            w0, h0 = im.size
            im.convert('RGBA').save(raw)
        json.dump({'scale': 1, 'dpi': dpi0 or 300.0, 'scans': [{'scan': os.path.basename(a.scans[0]),
                   'corners': [[0, 0], [w0, 0], [w0, h0], [0, h0]]}]}, open(raw + '.scans.json', 'w'))
        st = subprocess.CompletedProcess([], 0, '', '')
        if not dpi0:
            result['why'].append('the scan has no resolution (dpi) stored; 300 dpi assumed for the size facts')
    else:
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None
        total_px = 0
        for f in scans_in:
            with Image.open(f) as im:
                total_px += im.width * im.height
        # Vinyl sources are decoded one at a time. Admission is governed by
        # scan_stitch's actual decoder, preparation and scratch reservations,
        # rather than the sum of all original pixels. Keep the CD path intact.
        if total_px > 700e6 and fmt != 'vinyl':
            result.update(verdict='FAILED', why=[
                f'{len(scans_in)} scans ({total_px / 1e6:.0f} Mpx) exceed the full-resolution merge limit; '
                'no lower-resolution export was made'
            ])
            print(json.dumps(result, ensure_ascii=False))
            return
        step(f'merging {len(scans_in)} scans')
        is_disc = SF.SHAPES.get(fmt, SF.SHAPES['vinyl']).get(fact_part, ('rect',))[0] == 'disc'
        tone_on = os.environ.get('SLEEVE_TONE', '1') != '0'                 # 0 = off (for comparison)
        os.environ['SLEEVE_TONE_KEY'] = f'{fact_part}|{fmt}' if tone_on else 'off'   # the part belongs to the key of the cache
        tone_args = ['--tone-part', fact_part, '--tone-format', fmt] if tone_on else []    # fact: the coarse tone only on the part itself (scan_stitch.tone_support)
        if is_disc:
            # Option A (translucent vinyl): per position one scan with the white lid (the real colour) and one with a
            # sheet on the record (where the edge can be seen). Fact per scan: the background along the scan edge,
            # white or coloured.
            kinds = {f: scan_background(f) for f in scans_in}
            lids = [f for f in scans_in if kinds[f] == 'lid']; sheets = [f for f in scans_in if kinds[f] == 'sheet']
            # a separate label scan (at most 140 mm, only the label with dark vinyl around it) is not a scan with a
            # sheet on the record (FBOW 2009 side A: three label scans turned black vinyl into 'option A')
            import scan_dpi as _sd
            def _small(f):
                d_, s_ = _sd.read(f), _sd.size_px(f)
                return bool(d_ and s_ and max(s_) / d_ * 25.4 <= 140)
            sheets = [f for f in sheets if not _small(f)]
            if len(lids) >= 2 and len(sheets) >= 2:
                step(f'option A: finding the edge on the {len(sheets)} scans with a sheet on top')
                se = subprocess.run([PY, os.path.join(HERE, 'scan_stitch.py'), edge_raw] + sheets + ['--shape', 'raw', '--record-part'], capture_output=True, text=True)
                if se.returncode == 0 and os.path.exists(edge_raw):
                    subprocess.run([PY, os.path.join(HERE, 'scan_facts.py'), edge_raw, fact_part, '--format', fmt, '--out', edge_crop], capture_output=True, text=True)
                    try:
                        ef = json.load(open(edge_crop + '.facts.json'))
                    except (OSError, ValueError):
                        ef = {}
                    if ef.get('cut_circle_px') and ef.get('verdict') != 'FAILED':
                        edge_circle = ef['cut_circle_px']; scans_in = lids
                        result['applied'] = (result.get('applied', '') + f' option A: colour from {len(lids)} scans with the white lid, edge from {len(sheets)} scans with a sheet on top').strip()
                if edge_circle is None:
                    result['why'].append('option A: the edge could not be measured on the scans with a sheet on top; all scans were merged together')
        cached = stitch_cache_get(a.scans, scans_in != a.scans, is_disc, raw) if edge_circle is None else None
        if cached is not None:
            st = cached                                     # only in the fixed test (SLEEVE_STITCH_CACHE)
        else:
            light_args = ['--light-columns', os.environ['SLEEVE_LIGHT_COLUMNS']] if is_disc and os.environ.get('SLEEVE_LIGHT_COLUMNS') else []   # light correction per scanner column (record only)
            # Switch on: do not even out the exposure between the part scans (--no-colour). With transparent vinyl
            # the background shines through and evening out made a whole part scan darker (GF green 0001: -5 L, 20
            # Nov). Only the scan with the sharpest label (often a label scan from another session) is still evened
            # out: it supplies the narrow piece of vinyl next to the label edge (otherwise a light strip, GF magenta
            # B).
            if light_args:
                light_args = light_args + ['--no-colour']
                if fmt == 'vinyl' and fact_part.startswith('side') and len(a.scans) > 1 and not image_side:
                    try:
                        label_pick = sharpest_label(a.scans, a.release_dpi)
                    except Exception:
                        label_pick = None
                    if label_pick:
                        light_args += ['--exposure-only', os.path.basename(label_pick[0]),
                                       '--not-on-vinyl', os.path.basename(label_pick[0])]   # the label scan supplies the label, not the vinyl
            st = subprocess.run([PY, os.path.join(HERE, 'scan_stitch.py'), raw] + scans_in + ['--shape', 'raw'] + (['--record-part'] if is_disc else []) + tone_args + light_args, capture_output=True, text=True)
            if st.returncode == 0 and edge_circle is None:
                stitch_cache_put(a.scans, scans_in != a.scans, is_disc, raw, st.stdout)
        if edge_circle is not None and st.returncode == 0:
            # put the cut of the sheet version on the lid version: both show the same record and the same label
            mapped = map_circle(edge_raw, raw, edge_circle)
            if mapped is not None and stitch_covers_circle(raw, mapped):
                cut_circle = mapped
            else:
                # The sheet scans may contain unique parts of the record. A
                # circle measured on those scans proves its shape, not that
                # the lid scans cover it.
                step('the scans with the white lid do not confirm full coverage; merging all record scans')
                st = subprocess.run([PY, os.path.join(HERE, 'scan_stitch.py'), raw] + a.scans
                                    + ['--shape', 'raw', '--record-part'] + tone_args + light_args,
                                    capture_output=True, text=True)
                scans_in = a.scans
                if st.returncode == 0:
                    cut_circle = map_circle(edge_raw, raw, edge_circle)
                    result['applied'] = 'all record scans used to keep the areas missing from the white-lid scans'
        if a.seam_level and st.returncode == 0:
            # Option: stitch once more with the tone along the seams evened out. The edges are searched on the normal
            # version (evening out shifted the edge before: Queen insert 1.2 mm); only the pixels come from this
            # version, if it lies on exactly the same canvas.
            step('merging again with the tone levelled across the seams')
            lv = subprocess.run([PY, os.path.join(HERE, 'scan_stitch.py'), level_raw] + scans_in + ['--shape', 'raw'] + (['--record-part'] if is_disc else []) + tone_args + light_args,
                                capture_output=True, text=True, env=dict(os.environ, SLEEVE_SEAM_LEVEL='1'))
            try:
                same = lv.returncode == 0 and json.load(open(raw + '.scans.json'))['scans'] == json.load(open(level_raw + '.scans.json'))['scans']
            except (OSError, ValueError, KeyError):
                same = False
            if same:
                levelled = True
            else:
                result['why'].append('the tone could not be levelled across the seams (the second merge did not line up exactly); made without it')
    # What stitching reports about separate part scans is for the user to know (never leave it out silently).
    for line in (st.stdout or '').splitlines():
        if line.startswith('SEAM_DETAILS: '):
            path = line.removeprefix('SEAM_DETAILS: ')
            if os.path.isdir(path):
                result['seamDetails'] = path
        elif line.startswith('PAPER_WHITE_CHECK: '):
            result['paper_white_check'] = json.loads(line.removeprefix('PAPER_WHITE_CHECK: '))
        elif line.startswith('PAPER_WHITE: '):
            result['paper_white'] = json.loads(line.removeprefix('PAPER_WHITE: '))
            result['applied'] = (result.get('applied', '') + ' preserved source-observed white paper').strip()
        elif line.startswith('SEAM_CHECK: '):
            result.setdefault('source_notes', []).append(line.removeprefix('SEAM_CHECK: '))
            print(line, file=sys.stderr, flush=True)
        elif line.startswith('NOTE: left out'):
            name = line.rsplit(': ', 1)[-1]
            result['why'].append(f'{name} was left out: it shares no print with the other scans and its paper edges are not visible. '
                                 'Scan that corner with a contrasting sheet behind it.')
        elif line.startswith('NOTE: cover line changes at a seam:'):
            result['why'].append(line[6:])
        elif line.startswith(('NOTE: vinyl spots replaced from overlapping scans:',
                              'NOTE: cover lines restored from overlapping scans:')):
            result['applied'] = (result.get('applied', '') + ' ' + line[6:]).strip()
        elif line.startswith('NOTE: placed on its paper edges') or line.startswith('NOTE: aligned on faint print'):
            result['applied'] = (result.get('applied', '') + ' ' + line[6:]).strip()
        elif line.startswith(('label scan not used on the vinyl', 'label scan lies like')):
            result['applied'] = (result.get('applied', '') + ' ' + line).strip()
        elif line.startswith('light columns:'):                # light correction always in the log
            result.setdefault('light_correction', []).append(line)
            print(line, file=sys.stderr, flush=True)
    if not already and st.returncode == 0 and os.path.exists(raw + '.scans.json') and a.release_dpi:
        meta = json.load(open(raw + '.scans.json'))
        if not meta.get('dpi'):                            # stitched without a reliable resolution: that of the release
            meta['dpi'] = a.release_dpi; json.dump(meta, open(raw + '.scans.json', 'w'))
    if not already and (st.returncode != 0 or not os.path.exists(raw)):
        result.update(verdict='FAILED', why=[(st.stderr or st.stdout).strip().splitlines()[-1] if (st.stderr or st.stdout).strip() else 'merging failed'])
        print(json.dumps(result)); return
    spindle_measurements = {}
    if not already and fmt == 'vinyl' and fact_part.startswith('side') and len(a.scans) > 1 and not image_side:
        # all vinyl: the whole label from the scan with the sharpest complete label (paste_label)
        step('placing the sharpest label')
        try:
            pick = label_pick or sharpest_label(a.scans, a.release_dpi)
        except Exception as e:                          # never let the whole side fail because of the label
            pick = None; print(f'label placement: label search failed ({e})', file=sys.stderr, flush=True)
        if pick is None:
            result['applied'] = (result.get('applied', '') + ' no complete label found in a single scan; label as merged').strip()
        else:
            lpath, lab, lfacts, ldpi, lscores = pick[:5]
            lothers = (pick[5] if len(pick) > 5 else []) if not os.environ.get('SLEEVE_LABEL_ONE_SCAN') else []   # off: only the label scan (for comparison)
            if lothers:
                step('combining the sharpest parts of the label')
            for target in [raw] + ([level_raw] if levelled else []):
                try:
                    note, err = paste_label(target, lpath, ldpi, lothers, label_data=(lab, lfacts),
                                            spindle_measurements=spindle_measurements)
                except Exception as e:                  # never let the whole side fail because of the label
                    note, err = None, f'error while placing ({e})'
                if err:
                    break
            lab = None
            msg = (f'whole label from {os.path.basename(lpath)}: ' + (note if not err else f'not placed ({err}); label as merged')
                   + ' (label sharpness and size: ' + ', '.join(f'{n_} {s_} {d_} mm' for n_, s_, d_ in lscores) + ')')
            result['applied'] = (result.get('applied', '') + ' ' + msg).strip()
            if err:
                result['why'].append(f'the sharpest label ({os.path.basename(lpath)}) could not be placed: {err}')
            print('label placement: ' + msg, file=sys.stderr, flush=True)
    if (fmt == 'vinyl' and fact_part.startswith('side')
            and not image_side and os.environ.get('SLEEVE_LABEL_EXPAND_MM') == '1'
            and 'user retouch: paper label rim enlarged' not in result.get('applied', '')):
        result['why'].append('label enlargement requested but not applied: no independently confirmed paper mask was placed')
    if result.get('light_correction'):
        skipped = [x for x in result['light_correction'] if 'not corrected' in x]
        result['applied'] = (result.get('applied', '') + f' light correction per scanner column ({len(a.scans) - len(skipped)} of {len(a.scans)} scans'
                             + (f'; not on {", ".join(x.split()[1] for x in skipped)}: other glass' if skipped else '') + ')'
                             + ' exposure of the partial scans kept as scanned (transparent vinyl)').strip()
    if not already:
        step('finding the edges and cutting out')
    jacket_cut = False
    if (not already and fmt == 'vinyl' and a.packaging == 'sleeve' and a.part in ('front', 'back')
            and not a.window_detail and decision.get('crop') not in ('keep', 'square')):
        try:
            from scan_vinyl_jacket import crop_jacket
            measured_margins = {}
            barcode_fields = {}
            jacket, jacket_dpi = crop_jacket(raw, scans_in if len(a.scans) > 1 else a.scans,
                                            level_raw if levelled else None, measured_margins,
                                            barcodes=barcode_fields)
            if not cv2.imwrite(crop, jacket):
                raise OSError('Could not write the jacket crop')
            del jacket
            with open(crop + '.facts.json', 'w') as stream:
                json.dump({'verdict': 'GOOD', 'why': [], 'dpi': jacket_dpi}, stream)
            jacket_cut = True
            result['crop_backend'] = 'opencv_vinyl_jacket'
            if barcode_fields:
                result['vinyl_barcode_fields'] = barcode_fields
            if measured_margins:
                result['vinyl_source_margin_mm'] = measured_margins
        except Exception as error:
            for unfinished in (crop, crop + '.facts.json'):
                try:
                    os.unlink(unfinished)
                except OSError:
                    pass
            print(f'Vinyl jacket cutter fell back: {error}', file=sys.stderr, flush=True)
    if jacket_cut:
        fe = subprocess.CompletedProcess([], 0, '', '')
    else:
        spindle_args = ['--vinyl-label-spindle', *map(str,spindle_measurements[raw][0])] if raw in spindle_measurements else []
        fe = subprocess.run([PY, os.path.join(HERE, 'scan_facts.py'), raw, fact_part, '--format', fmt, '--out', crop] + (['--pixels', level_raw] if levelled else [])
                            + (['--cut-circle', ','.join(f'{v:.2f}' for v in cut_circle)] if cut_circle else [])
                            + spindle_args, capture_output=True, text=True) if not already else subprocess.CompletedProcess([], 0, '', '')
    if levelled and facts_levelled(crop):
        result['applied'] = (result.get('applied', '') + ' tone levelled across the seams').strip()
    try:
        facts = json.load(open(crop + '.facts.json'))
    except (OSError, ValueError):
        facts = None
    white_on_white = paper_on_lid(raw, facts) if (fmt == 'vinyl' and fact_part == 'insert' and result.get('paper_white')
                                                  and facts and facts.get('verdict') != 'FAILED') else None
    if white_on_white:
        result['why'].append(white_on_white)
    # Fact: a CD part has the size of its packaging. If it does not fit the jewel case (for example the 'back' is a
    # square card without side flaps, as with a promo), the measured shape determines which packaging it is: slim
    # jewel (card about 121), cardboard sleeve (about 127), digipak. And: the real edge is the outermost. A print
    # border inside a larger card (Places To Go: yellow frame around an orange area) can happen to fit the jewel size;
    # if another CD size finds an edge that clearly lies around it, that is the real edge.
    def box_of(f):
        b = (f or {}).get('precise_mm') or (f or {}).get('box_mm')
        return (b[2], b[3]) if b and len(b) >= 4 else None
    if not already and fmt == 'cd' and SF.SHAPES['cd'][fact_part][0] == 'rect':
        first = box_of(facts) if facts and facts.get('verdict') != 'FAILED' else None
        # square parts already search up to 131 mm themselves (outermost edge); only try the other sizes if nothing
        # was found. Always compare non-square parts (back card 150 mm).
        if first and SF.SHAPES['cd'][fact_part][3]:
            first = 'keep'
        if first and first != 'keep':
            os.replace(crop, crop + '.jewel.png'); os.replace(crop + '.facts.json', crop + '.jewel.json')
        chosen = None
        for alt in ([] if first == 'keep' else ('cd-slimjewel', 'cd-cardsleeve', 'cd-digipak')):
            if fact_part not in SF.SHAPES[alt] or SF.SHAPES[alt][fact_part] == SF.SHAPES['cd'].get(fact_part):
                continue
            step('measuring against other CD packagings')
            subprocess.run([PY, os.path.join(HERE, 'scan_facts.py'), raw, fact_part, '--format', alt, '--out', crop], capture_output=True, text=True)
            try:
                f2 = json.load(open(crop + '.facts.json'))
            except (OSError, ValueError):
                continue
            b2 = box_of(f2)
            outside = first is None or (b2 is not None and min(b2) >= min(first) + 2 and max(b2) >= max(first) + 2)
            if f2.get('verdict') != 'FAILED' and outside:
                chosen = alt; facts, fmt = f2, alt
                label = {'cd-slimjewel': 'a square card of a slim jewel case (no side flaps)', 'cd-cardsleeve': 'a cardboard sleeve or larger card',
                         'cd-digipak': 'a digipak panel'}[alt]
                result['applied'] = (result.get('applied', '') + f' measured as {label}, not a jewel case part').strip()
                break
        if first and first != 'keep':
            if chosen is None:                             # the jewel size remained the outermost real edge
                os.replace(crop + '.jewel.png', crop); os.replace(crop + '.jewel.json', crop + '.facts.json')
                facts = json.load(open(crop + '.facts.json'))
            else:
                os.remove(crop + '.jewel.png'); os.remove(crop + '.jewel.json')
    def fits_cd(wh):
        # does this size fit a CD packaging for this part (within about 1 mm)?
        for f in ('cd', 'cd-slimjewel', 'cd-cardsleeve', 'cd-digipak'):
            sp = SF.SHAPES[f].get(fact_part)
            if sp and sp[0] == 'rect':
                (wl, wh_), (hl, hh) = sp[1], sp[2]
                W, H = wh
                if (wl - 1 <= W <= wh_ + 1 and hl - 1 <= H <= hh + 1) or (wl - 1 <= H <= wh_ + 1 and hl - 1 <= W <= hh + 1):
                    return True
        return False
    if opaque_fallback is None and len(a.scans) == 1 and fmt.startswith('cd') and SF.SHAPES['cd'].get(fact_part, ('',))[0] == 'rect':
        # the whole image against all CD sizes (not only the chosen packaging)
        for f in ('cd', 'cd-slimjewel', 'cd-cardsleeve', 'cd-digipak'):
            if fact_part in SF.SHAPES[f]:
                got = already_cut(a.scans[0], SF.SHAPES[f][fact_part], a.release_dpi)
                if got and not got[1].get('transparent'):
                    opaque_fallback = got; break
    if opaque_fallback is None and len(a.scans) == 1 and fmt == 'vinyl' and fact_part == 'insert':
        # One scan that is clearly smaller than the glass in one direction (216 x 297 mm; a full glass scan is exactly
        # that): the scanner cropped it to the sheet itself (A4 card with Set This Thing On Fire: 208 x 295 mm). If
        # cutting finds no edge, the scan is the sheet: cut off nothing more.
        got = already_cut(a.scans[0], ('rect', (20, 1000), (20, 1000), False), a.release_dpi)
        if got and not got[1].get('transparent'):
            mm_ = sorted(got[1]['mm'])
            if mm_[1] <= 299 and (mm_[0] <= 211 or mm_[1] <= 292):
                opaque_fallback = got
    # Fact: if the cut fits no CD size but the whole image does, the image was already cut out (white card up to the
    # image edge: Dominique back 121 mm, cut at 115 mm).
    if (opaque_fallback and fmt.startswith('cd') and facts and facts.get('verdict') != 'FAILED'
            and box_of(facts) and not fits_cd(box_of(facts))):
        facts = {'verdict': 'FAILED'}
    # Fact: outside the card lies the lid (plain and light). If there is still print between the cut and the image
    # edge, the card continues to the image edge: the image was already cut out (Deena booklet 119.7 mm: the cut fell
    # in the photo).
    if (opaque_fallback and fmt.startswith('cd') and facts and facts.get('verdict') != 'FAILED'
            and (facts.get('precise_mm') or facts.get('box_mm')) and print_outside(raw, facts)):
        facts = {'verdict': 'FAILED'}
    if opaque_fallback and (facts is None or facts.get('verdict') == 'FAILED'):
        # no edge found and the whole scan already has the size of this part: already cut out
        img0, note = opaque_fallback
        cv2.imwrite(crop, img0)
        facts = {'verdict': 'GOOD', 'why': [], 'dpi': note['dpi'], 'already_cut': note}
        json.dump(facts, open(crop + '.facts.json', 'w'))
        result['applied'] = (f'the scanner cut this scan to the sheet itself ({note["mm"][0]} x {note["mm"][1]} mm, no edge found inside); not cropped again'
                             if fmt == 'vinyl' and fact_part == 'insert' else
                             f'already cut ({note["mm"][0]} x {note["mm"][1]} mm matches the facts, no edge found inside); not cropped again')
    if facts is None:
        result.update(verdict='FAILED', why=[fe.stderr.strip().splitlines()[-1] if fe.stderr.strip() else 'cropping failed'])
        print(json.dumps(result)); return
    if facts.get('verdict') == 'FAILED' and a.part == 'inside' and fmt == 'vinyl' and not already:
        # Fact: an opened sleeve is two panels (about 62 x 31 cm). If that does not fit these scans but a separate
        # sheet does, it is a separate sheet: the measured shape decides (as for CD packaging).
        step('no opened gatefold in these scans; measuring as a single sheet')
        subprocess.run([PY, os.path.join(HERE, 'scan_facts.py'), raw, 'insert', '--format', fmt, '--out', crop], capture_output=True, text=True)
        try:
            sheet = json.load(open(crop + '.facts.json'))
        except (OSError, ValueError):
            sheet = None
        if sheet and sheet.get('verdict') != 'FAILED':
            facts = sheet; fact_part = 'insert'
            result['applied'] = (result.get('applied', '') + ' measured as a single sheet, not an opened gatefold (for a loose sheet or booklet page use the Insert slot)').strip()
        else:
            facts = {'verdict': 'FAILED', 'why': ['this is not an opened gatefold sleeve (two panels, about 62 x 31 cm), and no single sheet was found either. '
                                               'Inside is only for a gatefold; put a loose sheet or a booklet page in an Insert slot, with all scans of that one side.']}
    if facts.get('verdict') == 'FAILED':
        result.update(verdict='FAILED', why=facts.get('why', ['not found']))
        print(json.dumps(result)); return
    dpi = facts.get('dpi') or 300.0
    why = result['why'] + list(facts.get('why', []))
    if facts.get('vinyl_label_spindle') and raw in spindle_measurements:
        _,source,arcs = spindle_measurements[raw]
        result['vinyl_label_spindle'] = dict(facts['vinyl_label_spindle'],source=source)
        if arcs:
            result['vinyl_label_spindle']['arc_sources'] = arcs
    if facts.get('message'):
        result['message'] = facts['message']
    img = cv2.imread(crop, cv2.IMREAD_UNCHANGED)
    render_crop = crop
    if fmt == 'vinyl' and cut_circle is not None and img is not None:
        tone_notes = [note for note in why if note.startswith('record tone near the cut:')]
        if tone_notes:
            from scan_rim import confirm_source_rim_tone
            sectors = [sector for note in tone_notes for sector in re.findall(r'\d+° \([\d.]+\)', note)]
            angles = sorted({int(sector.split('°')[0]) for sector in sectors})
            try:
                supported = confirm_source_rim_tone(img, scans_in, dpi, angles)
            except (OSError, ValueError, cv2.error):
                supported = {}
            if supported:
                result['source_rim_tone_evidence'] = supported
                result['source_edge_notes'] = [
                    'darker rim also present in the original scans at '
                    + ', '.join(f'{angle}°' for angle in sorted(supported))]
                why = [note for note in why if note not in tone_notes]
                remaining = [sector for sector in sectors if int(sector.split('°')[0]) not in supported]
                if remaining:
                    why.append('record tone near the cut: darker than the nearby vinyl at ' + ', '.join(remaining)
                               + ' (levels out of 255; not corroborated by the source scans)')
    if (not already and fmt == 'vinyl' and img is not None and cut_circle is None
            and facts.get('cut_circle_px') and decision.get('crop') != 'keep'):
        import scan_rim
        try:
            refinements = scan_rim.refine(img, facts, raw + '.scans.json', scans_in)
        except (OSError, ValueError, cv2.error):
            refinements = []
        if refinements:
            result['rim_sources'] = refinements
            result['applied'] = (result.get('applied', '') + ' record rim improved from overlapping scans').strip()
            why = [note for note in why if not note.startswith('record tone near the cut:')]
            audit = {'verdict': 'GOOD', 'why': []}
            SF.report_vinyl_edge_tone(audit, img, dpi / 25.4, True)
            why.extend(audit['why'])
            render_crop = os.path.join(a.work, f'{a.part}_rim.png')
            if not cv2.imwrite(render_crop, img):
                raise OSError('Could not save the refined record rim')
    if not already and fmt.startswith('cd') and SF.SHAPES[fmt][fact_part][0] == 'rect' and img is not None:
        better = colour_extent(raw, dpi, img, fmt, fact_part)
        if better is not None:
            img, mm = better
            cv2.imwrite(crop, img)
            why = [w for w in why if not w.startswith('not square')]
            result['applied'] = (result.get('applied', '') + f' cut on the outer edge of the coloured card ({mm[0]:.1f} x {mm[1]:.1f} mm): the found edge lay inside the print').strip()
    if why and decision.get('crop') == 'square' and 'sides' in facts:
        img, weak = square_up(img, facts['sides'])
        why = [w for w in why if not w.startswith('not square')]
        result['applied'] = f'square ({weak} side moved in)'
        cv2.imwrite(crop, img)
    # Fact: the measured size must fit the packaging (the edges can still move inwards after the coarse search). If it
    # does not fit, the choice of packaging or the edge is wrong.
    spec = SF.SHAPES[fmt][fact_part]
    if spec[0] == 'rect' and img is not None:
        wm, hm = img.shape[1] / dpi * 25.4, img.shape[0] / dpi * 25.4
        (wl, wh), (hl, hh) = spec[1], spec[2]
        fits = lambda W, H: wl - 1 <= W <= wh + 1 and hl - 1 <= H <= hh + 1
        if not (fits(wm, hm) or fits(hm, wm)) and not (isinstance(facts, dict) and (facts.get('loose_sheet_mm') or (fmt == 'vinyl' and fact_part == 'insert' and facts.get('already_cut')))):
            # (a separate sheet of its own size, measured in scan_facts, need not have the standard size)
            why.append(f'measured {wm:.1f} x {hm:.1f} mm, but this packaging is {wl}-{wh} x {hl}-{hh} mm: check the packaging choice')
    # upright
    check_shape = img.shape
    check_rotation = 0
    words_note = None
    words = None
    vinyl_insert = fmt == 'vinyl' and fact_part == 'insert'
    disc = SF.SHAPES[fmt][fact_part][0] == 'disc'
    if image_side:
        if decision.get('rotate') in (0, *ROTATE):
            check_rotation = decision['rotate']
            if check_rotation:
                img = cv2.rotate(img, ROTATE[check_rotation])
            result['upright'] = {'rotate_clockwise': check_rotation, 'verdict': 'GOOD', 'read_upright': []}
        else:
            result['upright'] = {'rotate_clockwise': 0, 'verdict': 'DOUBT', 'read_upright': []}
            why.insert(0, 'which way is up: picture side without a paper label or tracklist; choose the orientation from the image')
    elif not ((jacket_cut or vinyl_insert) and decision.get('rotate') in (0, *ROTATE)):
        try:
            words = release_words(a.discogs, disc=disc) if a.discogs else []
        except Exception as e:
            words = []
            words_note = f'which way is up: the text of the release could not be fetched from Discogs ({e})'
        args = [PY, os.path.join(HERE, 'scan_upright.py'), crop, '--words', os.path.join(a.work, 'words.json')]
        if not vinyl_insert:
            args += ['--out', up]
        json.dump(words, open(os.path.join(a.work, 'words.json'), 'w'))
        if disc:
            args += ['--disc', '--dpi', str(dpi)] + (['--lanczos'] if fmt == 'vinyl' else [])   # sharper rotation (vinyl)
            if fmt == 'vinyl' and re.fullmatch(r'side[a-d]',fact_part):
                args += ['--record-side',fact_part[-1]]
        elif vinyl_insert:
            args += ['--loose-vinyl-sheet']
            if len(scans_in) > 1:
                args += ['--booklet-overlap']
        if render_crop != crop:
            args += ['--pixels', render_crop]
        credit = False, None
        if vinyl_insert and len(scans_in) > 1:
            from scan_leaf_orientation import early_booklet_credit
            credit = early_booklet_credit(img)
        import scan_upright as _R
        step('macOS text recognition is not answering: setting it upright with the Discogs photo' if _R.ocr_unavailable()
             else 'reading text to set it upright (macOS text recognition)' + (' and straightening the label' if disc else ''))
        ro = subprocess.run(args, stdout=subprocess.PIPE, text=True)
        try:
            upright = json.loads(ro.stdout.strip().splitlines()[-1])
            if vinyl_insert and (ro.returncode or not isinstance(upright, dict)
                    or upright.get('verdict') not in ('GOOD', 'READABLE', 'DOUBT')
                    or (upright.get('verdict') != 'DOUBT' and upright.get('rotate_clockwise') not in (0, *ROTATE))):
                raise ValueError('incomplete insert orientation')
        except (ValueError, IndexError):
            upright = {'verdict': 'DOUBT'}
            if vinyl_insert:
                import scan_vinyl_ocr
                reader = scan_vinyl_ocr.current()
                if reader is not None:
                    reader.mark('booklet-incomplete')
        result['upright'] = {k: upright.get(k) for k in ('rotate_clockwise', 'verdict', 'read_upright')}
        turned = cv2.imread(up, cv2.IMREAD_UNCHANGED) if os.path.exists(up) else None
        if vinyl_insert:
            # Only transfer the measured angle. Rotate this exact crop once,
            # irrespective of whether a temporary orientation image exists.
            turn, evidence, note = insert_orientation(img, upright, credit, a.discogs, len(scans_in) > 1)
            if turn is None:
                result['upright'] = dict(rotate_clockwise=0, verdict='DOUBT', read_upright=[])
                why.append('which way is up: ' + note)
            else:
                check_rotation = int(turn)
                if check_rotation:
                    img = cv2.rotate(img, ROTATE[check_rotation])
                result['upright'] = dict(rotate_clockwise=check_rotation, verdict='GOOD', read_upright=evidence)
                if note:
                    result['applied'] = (result.get('applied', '') + ' ' + note).strip()
        elif upright.get('verdict') == 'GOOD':
            if turned is not None:
                img = turned
                check_rotation = upright.get('rotate_clockwise')
        else:
            # No clear orientation: Sleeve does not guess. The image stays as it was cut, except a label straightened
            # on its title (that was measured, only not certain): you see it straightened. Your rotation applies to
            # exactly the image you saw.
            base = cv2.imread(render_crop, cv2.IMREAD_UNCHANGED)
            title_only = 'title only' in (upright.get('read_upright') or [])
            shown = turned if (title_only and turned is not None) else base
            img = shown
            check_rotation = upright.get('rotate_clockwise') if title_only and turned is not None else 0
            if not title_only:
                result['upright']['rotate_clockwise'] = 0   # nothing was turned
            if decision.get('rotate') in ROTATE or decision.get('rotate') == 0:
                img = cv2.rotate(shown, ROTATE[decision['rotate']]) if decision['rotate'] else shown
                check_rotation = (check_rotation or 0) + decision['rotate']
                result['applied'] = (result.get('applied', '') + f' rotated {decision["rotate"]}').strip()
            elif title_only:
                why.append('which way is up: the label was set straight on the title only (no tracklist read); a title can be printed at an angle')
            else:
                # no known text: the Discogs photo of this release determines the orientation
                orientation_source = cv2.imread(crop, cv2.IMREAD_UNCHANGED) if render_crop != crop else base
                got = discogs_orientation(orientation_source, a.discogs, disc) if a.discogs else None
                if got:
                    ang_d, nk = got
                    check_rotation = ang_d
                    if disc:
                        hh, ww = base.shape[:2]
                        Rm = cv2.getRotationMatrix2D((ww / 2, hh / 2), -ang_d, 1.0)
                        img = cv2.warpAffine(base, Rm, (ww, hh), flags=cv2.INTER_CUBIC, borderValue=(0, 0, 0, 0))
                    else:
                        img = cv2.rotate(base, ROTATE[int(ang_d)]) if int(ang_d) else base
                    result['upright'] = {'rotate_clockwise': round(ang_d, 1), 'verdict': 'GOOD', 'read_upright': [f'Discogs photo ({nk} matching points)']}
                    result['applied'] = (result.get('applied', '') + ' upright from the Discogs photo').strip()
                elif upright.get('verdict') == 'READABLE':
                    # fact: other text on this part clearly reads in one orientation
                    if turned is not None:
                        img = turned
                        check_rotation = upright.get('rotate_clockwise')
                    result['upright'] = {'rotate_clockwise': upright.get('rotate_clockwise'), 'verdict': 'GOOD', 'read_upright': upright.get('read_upright')}
                    result['applied'] = (result.get('applied', '') + ' upright from readable text').strip()
                elif not disc and (turn := face_orientation(base)) is not None:
                    # fact: a face is upright (GF booklet: a full-page face, no text, no Discogs photo)
                    img = cv2.rotate(base, ROTATE[turn]) if turn else base
                    check_rotation = turn
                    result['upright'] = {'rotate_clockwise': turn, 'verdict': 'GOOD', 'read_upright': ['face (upright)']}
                    result['applied'] = (result.get('applied', '') + ' upright from a face').strip()
                else:
                    if disc and 'level: none' in (upright.get('read_upright') or []):
                        why.append('which way is up: label text was read, but no track rows could be levelled')
                    else:
                        why.append('which way is up: no text could be read clearly' + (', and no Discogs photo matches clearly' if a.discogs else ''))
    elif decision.get('rotate') in ROTATE or decision.get('rotate') == 0:
        # no text to read, but you said how it must be: that applies (0.5.29 ignored this)
        if decision['rotate']:
            img = cv2.rotate(img, ROTATE[decision['rotate']])
            check_rotation = decision['rotate']
        if jacket_cut:
            result['upright'] = {'rotate_clockwise': check_rotation, 'verdict': 'GOOD', 'read_upright': []}
        elif vinyl_insert:
            result['upright'] = dict(rotate_clockwise=check_rotation, verdict='GOOD',
                                     read_upright=['booklet orientation chosen by you'])
        result['applied'] = (result.get('applied', '') + f' rotated {decision["rotate"]}').strip()
    else:
        why.append(words_note or 'which way is up: no Discogs release, so no known text to read')
    # side on the label (fact) against the slot
    if disc and fact_part.startswith('side') and not image_side:
        letter = side_on_label(img, dpi)
        result['side_on_label'] = letter
        if letter and a.part.startswith('side') and a.part != 'side' + letter:
            why.append(f'the label says side {letter.upper()}, the slot says {a.part[4:].upper()}')
    if (not already and not facts.get('already_cut') and fmt == 'vinyl'
            and fact_part.startswith('side') and disc and cut_circle is None
            and decision.get('crop') != 'keep' and img is not None):
        trimmed = inset_vinyl(img, dpi, facts.get('cut_diameter_mm'))
        if trimmed is not None:
            img = trimmed
            result['vinyl_inset_mm'] = VINYL_INSET_MM
            result['applied'] = (result.get('applied', '') + ' vinyl rim inset 2 mm').strip()
            measured_radius = facts.get('precise_diameter_mm', 0) / 2
            cut_radius = facts.get('cut_diameter_mm', 0) / 2 - VINYL_INSET_MM
            deviation = facts.get('precise_inward_mm', facts.get('precise_dev_mm'))   # only a deviation inwards counts
            if (deviation is not None and measured_radius > 0 and cut_radius > 0
                    and measured_radius - float(deviation) >= cut_radius + .2):
                removed = [note for note in why if re.match(r'^\d+ directions more than .* off the circle:', note)]
                why = [note for note in why if note not in removed]
                if removed:
                    result['source_edge_notes'] = removed
                    result['applied'] += ' measured rim deviations fall outside the exported cut'
            # Inspect the exported edge; the old reported edge has been removed.
            why = [note for note in why if not note.startswith('record tone near the cut:')]
            audit = {'verdict': 'GOOD', 'why': []}
            SF.report_vinyl_edge_tone(audit, img, dpi / 25.4, True)
            why.extend(audit['why'])
            rim_notes = [note for note in why if re.match(r'^\d+ directions more than .* off the circle:',note)]
            if rim_notes and not audit['why'] and not image_side:
                from scan_rim import confirm_exported_edge
                angles = sorted({int(angle) for note in rim_notes for angle in re.findall(r'(\d+)deg',note)})
                try:
                    rim_check = confirm_exported_edge(img, scans_in, dpi, angles, check_rotation)
                except (OSError,ValueError,cv2.error):
                    rim_check = None
                if rim_check:
                    result['exported_rim_evidence'] = rim_check
                    result['source_edge_notes'] = rim_notes
                    why = [note for note in why if note not in rim_notes]
                    result['applied'] += ' exported cut corroborated inside the rim by the original scans'
    check_trim_left = check_trim_top = 0
    if (fmt == 'vinyl' and fact_part == 'insert' and img is not None
            and not already and not facts.get('already_cut') and decision.get('crop') != 'keep'):
        _, proposed_cut = SF.trim_white_insert_sides(img, dpi / 25.4)
        print_boxes = []
        if any(proposed_cut):
            import scan_upright as _margin_text
            if words is None and a.discogs:
                # Choosing the direction still leaves the printed margin to protect.
                try:
                    words = release_words(a.discogs, disc=False)
                except Exception:
                    words = []
            lines = _margin_text.faint_known_lines(img, words)
            read_scale = min(1., 1600 / max(img.shape[:2]))
            print_boxes = [tuple(float(v) / read_scale for v in line['box']) for line in lines]
        img, side_cut = SF.trim_white_insert_sides(img, dpi / 25.4, print_boxes)
        if side_cut != proposed_cut:
            result['margin_print_protected_px'] = list(proposed_cut)
            result['margin_print_evidence'] = [{'text': line['text'], 'box_native': list(box)}
                                               for line, box in zip(lines, print_boxes)]
        check_trim_left += side_cut[0]
        if any(side_cut):
            result['white_margin_trimmed_px'] = list(side_cut)
            result['applied'] = (result.get('applied', '') + ' trimmed shadow along white paper').strip()
        if SF.level_white_insert_sides(img, dpi / 25.4):
            result['applied'] = (result.get('applied', '') + ' levelled light against nearby blank paper').strip()
        # The old warning describes the raw orientation and untreated margins.
        # Inspect the actual upright, trimmed and locally levelled paper again.
        why = [note for note in why if not note.startswith('paper tone near the cut:')]
        paper_audit = {'verdict': 'GOOD', 'why': []}
        SF.report_vinyl_edge_tone(paper_audit, img, dpi / 25.4, False)
        why.extend(paper_audit['why'])
        if paper_audit.get('applied'):
            result['applied'] = (result.get('applied', '') + ' ' + paper_audit['applied']).strip()
    if (not jacket_cut and fmt == 'vinyl' and a.part == 'front' and img is not None
            and not already and not facts.get('already_cut') and decision.get('crop') != 'keep'
            and os.environ.get('SLEEVE_COVER_SIDE_SHADOW', '1') == '1'):
        img, side_cut = SF.trim_cover_sides(img, dpi / 25.4)
        check_trim_left += side_cut[0]
        if any(side_cut):
            result['cover_side_trimmed_px'] = list(side_cut)
            result['applied'] = (result.get('applied', '') + ' trimmed measured strips along the cover sides').strip()
    if (not jacket_cut and fmt == 'vinyl' and a.part in ('front', 'back') and img is not None and img.ndim == 3
            and not already and not facts.get('already_cut') and decision.get('crop') != 'keep'
            and os.environ.get('SLEEVE_EDGE_LINE', '1') == '1'):
        img, line_cut = SF.trim_dark_edge_lines(img, dpi / 25.4)
        check_trim_top += line_cut[0]
        check_trim_left += line_cut[3]
        if any(line_cut):
            result['edge_line_trimmed_px'] = list(line_cut)
            mm_ = ', '.join(f'{n} {v / (dpi / 25.4):.2f} mm' for n, v in zip(('top', 'right', 'bottom', 'left'), line_cut) if v)
            result['applied'] = (result.get('applied', '') + f' thin dark line along the cut trimmed ({mm_})').strip()
    if a.window_detail and a.part == 'front' and fmt == 'vinyl':
        import scan_window_detail
        try:
            img, detail = scan_window_detail.merge_detail(img, a.window_detail, dpi)
            result['window_detail'] = detail
            result['applied'] = (result.get('applied', '') + ' opening restored from the complete detail scan').strip()
        except ValueError as error:
            why.append('detail scan: ' + str(error))
    if (fmt == 'vinyl' and fact_part == 'insert' and len(scans_in) > 1 and not already
            and facts.get('raw_to_crop_px') and decision.get('crop') not in ('keep', 'square')):
        from scan_final_check import quarter_turn_matrix
        from scan_vinyl_booklet import booklet_source_frames, is_large_sheet, recover_booklet_edge
        try:
            geometry = quarter_turn_matrix(check_shape, check_rotation)
            geometry = geometry @ np.vstack([facts['raw_to_crop_px'], [0, 0, 1]])
            geometry[0, 2] -= check_trim_left
            img, recovered = recover_booklet_edge(img, level_raw if levelled else raw, scans_in, geometry, dpi)
        except (OSError, ValueError, KeyError, MemoryError, np.linalg.LinAlgError, cv2.error) as error:
            print(f'Booklet print recovery unavailable: {error}', file=sys.stderr, flush=True)
        else:
            if recovered:
                result['booklet_edge_restored_mm'] = recovered
                where = recovered['side']
                result['applied'] = (result.get('applied', '') +
                                     f' recovered source print along the {where} booklet edge').strip()
                if where == 'left':
                    check_trim_left -= recovered['pixels']
                elif where == 'top':
                    check_trim_top -= recovered['pixels']
            if is_large_sheet(img, dpi / 25.4):
                geometry[0,2] += recovered['pixels'] if recovered and recovered['side']=='left' else 0
                geometry[1,2] += recovered['pixels'] if recovered and recovered['side']=='top' else 0
                try:
                    result['booklet_source_frames'] = booklet_source_frames(
                        level_raw if levelled else raw, scans_in, geometry)
                    result['booklet_stitch_check'] = dict(path=str(level_raw if levelled else raw),frame=geometry.tolist())
                except (OSError,ValueError,KeyError,cv2.error) as error:
                    print(f'Booklet tile geometry unavailable: {error}',file=sys.stderr,flush=True)
    if (fmt == 'vinyl' and not disc and result.get('seamDetails')
            and facts.get('raw_to_crop_px') and img is not None):
        import scan_final_check
        try:
            geometry = scan_final_check.quarter_turn_matrix(check_shape, check_rotation)
            geometry = geometry @ np.vstack([facts['raw_to_crop_px'], [0, 0, 1]])
            geometry[0, 2] -= check_trim_left
            geometry[1, 2] -= check_trim_top
            why, check = scan_final_check.recheck(img, result['seamDetails'], geometry,
                                                why, result.get('window_detail'))
            if check is not None and a.part == 'inside' and not decision:
                why, check, repair_source = scan_final_check.repair_gatefold_seam(
                    img, result['seamDetails'], geometry, why, check, raw + '.scans.json', a.scans, dpi)
                if repair_source:
                    result['applied'] = (result.get('applied','') + f' gatefold seam restored from {repair_source} and verified against the source').strip()
            if check is not None:
                result['final_source_check'] = check
                if check.get('details'):
                    result['seamDetails'] = check['details']
        except (OSError, ValueError, KeyError, IndexError, TypeError, cv2.error) as error:
            result['final_source_check'] = {'unavailable': str(error)}
    if why and decision.get('crop') == 'keep':
        result['applied'] = (result.get('applied', '') + ' kept as it is').strip()
        why = []                                           # your decision 'leave as is' = done
    result['why'] = why
    if why:
        result['verdict'] = 'DOUBT'; result['choices'] = choices_for(why)
        if any(w.startswith('not scanned:') for w in why):
            result['verdict'] = 'FAILED'                     # a piece is missing on the scans: scan again
        if any(w.startswith('which way is up') for w in why):
            result['choices'] += ['rotate90', 'rotate180', 'rotate270']
    # gatefold: split into two panels (fact: two equal halves side by side)
    panels = [(a.part, img)]
    fold_edges = ()
    if a.part == 'inside' and fmt == 'vinyl' and img.shape[1] > 1.7 * img.shape[0]:
        half = img.shape[1] // 2
        panels = [('insert_left', img[:, :half]), ('insert_right', img[:, half:])]
        fold_edges = ('right', 'left')
    elif a.part == 'inside' and fmt == 'vinyl' and img.shape[0] > 1.7 * img.shape[1]:
        half = img.shape[0] // 2
        panels = [('insert_left', img[:half]), ('insert_right', img[half:])]
        fold_edges = ('bottom', 'top')
    if len(panels) > 1:
        paths = []
        for (side_part, pimg), fold in zip(panels, fold_edges):
            nm = None
            if a.discogs and not a.own_names:
                try:
                    import scan_name as N
                    nm = N.release_name(a.discogs, side_part, a.variant, a.year)
                except Exception:
                    pass
            named = bool(nm)
            nm = nm or f'{os.path.splitext(os.path.basename(a.scans[0]))[0]}_{side_part}'
            os.makedirs(a.out, exist_ok=True)
            pth = os.path.join(a.out, nm + '.png'); n = 2
            while os.path.exists(pth) and not a.decision:
                pth = os.path.join(a.out, f'{nm}_{n}.png'); n += 1
            if disc and pimg.ndim == 3 and pimg.shape[2] == 4:
                pimg = pimg.copy(); pimg[pimg[:, :, 3] == 0, :3] = 255     # transparent = no scan: carry no colour of the sheet or lid along
            cv2.imwrite(pth, pimg)
            try:
                from PIL import Image
                with Image.open(pth) as im:
                    im.load(); im.save(pth, dpi=(dpi, dpi))
            except Exception:
                pass
            paths.append({'path': pth, 'part': side_part, 'namesApplied': named, 'paper_internal_edges': [fold],
                          'size_mm': [round(pimg.shape[1] / dpi * 25.4, 1), round(pimg.shape[0] / dpi * 25.4, 1)]})
        result['path'] = paths[0]['path']; result['panels'] = paths; result['dpi'] = dpi
        if result.get('why_note'):
            result['applied'] = (result.get('applied', '') + ' ' + result['why_note']).strip()
        result['size_mm'] = [round(img.shape[1] / dpi * 25.4, 1), round(img.shape[0] / dpi * 25.4, 1)]
        for f in (raw, raw + '.scans.json', level_raw, level_raw + '.scans.json', edge_raw, edge_raw + '.scans.json', edge_crop, edge_crop + '.facts.json', crop, crop + '.facts.json', up):
            if os.path.exists(f):
                os.remove(f)
        print(json.dumps(result, ensure_ascii=False)); return
    # name
    name = None
    if a.discogs and not a.own_names:
        try:
            import scan_name as N
            name = N.release_name(a.discogs, a.part, a.variant, a.year)
        except Exception as e:                             # no connection or the like: neutral name
            result['name_note'] = str(e)
    result['namesApplied'] = bool(name and not a.target)
    name = name or f'{os.path.splitext(os.path.basename(a.scans[0]))[0]}_{a.part}'
    os.makedirs(a.out, exist_ok=True)
    # Sleeve 0.5.53, fact: the n-th part with the same name in scan order gets _n. Two parts run at once; whichever
    # finished first got the name without a number (Queen For A Day 2021: _insert was the lyric sheet of side B, scans
    # 35-38).
    occ = max(1, a.occurrence)
    path = os.path.join(a.out, name + ('.png' if occ == 1 else f'_{occ}.png')); n = occ + 1
    while os.path.exists(path) and not a.decision:
        path = os.path.join(a.out, f'{name}_{n}.png'); n += 1
    if a.target:
        # Fact: a decision applies to the file you saw. Two inserts have the same name (_insert and _insert_2);
        # without this the second overwrote the first (0.5.29).
        path = a.target
    if a.level_vinyl and SF.SHAPES.get(fmt, SF.SHAPES['vinyl']).get(fact_part, ('rect',))[0] == 'disc':
        # Option (owner, 14 Nov): brighten light patches in plain vinyl to the brightness all around; measured,
        # nothing invented
        import scan_even
        img, lv_ = scan_even.level(img, dpi)
        if lv_.get('levelled'):
            result['applied'] = (result.get('applied', '') + f" vinyl tone levelled (up to {lv_['max_L']} L lighter)").strip()
        else:
            result['applied'] = (result.get('applied', '') + ' vinyl tone not levelled: ' + lv_.get('why', '')).strip()
    if disc and img.ndim == 3 and img.shape[2] == 4:
        img = img.copy(); img[img[:, :, 3] == 0, :3] = 255                 # same (the edge can be black after straightening)
    if vinyl_insert:
        save_insert(path, img, dpi)
    else:
        cv2.imwrite(path, img)
        try:                                               # set the dpi in the file
            from PIL import Image
            with Image.open(path) as im:
                im.load(); im.save(path, dpi=(dpi, dpi))
        except Exception:
            pass
    result['path'] = path; result['dpi'] = dpi
    if result.get('why_note'):
        result['applied'] = (result.get('applied', '') + ' ' + result['why_note']).strip()
    result['size_mm'] = [round(img.shape[1] / dpi * 25.4, 1), round(img.shape[0] / dpi * 25.4, 1)]
    booklet_stitch = result.get('booklet_stitch_check', {}).get('path')
    if not a.keep_booklet_stitch or result['verdict'] not in ('GOOD', 'DOUBT'):
        booklet_stitch = None
        result.pop('booklet_stitch_check', None)
    for f in (raw, raw + '.scans.json', level_raw, level_raw + '.scans.json', edge_raw, edge_raw + '.scans.json', edge_crop, edge_crop + '.facts.json', crop, crop + '.facts.json', up, render_crop):   # clean up intermediate files (1200 dpi: about 1.5 GB)
        if f != booklet_stitch and os.path.exists(f):
            os.remove(f)
    note_fast_reading(result)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
